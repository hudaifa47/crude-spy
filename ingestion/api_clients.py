"""
crude_oil_intel/ingestion/api_clients.py
========================================
Pluggable, production-grade API clients for EIA, FRED, Copernicus CDSE,
NewsAPI, and NOAA RSS.  All clients share a common BaseAPIClient that
handles:
  - Exponential back-off with jitter
  - Per-host rate-limiting (token-bucket)
  - Structured logging with data_age tracking
  - Graceful degradation: returns DataResult(status='STALE') on 4xx/5xx
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional
from xml.etree import ElementTree

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared result container
# ---------------------------------------------------------------------------

@dataclass
class DataResult:
    """Unified response envelope returned by every API client method."""
    status: str                     # 'OK' | 'STALE' | 'ERROR'
    data: Any = None                # parsed payload (dict / list / str)
    http_code: Optional[int] = None
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = ""
    error: Optional[str] = None

    @property
    def is_fresh(self) -> bool:
        return self.status == "OK"


# ---------------------------------------------------------------------------
# Token-bucket rate limiter (thread-safe)
# ---------------------------------------------------------------------------

class TokenBucket:
    """
    Classic token-bucket for rate limiting.
    capacity  — maximum burst size (tokens)
    refill_rate — tokens added per second
    """

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self._capacity = capacity
        self._tokens = capacity
        self._refill_rate = refill_rate
        self._last_refill = time.monotonic()
        self._lock = Lock()

    def consume(self, tokens: float = 1.0, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
            wait = (tokens - self._tokens) / self._refill_rate
            if time.monotonic() + wait > deadline:
                return False
            time.sleep(min(wait, 0.5))

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_rate)
        self._last_refill = now


# ---------------------------------------------------------------------------
# Base client
# ---------------------------------------------------------------------------

class BaseAPIClient:
    """
    Shared HTTP machinery for all data sources.

    Sub-classes only need to implement `_build_request()` and `_parse_response()`.
    """

    DEFAULT_RETRY_CODES = {429, 500, 502, 503, 504}
    MAX_RETRIES = 4
    BASE_BACKOFF = 1.0      # seconds
    MAX_BACKOFF  = 60.0     # seconds

    def __init__(
        self,
        base_url: str,
        source_name: str,
        rate_limit_rps: float = 2.0,    # requests per second
        timeout: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.source_name = source_name
        self._bucket = TokenBucket(capacity=rate_limit_rps * 5, refill_rate=rate_limit_rps)
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; python-httpx/0.27)"},
        )

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def fetch(self, endpoint: str, params: dict | None = None, **kwargs) -> DataResult:
        """Rate-limited, retrying GET request. Returns DataResult."""
        if not self._bucket.consume():
            logger.warning("[%s] Rate limit budget exhausted", self.source_name)
            return DataResult(status="STALE", source=self.source_name,
                              error="Rate limit budget exhausted")

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        last_error: Optional[str] = None

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = self._client.get(url, params=params, **kwargs)
                http_code = response.status_code

                if http_code == 200:
                    parsed = self._parse_response(response)
                    return DataResult(status="OK", data=parsed,
                                      http_code=http_code, source=self.source_name)

                last_error = f"HTTP {http_code}: {response.text[:200]}"

                if http_code == 403:
                    # Auth error — no point retrying
                    logger.error("[%s] 403 Forbidden. Check API key.", self.source_name)
                    return DataResult(status="STALE", http_code=403,
                                      source=self.source_name, error=last_error)

                if http_code not in self.DEFAULT_RETRY_CODES:
                    return DataResult(status="ERROR", http_code=http_code,
                                      source=self.source_name, error=last_error)

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_error = str(exc)
                logger.warning("[%s] Network error (attempt %d/%d): %s",
                               self.source_name, attempt + 1, self.MAX_RETRIES, exc)

            if attempt < self.MAX_RETRIES:
                sleep_s = min(
                    self.MAX_BACKOFF,
                    self.BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 1)
                )
                logger.info("[%s] Backing off %.1fs before retry %d",
                            self.source_name, sleep_s, attempt + 2)
                time.sleep(sleep_s)

        return DataResult(status="STALE", source=self.source_name, error=last_error)

    def _parse_response(self, response: httpx.Response) -> Any:
        """Override in sub-classes. Default: parse JSON."""
        return response.json()

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---------------------------------------------------------------------------
# EIA (U.S. Energy Information Administration)
# ---------------------------------------------------------------------------

class EIAClient(BaseAPIClient):
    """
    Fetches weekly U.S. crude oil inventory data with a Cushing, OK focus.
    EIA API v2: https://api.eia.gov/v2/
    """

    # Series IDs
    CUSHING_STOCKS   = "PET.W_EPC0_SAX_YCUOK_MBBL.W"   # Cushing stocks (thousand BBL)
    TOTAL_US_STOCKS  = "PET.WCRSTUS1.W"                  # Total U.S. crude stocks

    def __init__(self, api_key: str) -> None:
        super().__init__(
            base_url="https://api.eia.gov",
            source_name="EIA",
            rate_limit_rps=0.5,
        )
        self._api_key = api_key

    def get_cushing_inventory(self, num_periods: int = 12) -> DataResult:
        """Returns last `num_periods` weekly Cushing stocks observations."""
        result = self.fetch(
            "/v2/petroleum/stoc/wstk/data/",
            params={
                "api_key":              self._api_key,
                "frequency":            "weekly",
                "data[0]":              "value",
                "facets[duoarea][]":    "YCUOK",
                "facets[product][]":    "EPC0",
                "facets[process][]":    "SAX",
                "sort[0][column]":      "period",
                "sort[0][direction]":   "desc",
                "length":               num_periods,
            }
        )
        if result.is_fresh:
            result.data = self._normalise_eia_v2(result.data, "crude_inventory_cushing_bbl")
        return result

    @staticmethod
    def _normalise_eia_v2(raw: dict, metric_name: str) -> list[dict]:
        """Normalise EIA v2 wstk response."""
        rows = []
        for obs in raw.get("response", {}).get("data", []):
            try:
                ts_utc = datetime.strptime(obs["period"], "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
                rows.append({
                    "ts_utc":      ts_utc.isoformat(),
                    "metric_name": metric_name,
                    "value":       float(obs["value"]) * 1_000,  # MBBL → BBL
                    "unit":        "BBL",
                })
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning("EIA v2 parse error: %s", exc)
        return rows

    def get_series(self, series_id: str, num_periods: int = 52) -> DataResult:
        """Generic series fetch for any EIA v2 series."""
        result = self.fetch(
            f"/seriesid/{series_id}",
            params={"api_key": self._api_key, "num": num_periods}
        )
        return result

    @staticmethod
    def _normalise_eia_v1(raw: dict, metric_name: str) -> list[dict]:
        """Normalise EIA v1 /seriesid response."""
        rows = []
        series_list = raw.get("series", [])
        if not series_list:
            return rows
        for obs in series_list[0].get("data", []):
            # obs format: ["20240329", 123456]
            try:
                period_str = str(obs[0])   # e.g. "20240329"
                ts_utc = datetime.strptime(period_str, "%Y%m%d").replace(
                    tzinfo=timezone.utc
                )
                rows.append({
                    "ts_utc":      ts_utc.isoformat(),
                    "metric_name": metric_name,
                    "value":       float(obs[1]) * 1_000,  # kBBL → BBL
                    "unit":        "BBL",
                })
            except (ValueError, TypeError, IndexError) as exc:
                logger.warning("EIA v1 parse error for %s: %s", obs, exc)
        return rows

    @staticmethod
    def _normalise_eia(raw: dict, metric_name: str) -> list[dict]:
        """Normalise EIA v2 response to a list of {ts_utc, value, metric_name}."""
        rows = []
        for obs in raw.get("response", {}).get("data", []):
            period_str = obs.get("period", "")        # '2024-03-29'
            try:
                ts_utc = datetime.strptime(period_str, "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
                rows.append({
                    "ts_utc":      ts_utc.isoformat(),
                    "metric_name": metric_name,
                    "value":       float(obs.get("value", 0)) * 1_000,  # kBBL → BBL
                    "unit":        "BBL",
                })
            except (ValueError, TypeError) as exc:
                logger.warning("EIA parse error for period %s: %s", period_str, exc)
        return rows


# ---------------------------------------------------------------------------
# FRED (Federal Reserve Economic Data)
# ---------------------------------------------------------------------------

class FREDClient(BaseAPIClient):
    """
    Fetches macro signals from FRED API.
    Docs: https://fred.stlouisfed.org/docs/api/fred/
    """

    SERIES_DEXINUS = "DEXINUS"   # USD/INR daily
    SERIES_FEDFUNDS = "FEDFUNDS" # Effective Federal Funds Rate

    def __init__(self, api_key: str) -> None:
        super().__init__(
            base_url="https://api.stlouisfed.org/fred",
            source_name="FRED",
            rate_limit_rps=2.0,
        )
        self._api_key = api_key

    def get_series(self, series_id: str, observation_start: str | None = None,
                   limit: int = 100) -> DataResult:
        """
        Fetch observations for a FRED series.
        observation_start: 'YYYY-MM-DD'
        """
        params = {
            "series_id":    series_id,
            "api_key":      self._api_key,
            "file_type":    "json",
            "sort_order":   "desc",
            "limit":        limit,
        }
        if observation_start:
            params["observation_start"] = observation_start

        result = self.fetch("/series/observations", params=params)
        if result.is_fresh:
            result.data = self._normalise_fred(result.data, series_id)
        return result

    def get_usd_inr(self, days: int = 30) -> DataResult:
        return self.get_series(self.SERIES_DEXINUS, limit=days)

    def get_fed_funds_rate(self) -> DataResult:
        return self.get_series(self.SERIES_FEDFUNDS, limit=12)

    @staticmethod
    def _normalise_fred(raw: dict, series_id: str) -> list[dict]:
        rows = []
        metric_map = {
            "DEXINUS":   ("usd_inr_rate",     "INR"),
            "FEDFUNDS":  ("fed_funds_rate_pct", "%"),
        }
        metric_name, unit = metric_map.get(series_id, (series_id.lower(), ""))
        for obs in raw.get("observations", []):
            val_str = obs.get("value", ".")
            if val_str == ".":   # FRED uses '.' for missing data
                continue
            try:
                ts_utc = datetime.strptime(obs["date"], "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
                rows.append({
                    "ts_utc":      ts_utc.isoformat(),
                    "metric_name": metric_name,
                    "value":       float(val_str),
                    "unit":        unit,
                })
            except (ValueError, KeyError) as exc:
                logger.warning("FRED parse error: %s", exc)
        return rows


# ---------------------------------------------------------------------------
# Copernicus CDSE (Sentinel-1 / Sentinel-2 metadata)
# ---------------------------------------------------------------------------

class CopernicusClient(BaseAPIClient):
    """
    Queries the Copernicus Data Space Ecosystem OData API for Sentinel
    product metadata over Cushing, OK (35.98°N, 96.75°W).

    Authentication: OAuth2 client-credentials (token endpoint).
    Docs: https://documentation.dataspace.copernicus.eu/APIs/OData.html
    """

    TOKEN_URL   = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    ODATA_BASE  = "https://catalogue.dataspace.copernicus.eu/odata/v1"

    # Cushing, OK bounding box for catalogue search
    CUSHING_BBOX = (-97.25, 35.48, -96.25, 36.48)

    def __init__(self, client_id: str, client_secret: str,
                 username: str = "", password: str = "") -> None:
        super().__init__(
            base_url=self.ODATA_BASE,
            source_name="COPERNICUS",
            rate_limit_rps=1.0,
        )
        self._client_id = client_id
        self._client_secret = client_secret
        self._username = username
        self._password = password
        self._download_token: Optional[str] = None
        self._download_token_expiry: float = 0.0

    # Cushing tank farm area (tighter bbox for clip, ~8km × 8km)
    CUSHING_CLIP_BBOX = (-96.80, 35.94, -96.72, 36.02)

    # Sentinel Hub Process API (CDSE)
    SH_TOKEN_URL  = "https://sh.dataspace.copernicus.eu/oauth/token"
    SH_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

    # Evalscript: returns B04 (Red), B03 (Green), B02 (Blue) + sunZenithAngles + sunAzimuthAngles
    _EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04"],
      units: "DN"
    }],
    output: {
      bands: 3,
      sampleType: "UINT16"
    }
  };
}
function evaluatePixel(sample) {
  return [sample.B04, sample.B03, sample.B02];
}
"""

    # --- Sentinel Hub authentication ---

    def _get_sh_token(self) -> Optional[str]:
        """
        Get OAuth2 token for Sentinel Hub Process API.
        Strategy: try SH client_credentials first, fall back to CDSE identity (username/password).
        """
        if time.monotonic() < self._download_token_expiry - 30:
            return self._download_token

        # Attempt 1: Sentinel Hub client_credentials (sh- credentials)
        if self._client_id and self._client_id.startswith("sh-"):
            try:
                resp = httpx.post(
                    self.SH_TOKEN_URL,
                    data={
                        "grant_type": "client_credentials",
                        "client_id": self._client_id,
                        "client_secret": self._client_secret,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                payload = resp.json()
                self._download_token = payload["access_token"]
                self._download_token_expiry = time.monotonic() + payload.get("expires_in", 600)
                logger.info("[COPERNICUS] Sentinel Hub token acquired (client_credentials).")
                return self._download_token
            except Exception as exc:
                logger.warning("[COPERNICUS] SH token failed (%s). Trying CDSE identity fallback...", exc)

        # Attempt 2: CDSE identity provider (username/password)
        if self._username and self._password:
            try:
                resp = httpx.post(
                    self.TOKEN_URL,
                    data={
                        "grant_type": "password",
                        "client_id": "cdse-public",
                        "username": self._username,
                        "password": self._password,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                payload = resp.json()
                self._download_token = payload["access_token"]
                self._download_token_expiry = time.monotonic() + payload.get("expires_in", 600)
                logger.info("[COPERNICUS] Token acquired via CDSE identity fallback.")
                return self._download_token
            except Exception as exc:
                logger.error("[COPERNICUS] CDSE identity fallback also failed: %s", exc)

        logger.error("[COPERNICUS] No valid authentication method available.")
        return None

    def download_cushing_clip(self, acquisition_date: str, output_dir: str) -> Optional[str]:
        """
        Download a small RGB GeoTIFF clipped to the Cushing tank farm area
        via the Sentinel Hub Process API. ~2MB instead of ~800MB.

        Args:
            acquisition_date: ISO date string (e.g., '2026-05-13')
            output_dir: directory to save the GeoTIFF

        Returns:
            Path to the saved GeoTIFF, or None on failure.
        """
        import os

        token = self._get_sh_token()
        if token is None:
            return None

        os.makedirs(output_dir, exist_ok=True)
        lon_min, lat_min, lon_max, lat_max = self.CUSHING_CLIP_BBOX

        # Date range: the specific day of acquisition
        date_from = acquisition_date[:10]  # e.g., '2026-05-13'
        date_to = date_from  # single day

        request_body = {
            "input": {
                "bounds": {
                    "bbox": [lon_min, lat_min, lon_max, lat_max],
                    "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
                },
                "data": [{
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{date_from}T00:00:00Z",
                            "to": f"{date_to}T23:59:59Z",
                        },
                        "maxCloudCoverage": 30,
                    },
                }],
            },
            "output": {
                "width": 800,   # ~10m resolution for 8km width
                "height": 800,
                "responses": [{
                    "identifier": "default",
                    "format": {"type": "image/tiff"},
                }],
            },
            "evalscript": self._EVALSCRIPT,
        }

        output_path = os.path.join(output_dir, f"cushing_{date_from}.tiff")

        logger.info("[COPERNICUS] Requesting Cushing clip for %s (~2MB) ...", date_from)
        try:
            resp = httpx.post(
                self.SH_PROCESS_URL,
                json=request_body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "image/tiff",
                },
                timeout=httpx.Timeout(60.0, connect=15.0),
            )

            if resp.status_code != 200:
                logger.error("[COPERNICUS] SH Process API failed: HTTP %d — %s",
                             resp.status_code, resp.text[:300])
                return None

            with open(output_path, "wb") as f:
                f.write(resp.content)

            size_mb = os.path.getsize(output_path) / 1e6
            logger.info("[COPERNICUS] Cushing clip saved: %s (%.2f MB)", output_path, size_mb)
            return output_path

        except Exception as exc:
            logger.error("[COPERNICUS] SH clip download error: %s", exc)
            return None

    # --- Product search ---

    def search_sentinel2(self, days_back: int = 10, max_cloud_pct: float = 20.0,
                          max_results: int = 5) -> DataResult:
        """
        Find recent Sentinel-2 L2A scenes over Cushing with low cloud cover.
        Returns product metadata (no image bytes — use download links separately).
        """
        lon_min, lat_min, lon_max, lat_max = self.CUSHING_BBOX
        wkt_polygon = (
            f"POLYGON(({lon_min} {lat_min},{lon_max} {lat_min},"
            f"{lon_max} {lat_max},{lon_min} {lat_max},{lon_min} {lat_min}))"
        )
        from datetime import timedelta
        date_end   = datetime.now(timezone.utc)
        date_start = date_end - timedelta(days=days_back)

        filter_expr = (
            f"Collection/Name eq 'SENTINEL-2' "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt_polygon}') "
            f"and ContentDate/Start gt {date_start.strftime('%Y-%m-%dT%H:%M:%SZ')} "
            f"and Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' "
            f"and att/OData.CSC.DoubleAttribute/Value lt {max_cloud_pct}) "
            f"and contains(Name,'MSIL2A')"
        )
        result = self.fetch(
            "/Products",
            params={"$filter": filter_expr, "$top": max_results,
                    "$orderby": "ContentDate/Start desc"},
        )
        if result.is_fresh:
            result.data = self._normalise_cdse(result.data, platform="SENTINEL-2")
        return result

    def search_sentinel1_sar(self, days_back: int = 10, max_results: int = 5) -> DataResult:
        """
        Find Sentinel-1 GRD products over Cushing for SAR-based tank detection.
        """
        lon_min, lat_min, lon_max, lat_max = self.CUSHING_BBOX
        wkt_polygon = (
            f"POLYGON(({lon_min} {lat_min},{lon_max} {lat_min},"
            f"{lon_max} {lat_max},{lon_min} {lat_max},{lon_min} {lat_min}))"
        )
        from datetime import timedelta
        date_end   = datetime.now(timezone.utc)
        date_start = date_end - timedelta(days=days_back)

        filter_expr = (
            f"Collection/Name eq 'SENTINEL-1' "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt_polygon}') "
            f"and ContentDate/Start gt {date_start.strftime('%Y-%m-%dT%H:%M:%SZ')} "
            f"and contains(Name,'GRD')"
        )
        result = self.fetch(
            "/Products",
            params={"$filter": filter_expr, "$top": max_results,
                    "$orderby": "ContentDate/Start desc"},
        )
        if result.is_fresh:
            result.data = self._normalise_cdse(result.data, platform="SENTINEL-1")
        return result

    @staticmethod
    def _normalise_cdse(raw: dict, platform: str) -> list[dict]:
        products = []
        for item in raw.get("value", []):
            products.append({
                "product_id":      item.get("Id"),
                "name":            item.get("Name"),
                "platform":        platform,
                "acquisition_ts":  item.get("ContentDate", {}).get("Start"),
                "size_bytes":      item.get("ContentLength"),
                "online":          item.get("Online", False),
                "download_url":    item.get("S3Path"),
                "attributes":      item.get("Attributes", []),
            })
        return products


# ---------------------------------------------------------------------------
# NewsAPI client
# ---------------------------------------------------------------------------

class NewsAPIClient(BaseAPIClient):
    """
    Fetches news headlines for OPEC, geopolitics, and crude oil.
    Docs: https://newsapi.org/docs
    """

    CRUDE_QUERY = "(crude oil OR OPEC OR Brent OR WTI OR petroleum) AND (supply OR inventory OR production)"

    def __init__(self, api_key: str) -> None:
        super().__init__(
            base_url="https://newsapi.org/v2",
            source_name="NEWSAPI",
            rate_limit_rps=0.2,   # free tier: 100 req/day
        )
        self._api_key = api_key

    def get_crude_headlines(self, page_size: int = 20) -> DataResult:
        result = self.fetch(
            "/everything",
            params={
                "q":        self.CRUDE_QUERY,
                "apiKey":   self._api_key,
                "language": "en",
                "sortBy":   "publishedAt",
                "pageSize": page_size,
            }
        )
        if result.is_fresh:
            result.data = [
                {
                    "published_at": a.get("publishedAt"),
                    "source":       a.get("source", {}).get("name"),
                    "headline":     a.get("title", ""),
                    "url":          a.get("url"),
                }
                for a in result.data.get("articles", [])
                if a.get("title")
            ]
        return result


# ---------------------------------------------------------------------------
# NOAA RSS client (hurricane / tropical weather)
# ---------------------------------------------------------------------------

class NOAAClient(BaseAPIClient):
    """
    Parses NOAA National Hurricane Center RSS feed.
    No API key required.
    """

    NHC_RSS = "https://www.nhc.noaa.gov/nhc_at1.xml"

    def __init__(self) -> None:
        super().__init__(
            base_url="https://www.nhc.noaa.gov",
            source_name="NOAA",
            rate_limit_rps=0.1,
        )

    def get_active_storms(self) -> DataResult:
        result = self.fetch("/nhc_at1.xml")
        return result

    def _parse_response(self, response: httpx.Response) -> list[dict]:
        """Parse NOAA RSS XML into structured storm records."""
        items = []
        try:
            root = ElementTree.fromstring(response.text)
            ns = {"geo": "http://www.w3.org/2003/01/geo/wgs84_pos#"}
            for item in root.iter("item"):
                title = item.findtext("title", "")
                if any(kw in title.lower() for kw in ("tropical", "hurricane", "storm")):
                    items.append({
                        "title":       title,
                        "description": item.findtext("description", ""),
                        "link":        item.findtext("link", ""),
                        "pubDate":     item.findtext("pubDate", ""),
                        "lat":         item.findtext("geo:lat", namespaces=ns),
                        "lon":         item.findtext("geo:long", namespaces=ns),
                    })
        except ElementTree.ParseError as exc:
            logger.error("NOAA XML parse error: %s", exc)
        return items