#!/usr/bin/env python3
"""
backtest.py
===========
Download Sentinel-2 clips for Cushing, OK over the last N years, run the
tank-fill model on every available scene, then compare the predictions against
the EIA weekly Cushing crude stock reports.

Outputs
-------
  backtest_results.csv   per-scene satellite estimates (resumable — append-only)
  backtest_chart.png     dual-line chart: model prediction vs EIA actual

Usage
-----
  python backtest.py                         # defaults: 10 years, ./backtest_tiffs
  python backtest.py --years 5
  python backtest.py --data-dir /tmp/tiffs --out-dir ./results

Credentials are read from environment variables (or a .env file if
python-dotenv is installed):
  COPERNICUS_CLIENT_ID      Sentinel Hub / CDSE OAuth2 client ID
  COPERNICUS_CLIENT_SECRET  Sentinel Hub / CDSE client secret
  COPERNICUS_USERNAME       CDSE username  (fallback auth)
  COPERNICUS_PASSWORD       CDSE password  (fallback auth)
  EIA_API_KEY               EIA API v2 key
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import time
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger("backtest")

# Sentinel-2 earliest reliable L2A coverage over Cushing
S2_START_DATE = date(2017, 4, 1)

# Cushing tank farm bounding box (matches CopernicusClient.CUSHING_BBOX)
CUSHING_ODATA_BBOX = (-97.25, 35.48, -96.25, 36.48)

# Delay between Sentinel Hub API calls to stay within rate limits
DOWNLOAD_DELAY_S = 2.5
SEARCH_DELAY_S   = 1.0


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

def load_credentials() -> dict[str, str]:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    return {
        "copernicus_id":     os.environ.get("COPERNICUS_CLIENT_ID", ""),
        "copernicus_secret": os.environ.get("COPERNICUS_CLIENT_SECRET", ""),
        "copernicus_user":   os.environ.get("COPERNICUS_USERNAME", ""),
        "copernicus_pass":   os.environ.get("COPERNICUS_PASSWORD", ""),
        "eia_key":           os.environ.get("EIA_API_KEY", ""),
    }


# ---------------------------------------------------------------------------
# EIA – fetch full history
# ---------------------------------------------------------------------------

def fetch_eia_history(eia_key: str, years: int) -> dict[str, float]:
    """
    Return {date_iso: mmbbl} for Cushing crude stocks over the last `years` years.
    EIA reports weekly; 10 years ≈ 520 records.
    """
    from ingestion.api_clients import EIAClient

    num_periods = years * 52 + 10  # small buffer
    logger.info("Fetching EIA Cushing history (%d weeks) …", num_periods)

    client = EIAClient(eia_key)
    result = client.get_cushing_inventory(num_periods=num_periods)

    if not result.is_fresh:
        logger.error("EIA fetch failed: %s", result.error)
        return {}

    out: dict[str, float] = {}
    for row in result.data:
        d = row["ts_utc"][:10]               # 'YYYY-MM-DD'
        out[d] = row["value"] / 1_000_000    # BBL → MMBbl
    logger.info("EIA: %d weekly records fetched.", len(out))
    return out


# ---------------------------------------------------------------------------
# Copernicus – search for available S2 scenes in a date window
# ---------------------------------------------------------------------------

def _search_s2_window(cop_client, window_start: date, window_end: date) -> list[dict]:
    """
    Query the CDSE OData catalog for Sentinel-2 L2A scenes over Cushing with
    cloud cover < 30 % between window_start and window_end (inclusive).

    Returns a deduplicated list of {acquisition_date, product_id, name}.
    One entry per calendar day (earliest overpass kept).
    """
    lon_min, lat_min, lon_max, lat_max = CUSHING_ODATA_BBOX
    wkt = (
        f"POLYGON(({lon_min} {lat_min},{lon_max} {lat_min},"
        f"{lon_max} {lat_max},{lon_min} {lat_max},{lon_min} {lat_min}))"
    )
    start_str = window_start.strftime("%Y-%m-%dT00:00:00Z")
    end_str   = window_end.strftime("%Y-%m-%dT23:59:59Z")

    filter_expr = (
        f"Collection/Name eq 'SENTINEL-2' "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt}') "
        f"and ContentDate/Start gt {start_str} "
        f"and ContentDate/Start lt {end_str} "
        f"and Attributes/OData.CSC.DoubleAttribute/any("
        f"att:att/Name eq 'cloudCover' and "
        f"att/OData.CSC.DoubleAttribute/Value lt 30) "
        f"and contains(Name,'MSIL2A')"
    )

    result = cop_client.fetch(
        "/Products",
        params={
            "$filter":   filter_expr,
            "$top":      200,
            "$orderby":  "ContentDate/Start asc",
        },
    )

    if not result.is_fresh:
        logger.warning("OData search failed (%s–%s): %s", window_start, window_end, result.error)
        return []

    seen_dates: set[str] = set()
    products: list[dict] = []
    for item in result.data.get("value", []):
        acq_ts   = item.get("ContentDate", {}).get("Start", "")
        acq_date = acq_ts[:10]
        if acq_date in seen_dates:
            continue
        seen_dates.add(acq_date)
        products.append({
            "acquisition_date": acq_date,
            "product_id":       item.get("Id", ""),
            "name":             item.get("Name", ""),
        })

    return products


def discover_all_scenes(cop_client, start: date, end: date) -> list[dict]:
    """
    Search the CDSE catalog in 90-day windows from `start` to `end`.
    Returns a time-ordered list of available S2 scenes.
    """
    all_products: list[dict] = []
    window = start
    while window < end:
        window_end = min(window + timedelta(days=89), end)
        logger.info("Searching OData %s → %s …", window, window_end)
        batch = _search_s2_window(cop_client, window, window_end)
        logger.info("  → %d scenes found", len(batch))
        all_products.extend(batch)
        window = window_end + timedelta(days=1)
        time.sleep(SEARCH_DELAY_S)

    return all_products


# ---------------------------------------------------------------------------
# Load the processed-dates index from an existing CSV
# ---------------------------------------------------------------------------

CSV_FIELDS = ["date", "mmbbl_pred", "fill_fraction", "confidence", "tanks_detected"]


def load_existing_results(results_csv: Path) -> dict[str, dict]:
    if not results_csv.exists():
        return {}
    with results_csv.open(newline="") as f:
        return {row["date"]: row for row in csv.DictReader(f)}


# ---------------------------------------------------------------------------
# Main backtest loop
# ---------------------------------------------------------------------------

def run_backtest(
    cop_client,
    years:       int,
    data_dir:    Path,
    results_csv: Path,
) -> dict[str, dict]:
    from ingestion.api_clients import CopernicusClient
    from processing.tank_detector import analyse_scene

    data_dir.mkdir(parents=True, exist_ok=True)

    processed = load_existing_results(results_csv)
    logger.info("Resuming: %d dates already processed.", len(processed))

    end_date   = date.today()
    start_date = max(S2_START_DATE, date(end_date.year - years, end_date.month, end_date.day))
    logger.info("Backtest window: %s → %s", start_date, end_date)

    all_products = discover_all_scenes(cop_client, start_date, end_date)
    logger.info("Total S2 scenes available: %d", len(all_products))

    write_header = not results_csv.exists()
    with results_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        for prod in all_products:
            acq_date = prod["acquisition_date"]

            if acq_date in processed:
                logger.debug("Skip %s (already done)", acq_date)
                continue

            logger.info("─── Processing %s ───", acq_date)

            # Download ~2 MB clip from Sentinel Hub
            tiff_path: Optional[str] = cop_client.download_cushing_clip(
                acq_date, str(data_dir)
            )
            if tiff_path is None:
                logger.warning("Download failed for %s — skipping.", acq_date)
                time.sleep(DOWNLOAD_DELAY_S)
                continue

            try:
                result = analyse_scene(
                    tiff_path=tiff_path,
                    product_id=prod["product_id"],
                    scene_name=prod["name"],
                    acquisition_ts=f"{acq_date}T17:00:00Z",
                    cloud_cover_pct=-1.0,
                )
            finally:
                # Always clean up the tiff to keep disk usage low
                try:
                    os.remove(tiff_path)
                except OSError:
                    pass

            if result is None:
                logger.warning("analyse_scene returned None for %s — skipping.", acq_date)
                time.sleep(DOWNLOAD_DELAY_S)
                continue

            row = {
                "date":           acq_date,
                "mmbbl_pred":     round(result.total_estimated_volume_bbl / 1_000_000, 4),
                "fill_fraction":  result.fill_fraction,
                "confidence":     result.confidence,
                "tanks_detected": result.tanks_detected,
            }
            writer.writerow(row)
            f.flush()
            processed[acq_date] = row

            logger.info(
                "  → %.2f MMBbl predicted (fill=%.1f%%, conf=%.2f, tanks=%d)",
                row["mmbbl_pred"],
                result.fill_fraction * 100,
                result.confidence,
                result.tanks_detected,
            )
            time.sleep(DOWNLOAD_DELAY_S)

    return processed


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def build_chart(
    satellite_data: dict[str, dict],
    eia_data:       dict[str, float],
    out_path:       Path,
    years:          int,
) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        logger.error("matplotlib not installed. Run: pip install matplotlib")
        return

    if not satellite_data:
        logger.error("No satellite data to plot.")
        return
    if not eia_data:
        logger.error("No EIA data to plot.")
        return

    # ---- Satellite series ----
    sat_items = sorted(satellite_data.items())
    sat_dt    = [datetime.strptime(d, "%Y-%m-%d") for d, _ in sat_items]
    sat_val   = [float(v["mmbbl_pred"]) for _, v in sat_items]
    sat_conf  = [float(v["confidence"]) for _, v in sat_items]

    # ---- EIA series ----
    eia_items = sorted(eia_data.items())
    eia_dt    = [datetime.strptime(d, "%Y-%m-%d") for d, _ in eia_items]
    eia_val   = [v for _, v in eia_items]

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(18, 7))

    ax.plot(
        eia_dt, eia_val,
        color="#1565C0", linewidth=1.8,
        label="EIA Actual — Cushing Weekly Stocks",
        zorder=3,
    )
    ax.scatter(
        sat_dt, sat_val,
        c=sat_conf, cmap="RdYlGn", vmin=0.0, vmax=0.9,
        s=18, zorder=4, label="Satellite Model Prediction",
        alpha=0.85,
    )
    # Thin line connecting satellite points for readability
    ax.plot(sat_dt, sat_val, color="#E64A19", linewidth=0.6, alpha=0.5, zorder=2)

    # Colour bar for confidence
    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(vmin=0.0, vmax=0.9))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.01, shrink=0.85)
    cbar.set_label("Model Confidence", fontsize=9)

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Cushing Crude Stocks (MMBbl)", fontsize=11)
    ax.set_title(
        f"Cushing, OK Crude Storage — Satellite Prediction vs EIA Actual\n"
        f"{years}-Year Backtest  |  Sentinel-2 L2A shadow-trigonometry model",
        fontsize=13,
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(bottom=0)

    # X-axis: one tick per year
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    plt.xticks(rotation=30, ha="right")

    # Annotate satellite count
    ax.annotate(
        f"n = {len(sat_dt)} satellite scenes",
        xy=(0.01, 0.03), xycoords="axes fraction",
        fontsize=9, color="#555",
    )

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    logger.info("Chart saved → %s", out_path)

    try:
        plt.show()
    except Exception:
        pass  # headless environment


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Satellite backtest: Sentinel-2 tank model vs EIA Cushing stocks"
    )
    parser.add_argument(
        "--years", type=int, default=10,
        help="Number of years of history to backtest (default: 10)",
    )
    parser.add_argument(
        "--data-dir", default="./backtest_tiffs",
        help="Temporary directory for downloaded GeoTIFFs (deleted after processing)",
    )
    parser.add_argument(
        "--out-dir", default=".",
        help="Directory for output CSV and chart PNG",
    )
    args = parser.parse_args()

    creds = load_credentials()
    missing = [k for k in ("copernicus_id", "copernicus_secret", "eia_key") if not creds[k]]
    if missing:
        raise SystemExit(
            f"Missing credentials: {', '.join(k.upper() for k in missing)}\n"
            "Set them as environment variables or add them to a .env file."
        )

    from ingestion.api_clients import CopernicusClient

    cop_client = CopernicusClient(
        client_id=creds["copernicus_id"],
        client_secret=creds["copernicus_secret"],
        username=creds["copernicus_user"],
        password=creds["copernicus_pass"],
    )

    out_dir     = Path(args.out_dir)
    results_csv = out_dir / "backtest_results.csv"
    chart_path  = out_dir / "backtest_chart.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Crude-Spy %d-Year Backtest ===", args.years)

    # Phase 1: download + process all satellite scenes
    satellite_data = run_backtest(
        cop_client=cop_client,
        years=args.years,
        data_dir=Path(args.data_dir),
        results_csv=results_csv,
    )
    logger.info("Satellite processing complete: %d scenes.", len(satellite_data))

    # Phase 2: fetch EIA history
    eia_data = fetch_eia_history(creds["eia_key"], args.years)

    # Phase 3: build chart
    build_chart(satellite_data, eia_data, chart_path, args.years)

    logger.info("=== Backtest complete ===")
    logger.info("  Results CSV : %s", results_csv)
    logger.info("  Chart       : %s", chart_path)


if __name__ == "__main__":
    main()
