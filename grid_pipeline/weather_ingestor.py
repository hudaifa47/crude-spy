"""
Weather Ingestor — Open-Meteo hourly temperature data for Cushing and Houston.

No API key required.  Uses Open-Meteo's free forecast + archive endpoints.

Usage:
    python -m grid_pipeline.weather_ingestor
    python -m grid_pipeline.weather_ingestor --backfill 30
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from grid_pipeline.config import (
    OPEN_METEO_BASE_URL,
    OPEN_METEO_HISTORICAL_URL,
    OPEN_METEO_HOURLY_VARS,
    TIMESCALE_DSN,
    WEATHER_LOCATIONS,
)

logger = logging.getLogger("grid_pipeline.weather_ingestor")


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _kmh_to_mph(kmh: float) -> float:
    return kmh * 0.621371


# ---------------------------------------------------------------------------
# Open-Meteo fetching
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=30),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    reraise=True,
)
def _fetch_open_meteo(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    historical: bool = False,
) -> dict:
    """
    Fetch hourly weather data from Open-Meteo.

    Parameters:
        start_date, end_date: "YYYY-MM-DD" format
        historical: if True, use archive API for past data
    """
    base_url = OPEN_METEO_HISTORICAL_URL if historical else OPEN_METEO_BASE_URL

    params = {
        "latitude":  latitude,
        "longitude": longitude,
        "hourly":    ",".join(OPEN_METEO_HOURLY_VARS),
        "timezone":  "UTC",
        "start_date": start_date,
        "end_date":   end_date,
    }

    resp = requests.get(base_url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_weather(
    location_key: str,
    start_date: str,
    end_date: str,
    historical: bool = False,
) -> pd.DataFrame:
    """
    Fetch hourly weather for a named location.

    Returns DataFrame: [ts, location, temperature_f, humidity_pct, wind_speed_mph]
    """
    loc = WEATHER_LOCATIONS.get(location_key)
    if not loc:
        raise ValueError(f"Unknown location: {location_key}. "
                         f"Available: {list(WEATHER_LOCATIONS.keys())}")

    logger.info("Fetching weather for %s (%s to %s, historical=%s)",
                location_key, start_date, end_date, historical)

    data = _fetch_open_meteo(
        latitude=loc["latitude"],
        longitude=loc["longitude"],
        start_date=start_date,
        end_date=end_date,
        historical=historical,
    )

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    temps_c = hourly.get("temperature_2m", [])
    humidity = hourly.get("relative_humidity_2m", [])
    wind_kmh = hourly.get("wind_speed_10m", [])

    if not times:
        logger.warning("No hourly data returned for %s.", location_key)
        return pd.DataFrame()

    df = pd.DataFrame({
        "ts":             pd.to_datetime(times, utc=True),
        "location":       location_key,
        "temperature_f":  [_celsius_to_fahrenheit(t) if t is not None else np.nan for t in temps_c],
        "humidity_pct":   [h if h is not None else np.nan for h in humidity],
        "wind_speed_mph": [_kmh_to_mph(w) if w is not None else np.nan for w in wind_kmh],
    })

    # Impute any NaN temperatures using linear interpolation
    df["temperature_f"] = df["temperature_f"].interpolate(method="linear").bfill().ffill()

    logger.info("Fetched %d hourly records for %s (%.1f°F to %.1f°F).",
                len(df), location_key,
                df["temperature_f"].min(), df["temperature_f"].max())
    return df


# ---------------------------------------------------------------------------
# Database insertion
# ---------------------------------------------------------------------------

def _insert_weather_to_db(df: pd.DataFrame) -> int:
    """Insert weather data into TimescaleDB weather_hourly table."""
    if df.empty:
        return 0

    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError:
        logger.error("psycopg2 not installed. Skipping DB insert.")
        return 0

    sql = """
        INSERT INTO weather_hourly (ts, location, temperature_f, humidity_pct, wind_speed_mph)
        VALUES %s
        ON CONFLICT (ts, location) DO UPDATE SET
            temperature_f  = EXCLUDED.temperature_f,
            humidity_pct   = EXCLUDED.humidity_pct,
            wind_speed_mph = EXCLUDED.wind_speed_mph,
            ingested_at    = NOW()
    """

    records = [
        (
            row["ts"],
            row["location"],
            row["temperature_f"],
            None if pd.isna(row.get("humidity_pct")) else row["humidity_pct"],
            None if pd.isna(row.get("wind_speed_mph")) else row["wind_speed_mph"],
        )
        for _, row in df.iterrows()
    ]

    try:
        conn = psycopg2.connect(TIMESCALE_DSN)
        with conn.cursor() as cur:
            execute_values(cur, sql, records, page_size=500)
        conn.commit()
        conn.close()
        logger.info("Inserted %d rows into weather_hourly.", len(records))
        return len(records)
    except Exception as e:
        logger.error("DB insert failed: %s", e)
        return 0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def ingest_weather(
    days_back: int = 1,
    write_db: bool = True,
) -> pd.DataFrame:
    """
    Fetch weather for all configured locations.

    Args:
        days_back: how many days of history to fetch (1 = today + yesterday)
        write_db: whether to write to TimescaleDB
    """
    now = datetime.now(timezone.utc)
    end_date = now.strftime("%Y-%m-%d")
    start_date = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")

    # Use forecast API for recent data (<7 days), archive for historical
    historical = days_back > 7

    frames: list[pd.DataFrame] = []
    for loc_key in WEATHER_LOCATIONS:
        try:
            df = fetch_weather(loc_key, start_date, end_date, historical=historical)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            logger.error("Failed to fetch weather for %s: %s", loc_key, e)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    if write_db:
        _insert_weather_to_db(combined)

    return combined


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    parser = argparse.ArgumentParser(description="Weather data ingestion (Open-Meteo)")
    parser.add_argument("--backfill", type=int, default=1,
                        help="Days of history to fetch (default: 1)")
    parser.add_argument("--no-db", action="store_true",
                        help="Skip database insertion")
    args = parser.parse_args()

    df = ingest_weather(days_back=args.backfill, write_db=not args.no_db)
    if not df.empty:
        logger.info("Total records: %d", len(df))
        logger.info("Sample:\n%s", df.head(10).to_string())


if __name__ == "__main__":
    main()
