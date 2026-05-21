"""
Weather Normalizer — Strips HVAC demand to isolate industrial load proxy.

The core insight: Cushing and Houston power grids carry a mix of residential
HVAC load and industrial/pipeline load.  By estimating and subtracting the
HVAC component (correlated with temperature), we isolate the industrial
signal that tracks crude oil pumping and refinery activity.

HVAC model:
    hvac_mw = β_cool × max(0, temp - 65)²   when temp > 80°F
    hvac_mw = β_heat × max(0, 65 - temp)²   when temp < 40°F
    hvac_mw = 0                               when 40°F ≤ temp ≤ 80°F

The quadratic relationship reflects that HVAC demand is non-linear:
a 100°F day draws far more than 2× the cooling load of a 90°F day.

Usage:
    python -m grid_pipeline.normalizer --test
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from grid_pipeline.config import (
    HVAC_BASELINE_TEMP_F,
    HVAC_BETA_COOLING,
    HVAC_BETA_HEATING,
    HVAC_COOLING_THRESHOLD_F,
    HVAC_HEATING_THRESHOLD_F,
    TIMESCALE_DSN,
)

logger = logging.getLogger("grid_pipeline.normalizer")


# ---------------------------------------------------------------------------
# HVAC demand estimation
# ---------------------------------------------------------------------------

def estimate_hvac_load(temperature_f: pd.Series) -> pd.Series:
    """
    Estimate the HVAC demand component from dry-bulb temperature.

    Returns a Series of estimated HVAC MW demand (same length as input).

    Uses quadratic model:
      - Cooling: β_cool × (temp - 65)²  when temp > 80°F
      - Heating: β_heat × (65 - temp)²  when temp < 40°F
      - Neutral: 0                       when 40°F ≤ temp ≤ 80°F
    """
    hvac = pd.Series(0.0, index=temperature_f.index, dtype=float)

    # Cooling demand (above threshold)
    cooling_mask = temperature_f > HVAC_COOLING_THRESHOLD_F
    if cooling_mask.any():
        delta = temperature_f[cooling_mask] - HVAC_BASELINE_TEMP_F
        hvac[cooling_mask] = HVAC_BETA_COOLING * delta ** 2

    # Heating demand (below threshold)
    heating_mask = temperature_f < HVAC_HEATING_THRESHOLD_F
    if heating_mask.any():
        delta = HVAC_BASELINE_TEMP_F - temperature_f[heating_mask]
        hvac[heating_mask] = HVAC_BETA_HEATING * delta ** 2

    return hvac


def normalize_load(
    load_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Strip HVAC demand from raw grid load to produce industrial load proxy.

    Parameters:
        load_df: DataFrame with columns [ts, iso, raw_load_mw]
                 (hourly, UTC timestamps)
        weather_df: DataFrame with columns [ts, location, temperature_f]
                    (hourly, UTC timestamps)

    Returns:
        DataFrame with columns:
            [ts, iso, raw_load_mw, hvac_component_mw, industrial_mw, temperature_f]
    """
    if load_df.empty or weather_df.empty:
        logger.warning("Empty input DataFrames. Returning empty result.")
        return pd.DataFrame()

    # Map ISO to weather location
    iso_to_location = {
        "SPP":   "cushing_ok",
        "ERCOT": "houston_tx",
    }

    results: list[pd.DataFrame] = []

    for iso, loc_key in iso_to_location.items():
        iso_load = load_df[load_df["iso"] == iso].copy()
        if iso_load.empty:
            continue

        loc_weather = weather_df[weather_df["location"] == loc_key].copy()
        if loc_weather.empty:
            logger.warning("No weather data for %s (%s). Skipping normalization.", iso, loc_key)
            continue

        # Ensure ts is the index for merge
        iso_load["ts_hour"] = iso_load["ts"].dt.floor("h")
        loc_weather["ts_hour"] = loc_weather["ts"].dt.floor("h")

        # Merge load with weather on nearest hour
        merged = pd.merge(
            iso_load,
            loc_weather[["ts_hour", "temperature_f"]],
            on="ts_hour",
            how="left",
        )

        # Interpolate missing temperatures
        merged["temperature_f"] = merged["temperature_f"].interpolate(method="linear").bfill().ffill()

        # Estimate HVAC component
        merged["hvac_component_mw"] = estimate_hvac_load(merged["temperature_f"])

        # Industrial load = raw - HVAC (floored at 0)
        merged["industrial_mw"] = (
            merged["raw_load_mw"] - merged["hvac_component_mw"]
        ).clip(lower=0)

        # Apply 4-hour rolling median smoothing to remove transient spikes
        if len(merged) >= 4:
            merged["industrial_mw"] = merged["industrial_mw"].rolling(
                window=4, min_periods=1, center=True
            ).median()

        result = merged[["ts", "iso", "raw_load_mw", "hvac_component_mw",
                         "industrial_mw", "temperature_f"]].copy()
        results.append(result)

        logger.info(
            "%s normalization: %d hours, raw_avg=%.1f MW, hvac_avg=%.1f MW, "
            "industrial_avg=%.1f MW, temp_range=[%.0f, %.0f]°F",
            iso, len(result),
            result["raw_load_mw"].mean(),
            result["hvac_component_mw"].mean(),
            result["industrial_mw"].mean(),
            result["temperature_f"].min(),
            result["temperature_f"].max(),
        )

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


# ---------------------------------------------------------------------------
# Z-score normalization against rolling baseline
# ---------------------------------------------------------------------------

def add_zscore(df: pd.DataFrame, lookback_days: int = 30) -> pd.DataFrame:
    """
    Add z-score column to industrial load proxy.

    Z-score is computed against a rolling 30-day window of the same hour-of-day
    (to account for diurnal patterns).

    A positive z-score means higher-than-normal industrial activity.
    """
    if df.empty:
        df["z_score"] = np.nan
        return df

    df = df.sort_values("ts").copy()
    df["hour"] = df["ts"].dt.hour

    z_scores = pd.Series(0.0, index=df.index)

    for iso in df["iso"].unique():
        iso_mask = df["iso"] == iso
        iso_df = df[iso_mask]

        for hour in range(24):
            hour_mask = iso_df["hour"] == hour
            vals = iso_df.loc[hour_mask, "industrial_mw"]

            if len(vals) < 2:
                continue

            rolling_mean = vals.rolling(window=lookback_days, min_periods=1).mean()
            rolling_std = vals.rolling(window=lookback_days, min_periods=1).std().replace(0, 1)

            z = (vals - rolling_mean) / rolling_std
            z_scores.loc[vals.index] = z

    df["z_score"] = z_scores
    df.drop(columns=["hour"], inplace=True, errors="ignore")

    return df


# ---------------------------------------------------------------------------
# Database insertion
# ---------------------------------------------------------------------------

def _insert_proxy_to_db(df: pd.DataFrame) -> int:
    """Insert normalized data into industrial_load_proxy table."""
    if df.empty:
        return 0

    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError:
        logger.error("psycopg2 not installed.")
        return 0

    sql = """
        INSERT INTO industrial_load_proxy
            (ts, iso, raw_load_mw, hvac_component_mw, industrial_mw, temperature_f, z_score)
        VALUES %s
        ON CONFLICT (ts, iso) DO UPDATE SET
            raw_load_mw       = EXCLUDED.raw_load_mw,
            hvac_component_mw = EXCLUDED.hvac_component_mw,
            industrial_mw     = EXCLUDED.industrial_mw,
            temperature_f     = EXCLUDED.temperature_f,
            z_score           = EXCLUDED.z_score,
            ingested_at       = NOW()
    """

    records = [
        (
            row["ts"], row["iso"], row["raw_load_mw"],
            row["hvac_component_mw"], row["industrial_mw"],
            row.get("temperature_f"), row.get("z_score"),
        )
        for _, row in df.iterrows()
    ]

    try:
        conn = psycopg2.connect(TIMESCALE_DSN)
        with conn.cursor() as cur:
            execute_values(cur, sql, records, page_size=500)
        conn.commit()
        conn.close()
        logger.info("Inserted %d rows into industrial_load_proxy.", len(records))
        return len(records)
    except Exception as e:
        logger.error("DB insert failed: %s", e)
        return 0


# ---------------------------------------------------------------------------
# Test mode: generate synthetic data and validate
# ---------------------------------------------------------------------------

def _run_test() -> None:
    """Run normalization on synthetic data to validate the pipeline."""
    logger.info("=== Running normalization test with synthetic data ===")

    # Generate 48 hours of synthetic load + weather
    hours = pd.date_range("2025-07-01 00:00", periods=48, freq="h", tz="UTC")

    # Synthetic load: 500 MW base + 200 MW industrial + HVAC noise
    np.random.seed(42)
    base_load = 500.0
    industrial = 200.0 + np.random.normal(0, 10, len(hours))
    temps = 70 + 25 * np.sin(np.linspace(0, 2 * np.pi, len(hours)))  # 45°F to 95°F

    # Add HVAC component to raw load
    hvac_true = np.where(
        temps > 80, 0.015 * (temps - 65) ** 2,
        np.where(temps < 40, 0.012 * (65 - temps) ** 2, 0)
    )
    raw_load = base_load + industrial + hvac_true + np.random.normal(0, 5, len(hours))

    load_df = pd.DataFrame({
        "ts": hours,
        "iso": "SPP",
        "raw_load_mw": raw_load,
    })

    weather_df = pd.DataFrame({
        "ts": hours,
        "location": "cushing_ok",
        "temperature_f": temps,
    })

    result = normalize_load(load_df, weather_df)
    result = add_zscore(result)

    logger.info("Test results:")
    logger.info("  Raw load:       mean=%.1f, std=%.1f", raw_load.mean(), raw_load.std())
    logger.info("  True industrial: mean=%.1f, std=%.1f", industrial.mean(), industrial.std())
    logger.info("  Est. industrial: mean=%.1f, std=%.1f",
                result["industrial_mw"].mean(), result["industrial_mw"].std())
    logger.info("  HVAC stripped:   mean=%.1f MW", result["hvac_component_mw"].mean())
    logger.info("  Recovery error:  %.1f%% of true industrial signal",
                abs(result["industrial_mw"].mean() - industrial.mean()) / industrial.mean() * 100)
    logger.info("\nSample:\n%s", result.head(10).to_string())


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    parser = argparse.ArgumentParser(description="Weather normalization")
    parser.add_argument("--test", action="store_true", help="Run on synthetic data")
    args = parser.parse_args()

    if args.test:
        _run_test()
    else:
        logger.info("Use --test to run normalization test, or call normalize_load() programmatically.")


if __name__ == "__main__":
    main()
