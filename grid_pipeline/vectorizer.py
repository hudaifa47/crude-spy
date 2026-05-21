"""
Vectorizer — Produces a 1D tensor from the industrial load proxy time series.

Takes the last 168 hours (7 days) of hourly industrial_mw for both SPP and
ERCOT, Z-score normalizes against a 30-day rolling baseline, and outputs a
single torch.Tensor of shape (336,) suitable for the downstream PyTorch
Fusion Network.

Tensor layout:
    [spp_h1, spp_h2, ..., spp_h168, ercot_h1, ..., ercot_h168]
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
           SPP (Cushing)                    ERCOT (Houston)

Usage:
    python -m grid_pipeline.vectorizer --test
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from grid_pipeline.config import (
    VECTOR_WINDOW_HOURS,
    ZSCORE_LOOKBACK_DAYS,
    TIMESCALE_DSN,
)

logger = logging.getLogger("grid_pipeline.vectorizer")


# ---------------------------------------------------------------------------
# Core vectorization
# ---------------------------------------------------------------------------

def build_feature_vector(
    proxy_df: pd.DataFrame,
    window_hours: int = VECTOR_WINDOW_HOURS,
    lookback_days: int = ZSCORE_LOOKBACK_DAYS,
) -> np.ndarray:
    """
    Build a 1D feature vector from industrial load proxy data.

    Parameters:
        proxy_df: DataFrame with columns [ts, iso, industrial_mw]
                  Must contain at least `window_hours` of hourly data per ISO.
        window_hours: number of trailing hours to include (default: 168 = 7 days)
        lookback_days: rolling window for z-score normalization

    Returns:
        numpy array of shape (window_hours * 2,) = (336,)
        Layout: [spp_h1..spp_h168, ercot_h1..ercot_h168]
    """
    if proxy_df.empty:
        logger.warning("Empty proxy DataFrame. Returning zero vector.")
        return np.zeros(window_hours * 2)

    proxy_df = proxy_df.sort_values("ts").copy()

    vectors = []
    for iso in ["SPP", "ERCOT"]:
        iso_df = proxy_df[proxy_df["iso"] == iso].copy()

        if iso_df.empty:
            logger.warning("No data for %s. Padding with zeros.", iso)
            vectors.append(np.zeros(window_hours))
            continue

        # Resample to strict hourly frequency (fill gaps)
        iso_df = iso_df.set_index("ts")
        hourly = iso_df["industrial_mw"].resample("1h").mean()

        # Handle gaps: forward-fill then rolling median interpolation
        if hourly.isna().any():
            nan_count = hourly.isna().sum()
            logger.info("Imputing %d missing hours for %s.", nan_count, iso)
            hourly = hourly.ffill()
            rolling_med = hourly.rolling(window=12, min_periods=1, center=True).median()
            hourly = hourly.fillna(rolling_med)
            hourly = hourly.bfill()  # catch any remaining edge NaNs

        # Take last window_hours
        if len(hourly) > window_hours:
            hourly = hourly.iloc[-window_hours:]
        elif len(hourly) < window_hours:
            # Pad the front with the earliest available value
            pad_length = window_hours - len(hourly)
            pad_val = hourly.iloc[0] if len(hourly) > 0 else 0.0
            pad = pd.Series(
                [pad_val] * pad_length,
                index=pd.date_range(
                    end=hourly.index[0] - timedelta(hours=1),
                    periods=pad_length,
                    freq="h",
                    tz="UTC",
                ),
            )
            hourly = pd.concat([pad, hourly])

        # Z-score normalization using lookback_days rolling stats
        # Use all available data for rolling stats, but only output the last window_hours
        full_series = proxy_df[proxy_df["iso"] == iso].set_index("ts")["industrial_mw"]
        full_hourly = full_series.resample("1h").mean().ffill().bfill()

        lookback_samples = lookback_days * 24
        if len(full_hourly) >= lookback_samples:
            rolling_mean = full_hourly.rolling(window=lookback_samples, min_periods=24).mean()
            rolling_std = full_hourly.rolling(window=lookback_samples, min_periods=24).std()
            rolling_std = rolling_std.replace(0, 1)  # avoid division by zero

            # Apply z-score to the window
            z_mean = rolling_mean.iloc[-window_hours:].values if len(rolling_mean) >= window_hours else rolling_mean.values[-window_hours:]
            z_std = rolling_std.iloc[-window_hours:].values if len(rolling_std) >= window_hours else rolling_std.values[-window_hours:]

            values = hourly.values[-window_hours:]
            # Handle length mismatches
            min_len = min(len(values), len(z_mean), len(z_std))
            z_scored = (values[:min_len] - z_mean[:min_len]) / z_std[:min_len]
            # Pad if needed
            if len(z_scored) < window_hours:
                z_scored = np.pad(z_scored, (0, window_hours - len(z_scored)), constant_values=0)
        else:
            # Not enough history for z-score: use simple standardization
            values = hourly.values[-window_hours:]
            mean = np.nanmean(values)
            std = np.nanstd(values)
            if std == 0:
                std = 1.0
            z_scored = (values - mean) / std

        # Replace any remaining NaN with 0
        z_scored = np.nan_to_num(z_scored, nan=0.0, posinf=0.0, neginf=0.0)

        vectors.append(z_scored[:window_hours])

    # Concatenate: [SPP_168, ERCOT_168] = 336 elements
    feature_vec = np.concatenate(vectors)
    assert feature_vec.shape == (window_hours * 2,), \
        f"Expected ({window_hours * 2},), got {feature_vec.shape}"

    return feature_vec


def build_tensor(proxy_df: pd.DataFrame, **kwargs):
    """
    Build a PyTorch tensor from industrial load proxy data.

    Returns torch.Tensor of shape (336,).
    """
    vec = build_feature_vector(proxy_df, **kwargs)

    try:
        import torch
        return torch.tensor(vec, dtype=torch.float32)
    except ImportError:
        logger.warning("PyTorch not available. Returning numpy array instead.")
        return vec


# ---------------------------------------------------------------------------
# Load from database
# ---------------------------------------------------------------------------

def load_proxy_from_db(
    days_back: int = 37,  # 30-day lookback + 7-day window
) -> pd.DataFrame:
    """
    Load industrial load proxy from TimescaleDB.

    Fetches enough history for z-score normalization (30 days + 7 day window).
    """
    try:
        import psycopg2
    except ImportError:
        logger.error("psycopg2 not installed.")
        return pd.DataFrame()

    sql = f"""
        SELECT ts, iso, industrial_mw
        FROM industrial_load_proxy
        WHERE ts >= NOW() - INTERVAL '{days_back} days'
        ORDER BY iso, ts
    """

    try:
        conn = psycopg2.connect(TIMESCALE_DSN)
        df = pd.read_sql(sql, conn, parse_dates=["ts"])
        conn.close()
        logger.info("Loaded %d rows from industrial_load_proxy.", len(df))
        return df
    except Exception as e:
        logger.error("Failed to load from DB: %s", e)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Test mode
# ---------------------------------------------------------------------------

def _run_test() -> None:
    """Generate synthetic data and verify tensor output."""
    logger.info("=== Vectorizer Test ===")

    # Generate 30 days of hourly synthetic data for both ISOs
    hours = pd.date_range("2025-06-01", periods=30 * 24, freq="h", tz="UTC")
    np.random.seed(42)

    data = []
    for iso, base in [("SPP", 200.0), ("ERCOT", 800.0)]:
        # Diurnal pattern + trend + noise
        diurnal = 30 * np.sin(np.linspace(0, 30 * 2 * np.pi, len(hours)))
        trend = np.linspace(0, 10, len(hours))
        noise = np.random.normal(0, 5, len(hours))
        values = base + diurnal + trend + noise

        for ts, val in zip(hours, values):
            data.append({"ts": ts, "iso": iso, "industrial_mw": val})

    proxy_df = pd.DataFrame(data)

    # Build vector
    vec = build_feature_vector(proxy_df)

    logger.info("Vector shape: %s", vec.shape)
    logger.info("Vector dtype: %s", vec.dtype)
    logger.info("SPP segment:   mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
                vec[:168].mean(), vec[:168].std(), vec[:168].min(), vec[:168].max())
    logger.info("ERCOT segment: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
                vec[168:].mean(), vec[168:].std(), vec[168:].min(), vec[168:].max())

    # Try torch tensor
    tensor = build_tensor(proxy_df)
    logger.info("Tensor shape: %s, dtype: %s", tensor.shape, tensor.dtype)
    logger.info("✓ Test passed: output shape is (%d,)", len(vec))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    parser = argparse.ArgumentParser(description="Industrial load vectorizer")
    parser.add_argument("--test", action="store_true", help="Run test with synthetic data")
    args = parser.parse_args()

    if args.test:
        _run_test()
    else:
        proxy_df = load_proxy_from_db()
        if not proxy_df.empty:
            tensor = build_tensor(proxy_df)
            logger.info("Output tensor: shape=%s, dtype=%s", tensor.shape, tensor.dtype)
        else:
            logger.warning("No data available. Run ingestion first.")


if __name__ == "__main__":
    main()
