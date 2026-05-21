"""
Grid Ingestor — SPP and ERCOT load / LMP data via gridstatus.

Handles:
  - Retry with exponential backoff (tenacity)
  - NaN imputation via rolling median
  - Timezone coercion to UTC
  - Batch insert into TimescaleDB grid_load_raw table

Usage:
    # Fetch latest data
    python -m grid_pipeline.grid_ingestor

    # Backfill N days
    python -m grid_pipeline.grid_ingestor --backfill 7
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import gridstatus
import numpy as np
import pandas as pd
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_log,
)

from grid_pipeline.config import (
    DEFAULT_ERCOT_NODES,
    DEFAULT_SPP_NODES,
    IMPUTE_ROLLING_WINDOW,
    PNODE_CONFIG,
    RETRY_MAX_ATTEMPTS,
    RETRY_MULTIPLIER,
    RETRY_WAIT_SECONDS,
    TIMESCALE_DSN,
    load_pnode_config,
)

logger = logging.getLogger("grid_pipeline.grid_ingestor")

# ---------------------------------------------------------------------------
# PNode loading
# ---------------------------------------------------------------------------

def _load_target_nodes() -> dict[str, list[str]]:
    """Load target PNode IDs from config, falling back to defaults."""
    try:
        cfg = load_pnode_config()
        spp_nodes = cfg.get("spp", {}).get("nodes", DEFAULT_SPP_NODES)
        ercot_nodes = cfg.get("ercot", {}).get("nodes", DEFAULT_ERCOT_NODES)
        logger.info("Loaded PNodes from config: SPP=%d, ERCOT=%d",
                     len(spp_nodes), len(ercot_nodes))
    except FileNotFoundError:
        logger.warning("PNode config not found. Using defaults.")
        spp_nodes = DEFAULT_SPP_NODES
        ercot_nodes = DEFAULT_ERCOT_NODES
    return {"SPP": spp_nodes, "ERCOT": ercot_nodes}


# ---------------------------------------------------------------------------
# Data fetching with retry
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
    before=before_log(logger, logging.WARNING),
    reraise=True,
)
def _fetch_spp_lmp(date: str | datetime) -> pd.DataFrame:
    """Fetch SPP LMP data, trying real-time first then day-ahead as fallback."""
    spp = gridstatus.SPP()

    # Strategy 1: Real-time 5-min by location
    try:
        df = spp.get_lmp_real_time_5_min_by_location(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("SPP RT-5min failed (will try DA): %s", e)

    # Strategy 2: Day-ahead hourly (more reliable, fewer files)
    try:
        df = spp.get_lmp_day_ahead_hourly(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("SPP DA-hourly also failed: %s", e)

    raise ValueError(f"All SPP LMP strategies failed for {date}")


@retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
    before=before_log(logger, logging.WARNING),
    reraise=True,
)
def _fetch_spp_load(date: str | datetime) -> pd.DataFrame:
    """Fetch SPP hourly system load."""
    spp = gridstatus.SPP()
    df = spp.get_hourly_load(date=date)
    if df is None or df.empty:
        raise ValueError(f"SPP load returned empty for {date}")
    return df


@retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
    before=before_log(logger, logging.WARNING),
    reraise=True,
)
def _fetch_ercot_lmp(date: str | datetime) -> pd.DataFrame:
    """Fetch ERCOT settlement point pricing data, trying multiple strategies."""
    ercot = gridstatus.Ercot()

    # Coerce date for ERCOT (doesn't accept 'latest')
    if isinstance(date, str) and date == "latest":
        date = "today"

    # Strategy 1: get_spp (settlement point prices) — real-time 15-min
    try:
        df = ercot.get_spp(date=date, market="REAL_TIME_15_MIN")
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT RT-15min SPP failed (will try DAM): %s", e)

    # Strategy 2: get_spp with day-ahead market
    try:
        df = ercot.get_spp(date=date, market="DAY_AHEAD_HOURLY")
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT DA-hourly SPP also failed: %s", e)

    # Strategy 3: Direct get_lmp (web scraper - may 403)
    try:
        df = ercot.get_lmp(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT get_lmp also failed: %s", e)

    raise ValueError(f"All ERCOT LMP strategies failed for {date}")


@retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
    before=before_log(logger, logging.WARNING),
    reraise=True,
)
def _fetch_ercot_load(date: str | datetime) -> pd.DataFrame:
    """Fetch ERCOT load by weather zone (includes Houston/Coast)."""
    ercot = gridstatus.Ercot()

    if isinstance(date, str) and date == "latest":
        date = "today"

    # Strategy 1: Load by weather zone
    try:
        df = ercot.get_load_by_weather_zone(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT load_by_weather_zone failed (will try forecast zone): %s", e)

    # Strategy 2: Load by forecast zone
    try:
        df = ercot.get_load_by_forecast_zone(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT load_by_forecast_zone also failed: %s", e)

    # Strategy 3: System-wide actual load (no zone breakdown)
    try:
        df = ercot.get_system_wide_actual_load(date=date)
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning("ERCOT system_wide_actual_load also failed: %s", e)

    raise ValueError(f"All ERCOT load strategies failed for {date}")


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Find the first matching column name (case-insensitive)."""
    df_cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in df_cols_lower:
            return df_cols_lower[cand.lower()]
    return None


def _coerce_utc(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """
    Coerce a datetime column to UTC.

    Grid ISOs often report in local time (CST/CDT).  We handle:
      - tz-naive datetimes (assume US/Central, then convert to UTC)
      - tz-aware datetimes (convert to UTC directly)
    """
    col = df[time_col]
    if col.dt.tz is None:
        # Assume Central Time (CST/CDT)
        df[time_col] = col.dt.tz_localize("US/Central", ambiguous="NaT", nonexistent="shift_forward")
    df[time_col] = df[time_col].dt.tz_convert("UTC")
    return df


def _impute_nans(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """
    Impute NaN values using rolling median (window = IMPUTE_ROLLING_WINDOW).

    Falls back to forward-fill, then backward-fill for edge cases.
    """
    if df[value_col].isna().sum() == 0:
        return df

    nan_count = df[value_col].isna().sum()
    total = len(df)
    logger.info("Imputing %d/%d NaN values in '%s' (%.1f%%)",
                nan_count, total, value_col, nan_count / total * 100)

    # Rolling median imputation
    rolling_median = df[value_col].rolling(
        window=IMPUTE_ROLLING_WINDOW, min_periods=1, center=True
    ).median()
    df[value_col] = df[value_col].fillna(rolling_median)

    # Edge cases: forward-fill then backward-fill
    df[value_col] = df[value_col].ffill().bfill()

    remaining = df[value_col].isna().sum()
    if remaining > 0:
        logger.warning("Still %d NaN values after imputation. Filling with 0.", remaining)
        df[value_col] = df[value_col].fillna(0)

    return df


# ---------------------------------------------------------------------------
# Core ingestion logic
# ---------------------------------------------------------------------------

def fetch_and_normalize_spp(
    date: str | datetime,
    target_nodes: list[str],
) -> pd.DataFrame:
    """
    Fetch SPP data, filter to target nodes, impute NaNs, coerce to UTC.

    Returns DataFrame with columns: [ts, iso, node_id, load_mw, lmp_usd_mwh, status]
    """
    try:
        lmp_df = _fetch_spp_lmp(date)
    except Exception as e:
        logger.error("Failed to fetch SPP LMP for %s: %s", date, e)
        return pd.DataFrame()

    # Identify columns
    time_col = _find_column(lmp_df, ["Time", "Interval Start", "Interval End", "timestamp"])
    loc_col = _find_column(lmp_df, ["Location", "Location Name", "Settlement Location", "Node"])
    lmp_col = _find_column(lmp_df, ["LMP", "Price", "SPP", "lmp"])

    if not time_col or not loc_col:
        logger.error("Cannot identify time/location columns. Available: %s", list(lmp_df.columns))
        return pd.DataFrame()

    logger.info("SPP columns: time=%s, loc=%s, lmp=%s | %d rows",
                time_col, loc_col, lmp_col, len(lmp_df))

    # Filter to target nodes
    if target_nodes:
        mask = lmp_df[loc_col].str.upper().isin([n.upper() for n in target_nodes])
        # Also try substring matching for partial names
        if mask.sum() == 0:
            for node in target_nodes:
                mask |= lmp_df[loc_col].str.upper().str.contains(node.upper(), na=False)
        lmp_df = lmp_df[mask].copy()
        logger.info("Filtered to %d rows matching target nodes.", len(lmp_df))

    if lmp_df.empty:
        logger.warning("No SPP data after filtering for target nodes.")
        return pd.DataFrame()

    # Coerce to UTC
    lmp_df = _coerce_utc(lmp_df, time_col)

    # Build output
    result = pd.DataFrame({
        "ts":          lmp_df[time_col],
        "iso":         "SPP",
        "node_id":     lmp_df[loc_col],
        "load_mw":     np.nan,  # SPP LMP doesn't include load per node
        "lmp_usd_mwh": lmp_df[lmp_col] if lmp_col else np.nan,
        "status":      "LIVE",
    })

    # Impute NaN in LMP
    if lmp_col and result["lmp_usd_mwh"].isna().any():
        result = _impute_nans(result, "lmp_usd_mwh")

    return result


def fetch_and_normalize_ercot(
    date: str | datetime,
    target_nodes: list[str],
) -> pd.DataFrame:
    """
    Fetch ERCOT data, filter to target nodes, impute NaNs, coerce to UTC.

    Returns DataFrame with columns: [ts, iso, node_id, load_mw, lmp_usd_mwh, status]
    """
    try:
        lmp_df = _fetch_ercot_lmp(date)
    except Exception as e:
        logger.error("Failed to fetch ERCOT LMP for %s: %s", date, e)
        return pd.DataFrame()

    # Identify columns
    time_col = _find_column(lmp_df, ["Time", "Interval Start", "Interval End", "timestamp"])
    loc_col = _find_column(lmp_df, ["Location", "Location Name", "Settlement Point", "Node"])
    lmp_col = _find_column(lmp_df, ["LMP", "Price", "SPP", "lmp"])

    if not time_col or not loc_col:
        logger.error("Cannot identify time/location columns. Available: %s", list(lmp_df.columns))
        return pd.DataFrame()

    logger.info("ERCOT columns: time=%s, loc=%s, lmp=%s | %d rows",
                time_col, loc_col, lmp_col, len(lmp_df))

    # Filter to target nodes
    if target_nodes:
        mask = lmp_df[loc_col].str.upper().isin([n.upper() for n in target_nodes])
        if mask.sum() == 0:
            for node in target_nodes:
                mask |= lmp_df[loc_col].str.upper().str.contains(node.upper(), na=False)
        lmp_df = lmp_df[mask].copy()
        logger.info("Filtered to %d rows matching target nodes.", len(lmp_df))

    if lmp_df.empty:
        logger.warning("No ERCOT data after filtering for target nodes.")
        return pd.DataFrame()

    # Coerce to UTC
    lmp_df = _coerce_utc(lmp_df, time_col)

    result = pd.DataFrame({
        "ts":          lmp_df[time_col],
        "iso":         "ERCOT",
        "node_id":     lmp_df[loc_col],
        "load_mw":     np.nan,
        "lmp_usd_mwh": lmp_df[lmp_col] if lmp_col else np.nan,
        "status":      "LIVE",
    })

    if lmp_col and result["lmp_usd_mwh"].isna().any():
        result = _impute_nans(result, "lmp_usd_mwh")

    return result


def fetch_ercot_load(date: str | datetime) -> pd.DataFrame:
    """
    Fetch ERCOT system-level load (includes Houston zone).

    Returns DataFrame with columns: [ts, iso, node_id, load_mw, lmp_usd_mwh, status]
    """
    try:
        load_df = _fetch_ercot_load(date)
    except Exception as e:
        logger.error("Failed to fetch ERCOT load for %s: %s", date, e)
        return pd.DataFrame()

    time_col = _find_column(load_df, ["Time", "Interval Start", "timestamp"])
    if not time_col:
        logger.error("Cannot identify time column. Available: %s", list(load_df.columns))
        return pd.DataFrame()

    # Look for Houston-specific load columns
    houston_cols = [c for c in load_df.columns
                    if "houston" in c.lower() or "coast" in c.lower()]

    if not houston_cols:
        logger.warning("No Houston-specific load column found. Using total load.")
        load_col = _find_column(load_df, ["Load", "Total", "ERCOT"])
        if load_col:
            houston_cols = [load_col]

    load_df = _coerce_utc(load_df, time_col)

    rows = []
    for col in houston_cols:
        sub = pd.DataFrame({
            "ts":          load_df[time_col],
            "iso":         "ERCOT",
            "node_id":     col,
            "load_mw":     load_df[col],
            "lmp_usd_mwh": np.nan,
            "status":      "LIVE",
        })
        sub = _impute_nans(sub, "load_mw")
        rows.append(sub)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Database insertion
# ---------------------------------------------------------------------------

def _insert_to_db(df: pd.DataFrame) -> int:
    """
    Insert grid data into TimescaleDB grid_load_raw table.

    Uses upsert (ON CONFLICT DO UPDATE) to handle re-runs.
    Returns number of rows inserted.
    """
    if df.empty:
        return 0

    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError:
        logger.error("psycopg2 not installed. Skipping DB insert.")
        return 0

    sql = """
        INSERT INTO grid_load_raw (ts, iso, node_id, load_mw, lmp_usd_mwh, status)
        VALUES %s
        ON CONFLICT (ts, iso, node_id) DO UPDATE SET
            load_mw     = COALESCE(EXCLUDED.load_mw, grid_load_raw.load_mw),
            lmp_usd_mwh = COALESCE(EXCLUDED.lmp_usd_mwh, grid_load_raw.lmp_usd_mwh),
            status      = EXCLUDED.status,
            ingested_at = NOW()
    """

    records = [
        (
            row["ts"],
            row["iso"],
            row["node_id"],
            None if pd.isna(row.get("load_mw")) else row["load_mw"],
            None if pd.isna(row.get("lmp_usd_mwh")) else row["lmp_usd_mwh"],
            row.get("status", "LIVE"),
        )
        for _, row in df.iterrows()
    ]

    try:
        conn = psycopg2.connect(TIMESCALE_DSN)
        with conn.cursor() as cur:
            execute_values(cur, sql, records, page_size=500)
        conn.commit()
        conn.close()
        logger.info("Inserted %d rows into grid_load_raw.", len(records))
        return len(records)
    except Exception as e:
        logger.error("DB insert failed: %s", e)
        return 0


# ---------------------------------------------------------------------------
# Main ingestion entry point
# ---------------------------------------------------------------------------

def ingest_grid_data(
    date: str | datetime = "latest",
    write_db: bool = True,
) -> pd.DataFrame:
    """
    Fetch SPP + ERCOT data, normalize, and optionally write to DB.

    Returns combined DataFrame of all fetched data.
    """
    nodes = _load_target_nodes()

    frames: list[pd.DataFrame] = []

    # SPP
    spp_df = fetch_and_normalize_spp(date, nodes["SPP"])
    if not spp_df.empty:
        frames.append(spp_df)
        logger.info("SPP: %d records fetched.", len(spp_df))

    # ERCOT LMP
    ercot_lmp = fetch_and_normalize_ercot(date, nodes["ERCOT"])
    if not ercot_lmp.empty:
        frames.append(ercot_lmp)
        logger.info("ERCOT LMP: %d records fetched.", len(ercot_lmp))

    # ERCOT Load (zone-level)
    ercot_load = fetch_ercot_load(date)
    if not ercot_load.empty:
        frames.append(ercot_load)
        logger.info("ERCOT Load: %d records fetched.", len(ercot_load))

    if not frames:
        logger.warning("No data fetched for %s.", date)
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["ts"])

    # Drop timezone-ambiguous rows
    combined = combined[combined["ts"].notna()].copy()

    if write_db:
        _insert_to_db(combined)

    return combined


def backfill(days: int = 7, write_db: bool = True) -> None:
    """Backfill grid data for the last N days."""
    today = datetime.now(timezone.utc).date()
    for i in range(days):
        target = today - timedelta(days=i)
        logger.info("─── Backfilling %s ───", target)
        ingest_grid_data(date=target.isoformat(), write_db=write_db)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    parser = argparse.ArgumentParser(description="Grid data ingestion")
    parser.add_argument("--backfill", type=int, default=0,
                        help="Backfill N days of historical data")
    parser.add_argument("--no-db", action="store_true",
                        help="Skip database insertion (dry run)")
    args = parser.parse_args()

    if args.backfill > 0:
        backfill(days=args.backfill, write_db=not args.no_db)
    else:
        df = ingest_grid_data(date="latest", write_db=not args.no_db)
        if not df.empty:
            logger.info("Fetched %d total records.", len(df))
            logger.info("Sample:\n%s", df.head(10).to_string())


if __name__ == "__main__":
    main()
