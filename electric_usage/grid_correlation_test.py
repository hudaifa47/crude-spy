#!/usr/bin/env python3
"""
electric_usage/grid_correlation_test.py
========================================
Validates the core Grid Fusion Engine hypothesis before any infrastructure
is built: does balancing-area electricity demand for SPP (Cushing, OK region)
and ERCOT (Houston refinery region) lead EIA Cushing crude inventory changes?

Uses only:
  - EIA API v2 (same EIA_API_KEY used by the rest of the project)
  - pandas, numpy, requests (already in requirements.txt)

No database, no Docker, no gridstatus. Run with:
  python electric_usage/grid_correlation_test.py

Output:
  electric_usage/correlation_results.csv   -- lagged correlation table
  Prints a formatted results table to stdout
"""

from __future__ import annotations

import os
import sys
import logging
from datetime import date, timedelta
from pathlib import Path

import requests
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

HERE = Path(__file__).parent
RESULTS_CSV = HERE / "correlation_results.csv"

EIA_BASE = "https://api.eia.gov/v2"
LOOKBACK_DAYS = 730  # 2 years of history

# EIA grid monitor respondent codes:
#   SWPP = Southwest Power Pool (SPP) — covers Cushing, OK
#   ERCO = Electric Reliability Council of Texas (ERCOT) — covers Houston Ship Channel
GRID_REGIONS = {
    "SPP (Cushing region)":   "SWPP",
    "ERCOT (Houston region)": "ERCO",
}


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_grid_demand(api_key: str, respondent_code: str, label: str) -> pd.DataFrame:
    """
    Pull daily electricity demand (MWh) for a balancing authority from EIA
    grid monitor. Returns a DataFrame indexed by date with column 'demand_mwh'.
    """
    start_date = (date.today() - timedelta(days=LOOKBACK_DAYS)).isoformat()
    params = {
        "api_key":               api_key,
        "frequency":             "daily",
        "data[0]":               "value",
        "facets[respondent][]":  respondent_code,
        "facets[type][]":        "D",   # D = Demand (vs NG=generation, TI=interchange)
        "sort[0][column]":       "period",
        "sort[0][direction]":    "asc",
        "start":                 start_date,
        "length":                5000,
    }
    log.info("Fetching EIA grid demand: %s (%s) from %s ...", label, respondent_code, start_date)
    try:
        resp = requests.get(
            f"{EIA_BASE}/electricity/rto/daily-region-data/data/",
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Grid demand fetch failed for %s: %s", label, exc)
        return pd.DataFrame()

    records = resp.json().get("response", {}).get("data", [])
    if not records:
        log.warning("No electricity data returned for %s. Check respondent code '%s'.",
                    label, respondent_code)
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["period"])
    df["demand_mwh"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["date", "demand_mwh"]].dropna().sort_values("date").set_index("date")
    log.info("  -> %d daily records for %s (%.1f to %.1f GWh/day range)",
             len(df), label,
             df["demand_mwh"].min() / 1e3, df["demand_mwh"].max() / 1e3)
    return df


def fetch_cushing_stocks(api_key: str) -> pd.DataFrame:
    """
    Pull weekly Cushing crude stocks (thousand BBL) from EIA.
    Returns a DataFrame indexed by date with column 'stocks_mbbl'.
    """
    start_date = (date.today() - timedelta(days=LOOKBACK_DAYS)).isoformat()
    params = {
        "api_key":             api_key,
        "frequency":           "weekly",
        "data[0]":             "value",
        "facets[duoarea][]":   "YCUOK",
        "facets[product][]":   "EPC0",
        "facets[process][]":   "SAX",
        "sort[0][column]":     "period",
        "sort[0][direction]":  "asc",
        "start":               start_date,
        "length":              5000,
    }
    log.info("Fetching EIA Cushing stocks from %s ...", start_date)
    try:
        resp = requests.get(
            f"{EIA_BASE}/petroleum/stoc/wstk/data/",
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Cushing stocks fetch failed: %s", exc)
        return pd.DataFrame()

    records = resp.json().get("response", {}).get("data", [])
    if not records:
        log.warning("No Cushing stock data returned.")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["period"])
    df["stocks_mbbl"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["date", "stocks_mbbl"]].dropna().sort_values("date").set_index("date")
    log.info("  -> %d weekly stock records (%.0f–%.0f MBBL range)",
             len(df), df["stocks_mbbl"].min(), df["stocks_mbbl"].max())
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def resample_weekly(daily: pd.DataFrame, col: str) -> pd.Series:
    """
    Resample daily demand to weekly averages, anchored to Friday to align with
    the EIA petroleum report release day (Wednesdays, but the reporting period
    ends on Friday the prior week).
    """
    return daily[col].resample("W-FRI").mean()


def lagged_correlation(
    signal: pd.Series,
    target: pd.Series,
    max_lag: int = 4,
) -> list[dict]:
    """
    For each lag k in [0, max_lag), compute Pearson r between signal[t] and
    target[t+k]. A positive lag tests whether the signal leads the target.
    """
    rows = []
    for lag in range(max_lag):
        # Align: shift target back by `lag` weeks so it lines up with the
        # signal from `lag` weeks earlier.
        combined = pd.concat([signal, target.shift(-lag)], axis=1).dropna()
        combined.columns = ["signal", "target"]
        n = len(combined)
        if n < 10:
            continue
        r = combined["signal"].corr(combined["target"])
        rows.append({
            "lag_weeks": lag,
            "pearson_r": round(r, 4),
            "abs_r":     round(abs(r), 4),
            "n_obs":     n,
            "note":      _interpret(r),
        })
    return rows


def _interpret(r: float) -> str:
    a = abs(r)
    if a < 0.10:
        return "negligible"
    if a < 0.20:
        return "weak"
    if a < 0.35:
        return "moderate"
    if a < 0.50:
        return "strong"
    return "very strong"


def run_analysis(
    grid_frames: dict[str, pd.DataFrame],
    stocks: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the weekly panel and compute lagged correlations for each region.
    Also tests a simple combined (SPP + ERCOT average) signal.
    """
    # Inventory week-over-week change (MBBL)
    inv_change = stocks["stocks_mbbl"].diff().rename("inventory_change_mbbl")

    # Resample each grid region to weekly
    weekly_signals: dict[str, pd.Series] = {}
    for label, df in grid_frames.items():
        if df.empty:
            continue
        weekly_signals[label] = resample_weekly(df, "demand_mwh")

    if not weekly_signals:
        log.error("No grid demand data available for analysis.")
        return pd.DataFrame()

    # Build panel and log coverage
    panel_parts = list(weekly_signals.values()) + [inv_change]
    panel = pd.concat(panel_parts, axis=1).dropna()
    panel.columns = list(weekly_signals.keys()) + ["inventory_change_mbbl"]
    log.info("Analysis panel: %d weeks with complete data (%s to %s)",
             len(panel), panel.index.min().date(), panel.index.max().date())

    if len(panel) < 20:
        log.error("Only %d overlapping weeks — need at least 20 for meaningful correlation.",
                  len(panel))
        return pd.DataFrame()

    all_rows = []
    for label in weekly_signals:
        for row in lagged_correlation(panel[label], panel["inventory_change_mbbl"]):
            all_rows.append({"signal": label, **row})

    # Combined signal: average normalised demand across both regions
    if len(weekly_signals) == 2:
        labels = list(weekly_signals.keys())
        combined = panel[labels].apply(
            lambda col: (col - col.mean()) / col.std()
        ).mean(axis=1).rename("combined_zscore")
        combined_panel = pd.concat([combined, panel["inventory_change_mbbl"]], axis=1).dropna()
        for row in lagged_correlation(combined_panel["combined_zscore"],
                                      combined_panel["inventory_change_mbbl"]):
            all_rows.append({"signal": "Combined (SPP + ERCOT z-score)", **row})

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: pd.DataFrame) -> None:
    w = 70
    print("\n" + "=" * w)
    print("  GRID DEMAND -> CUSHING INVENTORY CHANGE: LAGGED CORRELATION TEST")
    print("=" * w)
    print(f"  {'Signal':<34} {'Lag':>4} {'r':>8} {'|r|':>6}  Assessment")
    print("-" * w)

    prev_signal = None
    for _, row in results.iterrows():
        if row["signal"] != prev_signal and prev_signal is not None:
            print()
        prev_signal = row["signal"]
        print(
            f"  {row['signal']:<34} {row['lag_weeks']:>2}w  "
            f"{row['pearson_r']:>+.4f} {row['abs_r']:>6.4f}  {row['note']}"
        )

    print("=" * w)
    print()
    print("  Interpretation guide:")
    print("    lag=0: contemporaneous  | lag=1w: demand leads by 1 week")
    print("    lag=2w / lag=3w: demand leads by 2-3 weeks (most useful for trading)")
    print()
    print("    |r| thresholds: <0.10 negligible | 0.10-0.20 weak |")
    print("                    0.20-0.35 moderate | 0.35-0.50 strong | >0.50 very strong")
    print()
    print("    r > 0: higher demand -> inventory BUILD (crude flowing IN or being stored)")
    print("    r < 0: higher demand -> inventory DRAW (crude being refined/exported)")
    print()

    best = results.loc[results["abs_r"].idxmax()]
    print(f"  Best signal: {best['signal']} at lag={best['lag_weeks']}w  "
          f"r={best['pearson_r']:+.4f} ({best['note']})")
    print()

    threshold = 0.20
    useful = results[results["abs_r"] >= threshold]
    if useful.empty:
        print("  VERDICT: No signal exceeds the 'weak' threshold (|r| >= 0.20).")
        print("  The zone-level grid demand does not appear to be a reliable leading")
        print("  indicator of Cushing inventory changes at this granularity.")
        print("  Recommendation: do NOT proceed with the full pipeline build.")
    else:
        print(f"  VERDICT: {len(useful)} signal/lag combination(s) exceed |r| >= {threshold}.")
        print("  Some predictive content exists — review the table above carefully")
        print("  before committing to full pipeline infrastructure.")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.environ.get("EIA_API_KEY", "")
    if not api_key:
        sys.exit(
            "ERROR: EIA_API_KEY not set.\n"
            "Add it to your .env file or export it:  export EIA_API_KEY=your_key_here\n"
            "Register free at: https://www.eia.gov/opendata/register.php"
        )

    # Fetch grid demand for each region
    grid_frames: dict[str, pd.DataFrame] = {}
    for label, code in GRID_REGIONS.items():
        df = fetch_grid_demand(api_key, code, label)
        if not df.empty:
            grid_frames[label] = df

    # Fetch Cushing stocks
    stocks = fetch_cushing_stocks(api_key)

    if not grid_frames:
        sys.exit("ERROR: No grid demand data retrieved. Check EIA_API_KEY and network.")
    if stocks.empty:
        sys.exit("ERROR: No Cushing stock data retrieved. Check EIA_API_KEY.")

    # Run analysis
    results = run_analysis(grid_frames, stocks)
    if results.empty:
        sys.exit("ERROR: Correlation analysis produced no results.")

    # Report
    print_report(results)

    # Save
    results.to_csv(RESULTS_CSV, index=False)
    log.info("Results saved -> %s", RESULTS_CSV)


if __name__ == "__main__":
    main()
