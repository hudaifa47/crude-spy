#!/usr/bin/env python3
"""
electric_usage/lmp_correlation_test.py
=======================================
Refined hypothesis test using EIA's ERCOT sub-BA load zones rather than
total ERCOT demand. The Houston Ship Channel refinery cluster sits in the
COAS (Coast) zone. This gives us ~8x better geographic focus than the prior
test without requiring ERCOT API registration.

ERCOT sub-BA zones available (from EIA):
  COAS = Coast  — Texas City, Galveston, Freeport: refinery-dense
  EAST = East
  FWES = Far West
  NCEN = North Central
  NRTH = North
  SCEN = South Central
  SOUT = South
  WEST = West

We run lagged correlations for every zone, then report which (if any)
shows meaningful signal against EIA Cushing weekly inventory changes.

Run with:
  python electric_usage/lmp_correlation_test.py

Output:
  electric_usage/subba_correlation_results.csv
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
RESULTS_CSV = HERE / "subba_correlation_results.csv"

EIA_BASE = "https://api.eia.gov/v2"
LOOKBACK_DAYS = 730

ERCOT_SUBBA_ZONES = {
    "COAS": "Coast (Texas City / Freeport — refinery belt)",
    "EAST": "East",
    "FWES": "Far West",
    "NCEN": "North Central",
    "NRTH": "North",
    "SCEN": "South Central",
    "SOUT": "South",
    "WEST": "West",
}


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_subba_demand(api_key: str, subba: str, label: str) -> pd.DataFrame:
    """
    Pull hourly demand (MWh) for one ERCOT sub-BA zone, resampled to daily.
    EIA endpoint: /v2/electricity/rto/region-sub-ba-data/data/
    """
    start_date = (date.today() - timedelta(days=LOOKBACK_DAYS)).isoformat()
    params = {
        "api_key":          api_key,
        "frequency":        "hourly",
        "data[0]":          "value",
        "facets[parent][]": "ERCO",
        "facets[subba][]":  subba,
        "sort[0][column]":  "period",
        "sort[0][direction]": "asc",
        "start":            start_date,
        "length":           5000,
    }
    log.info("Fetching sub-BA demand: %s (%s) ...", subba, label)
    try:
        # Paginate — 2 years of hourly data = ~17,520 rows, need multiple pages
        all_records = []
        offset = 0
        while True:
            params["offset"] = offset
            resp = requests.get(
                f"{EIA_BASE}/electricity/rto/region-sub-ba-data/data/",
                params=params,
                timeout=30,
            )
            resp.raise_for_status()
            batch = resp.json().get("response", {}).get("data", [])
            if not batch:
                break
            all_records.extend(batch)
            if len(batch) < 5000:
                break
            offset += 5000
    except requests.RequestException as exc:
        log.error("Sub-BA fetch failed for %s: %s", subba, exc)
        return pd.DataFrame()

    if not all_records:
        log.warning("No data returned for sub-BA %s", subba)
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df["dt"] = pd.to_datetime(df["period"], utc=True)
    df["demand_mwh"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["dt", "demand_mwh"]].dropna().set_index("dt").sort_index()

    # Resample hourly → daily total (MWh/day)
    daily = df["demand_mwh"].resample("D").sum().rename("demand_mwh")
    # Drop days with fewer than 20 hours reported (partial days at boundaries)
    hour_counts = df["demand_mwh"].resample("D").count()
    daily = daily[hour_counts >= 20]

    log.info("  -> %d daily records for %s (%.1f–%.1f GWh/day)",
             len(daily), subba,
             daily.min() / 1e3, daily.max() / 1e3)
    return daily.to_frame()


def fetch_cushing_stocks(api_key: str) -> pd.DataFrame:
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
    log.info("Fetching EIA Cushing stocks ...")
    try:
        resp = requests.get(f"{EIA_BASE}/petroleum/stoc/wstk/data/",
                            params=params, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Cushing fetch failed: %s", exc)
        return pd.DataFrame()

    records = resp.json().get("response", {}).get("data", [])
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["period"], utc=True)
    df["stocks_mbbl"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["date", "stocks_mbbl"]].dropna().set_index("date").sort_index()
    log.info("  -> %d weekly stock records", len(df))
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def lagged_correlation(signal: pd.Series, target: pd.Series,
                       max_lag: int = 4) -> list[dict]:
    rows = []
    for lag in range(max_lag):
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
        })
    return rows


def _interpret(r: float) -> str:
    a = abs(r)
    if a < 0.10: return "negligible"
    if a < 0.20: return "weak"
    if a < 0.35: return "moderate"
    if a < 0.50: return "strong"
    return "very strong"


def run_analysis(zone_frames: dict[str, pd.DataFrame],
                 stocks: pd.DataFrame) -> pd.DataFrame:
    inv_change = stocks["stocks_mbbl"].diff().rename("inv_change")

    all_rows = []
    weekly_series: dict[str, pd.Series] = {}

    for subba, daily_df in zone_frames.items():
        if daily_df.empty:
            continue
        label = f"{subba}: {ERCOT_SUBBA_ZONES[subba]}"
        # Resample to weekly (anchored to Friday to align with EIA report week)
        weekly = daily_df["demand_mwh"].resample("W-FRI").mean()
        weekly.index = weekly.index.tz_localize(None)
        weekly_series[subba] = weekly

        inv_weekly = inv_change.copy()
        inv_weekly.index = inv_weekly.index.tz_localize(None)

        for row in lagged_correlation(weekly, inv_weekly):
            all_rows.append({
                "subba":     subba,
                "zone_name": ERCOT_SUBBA_ZONES[subba],
                "signal":    label,
                **row,
                "note":      _interpret(row["pearson_r"]),
            })

    # Also test COAS demand / total ERCOT demand ratio (industrial fraction proxy)
    if "COAS" in weekly_series and len(weekly_series) > 1:
        total = sum(weekly_series.values())
        coas_share = (weekly_series["COAS"] / total).rename("coas_share")
        inv_weekly = inv_change.copy()
        inv_weekly.index = inv_weekly.index.tz_localize(None)
        for row in lagged_correlation(coas_share, inv_weekly):
            all_rows.append({
                "subba":     "COAS_SHARE",
                "zone_name": "COAS share of total ERCOT demand",
                "signal":    "COAS share of total ERCOT",
                **row,
                "note":      _interpret(row["pearson_r"]),
            })

    return pd.DataFrame(all_rows)


def run_detrended_analysis(zone_frames: dict[str, pd.DataFrame],
                           stocks: pd.DataFrame) -> pd.DataFrame:
    """
    Same as run_analysis but uses week-over-week *changes* in demand rather
    than absolute levels. This strips out the shared seasonal structure
    (summer/winter peaks) that can inflate or suppress the raw correlation.

    Signal:  demand[t] - demand[t-1]   (WoW demand change)
    Target:  stocks[t] - stocks[t-1]   (WoW inventory change, same as before)

    If removing seasonality strengthens the signal, that's evidence the
    raw correlation was partially driven by shared calendar effects.
    If it weakens it, the raw signal was real.
    """
    inv_change = stocks["stocks_mbbl"].diff().rename("inv_change")
    inv_change.index = inv_change.index.tz_localize(None)

    all_rows = []
    weekly_series: dict[str, pd.Series] = {}

    for subba, daily_df in zone_frames.items():
        if daily_df.empty:
            continue
        weekly = daily_df["demand_mwh"].resample("W-FRI").mean()
        weekly.index = weekly.index.tz_localize(None)
        weekly_series[subba] = weekly

        # First difference of demand
        demand_change = weekly.diff().rename("demand_change")

        for row in lagged_correlation(demand_change, inv_change):
            all_rows.append({
                "subba":     subba,
                "zone_name": ERCOT_SUBBA_ZONES[subba],
                **row,
                "note":      _interpret(row["pearson_r"]),
            })

    # Also test FWES - COAS demand change spread (production minus consumption proxy)
    if "FWES" in weekly_series and "COAS" in weekly_series:
        spread = (weekly_series["FWES"].diff() - weekly_series["COAS"].diff()).rename("spread")
        for row in lagged_correlation(spread, inv_change):
            all_rows.append({
                "subba":     "FWES-COAS",
                "zone_name": "Far West minus Coast (production vs refinery spread)",
                **row,
                "note":      _interpret(row["pearson_r"]),
            })

    return pd.DataFrame(all_rows)


def print_detrended_report(results: pd.DataFrame,
                           level_results: pd.DataFrame) -> None:
    w = 75
    print("\n" + "=" * w)
    print("  DETRENDED (WoW DEMAND CHANGE) -> CUSHING INVENTORY CHANGE")
    print("=" * w)
    print(f"  {'Zone':<42} {'Lag':>4} {'r':>8} {'|r|':>6}  Assessment")
    print("-" * w)

    prev_subba = None
    for _, row in results.iterrows():
        if row["subba"] != prev_subba and prev_subba is not None:
            print()
        prev_subba = row["subba"]
        zone_label = f"{row['subba']}: {row['zone_name']}"[:42]
        print(
            f"  {zone_label:<42} {row['lag_weeks']:>2}w  "
            f"{row['pearson_r']:>+.4f} {row['abs_r']:>6.4f}  {row['note']}"
        )

    print("=" * w)

    best_per_zone = results.loc[results.groupby("subba")["abs_r"].idxmax()]
    best_per_zone = best_per_zone.sort_values("abs_r", ascending=False)

    # Side-by-side: detrended vs levels for each zone
    level_best = level_results.loc[level_results.groupby("subba")["abs_r"].idxmax()].set_index("subba")
    print("\n  Detrended vs level comparison (best lag per zone):")
    print(f"  {'Zone':<10} {'Detrended r':>12} {'Level r':>9}  Direction")
    print("  " + "-" * 45)
    for _, row in best_per_zone.iterrows():
        subba = row["subba"]
        level_r = level_best.loc[subba, "pearson_r"] if subba in level_best.index else float("nan")
        change = "stronger" if row["abs_r"] > abs(level_r) else "weaker"
        print(f"  {subba:<10} {row['pearson_r']:>+.4f} (lag={row['lag_weeks']}w) "
              f"{level_r:>+.4f}  {change} after detrending")

    print()
    threshold = 0.20
    useful = results[results["abs_r"] >= threshold]
    if useful.empty:
        print(f"  VERDICT: No detrended signal exceeds |r| >= {threshold}.")
        print("  Removing seasonality did not reveal hidden signal — the raw")
        print("  correlations were not being suppressed by shared calendar structure.")
    else:
        best = results.loc[results["abs_r"].idxmax()]
        print(f"  VERDICT: {len(useful)} detrended combination(s) exceed |r| >= {threshold}.")
        print(f"  Strongest: {best['subba']} at lag={best['lag_weeks']}w, "
              f"r={best['pearson_r']:+.4f} ({best['note']})")
        # Compare to level best
        overall_level_best = level_results["abs_r"].max()
        if best["abs_r"] > overall_level_best:
            print(f"  Detrending IMPROVED the signal ({best['abs_r']:.4f} vs {overall_level_best:.4f}).")
            print("  Seasonality was partially masking the true relationship.")
        else:
            print(f"  Detrending did not improve the signal ({best['abs_r']:.4f} vs {overall_level_best:.4f}).")
            print("  The raw level correlation appears to be the cleaner signal.")
    print()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: pd.DataFrame) -> None:
    w = 75
    print("\n" + "=" * w)
    print("  ERCOT SUB-BA ZONE DEMAND -> CUSHING INVENTORY CHANGE: LAGGED CORRELATION")
    print("=" * w)
    print(f"  {'Zone':<42} {'Lag':>4} {'r':>8} {'|r|':>6}  Assessment")
    print("-" * w)

    prev_subba = None
    for _, row in results.iterrows():
        if row["subba"] != prev_subba and prev_subba is not None:
            print()
        prev_subba = row["subba"]
        zone_label = f"{row['subba']}: {row['zone_name']}"[:42]
        print(
            f"  {zone_label:<42} {row['lag_weeks']:>2}w  "
            f"{row['pearson_r']:>+.4f} {row['abs_r']:>6.4f}  {row['note']}"
        )

    print("=" * w)

    # Best per zone (across all lags)
    best_per_zone = results.loc[results.groupby("subba")["abs_r"].idxmax()]
    best_per_zone = best_per_zone.sort_values("abs_r", ascending=False)

    print("\n  Best result per zone:")
    print(f"  {'Zone':<10} {'Best lag':>9} {'r':>8}  Assessment")
    print("  " + "-" * 40)
    for _, row in best_per_zone.iterrows():
        print(f"  {row['subba']:<10} lag={row['lag_weeks']}w  "
              f"{row['pearson_r']:>+.4f}  {row['note']}")

    print()
    threshold = 0.20
    useful = results[results["abs_r"] >= threshold]
    if useful.empty:
        print(f"  VERDICT: No zone/lag combination exceeds |r| >= {threshold} (weak).")
        print("  Sub-BA level ERCOT demand is also not a reliable leading indicator.")
        print("  The geographic focus helped somewhat but not enough to justify")
        print("  the full pipeline infrastructure.")
    else:
        best = results.loc[results["abs_r"].idxmax()]
        print(f"  VERDICT: {len(useful)} combination(s) exceed |r| >= {threshold}.")
        print(f"  Strongest: {best['subba']} at lag={best['lag_weeks']}w, "
              f"r={best['pearson_r']:+.4f} ({best['note']})")
        print("  This warrants further investigation before committing to infrastructure.")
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
        sys.exit("ERROR: EIA_API_KEY not set.")

    # Fetch all 8 ERCOT sub-BA zones
    zone_frames: dict[str, pd.DataFrame] = {}
    for subba, label in ERCOT_SUBBA_ZONES.items():
        df = fetch_subba_demand(api_key, subba, label)
        if not df.empty:
            zone_frames[subba] = df

    if not zone_frames:
        sys.exit("ERROR: No sub-BA data retrieved.")

    stocks = fetch_cushing_stocks(api_key)
    if stocks.empty:
        sys.exit("ERROR: No Cushing stock data retrieved.")

    results = run_analysis(zone_frames, stocks)
    if results.empty:
        sys.exit("ERROR: Analysis produced no results.")

    detrended = run_detrended_analysis(zone_frames, stocks)

    print_report(results)
    if not detrended.empty:
        print_detrended_report(detrended, results)

    results.to_csv(RESULTS_CSV, index=False)
    detrended_csv = HERE / "subba_detrended_results.csv"
    detrended.to_csv(detrended_csv, index=False)
    log.info("Results saved -> %s and %s", RESULTS_CSV, detrended_csv)


if __name__ == "__main__":
    main()
