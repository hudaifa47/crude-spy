#!/usr/bin/env python3
"""
PNode Discovery Script for SPP and ERCOT.

Dynamically discovers settlement locations / PNodes relevant to:
  - SPP:   Cushing, OK area (Payne County pipeline infrastructure)
  - ERCOT: Houston, TX area (Harris County / Ship Channel refineries)

Saves discovered node IDs to config/grid_pnodes.json for the daily
ingestion job.

Usage:
    python -m grid_pipeline.discover_pnodes
"""

import json
import logging
import sys
from pathlib import Path

import gridstatus
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger("pnode_discovery")

# Search terms for Cushing / Oklahoma pipeline infrastructure
SPP_SEARCH_TERMS = [
    "cushing",
    "payne",
    "stillwater",
    "seaway",
    "keystone",
    "ozark",         # Ozark Pipeline
    "oge",           # OG&E generic
    "csws",          # Central and South West Services
    "cimarron",      # Cimarron River substation area
    "pawnee",        # Adjacent county with pipeline connections
]

# Search terms for Houston / Ship Channel refinery area
ERCOT_SEARCH_TERMS = [
    "houston",
    "harris",
    "ship_channel",
    "channel",
    "baytown",       # ExxonMobil Baytown refinery
    "deer_park",     # Shell Deer Park
    "pasadena",      # Refinery row
    "galena_park",
    "lz_houston",    # Load Zone Houston
    "hb_houston",    # Trading Hub Houston
]

CONFIG_OUT = Path(__file__).resolve().parent.parent / "config" / "grid_pnodes.json"


def discover_spp_nodes() -> list[dict]:
    """Query SPP for settlement locations matching Cushing-area search terms."""
    logger.info("=== SPP PNode Discovery ===")
    spp = gridstatus.SPP()

    all_matches: list[dict] = []

    # Strategy 1: LMP by location (correct method name)
    try:
        logger.info("Fetching SPP LMP by location (real-time 5-min)...")
        lmp = spp.get_lmp_real_time_5_min_by_location(date="today")
        if lmp is not None and not lmp.empty:
            logger.info("Columns: %s", list(lmp.columns))
            loc_col = None
            for col in lmp.columns:
                if "location" in col.lower() or "node" in col.lower() or "settlement" in col.lower():
                    loc_col = col
                    break

            if loc_col:
                locations = [str(l) for l in lmp[loc_col].unique()]
                logger.info("Found %d unique SPP locations.", len(locations))

                for term in SPP_SEARCH_TERMS:
                    matches = [l for l in locations if term.lower() in l.lower()]
                    if matches:
                        logger.info("  '%s' → %d matches: %s", term, len(matches), matches[:8])
                        for m in matches:
                            all_matches.append({
                                "iso": "SPP",
                                "location": m,
                                "search_term": term,
                                "source": "lmp_real_time_5_min",
                            })
            else:
                logger.warning("No location column found. Columns: %s", list(lmp.columns))
                logger.info("Sample:\n%s", lmp.head(2).to_string())
    except Exception as e:
        logger.error("SPP LMP discovery failed: %s", e)

    # Strategy 2: Day-ahead LMP
    try:
        logger.info("Fetching SPP day-ahead LMP for additional nodes...")
        lmp_da = spp.get_lmp_day_ahead_hourly(date="today")
        if lmp_da is not None and not lmp_da.empty:
            loc_col = None
            for col in lmp_da.columns:
                if "location" in col.lower() or "node" in col.lower():
                    loc_col = col
                    break
            if loc_col:
                locations = [str(l) for l in lmp_da[loc_col].unique()]
                for term in SPP_SEARCH_TERMS:
                    matches = [l for l in locations if term.lower() in l.lower()]
                    if matches:
                        logger.info("  DA '%s' → %d: %s", term, len(matches), matches[:5])
                        for m in matches:
                            all_matches.append({
                                "iso": "SPP",
                                "location": m,
                                "search_term": term,
                                "source": "lmp_day_ahead",
                            })
    except Exception as e:
        logger.error("SPP DA LMP discovery failed: %s", e)

    # Strategy 3: Hourly load
    try:
        logger.info("Fetching SPP hourly load for zone info...")
        load = spp.get_hourly_load(date="today")
        if load is not None and not load.empty:
            logger.info("SPP hourly load columns: %s", list(load.columns))
            logger.info("Sample:\n%s", load.head(2).to_string())
    except Exception as e:
        logger.error("SPP load query failed: %s", e)

    # Deduplicate
    seen = set()
    unique = []
    for m in all_matches:
        key = m["location"]
        if key not in seen:
            seen.add(key)
            unique.append(m)

    logger.info("SPP: %d unique matching locations found.", len(unique))
    return unique


def discover_ercot_nodes() -> list[dict]:
    """Query ERCOT for settlement locations matching Houston-area search terms."""
    logger.info("\n=== ERCOT PNode Discovery ===")
    ercot = gridstatus.Ercot()

    all_matches: list[dict] = []

    # Strategy 1: LMP (no market arg in this version)
    try:
        logger.info("Fetching ERCOT LMP (latest)...")
        lmp = ercot.get_lmp(date="latest")
        if lmp is not None and not lmp.empty:
            logger.info("ERCOT LMP columns: %s", list(lmp.columns))
            loc_col = None
            for col in lmp.columns:
                if "location" in col.lower() or "settlement" in col.lower() or "node" in col.lower():
                    loc_col = col
                    break

            if loc_col:
                locations = [str(l) for l in lmp[loc_col].unique()]
                logger.info("Found %d unique ERCOT locations.", len(locations))

                for term in ERCOT_SEARCH_TERMS:
                    matches = [l for l in locations if term.lower() in l.lower()]
                    if matches:
                        logger.info("  '%s' → %d matches: %s", term, len(matches), matches[:8])
                        for m in matches:
                            all_matches.append({
                                "iso": "ERCOT",
                                "location": m,
                                "search_term": term,
                                "source": "lmp",
                            })
            else:
                logger.warning("No location column. Columns: %s", list(lmp.columns))
                logger.info("Sample:\n%s", lmp.head(2).to_string())
    except Exception as e:
        logger.error("ERCOT LMP failed: %s", e)

    # Strategy 2: Load by weather zone
    try:
        logger.info("Fetching ERCOT load by weather zone...")
        load = ercot.get_load_by_weather_zone(date="latest")
        if load is not None and not load.empty:
            logger.info("ERCOT weather zone columns: %s", list(load.columns))
            houston_cols = [c for c in load.columns
                           if "houston" in c.lower() or "coast" in c.lower()]
            if houston_cols:
                logger.info("Houston-related columns: %s", houston_cols)
                for col in houston_cols:
                    all_matches.append({
                        "iso": "ERCOT",
                        "location": col,
                        "search_term": "weather_zone",
                        "source": "load_by_weather_zone",
                    })
            logger.info("Sample:\n%s", load.head(2).to_string())
    except Exception as e:
        logger.error("ERCOT weather zone load failed: %s", e)

    # Strategy 3: Settlement point mapping
    try:
        logger.info("Fetching ERCOT settlement point → bus mapping...")
        mapping = ercot.get_settlement_points_electrical_bus_mapping()
        if mapping is not None and not mapping.empty:
            logger.info("Mapping columns: %s", list(mapping.columns))
            sp_col = None
            for col in mapping.columns:
                if "settlement" in col.lower():
                    sp_col = col
                    break
            if sp_col:
                sps = [str(s) for s in mapping[sp_col].unique()]
                for term in ERCOT_SEARCH_TERMS:
                    matches = [s for s in sps if term.lower() in s.lower()]
                    if matches:
                        logger.info("  mapping '%s' → %d: %s", term, len(matches), matches[:5])
                        for m in matches:
                            all_matches.append({
                                "iso": "ERCOT",
                                "location": m,
                                "search_term": term,
                                "source": "sp_bus_mapping",
                            })
    except Exception as e:
        logger.error("ERCOT SP mapping failed: %s", e)

    # Deduplicate
    seen = set()
    unique = []
    for m in all_matches:
        key = m["location"]
        if key not in seen:
            seen.add(key)
            unique.append(m)

    logger.info("ERCOT: %d unique matching locations found.", len(unique))
    return unique


def main() -> None:
    logger.info("Starting PNode discovery...")
    logger.info("=" * 60)

    spp_nodes = discover_spp_nodes()
    ercot_nodes = discover_ercot_nodes()

    # Build config
    config = {
        "_generated": "Auto-discovered by grid_pipeline.discover_pnodes",
        "_instructions": "Review and prune to 3-5 nodes per ISO. These are used by grid_ingestor.py.",
        "spp": {
            "nodes": [n["location"] for n in spp_nodes],
            "details": spp_nodes,
        },
        "ercot": {
            "nodes": [n["location"] for n in ercot_nodes],
            "details": ercot_nodes,
        },
    }

    CONFIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_OUT.write_text(json.dumps(config, indent=2))
    logger.info("\nConfig written to: %s", CONFIG_OUT)
    logger.info("SPP nodes (%d):   %s", len(config["spp"]["nodes"]), config["spp"]["nodes"][:10])
    logger.info("ERCOT nodes (%d): %s", len(config["ercot"]["nodes"]), config["ercot"]["nodes"][:10])
    logger.info("\n⚠ Review the config file and prune to the 3-5 most relevant nodes per ISO.")


if __name__ == "__main__":
    main()
