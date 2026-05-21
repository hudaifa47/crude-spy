"""
crude_oil_intel/orchestrator.py
================================
Job scheduler using APScheduler.  Each data source runs on its own cadence:

  Source          Frequency       Rationale
  ─────────────── ─────────────── ─────────────────────────────────────────
  EIA Inventory   Every Wednesday  EIA releases weekly report at 10:30 ET
  FRED USD/INR    Daily 00:05 UTC  FX data updated daily
  FRED Fed Rate   Weekly (Mon)     Monthly release, weekly check
  Copernicus      Every 6h         New S2 scenes; 5-day revisit anyway
  NewsAPI         Every 30 min     Breaking geopolitical headlines
  NOAA Hurricanes Every 1h         NHC updates 4×/day during season
  Grid SPP+ERCOT  Every 5 min      Real-time LMP/load (Cushing + Houston)
  Weather (Meteo) Every 1h         Dry-bulb temp for HVAC normalization
  Normalize       Every 15 min     Weather-strip grid → industrial proxy

All jobs write results to TimescaleDB via the storage layer.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
from datetime import datetime, timezone

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from ingestion.api_clients import (
    EIAClient, FREDClient, CopernicusClient, NewsAPIClient, NOAAClient, DataResult
)
from processing.nlp_processor import batch_analyse, compute_aggregate_fear
from processing.tank_detector import analyse_scene
from storage.db import DatabaseWriter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger("orchestrator")

# ---------------------------------------------------------------------------
# Environment-driven configuration
# ---------------------------------------------------------------------------

cfg = {
    "eia_key":             os.environ["EIA_API_KEY"],
    "fred_key":            os.environ["FRED_API_KEY"],
    "copernicus_id":       os.environ["COPERNICUS_CLIENT_ID"],
    "copernicus_secret":   os.environ["COPERNICUS_CLIENT_SECRET"],
    "copernicus_user":     os.environ.get("COPERNICUS_USERNAME", ""),
    "copernicus_pass":     os.environ.get("COPERNICUS_PASSWORD", ""),
    "news_key":            os.environ["NEWS_API_KEY"],
    "db_dsn":              os.environ.get(
                               "TIMESCALE_DSN",
                               "postgresql://user:pass@localhost:5432/crude_intel"
                           ),
    "satellite_dir":       os.environ.get("SATELLITE_DATA_DIR", "/app/satellite_data"),
}

# ---------------------------------------------------------------------------
# Client singletons (created once, shared across jobs)
# ---------------------------------------------------------------------------

eia_client  = EIAClient(cfg["eia_key"])
fred_client = FREDClient(cfg["fred_key"])
cop_client  = CopernicusClient(cfg["copernicus_id"], cfg["copernicus_secret"],
                               username=cfg["copernicus_user"],
                               password=cfg["copernicus_pass"])
news_client = NewsAPIClient(cfg["news_key"])
noaa_client = NOAAClient()
db          = DatabaseWriter(cfg["db_dsn"])


# ---------------------------------------------------------------------------
# Job implementations
# ---------------------------------------------------------------------------

def _log_job(job_name: str, result: DataResult, records: int = 0) -> None:
    status_emoji = "✅" if result.is_fresh else "⚠️"
    logger.info(
        "%s [%s] http=%s records=%d age=%s",
        status_emoji, job_name,
        result.http_code, records,
        datetime.now(timezone.utc) - result.fetched_at,
    )
    db.write_ingestion_log(
        job_name=job_name,
        source=result.source,
        http_status=result.http_code,
        records_written=records,
        error_message=result.error,
        finished_at=datetime.now(timezone.utc),
    )


def job_eia_inventory() -> None:
    """Fetch EIA Cushing crude inventory and persist."""
    logger.info("→ job_eia_inventory starting")
    result = eia_client.get_cushing_inventory(num_periods=4)
    records = 0
    if result.is_fresh and result.data:
        records = db.upsert_market_signals(result.data, source="EIA")
    _log_job("eia_inventory", result, records)


def job_fred_usd_inr() -> None:
    """Fetch USD/INR rate from FRED."""
    logger.info("→ job_fred_usd_inr starting")
    result = fred_client.get_usd_inr(days=5)
    records = 0
    if result.is_fresh and result.data:
        records = db.upsert_market_signals(result.data, source="FRED")
    _log_job("fred_usd_inr", result, records)


def job_fred_fed_rate() -> None:
    """Fetch Federal Funds Rate from FRED."""
    logger.info("→ job_fred_fed_rate starting")
    result = fred_client.get_fed_funds_rate()
    records = 0
    if result.is_fresh and result.data:
        records = db.upsert_market_signals(result.data, source="FRED")
    _log_job("fred_fed_rate", result, records)


def job_copernicus_sentinel2() -> None:
    """Query Copernicus for new Sentinel-2 scenes, download clips, and run CV analysis."""
    logger.info("→ job_copernicus_sentinel2 starting")
    result = cop_client.search_sentinel2(days_back=6, max_cloud_pct=20)
    records = 0
    if result.is_fresh and result.data:
        records = db.upsert_satellite_products(result.data)

        # Deduplicate: one clip per acquisition date (multiple tiles share same date)
        seen_dates: set[str] = set()

        for product in result.data:
            pid = product.get("product_id")
            pname = product.get("name", "")
            acq_ts = product.get("acquisition_ts", "")

            if not pid or not acq_ts:
                continue

            acq_date = acq_ts[:10]  # e.g., '2026-05-13'
            if acq_date in seen_dates:
                logger.debug("Skipping duplicate date %s (%s)", acq_date, pname)
                continue
            seen_dates.add(acq_date)

            # Extract cloud cover from product attributes
            attrs = {a.get("Name"): a.get("Value") for a in product.get("attributes", [])
                     if isinstance(a, dict)}
            cloud_cover = float(attrs.get("cloudCover", -1.0))

            # Download small Cushing clip (~2MB) via Sentinel Hub
            tiff_path = cop_client.download_cushing_clip(acq_ts, cfg["satellite_dir"])
            if tiff_path is None:
                logger.warning("Skipping CV analysis for %s (clip download failed)", pname)
                continue

            # Attempt SAR fusion: find nearest Sentinel-1 acquisition within ±2 days
            sar_tiff_path = None
            try:
                sar_date_df = db.query_df(
                    "SELECT observation_ts::date AS acq_date "
                    "FROM satellite_inventory "
                    "WHERE platform = 'SENTINEL-1' "
                    "  AND observation_ts BETWEEN %s::timestamp - INTERVAL '2 days' "
                    "                          AND %s::timestamp + INTERVAL '2 days' "
                    "ORDER BY ABS(EXTRACT(EPOCH FROM (observation_ts - %s::timestamp))) "
                    "LIMIT 1",
                    (acq_ts, acq_ts, acq_ts),
                )
                if sar_date_df is not None and not sar_date_df.empty:
                    sar_date = str(sar_date_df.iloc[0]["acq_date"])
                    logger.info("Found nearby SAR acquisition on %s for optical %s", sar_date, acq_date)
                    sar_tiff_path = cop_client.download_cushing_sar_clip(sar_date, cfg["satellite_dir"])
                    if sar_tiff_path is None:
                        logger.warning("SAR clip download failed. Proceeding with optical-only.")
                else:
                    logger.info("No SAR acquisition within ±2 days of %s. Optical-only analysis.", acq_date)
            except Exception as exc:
                logger.warning("SAR lookup/download failed: %s. Optical-only.", exc)

            analysis = analyse_scene(
                tiff_path=tiff_path,
                product_id=pid,
                scene_name=pname,
                acquisition_ts=acq_ts,
                cloud_cover_pct=cloud_cover,
                sar_tiff_path=sar_tiff_path,
            )

            if analysis is not None:
                # Write aggregate satellite volume as a market signal
                db.upsert_market_signals([{
                    "ts_utc":      acq_ts,
                    "metric_name": "cushing_satellite_volume_bbl",
                    "value":       analysis.total_estimated_volume_bbl,
                    "unit":        "BBL",
                }], source="COPERNICUS")

                # Write satellite telemetry metrics for dashboard trust panel
                db.upsert_market_signals([
                    {
                        "ts_utc":      acq_ts,
                        "metric_name": "cushing_satellite_tanks_detected",
                        "value":       analysis.tanks_detected,
                        "unit":        "COUNT",
                    },
                    {
                        "ts_utc":      acq_ts,
                        "metric_name": "cushing_satellite_cloud_cover_pct",
                        "value":       analysis.cloud_cover_pct,
                        "unit":        "PCT",
                    },
                    {
                        "ts_utc":      acq_ts,
                        "metric_name": "cushing_satellite_confidence",
                        "value":       analysis.confidence,
                        "unit":        "SCORE",
                    },
                    {
                        "ts_utc":      acq_ts,
                        "metric_name": "cushing_satellite_fill_fraction",
                        "value":       analysis.fill_fraction,
                        "unit":        "RATIO",
                    },
                ], source="COPERNICUS")

                logger.info(
                    "🛰️ Satellite analysis: %s → %.0f BBL (%.1f%% fill, conf=%.2f, tanks=%d)",
                    pname, analysis.total_estimated_volume_bbl,
                    analysis.fill_fraction * 100, analysis.confidence,
                    analysis.tanks_detected
                )

            # Clean up GeoTIFFs to save disk
            for path in [tiff_path, sar_tiff_path]:
                if path and os.path.exists(path):
                    os.remove(path)

    _log_job("copernicus_s2", result, records)


def job_copernicus_sentinel1() -> None:
    """Query Copernicus for new Sentinel-1 SAR scenes over Cushing."""
    logger.info("→ job_copernicus_sentinel1 starting")
    result = cop_client.search_sentinel1_sar(days_back=6)
    records = 0
    if result.is_fresh and result.data:
        records = db.upsert_satellite_products(result.data)
    _log_job("copernicus_s1", result, records)


def job_news_sentiment() -> None:
    """Fetch headlines, run NLP, persist sentiment + fear index."""
    logger.info("→ job_news_sentiment starting")
    result = news_client.get_crude_headlines(page_size=20)
    records = 0
    if result.is_fresh and result.data:
        headlines = [a["headline"] for a in result.data]
        sentiments = batch_analyse(headlines)
        agg_fear = compute_aggregate_fear(sentiments)

        for article, sentiment in zip(result.data, sentiments):
            db.upsert_geopolitical_event(article, sentiment)

        # Persist aggregate fear as a market_signal for time-series charting
        db.upsert_market_signals([{
            "ts_utc":      datetime.now(timezone.utc).isoformat(),
            "metric_name": "geopolitical_fear_index",
            "value":       agg_fear,
            "unit":        "SCORE",
        }], source="NEWSAPI")
        records = len(sentiments)
    _log_job("news_sentiment", result, records)


def job_noaa_hurricanes() -> None:
    """Ingest active tropical storm / hurricane alerts."""
    logger.info("→ job_noaa_hurricanes starting")
    result = noaa_client.get_active_storms()
    records = 0
    if result.is_fresh and result.data:
        for storm in result.data:
            # Each active storm is stored as a CRITICAL geopolitical event
            fake_article = {
                "published_at": datetime.now(timezone.utc).isoformat(),
                "source":       "NOAA/NHC",
                "headline":     storm["title"],
                "url":          storm["link"],
            }
            from processing.nlp_processor import analyse_headline
            sentiment = analyse_headline(storm["title"])
            db.upsert_geopolitical_event(fake_article, sentiment)
            records += 1
    _log_job("noaa_hurricanes", result, records)


# ---------------------------------------------------------------------------
# Grid Power Pipeline jobs
# ---------------------------------------------------------------------------

def job_grid_ingest() -> None:
    """Fetch latest SPP + ERCOT LMP/load data."""
    logger.info("→ job_grid_ingest starting")
    try:
        from grid_pipeline.grid_ingestor import ingest_grid_data
        df = ingest_grid_data(date="latest", write_db=True)
        logger.info("✅ [grid_ingest] %d records ingested.", len(df) if df is not None else 0)
    except Exception as e:
        logger.error("❌ [grid_ingest] Failed: %s", e)


def job_weather_ingest() -> None:
    """Fetch hourly temperature data from Open-Meteo for Cushing + Houston."""
    logger.info("→ job_weather_ingest starting")
    try:
        from grid_pipeline.weather_ingestor import ingest_weather
        df = ingest_weather(days_back=1, write_db=True)
        logger.info("✅ [weather_ingest] %d records ingested.", len(df) if df is not None else 0)
    except Exception as e:
        logger.error("❌ [weather_ingest] Failed: %s", e)


def job_normalize_grid() -> None:
    """Run weather normalization on grid data to produce industrial load proxy."""
    logger.info("→ job_normalize_grid starting")
    try:
        from grid_pipeline.normalizer import normalize_load, add_zscore, _insert_proxy_to_db
        import psycopg2
        import pandas as pd

        dsn = cfg["db_dsn"]
        conn = psycopg2.connect(dsn)

        # Load last 48h of hourly grid data
        load_df = pd.read_sql("""
            SELECT bucket_utc AS ts, iso,
                   avg_load_mw AS raw_load_mw
            FROM grid_load_1h
            WHERE bucket_utc >= NOW() - INTERVAL '48 hours'
            ORDER BY iso, bucket_utc
        """, conn, parse_dates=["ts"])

        # Load last 48h of weather
        weather_df = pd.read_sql("""
            SELECT ts, location, temperature_f
            FROM weather_hourly
            WHERE ts >= NOW() - INTERVAL '48 hours'
            ORDER BY location, ts
        """, conn, parse_dates=["ts"])

        conn.close()

        if load_df.empty:
            logger.warning("No grid load data available for normalization.")
            return
        if weather_df.empty:
            logger.warning("No weather data available for normalization.")
            return

        result = normalize_load(load_df, weather_df)
        result = add_zscore(result)
        rows = _insert_proxy_to_db(result)
        logger.info("✅ [normalize_grid] %d proxy rows written.", rows)
    except ImportError:
        logger.warning("Grid pipeline not installed. Skipping normalization.")
    except Exception as e:
        logger.error("❌ [normalize_grid] Failed: %s", e)


# ---------------------------------------------------------------------------
# Scheduler setup
# ---------------------------------------------------------------------------

def build_scheduler() -> BlockingScheduler:
    scheduler = BlockingScheduler(timezone="UTC")

    # EIA: Every Wednesday at 15:35 UTC (10:35 AM ET = 15:35 UTC)
    scheduler.add_job(
        job_eia_inventory,
        CronTrigger(day_of_week="wed", hour=15, minute=35),
        id="eia_inventory",
        name="EIA Cushing Inventory",
        misfire_grace_time=3600,       # allow up to 1h late start
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # FRED USD/INR: Daily at 00:05 UTC
    scheduler.add_job(
        job_fred_usd_inr,
        CronTrigger(hour=0, minute=5),
        id="fred_usd_inr",
        name="FRED USD/INR Rate",
        misfire_grace_time=1800,
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # FRED Fed Rate: Weekly, Monday 00:10 UTC
    scheduler.add_job(
        job_fred_fed_rate,
        CronTrigger(day_of_week="mon", hour=0, minute=10),
        id="fred_fed_rate",
        name="FRED Federal Funds Rate",
        misfire_grace_time=3600,
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # Copernicus: Every 6 hours (new S2 tiles arrive asynchronously)
    scheduler.add_job(
        job_copernicus_sentinel2,
        IntervalTrigger(hours=6),
        id="copernicus_s2",
        name="Copernicus Sentinel-2",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )
    scheduler.add_job(
        job_copernicus_sentinel1,
        IntervalTrigger(hours=6, minutes=15),  # stagger to avoid rate-limit
        id="copernicus_s1",
        name="Copernicus Sentinel-1 SAR",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # NewsAPI: Every 30 minutes
    scheduler.add_job(
        job_news_sentiment,
        IntervalTrigger(minutes=30),
        id="news_sentiment",
        name="News Sentiment (NLP)",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # NOAA: Every hour
    scheduler.add_job(
        job_noaa_hurricanes,
        IntervalTrigger(hours=1),
        id="noaa_hurricanes",
        name="NOAA Hurricane Alerts",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # Grid SPP + ERCOT: Every 5 minutes (real-time LMP/load)
    scheduler.add_job(
        job_grid_ingest,
        IntervalTrigger(minutes=5),
        id="grid_ingest",
        name="Grid Power (SPP + ERCOT)",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # Weather (Open-Meteo): Every hour
    scheduler.add_job(
        job_weather_ingest,
        IntervalTrigger(hours=1),
        id="weather_ingest",
        name="Weather (Open-Meteo)",
        max_instances=1,
        next_run_time=datetime.now(timezone.utc),
    )

    # Normalization: Every 15 minutes
    scheduler.add_job(
        job_normalize_grid,
        IntervalTrigger(minutes=15),
        id="normalize_grid",
        name="Grid Normalization (HVAC stripping)",
        max_instances=1,
    )

    return scheduler


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    scheduler = build_scheduler()

    def _shutdown(signum, frame):
        logger.info("Received signal %d — shutting down scheduler gracefully.", signum)
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    logger.info("=== Crude Oil Intel Orchestrator starting (%s) ===",
                datetime.now(timezone.utc).isoformat())
    logger.info("Registered jobs:")
    for job in scheduler.get_jobs():
        logger.info("  %s", job.name)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    main()