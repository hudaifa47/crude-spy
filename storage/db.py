"""
crude_oil_intel/storage/db.py
==============================
TimescaleDB write layer.  All writes are idempotent (ON CONFLICT DO UPDATE)
so re-runs after API failures don't create duplicates.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

from processing.nlp_processor import SentimentResult

logger = logging.getLogger(__name__)


class DatabaseWriter:
    """Thread-safe TimescaleDB writer backed by a connection pool."""

    def __init__(self, dsn: str, min_conn: int = 2, max_conn: int = 10) -> None:
        self._pool = ThreadedConnectionPool(min_conn, max_conn, dsn=dsn)
        logger.info("Database connection pool initialised (min=%d, max=%d)", min_conn, max_conn)

    # ------------------------------------------------------------------
    # Context manager helpers
    # ------------------------------------------------------------------

    def _conn(self):
        return self._pool.getconn()

    def _release(self, conn):
        self._pool.putconn(conn)

    # ------------------------------------------------------------------
    # market_signals
    # ------------------------------------------------------------------

    def upsert_market_signals(self, rows: list[dict], source: str) -> int:
        """
        Insert normalised signal rows.  Conflict key: (ts, source, metric_name).
        Returns number of rows written.
        """
        if not rows:
            return 0

        sql = """
            INSERT INTO market_signals (ts, source, metric_name, metric_value, unit, status)
            VALUES (%(ts)s, %(source)s, %(metric_name)s, %(value)s, %(unit)s, 'LIVE')
            ON CONFLICT (ts, source, metric_name)
                DO UPDATE SET
                    metric_value = EXCLUDED.metric_value,
                    status       = 'LIVE',
                    ingested_at  = NOW()
        """
        records = [
            {**r, "source": source, "ts": r.get("ts_utc")}
            for r in rows
        ]

        conn = self._conn()
        try:
            with conn.cursor() as cur:
                psycopg2.extras.execute_batch(cur, sql, records, page_size=100)
            conn.commit()
            logger.debug("Upserted %d rows into market_signals (source=%s)", len(records), source)
            return len(records)
        except Exception as exc:
            conn.rollback()
            logger.error("upsert_market_signals failed: %s", exc)
            return 0
        finally:
            self._release(conn)

    def mark_stale(self, source: str, metric_name: str) -> None:
        """Mark the latest signal from a source as STALE (called on API error)."""
        sql = """
            UPDATE market_signals
            SET status = 'STALE'
            WHERE source = %s AND metric_name = %s
              AND ts = (
                  SELECT MAX(ts) FROM market_signals
                  WHERE source = %s AND metric_name = %s
              )
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (source, metric_name, source, metric_name))
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error("mark_stale failed: %s", exc)
        finally:
            self._release(conn)

    # ------------------------------------------------------------------
    # satellite_inventory
    # ------------------------------------------------------------------

    def upsert_satellite_products(self, products: list[dict]) -> int:
        """Insert Copernicus product metadata. Conflict key: product_id."""
        if not products:
            return 0

        sql = """
            INSERT INTO satellite_inventory (
                observation_ts, platform, product_id, tile_id,
                centroid_lat, centroid_lon, processing_level,
                cloud_cover_pct, raw_metadata, status, tank_id
            ) VALUES (
                %(acquisition_ts)s, %(platform)s, %(product_id)s, %(tile_id)s,
                %(lat)s, %(lon)s, %(processing_level)s,
                %(cloud_cover_pct)s, %(raw_metadata)s, 'LIVE', 'PENDING'
            )
            ON CONFLICT (product_id, observation_ts) DO UPDATE SET
                observation_ts  = EXCLUDED.observation_ts,
                status          = 'LIVE',
                ingested_at     = NOW()
        """
        records = []
        for p in products:
            attrs = {a.get("Name"): a.get("Value") for a in p.get("attributes", [])
                     if isinstance(a, dict)}
            records.append({
                "acquisition_ts":    p.get("acquisition_ts"),
                "platform":          p.get("platform"),
                "product_id":        p.get("product_id"),
                "tile_id":           p.get("name", "")[-6:-1] if p.get("name") else None,
                "lat":               35.98,   # Cushing centroid
                "lon":               -96.75,
                "processing_level":  "L2A" if "MSIL2A" in (p.get("name") or "") else "GRD",
                "cloud_cover_pct":   attrs.get("cloudCover"),
                "raw_metadata":      json.dumps(p),
            })

        conn = self._conn()
        try:
            with conn.cursor() as cur:
                psycopg2.extras.execute_batch(cur, sql, records, page_size=50)
            conn.commit()
            return len(records)
        except Exception as exc:
            conn.rollback()
            logger.error("upsert_satellite_products failed: %s", exc)
            return 0
        finally:
            self._release(conn)

    # ------------------------------------------------------------------
    # geopolitical_events
    # ------------------------------------------------------------------

    def upsert_geopolitical_event(
        self, article: dict, sentiment: SentimentResult
    ) -> bool:
        """Insert a news article with its NLP scores."""
        sql = """
            INSERT INTO geopolitical_events (
                published_at, source_name, headline, url,
                finbert_score, vader_compound, composite_score,
                fear_index, alert_level, tags
            ) VALUES (
                %(published_at)s, %(source_name)s, %(headline)s, %(url)s,
                %(finbert_score)s, %(vader_compound)s, %(composite_score)s,
                %(fear_index)s, %(alert_level)s, %(tags)s
            )
            ON CONFLICT DO NOTHING
        """
        record = {
            "published_at":    article.get("published_at"),
            "source_name":     article.get("source"),
            "headline":        sentiment.headline[:1000],
            "url":             article.get("url"),
            "finbert_score":   sentiment.finbert_score,
            "vader_compound":  sentiment.vader_compound,
            "composite_score": sentiment.composite_score,
            "fear_index":      sentiment.fear_index,
            "alert_level":     sentiment.alert_level,
            "tags":            sentiment.tags,
        }

        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, record)
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.error("upsert_geopolitical_event failed: %s", exc)
            return False
        finally:
            self._release(conn)

    # ------------------------------------------------------------------
    # ingestion_log
    # ------------------------------------------------------------------

    def write_ingestion_log(
        self,
        job_name: str,
        source: Optional[str],
        http_status: Optional[int],
        records_written: int,
        error_message: Optional[str],
        finished_at: datetime,
    ) -> None:
        sql = """
            INSERT INTO ingestion_log
                (job_name, source, http_status, records_written, error_message, finished_at)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    job_name, source, http_status,
                    records_written, error_message, finished_at
                ))
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error("write_ingestion_log failed: %s", exc)
        finally:
            self._release(conn)

    def close(self) -> None:
        self._pool.closeall()
