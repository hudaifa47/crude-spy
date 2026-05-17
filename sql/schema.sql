-- =============================================================================
-- Crude Oil Intelligence Dashboard — TimescaleDB Schema
-- All timestamps stored in UTC. IST conversion handled at query/app layer.
-- =============================================================================

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- ---------------------------------------------------------------------------
-- ENUM TYPES
-- ---------------------------------------------------------------------------
CREATE TYPE data_source   AS ENUM ('EIA', 'FRED', 'COPERNICUS', 'NEWSAPI', 'NOAA', 'MCX');
CREATE TYPE signal_status AS ENUM ('LIVE', 'STALE', 'ERROR', 'INTERPOLATED');
CREATE TYPE alert_level   AS ENUM ('NONE', 'WATCH', 'WARNING', 'CRITICAL');

-- ---------------------------------------------------------------------------
-- TABLE: market_signals
-- Purpose: Unified time-series store for all numeric market signals
--          (prices, rates, inventory levels, sentiment scores).
-- ---------------------------------------------------------------------------
CREATE TABLE market_signals (
    -- Primary identity
    id              BIGSERIAL,
    ts              TIMESTAMPTZ     NOT NULL,           -- UTC timestamp
    source          data_source     NOT NULL,
    metric_name     TEXT            NOT NULL,           -- e.g. 'crude_inventory_cushing_bbl'
    metric_value    DOUBLE PRECISION NOT NULL,
    unit            TEXT,                               -- 'USD', 'BBL', 'INR', 'SCORE'

    -- Quality / provenance
    status          signal_status   NOT NULL DEFAULT 'LIVE',
    raw_payload     JSONB,                              -- original API response blob
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    lag_seconds     INTEGER,                            -- seconds between event_time and ingest

    -- IST convenience column (generated, never stored twice)
    ts_ist          TIMESTAMPTZ GENERATED ALWAYS AS (ts AT TIME ZONE 'Asia/Kolkata') STORED,
    PRIMARY KEY (id, ts),
    UNIQUE (ts, source, metric_name)
);

-- Convert to hypertable — partition by week (price data is high-frequency)
SELECT create_hypertable(
    'market_signals',
    'ts',
    chunk_time_interval => INTERVAL '7 days',
    if_not_exists       => TRUE
);

-- Indexes
CREATE INDEX idx_ms_source_metric ON market_signals (source, metric_name, ts DESC);
CREATE INDEX idx_ms_metric_ts     ON market_signals (metric_name, ts DESC);
CREATE INDEX idx_ms_status        ON market_signals (status) WHERE status != 'LIVE';
CREATE INDEX idx_ms_payload       ON market_signals USING GIN (raw_payload);

-- Retention policy: keep 5 years of raw data
SELECT add_retention_policy('market_signals', INTERVAL '5 years');

-- Continuous aggregate: 1-hour OHLCV-style rollup
CREATE MATERIALIZED VIEW market_signals_1h
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', ts)   AS bucket_utc,
    source,
    metric_name,
    first(metric_value, ts)     AS open,
    MAX(metric_value)           AS high,
    MIN(metric_value)           AS low,
    last(metric_value, ts)      AS close,
    AVG(metric_value)           AS avg,
    COUNT(*)                    AS sample_count,
    -- Propagate worst status in bucket
    MAX(status::TEXT)::signal_status AS worst_status
FROM market_signals
GROUP BY bucket_utc, source, metric_name
WITH NO DATA;

SELECT add_continuous_aggregate_policy(
    'market_signals_1h',
    start_offset  => INTERVAL '3 hours',
    end_offset    => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour'
);

-- ---------------------------------------------------------------------------
-- TABLE: satellite_inventory
-- Purpose: Cushing oil tank measurements derived from Sentinel-1/2 imagery.
--          Arrives every ~5 days; gaps filled by INTERPOLATED status in
--          market_signals when joining.
-- ---------------------------------------------------------------------------
CREATE TABLE satellite_inventory (
    id              BIGSERIAL,
    observation_ts  TIMESTAMPTZ     NOT NULL,           -- UTC acquisition time
    platform        TEXT            NOT NULL,           -- 'SENTINEL-1A', 'SENTINEL-2B', etc.
    product_id      TEXT            NOT NULL,           -- Copernicus product UUID
    tile_id         TEXT,                               -- e.g. '15SWC'

    -- Tank geometry inputs (one row per tank pad detected)
    tank_id         TEXT            NOT NULL,           -- internal label 'TANK_001' …
    centroid_lat    DOUBLE PRECISION NOT NULL,
    centroid_lon    DOUBLE PRECISION NOT NULL,

    -- Shadow-based volume formula: V = π·(d/2)²·(s·tan(θ))
    diameter_m      DOUBLE PRECISION,                   -- tank diameter in metres
    shadow_length_m DOUBLE PRECISION,                   -- 's' in formula
    sun_elevation_deg DOUBLE PRECISION,                 -- 'θ' in formula (degrees)
    estimated_volume_bbl DOUBLE PRECISION,              -- derived, NULL until processed
    volume_confidence REAL CHECK (volume_confidence BETWEEN 0 AND 1),

    -- Cloud / quality flags
    cloud_cover_pct REAL,
    processing_level TEXT,                              -- 'L1C', 'L2A', 'GRD'
    status          signal_status   NOT NULL DEFAULT 'LIVE',

    -- Raw metadata
    raw_metadata    JSONB,
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    PRIMARY KEY (id, observation_ts),
    UNIQUE (product_id, observation_ts)
);

SELECT create_hypertable(
    'satellite_inventory',
    'observation_ts',
    chunk_time_interval => INTERVAL '30 days',
    if_not_exists       => TRUE
);

CREATE INDEX idx_si_product    ON satellite_inventory (product_id);
CREATE INDEX idx_si_tank_ts    ON satellite_inventory (tank_id, observation_ts DESC);
CREATE INDEX idx_si_platform   ON satellite_inventory (platform, observation_ts DESC);

-- ---------------------------------------------------------------------------
-- TABLE: geopolitical_events
-- Purpose: Enriched news events with NLP sentiment scores.
-- ---------------------------------------------------------------------------
CREATE TABLE geopolitical_events (
    id              BIGSERIAL PRIMARY KEY,
    published_at    TIMESTAMPTZ     NOT NULL,
    source_name     TEXT,
    headline        TEXT            NOT NULL,
    url             TEXT,

    -- NLP outputs
    finbert_score   REAL,                               -- [-1 bearish … +1 bullish]
    vader_compound  REAL,                               -- VADER compound score
    composite_score REAL,                               -- weighted blend
    fear_index      REAL,                               -- [0 calm … 1 extreme fear]
    alert_level     alert_level     NOT NULL DEFAULT 'NONE',

    -- Tagging
    tags            TEXT[],                             -- ['OPEC', 'HURRICANE', 'IRAN']
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    UNIQUE (headline)
);

CREATE INDEX idx_geo_published ON geopolitical_events (published_at DESC);
CREATE INDEX idx_geo_fear      ON geopolitical_events (fear_index DESC);
CREATE INDEX idx_geo_tags      ON geopolitical_events USING GIN (tags);

-- ---------------------------------------------------------------------------
-- TABLE: ingestion_log
-- Purpose: Audit trail for every scheduled fetch job.
-- ---------------------------------------------------------------------------
CREATE TABLE ingestion_log (
    id              BIGSERIAL PRIMARY KEY,
    job_name        TEXT            NOT NULL,
    source          data_source,
    started_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ,
    records_written INTEGER,
    http_status     SMALLINT,
    error_message   TEXT,
    duration_ms     INTEGER GENERATED ALWAYS AS (
                        EXTRACT(EPOCH FROM (finished_at - started_at)) * 1000
                    ) STORED
);

CREATE INDEX idx_log_job       ON ingestion_log (job_name, started_at DESC);
CREATE INDEX idx_log_errors    ON ingestion_log (http_status) WHERE http_status >= 400;

-- ---------------------------------------------------------------------------
-- HELPER VIEWS
-- ---------------------------------------------------------------------------

-- Latest value per metric (used by dashboard "live ticker")
CREATE OR REPLACE VIEW v_latest_signals AS
SELECT DISTINCT ON (source, metric_name)
    source, metric_name, metric_value, unit, status,
    ts AS ts_utc,
    ts_ist,
    NOW() - ts AS data_age
FROM market_signals
ORDER BY source, metric_name, ts DESC;

-- Weekly EIA drawdown delta
CREATE OR REPLACE VIEW v_weekly_drawdown AS
SELECT
    time_bucket('1 week', ts) AS week_utc,
    metric_value,
    metric_value - LAG(metric_value) OVER (ORDER BY ts) AS delta_bbl,
    status
FROM market_signals
WHERE source = 'EIA'
  AND metric_name = 'crude_inventory_cushing_bbl'
ORDER BY week_utc DESC;

-- Geopolitical fear rolling 7-day average
CREATE OR REPLACE VIEW v_fear_rolling AS
SELECT
    published_at,
    fear_index,
    AVG(fear_index) OVER (
        ORDER BY published_at
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS fear_7d_avg,
    alert_level
FROM geopolitical_events
ORDER BY published_at DESC;
