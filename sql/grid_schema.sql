-- =============================================================================
-- Grid Power Pipeline — TimescaleDB Schema Extension
-- Adds tables for grid load data, weather data, and industrial load proxy.
-- Appended to the existing crude_intel database.
-- All timestamps stored in UTC.
-- =============================================================================

-- Extend the data_source enum to include grid ISOs
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_enum WHERE enumlabel = 'SPP'
                   AND enumtypid = 'data_source'::regtype) THEN
        ALTER TYPE data_source ADD VALUE 'SPP';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_enum WHERE enumlabel = 'ERCOT'
                   AND enumtypid = 'data_source'::regtype) THEN
        ALTER TYPE data_source ADD VALUE 'ERCOT';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_enum WHERE enumlabel = 'OPEN_METEO'
                   AND enumtypid = 'data_source'::regtype) THEN
        ALTER TYPE data_source ADD VALUE 'OPEN_METEO';
    END IF;
END $$;

-- ---------------------------------------------------------------------------
-- TABLE: grid_load_raw
-- Purpose: Raw MW load / LMP data from SPP and ERCOT at 5-min intervals.
--          One row per (timestamp, iso, node).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS grid_load_raw (
    ts              TIMESTAMPTZ     NOT NULL,        -- UTC observation time
    iso             TEXT            NOT NULL,        -- 'SPP' or 'ERCOT'
    node_id         TEXT            NOT NULL,        -- Settlement location / PNode ID
    load_mw         DOUBLE PRECISION,                -- Megawatt load (NULL if unavailable)
    lmp_usd_mwh     DOUBLE PRECISION,                -- Locational Marginal Price $/MWh
    status          signal_status   NOT NULL DEFAULT 'LIVE',
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    PRIMARY KEY (ts, iso, node_id)
);

SELECT create_hypertable(
    'grid_load_raw',
    'ts',
    chunk_time_interval => INTERVAL '1 day',
    if_not_exists       => TRUE
);

CREATE INDEX IF NOT EXISTS idx_glr_iso_node
    ON grid_load_raw (iso, node_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_glr_status
    ON grid_load_raw (status) WHERE status != 'LIVE';

-- Retention: 3 years of raw 5-min data
SELECT add_retention_policy('grid_load_raw', INTERVAL '3 years',
                            if_not_exists => TRUE);

-- Continuous aggregate: hourly rollup per node
CREATE MATERIALIZED VIEW IF NOT EXISTS grid_load_1h
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', ts)   AS bucket_utc,
    iso,
    node_id,
    AVG(load_mw)                AS avg_load_mw,
    MAX(load_mw)                AS max_load_mw,
    MIN(load_mw)                AS min_load_mw,
    AVG(lmp_usd_mwh)            AS avg_lmp,
    COUNT(*)                    AS sample_count,
    MAX(status::TEXT)::signal_status AS worst_status
FROM grid_load_raw
GROUP BY bucket_utc, iso, node_id
WITH NO DATA;

SELECT add_continuous_aggregate_policy(
    'grid_load_1h',
    start_offset      => INTERVAL '3 hours',
    end_offset        => INTERVAL '1 hour',
    schedule_interval  => INTERVAL '1 hour',
    if_not_exists      => TRUE
);

-- ---------------------------------------------------------------------------
-- TABLE: weather_hourly
-- Purpose: Hourly temperature and humidity from Open-Meteo for Cushing and
--          Houston.  Used to strip HVAC load from the grid signal.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS weather_hourly (
    ts              TIMESTAMPTZ     NOT NULL,        -- UTC hour
    location        TEXT            NOT NULL,        -- 'cushing_ok' or 'houston_tx'
    temperature_f   DOUBLE PRECISION NOT NULL,       -- Dry-bulb temp in Fahrenheit
    humidity_pct    DOUBLE PRECISION,                -- Relative humidity %
    wind_speed_mph  DOUBLE PRECISION,
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    PRIMARY KEY (ts, location)
);

SELECT create_hypertable(
    'weather_hourly',
    'ts',
    chunk_time_interval => INTERVAL '7 days',
    if_not_exists       => TRUE
);

CREATE INDEX IF NOT EXISTS idx_wh_location
    ON weather_hourly (location, ts DESC);

-- Retention: 5 years
SELECT add_retention_policy('weather_hourly', INTERVAL '5 years',
                            if_not_exists => TRUE);

-- ---------------------------------------------------------------------------
-- TABLE: industrial_load_proxy
-- Purpose: Weather-normalized industrial load baseline.  HVAC demand has been
--          stripped out, leaving only the industrial/pipeline signal.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS industrial_load_proxy (
    ts              TIMESTAMPTZ     NOT NULL,        -- UTC hour
    iso             TEXT            NOT NULL,        -- 'SPP' or 'ERCOT'
    raw_load_mw     DOUBLE PRECISION NOT NULL,       -- Original load (hourly avg)
    hvac_component_mw DOUBLE PRECISION NOT NULL,     -- Estimated HVAC demand
    industrial_mw   DOUBLE PRECISION NOT NULL,       -- raw - hvac = industrial
    temperature_f   DOUBLE PRECISION,                -- Ambient temp at that hour
    z_score         DOUBLE PRECISION,                -- Normalized against 30-day baseline
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    PRIMARY KEY (ts, iso)
);

SELECT create_hypertable(
    'industrial_load_proxy',
    'ts',
    chunk_time_interval => INTERVAL '7 days',
    if_not_exists       => TRUE
);

CREATE INDEX IF NOT EXISTS idx_ilp_iso
    ON industrial_load_proxy (iso, ts DESC);

-- Retention: 10 years
SELECT add_retention_policy('industrial_load_proxy', INTERVAL '10 years',
                            if_not_exists => TRUE);

-- ---------------------------------------------------------------------------
-- HELPER VIEW: Latest industrial load per ISO
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_latest_industrial_load AS
SELECT DISTINCT ON (iso)
    iso,
    ts AS ts_utc,
    industrial_mw,
    z_score,
    temperature_f,
    NOW() - ts AS data_age
FROM industrial_load_proxy
ORDER BY iso, ts DESC;
