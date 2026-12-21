-- Core schema, shared by every data source (FMI, Digitraffic, ...).

-- What each series is: one row per dataset we track.
CREATE TABLE series (
    source       text NOT NULL,           -- e.g. 'fmi', 'digitraffic'
    series_id    text NOT NULL,           -- the source's own id, e.g. FMI station + parameter
    name         text NOT NULL,
    unit         text,                    -- e.g. 'MW', 'degC'
    description  text,
    PRIMARY KEY (source, series_id)
);

-- The measurements. The primary key makes loads idempotent: the ingest step
-- upserts on (source, series_id, start_time), so re-running never duplicates rows.
CREATE TABLE observations (
    source       text NOT NULL,
    series_id    text NOT NULL,
    start_time   timestamptz NOT NULL,
    end_time     timestamptz,
    value        double precision,        -- NULL when the source reports a missing value
    ingested_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, series_id, start_time),
    FOREIGN KEY (source, series_id) REFERENCES series (source, series_id)
);

-- The dashboard mostly asks "latest N hours of series X"; the PK index already
-- covers (source, series_id, start_time), so no extra index is needed yet.

-- One row per pipeline run, so failures and gaps are visible in the dashboard.
CREATE TABLE ingest_runs (
    id            bigserial PRIMARY KEY,
    source        text NOT NULL,
    started_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    status        text NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'success', 'failed')),
    rows_upserted integer,
    error         text
);
