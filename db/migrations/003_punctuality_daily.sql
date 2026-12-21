-- Keep daily punctuality numbers permanently, but raw stops only for a while.
--
-- Why: one day of raw train_stops is about 27,000 rows (~7 MB with indexes).
-- Free hosted Postgres tiers are small, so the ingest job deletes raw stops
-- older than a retention window and keeps these small daily aggregates
-- (about 200 rows per day) for the long-term dashboard history.
CREATE TABLE station_punctuality_daily (
    departure_date     date    NOT NULL,
    station            text    NOT NULL,
    train_category     text    NOT NULL,
    arrivals           integer NOT NULL,
    avg_delay_minutes  numeric,
    on_time_pct        numeric,
    updated_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (departure_date, station, train_category)
);
