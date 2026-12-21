-- Digitraffic rail: one row per passenger train stop (arrival or departure).
CREATE TABLE train_stops (
    departure_date  date        NOT NULL,   -- the train's departure date (Finnish time)
    train_number    integer     NOT NULL,
    train_type      text        NOT NULL,   -- e.g. 'IC', 'S', 'HL'
    train_category  text        NOT NULL,   -- 'Long-distance' or 'Commuter'
    commuter_line   text,                   -- e.g. 'A', 'I', 'P'; NULL for long-distance
    station         text        NOT NULL,   -- station short code, e.g. 'HKI'
    stop_type       text        NOT NULL CHECK (stop_type IN ('ARRIVAL', 'DEPARTURE')),
    scheduled_time  timestamptz NOT NULL,
    actual_time     timestamptz,            -- NULL until the train has passed, or if cancelled
    delay_minutes   integer,                -- actual minus scheduled; NULL when unknown
    cancelled       boolean     NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    -- scheduled_time is part of the key because a train can stop at the same
    -- station more than once (e.g. ring lines start and end at Helsinki).
    PRIMARY KEY (departure_date, train_number, station, stop_type, scheduled_time)
);

CREATE INDEX train_stops_station_time ON train_stops (station, scheduled_time);

-- Daily punctuality per station, ready for the dashboard.
-- "On time" here means arrived less than 3 minutes late. This is a simple
-- threshold chosen for this project; official Finnish punctuality statistics
-- use their own rules. Uses arrivals only and ignores cancelled stops.
CREATE VIEW daily_station_punctuality AS
SELECT
    departure_date,
    station,
    train_category,
    count(*)                                              AS arrivals,
    round(avg(delay_minutes), 2)                          AS avg_delay_minutes,
    round(100.0 * avg((delay_minutes < 3)::int), 1)       AS on_time_pct
FROM train_stops
WHERE stop_type = 'ARRIVAL'
  AND NOT cancelled
  AND delay_minutes IS NOT NULL
GROUP BY departure_date, station, train_category;
