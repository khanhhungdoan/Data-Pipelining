-- Permanent copy of the model's training rows: one row per completed passenger
-- arrival, with only the features and the label. Raw train_stops are pruned after
-- 30 days; this table is not, so the model can later be retrained on a longer
-- period (for example a snowy winter). Roughly 13,000 rows per day.
CREATE TABLE ml_arrivals (
    departure_date  date        NOT NULL,
    train_number    integer     NOT NULL,
    station         text        NOT NULL,
    scheduled_time  timestamptz NOT NULL,
    train_category  text        NOT NULL,
    train_type      text        NOT NULL,
    commuter_line   text        NOT NULL,   -- 'none' for long-distance trains
    hour            smallint    NOT NULL,   -- Finnish local time
    weekday         smallint    NOT NULL,   -- 1 = Monday
    trip_minutes    real        NOT NULL,
    weather_obs_time timestamptz,           -- which hourly observation was used
    temperature_c   real,
    wind_speed_ms   real,
    precip_mm       real,
    late            boolean     NOT NULL,
    PRIMARY KEY (departure_date, train_number, station, scheduled_time)
);
