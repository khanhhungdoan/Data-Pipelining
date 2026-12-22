-- FMI weather observations and the link from train stations to weather stations.

-- FMI weather stations, identified by their coordinates as returned by the
-- "simple" WFS format (it has no station id). e.g. '60.30373,25.54916'.
CREATE TABLE weather_stations (
    station_id  text PRIMARY KEY,
    lat         double precision NOT NULL,
    lon         double precision NOT NULL
);

-- Hourly observations. FMI's *_PT1H_* values summarise the hour ENDING at obs_time.
CREATE TABLE weather_observations (
    station_id     text        NOT NULL REFERENCES weather_stations (station_id),
    obs_time       timestamptz NOT NULL,
    temperature_c  double precision,   -- TA_PT1H_AVG
    wind_speed_ms  double precision,   -- WS_PT1H_AVG
    precip_mm      double precision,   -- PRA_PT1H_ACC (precipitation in the hour)
    ingested_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (station_id, obs_time)
);

-- Railway stations from Digitraffic metadata, each mapped to the nearest
-- weather station so train stops can be joined to local weather.
CREATE TABLE train_stations (
    station              text PRIMARY KEY,    -- short code, e.g. 'HKI'
    name                 text NOT NULL,
    lat                  double precision NOT NULL,
    lon                  double precision NOT NULL,
    passenger_traffic    boolean NOT NULL,
    weather_station_id   text REFERENCES weather_stations (station_id),
    weather_distance_km  double precision
);
