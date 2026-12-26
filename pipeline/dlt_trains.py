"""Experiment: the Digitraffic train loader rebuilt with dlt (https://dlthub.com).

Same API and same rows as pipeline/sources/digitraffic_trains.py, so the two can
be compared. dlt handles the table creation, the upsert (merge), the "only new
days" state and the nested stop rows. It does not replace the main loader.

Usage:
    python -m pipeline.dlt_trains --start 2026-12-20              # DuckDB file dlt_trains.duckdb
    python -m pipeline.dlt_trains --start 2026-12-20 --postgres   # DATABASE_URL, schema dlt_trains
Run it again later and it only loads days from the last loaded day onward.
"""

import argparse
import os
from datetime import date, timedelta

import dlt

from pipeline.sources.digitraffic_trains import PASSENGER_CATEGORIES, fetch_trains, finnish_today


def passenger_trains(trains: list[dict]):
    """Same scope as the main loader: passenger trains, commercial stops only."""
    for train in trains:
        if train.get("trainCategory") not in PASSENGER_CATEGORIES:
            continue
        train["timeTableRows"] = [s for s in train.get("timeTableRows", []) if s.get("commercialStop")]
        yield train


def trains_resource(start: date, fetch=fetch_trains, today: date | None = None):
    @dlt.resource(
        name="trains",
        write_disposition="merge",
        # Field names as the API sends them; dlt turns them into snake_case columns.
        primary_key=["departureDate", "trainNumber"],
        # dlt guesses types from the data; "2026-12-20" would stay text without this hint.
        columns={"departureDate": {"data_type": "date"}},
        # timeTableRows becomes the child table trains__time_table_rows. On merge, the
        # stops of a train that is loaded again replace its old stops.
    )
    def trains(
        departure_date=dlt.sources.incremental(
            "departureDate",
            initial_value=start.isoformat(),  # first run only; later runs continue from state
            # No lag needed: the start is inclusive, so the last loaded day is loaded again
            # (its late trains finish after midnight), like the main loader's "yesterday".
        ),
    ):
        day = date.fromisoformat(departure_date.start_value)
        last = today or finnish_today()
        while day <= last:
            yield from passenger_trains(fetch(day))
            day += timedelta(days=1)

    return trains


def make_pipeline(destination, pipelines_dir: str | None = None, name: str = "dlt_trains"):
    return dlt.pipeline(pipeline_name=name, destination=destination, dataset_name="dlt_trains",
                        pipelines_dir=pipelines_dir)


def run(pipeline, start: date, fetch=fetch_trains, today: date | None = None):
    return pipeline.run(trains_resource(start, fetch, today))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True,
                        help="First departure date for the very first run (later runs continue from state).")
    parser.add_argument("--postgres", action="store_true", help="Load into DATABASE_URL instead of DuckDB.")
    args = parser.parse_args()
    destination = (dlt.destinations.postgres(credentials=os.environ["DATABASE_URL"]) if args.postgres
                   else dlt.destinations.duckdb("dlt_trains.duckdb"))
    info = run(make_pipeline(destination), args.start)
    print(info)


if __name__ == "__main__":
    main()
