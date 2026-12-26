# dlt friction log

Every problem I hit while rebuilding the train loader with [dlt](https://dlthub.com), written down
when it happened. Most entries are my own mistakes; the ones that are not are possible
contributions to dlt (search the existing issues before opening anything).

Versions: dlt 1.34.0, DuckDB 2.0.1, Python 3.13.18, PostgreSQL 16. The first entries were found
while building the first version together with Claude (Claude Code).

| Date | What I was doing | What went wrong | Exact error or docs page | Type |
|---|---|---|---|---|
| 2026-12-26 | First run into DuckDB with `primary_key=["departure_date", "train_number"]` | Warning that two columns were merged | `In schema snake_case_ci_65536 column departureDate got normalized into departure_date which collides with other column. Both columns got merged into one.` Fixed by giving the key in the API's own names (`departureDate`, `trainNumber`). | My mistake / docs question: which naming should hints use? |
| 2026-12-26 | First run | dlt tried to reach `telemetry.scalevector.ai` (blocked by my network sandbox) | dlt sends anonymous usage data by default. Turned off with `RUNTIME__DLTHUB_TELEMETRY=false`. | Question: check where the docs explain this |
| 2026-12-26 | Counting rows with DuckDB | `con.sql(...).fetchone()` failed | `AttributeError: Relations no longer have fetchone()` (DuckDB 2.0). Used `con.execute(...).fetchone()`. | My mistake (DuckDB change, not dlt) |
| 2026-12-26 | Checking the loaded schema | `departure_date` was stored as text, while timestamps were detected | Dates like `2026-12-20` are not detected automatically. Fixed with `columns={"departureDate": {"data_type": "date"}}`. | Docs / my mistake |
| 2026-12-26 | Switching the destination to my local Postgres, which has no password (trust auth) | dlt refused to connect | `ConfigFieldMissingException: Missing 1 field(s) in configuration PostgresClientConfiguration: credentials ... missing field(s): password`. `PostgresCredentials.password` is not `Optional`, while the parent `ConnectionStringCredentials.password` is. Worked after adding a password to the URL. | Possible bug: search issues first, then a minimal reproduction |
| 2026-12-26 | Making later runs reload the last loaded day | `lag=1` reloaded two days, not one | For a date cursor the lag is in days and moves the start back from the last value. The start is already inclusive, so no lag was needed. | My mistake |
