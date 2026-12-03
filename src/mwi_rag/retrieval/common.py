"""Read-only SQLite helpers and consistent UTC filtering."""

import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ..ingest.catalog import APPLICATION_ID, SCHEMA_VERSION


def open_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise ValueError(f"SQLite file not found: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def open_catalog(path: Path) -> sqlite3.Connection:
    conn = open_readonly(path)
    if (
        conn.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
        or conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION
    ):
        conn.close()
        raise ValueError(f"Expected a Phase 2 evidence catalog: {path}")
    return conn


def utc_bound(value: str | None, *, end: bool = False) -> int | None:
    if value is None:
        return None
    try:
        if len(value) == 10:
            day = date.fromisoformat(value)
            moment = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
            if end:
                moment += timedelta(days=1)
            return int(moment.timestamp())
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if moment.tzinfo is None or moment.microsecond:
            raise ValueError
        return int(moment.timestamp())
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Use a date or ISO-8601 timestamp with timezone: {value}") from error


def utc_window(start: str | None, end: str | None) -> tuple[int | None, int | None]:
    lower, upper = utc_bound(start), utc_bound(end, end=True)
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("The start of the UTC window must precede the end.")
    return lower, upper


def utc_text(stamp: int) -> str:
    return datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
