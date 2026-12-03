"""Parameterized filters and exact event calculations on the derived log table."""

import json
from contextlib import closing
from pathlib import Path

from .common import open_catalog, utc_text, utc_window


FILTER_FIELDS = frozenset({
    "source_file", "txn_id", "creator_id", "viewer_id", "gateway_ref", "actor_id",
    "actor_ip", "resource", "node", "event_type", "status", "error_code",
    "strike_id", "override_id", "incident_id", "item_type", "parse_mode",
})
GROUP_FIELDS = frozenset({"source_file", "event_type", "status", "creator_id", "txn_id", "actor_id"})


def query_logs(
    catalog: Path, *,
    filters: dict[str, str] | None = None,
    exact_id: str | None = None,
    start: str | None = None,
    end: str | None = None,
    limit: int = 20,
    group_by: str | None = None,
    sum_amounts: bool = False,
) -> dict:
    if not 1 <= limit <= 500:
        raise ValueError("Log result limit must be between 1 and 500.")
    if group_by is not None and group_by not in GROUP_FIELDS:
        raise ValueError("Group logs by source_file, event_type, status, creator_id, txn_id, or actor_id.")
    parts, parameters = [], []
    filters = filters or {}
    if sum_amounts and not (filters.get("event_type") or group_by == "event_type"):
        raise ValueError("To sum event amounts, select an event type or group by event_type.")
    for key, value in filters.items():
        if key not in FILTER_FIELDS or not isinstance(value, str) or not value:
            raise ValueError(f"Invalid log filter: {key}")
        parts.append(f"l.{key} = ? COLLATE NOCASE")
        parameters.append(value)
    if exact_id:
        parts.append(
            "(l.actor_id = ? COLLATE NOCASE OR EXISTS ("
            "SELECT 1 FROM json_each(e.entities_json) WHERE value = ? COLLATE NOCASE))"
        )
        parameters.extend((exact_id, exact_id))
    lower, upper = utc_window(start, end)
    if lower is not None:
        parts.append("l.timestamp_utc >= ?")
        parameters.append(utc_text(lower))
    if upper is not None:
        parts.append("l.timestamp_utc < ?")
        parameters.append(utc_text(upper))
    relations = " FROM log_events AS l JOIN evidence AS e USING(evidence_id)"
    if parts:
        relations += " WHERE " + " AND ".join(parts)
    with closing(open_catalog(catalog)) as conn:
        total = conn.execute("SELECT count(*)" + relations, parameters).fetchone()[0]
        evidence = [
            dict(row) for row in conn.execute(
                """SELECT l.*, e.citation, e.content AS raw_line, e.source_path, e.entities_json"""
                + relations + " ORDER BY l.timestamp_utc, l.source_file, l.line_number LIMIT ?",
                [*parameters, limit],
            )
        ]
        groups = []
        if group_by or sum_amounts:
            projection = f"l.{group_by} AS group_value, " if group_by else ""
            projection += "count(*) AS event_count"
            if sum_amounts:
                projection += ", sum(l.amount_paise) AS event_amount_paise, count(l.amount_paise) AS monetary_events"
            grouping = f" GROUP BY l.{group_by} ORDER BY event_count DESC, group_value" if group_by else ""
            groups = [dict(row) for row in conn.execute(
                "SELECT " + projection + relations + grouping, parameters,
            )]
            # Store all contributors by group, independent of the event preview limit.
            lineage = {}
            group_key = f"l.{group_by}" if group_by else "NULL"
            for group_value, citation, amount in conn.execute(
                f"SELECT {group_key}, e.citation, l.amount_paise" + relations
                + " ORDER BY l.source_file, l.line_number", parameters,
            ):
                lineage.setdefault(group_value, []).append({"citation": citation, "amount_paise": amount})
            for group in groups:
                group["contributors"] = lineage.get(group.get("group_value"), [])
        coverage = {
            name: {"start": first, "end": last}
            for name, first, last in conn.execute(
                "SELECT source_file, min(timestamp_utc), max(timestamp_utc) FROM log_events GROUP BY source_file"
            )
        }
    for row in evidence:
        row["fields"] = json.loads(row.pop("fields_json"))
        row["entities"] = json.loads(row.pop("entities_json"))
    return {
        "matching_events": total, "truncated": total > limit,
        "events": evidence, "group_by": group_by, "groups": groups,
        "source_coverage_utc": coverage,
    }
