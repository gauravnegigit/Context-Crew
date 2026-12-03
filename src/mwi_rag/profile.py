"""Inspect the verified raw dataset without creating ingestion artifacts."""

import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from pypdf import PdfReader


UTC_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) ")
LOG_TAG = re.compile(r"^\S+ \[([^]]+)\]")
KEY_VALUE = re.compile(r"(?:^|\s)([a-zA-Z_][a-zA-Z_0-9]*)=")
ENTITY_ID = re.compile(r"\b[A-Z]+-(?:2026-)?\d+\b")
WORD_XML = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
JSON_TYPES = {
    str: "string", list: "array", dict: "object", bool: "boolean",
    type(None): "null", int: "number", float: "number",
}


def read_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def timestamp_range(values) -> list[str] | None:
    timestamps = [value for value in values if value is not None]
    return [min(timestamps), max(timestamps)] if timestamps else None


def describe_database(conn: sqlite3.Connection) -> dict:
    tables = {}
    names = conn.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    for (name,) in names:
        identifier = '"' + name.replace('"', '""') + '"'
        tables[name] = {
            "rows": conn.execute(f"SELECT count(*) FROM {identifier}").fetchone()[0],
            "columns": [
                {
                    "name": column,
                    "type": kind,
                    "not_null_declared": bool(not_null),
                    "default": default,
                    "primary_key_position": pk,
                }
                for _, column, kind, not_null, default, pk in conn.execute(
                    "SELECT * FROM pragma_table_info(?)", (name,)
                )
            ],
            "foreign_keys": [
                {"column": source, "target_table": target, "target_column": destination}
                for _, _, target, source, destination, *_ in conn.execute(
                    "SELECT * FROM pragma_foreign_key_list(?) ORDER BY 1, 2", (name,)
                )
            ],
            "unique_indexes": [
                [
                    column
                    for (column,) in conn.execute(
                        "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index,)
                    )
                ]
                for (index,) in conn.execute(
                    """SELECT name FROM pragma_index_list(?)
                       WHERE "unique" = 1 AND origin != 'pk' ORDER BY name""",
                    (name,),
                )
            ],
        }
    return {
        "tables": tables,
        "quick_check": [value for (value,) in conn.execute("PRAGMA quick_check")],
        "foreign_key_violations": len(list(conn.execute("PRAGMA foreign_key_check"))),
        "transaction_time_range_utc": timestamp_range(
            value for (value,) in conn.execute("SELECT created_at FROM transactions")
        ),
        "payouts_without_paid_at": conn.execute(
            "SELECT count(*) FROM payouts WHERE paid_at IS NULL"
        ).fetchone()[0],
    }


def _json_shape(records: list[dict]) -> dict:
    fields = defaultdict(Counter)
    for record in records:
        for key, value in record.items():
            fields[key][JSON_TYPES[type(value)]] += 1
    return {
        "records": len(records),
        "fields": {key: dict(sorted(fields[key].items())) for key in sorted(fields)},
    }


def _communications(root: Path, emails: list[dict], messages: list[dict],
                    users: list[dict], channels: list[dict]) -> dict:
    groups = defaultdict(list)
    channel_sizes = Counter()
    for message in messages:
        channel = message["channel_id"]
        channel_sizes[channel] += 1
        if message["thread_ts"] is not None:
            groups[channel, message["thread_ts"]].append(message)

    attachments = [
        {
            "email_id": email["email_id"],
            "path": f"emails/attachments/{name}",
            "exists": (root / "emails" / "attachments" / name).is_file(),
        }
        for email in emails
        for name in email["attachments"]
    ]
    return {
        "email": {
            **_json_shape(emails),
            "timestamp_range_utc": timestamp_range(row["timestamp_utc"] for row in emails),
            "threads": len({email["thread_id"] for email in emails}),
            "attachments": attachments,
        },
        "slack": {
            "messages": _json_shape(messages),
            "users": _json_shape(users),
            "channels": _json_shape(channels),
            "timestamp_range_utc": timestamp_range(row["timestamp_utc"] for row in messages),
            "non_null_thread_groups": len(groups),
            "null_thread_messages": sum(row["thread_ts"] is None for row in messages),
            "non_null_groups_without_exactly_one_root": sum(
                sum(not row["is_thread_reply"] for row in group) != 1
                for group in groups.values()
            ),
            "thread_replies": sum(row["is_thread_reply"] for row in messages),
            "channel_counts": [
                {
                    "name": row["channel_name"],
                    "private": row["is_private"],
                    "observed": channel_sizes[row["channel_id"]],
                    "declared": row["message_count"],
                }
                for row in channels
            ],
        },
    }


def _documents(root: Path) -> list[dict]:
    documents = []
    for path in sorted((root / "documents").iterdir()):
        kind = path.suffix[1:]
        record = {"file": path.name, "format": kind}
        if kind == "pdf":
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                record["pages"] = len(reader.pages)
                record["pages_with_text"] = sum(
                    bool(page.extract_text().strip()) for page in reader.pages
                )
        elif kind == "docx":
            with ZipFile(path) as archive:
                xml = ElementTree.fromstring(archive.read("word/document.xml"))
            record["tables"] = len(xml.findall(".//w:tbl", WORD_XML))
        else:
            content = path.read_text(encoding="utf-8-sig").splitlines()
            record["lines"] = len(content)
            if kind == "md":
                record["headings"] = sum(line.startswith("#") for line in content)
        documents.append(record)
    return documents


def _logs(root: Path) -> tuple[dict, set[str], set[str]]:
    logs = {}
    gateway_ids: set[str] = set()
    gift_creator_ids: set[str] = set()
    for path in sorted((root / "logs").iterdir()):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            lines = list(stream)
        details = {"physical_lines": len(lines)}
        if path.suffix == ".csv":
            reader = csv.DictReader(lines)
            rows = list(reader)
            timestamps = [row["timestamp_utc"] for row in rows]
            details.update(format="CSV", events=len(rows), fields=reader.fieldnames)
            if path.name == "payment_gateway.csv":
                gateway_ids = {row["txn_id"] for row in rows}
                details["event_types"] = dict(sorted(Counter(
                    row["event_type"] for row in rows
                ).items()))
            else:
                gift_creator_ids = {row["creator_id"] for row in rows}
        elif path.suffix == ".json":
            rows = [json.loads(line) for line in lines if line.strip()]
            timestamps = [row["timestamp_utc"] for row in rows]
            details.update(format="JSON Lines", events=len(rows),
                           fields=sorted({key for row in rows for key in row}))
        else:
            events = [line for line in lines if line.strip()]
            timestamps = [match[1] for line in events if (match := UTC_PREFIX.match(line))]
            tags = Counter(
                match[1] if (match := LOG_TAG.match(line)) else "unbracketed"
                for line in events
            )
            details.update(format="Plaintext", events=len(events),
                           tags=dict(sorted(tags.items())),
                           fields=sorted({key for line in events for key in KEY_VALUE.findall(line)}))
        details["timestamp_range_utc"] = timestamp_range(timestamps)
        details["events_with_timestamp"] = len(timestamps)
        logs[path.name] = details
    return logs, gateway_ids, gift_creator_ids


def _relationships(conn: sqlite3.Connection, emails: list[dict], messages: list[dict],
                   users: list[dict], gateway_ids: set[str], gift_creator_ids: set[str]) -> dict:
    employees = dict(conn.execute("SELECT emp_id, email FROM employees"))
    user_to_employee = {user["user_id"]: user["emp_id"] for user in users}
    transactions = {txn for (txn,) in conn.execute("SELECT txn_id FROM transactions")}
    creators = {creator for (creator,) in conn.execute("SELECT creator_id FROM creators")}
    email_ids = {key for email in emails for key in ENTITY_ID.findall(
        email["subject"] + " " + email["body"]
    )}
    slack_ids = {key for message in messages for key in ENTITY_ID.findall(message["text"])}
    entity_columns = (
        ("projects", "project_id"), ("incidents", "incident_id"), ("payouts", "payout_id"),
        ("dmca_strikes", "strike_id"), ("fraud_overrides", "override_id"),
        ("transactions", "txn_id"),
    )
    common = {}
    for table, key in entity_columns:
        canonical = {value for (value,) in conn.execute(f"SELECT {key} FROM {table}")}
        common[table] = {
            "email": len(canonical & email_ids),
            "slack": len(canonical & slack_ids),
            "both": len(canonical & email_ids & slack_ids),
        }
    return {
        "slack_users_matching_employee_id_and_email": sum(
            employees.get(row["emp_id"]) == row["email"] for row in users
        ),
        "slack_message_author_mismatches": sum(
            user_to_employee.get(row["user_id"]) != row["emp_id"] for row in messages
        ),
        "unique_email_senders_outside_employee_directory": len(
            {row["sender"].casefold() for row in emails}
            - {address.casefold() for address in employees.values()}
        ),
        "employee_manager_ids_without_directory_match": conn.execute(
            """SELECT count(*) FROM employees AS report
               LEFT JOIN employees AS manager ON report.manager_id = manager.emp_id
               WHERE report.manager_id IS NOT NULL AND manager.emp_id IS NULL"""
        ).fetchone()[0],
        "transaction_ids_in_both_database_and_gateway": len(transactions & gateway_ids),
        "transaction_ids_database_only": len(transactions - gateway_ids),
        "transaction_ids_gateway_only": len(gateway_ids - transactions),
        "gifting_creator_ids_in_database": len(gift_creator_ids & creators),
        "gifting_creator_ids_missing_from_database": len(gift_creator_ids - creators),
        "canonical_ids_in_communications": common,
    }


def build_profile(root: Path, snapshot: dict) -> dict:
    emails = read_json(root / "emails" / "emails.json")
    messages = read_json(root / "slack" / "messages.json")
    users = read_json(root / "slack" / "users.json")
    channels = read_json(root / "slack" / "channels.json")
    logs, gateway_ids, gift_creator_ids = _logs(root)
    uri = (root / "database" / "mwi_enterprise.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        database = describe_database(conn)
        relationships = _relationships(
            conn, emails, messages, users, gateway_ids, gift_creator_ids
        )
    return {
        "snapshot": snapshot,
        "database": database,
        "communications": _communications(root, emails, messages, users, channels),
        "documents": _documents(root),
        "logs": logs,
        "relationships": relationships,
    }
