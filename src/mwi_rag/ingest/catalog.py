"""Build and publish the derived evidence database as one atomic artifact."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..profile import read_json
from .communications import email_evidence, slack_evidence
from .documents import DocumentTable, document_items
from .logs import log_events
from .models import Evidence
from .sql import sql_items


APPLICATION_ID = int.from_bytes(b"MWIE")
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE evidence (
    evidence_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN (
        'document', 'attachment', 'email', 'slack', 'log', 'sql'
    )),
    source_path TEXT NOT NULL,
    source_id TEXT NOT NULL,
    locator TEXT NOT NULL,
    content TEXT NOT NULL,
    citation TEXT NOT NULL,
    timestamp_utc TEXT,
    title TEXT,
    thread_key TEXT,
    thread_position INTEGER,
    parent_evidence_id TEXT REFERENCES evidence(evidence_id) DEFERRABLE INITIALLY DEFERRED,
    metadata_json TEXT NOT NULL CHECK (json_valid(metadata_json)),
    entities_json TEXT NOT NULL CHECK (json_valid(entities_json)),
    CHECK ((thread_key IS NULL) = (thread_position IS NULL)),
    UNIQUE (thread_key, thread_position)
);
CREATE TABLE document_tables (
    source_path TEXT NOT NULL,
    block_number INTEGER NOT NULL,
    rows_json TEXT NOT NULL CHECK (json_valid(rows_json)),
    PRIMARY KEY (source_path, block_number)
);
CREATE TABLE slack_channels (
    channel_id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL CHECK (json_valid(record_json))
);
CREATE TABLE slack_users (
    user_id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL CHECK (json_valid(record_json))
);
CREATE TABLE sql_schema (
    table_name TEXT PRIMARY KEY,
    schema_json TEXT NOT NULL CHECK (json_valid(schema_json))
);
CREATE TABLE log_events (
    evidence_id TEXT PRIMARY KEY REFERENCES evidence(evidence_id),
    source_file TEXT NOT NULL,
    line_number INTEGER NOT NULL CHECK (line_number > 0),
    line_end INTEGER NOT NULL CHECK (line_end >= line_number),
    parse_mode TEXT NOT NULL CHECK (parse_mode IN ('csv', 'jsonl', 'key_value', 'narrative')),
    timestamp_utc TEXT NOT NULL,
    level TEXT,
    event_type TEXT,
    actor_id TEXT,
    actor_ip TEXT,
    creator_id TEXT,
    viewer_id TEXT,
    viewer_created_at TEXT,
    viewer_ip TEXT,
    txn_id TEXT,
    gateway_ref TEXT,
    resource TEXT,
    node TEXT,
    status TEXT,
    error_code TEXT,
    amount_paise INTEGER,
    item_type TEXT,
    auth_method TEXT,
    target TEXT,
    strike_id TEXT,
    override_id TEXT,
    incident_id TEXT,
    fields_json TEXT NOT NULL CHECK (json_valid(fields_json)),
    UNIQUE (source_file, line_number)
);
CREATE TABLE ingestion_info (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL CHECK (json_valid(value_json))
);
"""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _insert_evidence(conn: sqlite3.Connection, record: Evidence) -> None:
    conn.execute(
        """INSERT INTO evidence (
               evidence_id, source_type, source_path, source_id, locator,
               content, citation, timestamp_utc, title, thread_key, thread_position,
               parent_evidence_id, metadata_json, entities_json
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            record.evidence_id, record.source_type, record.source_path, record.source_id,
            record.locator, record.content, record.citation, record.timestamp_utc, record.title,
            record.thread_key, record.thread_position, record.parent_evidence_id,
            _json(record.metadata), _json(record.entities),
        ),
    )


def _fill(conn: sqlite3.Connection, root: Path) -> None:
    for item in document_items(root):
        if isinstance(item, DocumentTable):
            conn.execute(
                "INSERT INTO document_tables VALUES (?, ?, ?)",
                (item.source_path, item.block_number, _json(item.rows)),
            )
        else:
            _insert_evidence(conn, item)
    for record in email_evidence(root):
        _insert_evidence(conn, record)

    users = read_json(root / "slack/users.json")
    channels = read_json(root / "slack/channels.json")
    messages = read_json(root / "slack/messages.json")
    conn.executemany(
        "INSERT INTO slack_users VALUES (?, ?)",
        ((record["user_id"], _json(record)) for record in users),
    )
    conn.executemany(
        "INSERT INTO slack_channels VALUES (?, ?)",
        ((record["channel_id"], _json(record)) for record in channels),
    )
    for record in slack_evidence(messages, users, channels):
        _insert_evidence(conn, record)

    for record in log_events(root):
        evidence = record.evidence
        _insert_evidence(conn, evidence)
        conn.execute(
            """INSERT INTO log_events (
                   evidence_id, source_file, line_number, line_end, parse_mode, timestamp_utc,
                   level, event_type, actor_id, actor_ip, creator_id, viewer_id, viewer_created_at,
                   viewer_ip, txn_id, gateway_ref, resource, node, status, error_code, amount_paise,
                   item_type, auth_method, target, strike_id, override_id, incident_id, fields_json
               ) VALUES (
                   :evidence_id, :source_file, :line_number, :line_end, :parse_mode, :timestamp_utc,
                   :level, :event_type, :actor_id, :actor_ip, :creator_id, :viewer_id,
                   :viewer_created_at, :viewer_ip, :txn_id, :gateway_ref, :resource, :node,
                   :status, :error_code, :amount_paise, :item_type, :auth_method, :target,
                   :strike_id, :override_id, :incident_id, :fields_json
               )""",
            {
                **record.normalized,
                "evidence_id": evidence.evidence_id, "source_file": evidence.source_id,
                "line_number": record.line_number, "line_end": record.line_end,
                "parse_mode": record.parse_mode, "fields_json": _json(record.fields),
            },
        )

    for item in sql_items(root):
        if isinstance(item, Evidence):
            _insert_evidence(conn, item)
        else:
            table, schema = item
            conn.execute("INSERT INTO sql_schema VALUES (?, ?)", (table, _json(schema)))


def _summary(conn: sqlite3.Connection, snapshot: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "snapshot": snapshot,
        "evidence_counts": dict(conn.execute(
            "SELECT source_type, count(*) FROM evidence GROUP BY source_type ORDER BY source_type"
        )),
        "document_files": conn.execute(
            "SELECT count(DISTINCT source_path) FROM evidence WHERE source_type = 'document'"
        ).fetchone()[0],
        "pdf_pages": conn.execute(
            """SELECT count(*) FROM (
                   SELECT DISTINCT source_path, locator FROM evidence
                   WHERE source_type = 'document' AND source_path LIKE '%.pdf'
               )"""
        ).fetchone()[0],
        "docx_tables": conn.execute("SELECT count(*) FROM document_tables").fetchone()[0],
        "attachment_files": conn.execute(
            "SELECT count(DISTINCT source_path) FROM evidence WHERE source_type = 'attachment'"
        ).fetchone()[0],
        "slack_users": conn.execute("SELECT count(*) FROM slack_users").fetchone()[0],
        "slack_channels": conn.execute("SELECT count(*) FROM slack_channels").fetchone()[0],
        "sql_tables": conn.execute("SELECT count(*) FROM sql_schema").fetchone()[0],
        "log_files": dict(conn.execute(
            "SELECT source_file, count(*) FROM log_events GROUP BY source_file ORDER BY source_file"
        )),
        "log_parse_modes": dict(conn.execute(
            "SELECT parse_mode, count(*) FROM log_events GROUP BY parse_mode ORDER BY parse_mode"
        )),
    }


def _check_destination(output: Path) -> None:
    if not output.exists():
        return
    try:
        uri = output.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            application_id = conn.execute("PRAGMA application_id").fetchone()[0]
            version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.Error as error:
        raise ValueError(f"Output is an existing file outside the evidence format: {output}") from error
    if application_id != APPLICATION_ID or version != SCHEMA_VERSION:
        raise ValueError(f"Output is an existing file outside the evidence format: {output}")


def build_catalog(root: Path, snapshot: dict, output: Path) -> dict:
    root = root.resolve()
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Choose a catalog path outside the raw dataset directory.")
    _check_destination(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mwi-ingest-", dir=output.parent) as directory:
        pending = Path(directory) / output.name
        with closing(sqlite3.connect(pending)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.executescript(SCHEMA)
            with conn:
                _fill(conn, root)
                summary = _summary(conn, snapshot)
                conn.execute("INSERT INTO ingestion_info VALUES (?, ?)", ("summary", _json(summary)))
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("Derived database integrity check failed.")
        _check_destination(output)
        os.replace(pending, output)
    return summary
