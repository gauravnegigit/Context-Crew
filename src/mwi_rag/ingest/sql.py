"""Read the original SQLite schema and rows with primary-key provenance."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..profile import describe_database
from .models import Evidence, entity_mentions


SOURCE_PATH = "database/mwi_enterprise.db"
TABLE_DESCRIPTIONS = {
    "agencies": "Agency directory, contact information, and commission percentages.",
    "channel_status": "Stored channel state and last update per creator.",
    "creators": "Creator directory, tier, Q3 watch hours, KYC, agency, and ad split.",
    "dmca_strikes": "Copyright strike records, claimant, referenced content, and status.",
    "employees": "Employee directory, roles, departments, and reporting lines.",
    "fraud_overrides": "Creator fraud overrides, responsible analyst, reason, and creation time.",
    "incidents": "Incident register with detection, notification, severity, and owner.",
    "payouts": "Creator payouts with gross, fee, net, approval, status, and payment time.",
    "projects": "Project register with lead, department, status, and target date.",
    "role_permissions": "Employee scope grants with grant and revocation times.",
    "transactions": "Viewer-to-creator transactions with item, amount, status, and creation time.",
}
TIMESTAMP_FIELDS = {
    "agencies": "created_at",
    "channel_status": "updated_at",
    "dmca_strikes": "issued_at",
    "fraud_overrides": "created_at",
    "incidents": "detected_at",
    "payouts": "paid_at",
    "role_permissions": "granted_at",
    "transactions": "created_at",
}


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def sql_items(root: Path):
    uri = (root / SOURCE_PATH).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        description = describe_database(conn)
        for table, schema in description["tables"].items():
            key, = (column["name"] for column in schema["columns"] if column["primary_key_position"])
            create_sql, = conn.execute(
                "SELECT sql FROM sqlite_schema WHERE type='table' AND name=?", (table,)
            ).fetchone()
            logical_keys = (
                [{"column": "manager_id", "target_table": "employees", "target_column": "emp_id"}]
                if table == "employees" else []
            )
            yield table, {
                **schema, "description": TABLE_DESCRIPTIONS[table],
                "create_sql": create_sql, "logical_foreign_keys": logical_keys,
            }
            cursor = conn.execute(f"SELECT * FROM {_identifier(table)} ORDER BY {_identifier(key)}")
            columns = [item[0] for item in cursor.description]
            for raw in cursor:
                row = dict(zip(columns, raw))
                primary = row[key]
                locator = f"{table}:{primary}"
                content = json.dumps(row, ensure_ascii=False, sort_keys=True)
                timestamp_field = TIMESTAMP_FIELDS.get(table)
                yield Evidence(
                    f"sql:{locator}", "sql", SOURCE_PATH, primary, locator, content,
                    f"[SQL: {locator}]", timestamp_utc=row.get(timestamp_field), title=table,
                    metadata={
                        "table": table, "primary_key_column": key, "primary_key": primary,
                        "timestamp_column": timestamp_field,
                    },
                    entities=entity_mentions(content),
                )
