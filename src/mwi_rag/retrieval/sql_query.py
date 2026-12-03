"""Translate supported questions or a hosted plan into guarded relational queries."""

import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ..ingest.models import ID_PATTERN
from ..providers import groq_configured, groq_model, post_json
from .common import open_catalog, open_readonly
from .sql_plan import SQLPlan, compile_plan


FUNCTIONS = frozenset({"count", "sum", "avg", "min", "max", "round", "json_group_array", "like"})


def source_schema(catalog: Path, expected_fingerprint: str | None = None) -> dict:
    with closing(open_catalog(catalog)) as conn:
        if expected_fingerprint:
            row = conn.execute("SELECT value_json FROM ingestion_info WHERE key='summary'").fetchone()
            fingerprint = json.loads(row[0])["snapshot"]["fingerprint_sha256"] if row else None
            if fingerprint != expected_fingerprint:
                raise ValueError("The catalog and original database snapshot do not match.")
        return {table: json.loads(schema) for table, schema in conn.execute(
            "SELECT table_name, schema_json FROM sql_schema ORDER BY table_name"
        )}


def _readonly_authorizer(conn: sqlite3.Connection, schema: dict) -> None:
    columns = {
        table: {column["name"] for column in spec["columns"]}
        for table, spec in schema.items()
    }

    def authorize(action, name, value, database, _trigger):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and database in ("main", None) and name in columns:
            if not value or value in columns[name]:
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (value or "").casefold() in FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorize)


def execute_plan(plan: SQLPlan, schema: dict, database: Path, *, row_limit: int = 50) -> dict:
    if not 1 <= row_limit <= 500:
        raise ValueError("SQL result limit must be between 1 and 500.")
    compiled = compile_plan(plan, schema)
    limit = min(row_limit, plan.limit or row_limit)
    executed = compiled.sql + " LIMIT ?"
    parameters = [*compiled.parameters, limit + 1]
    with closing(open_readonly(database)) as conn:
        conn.execute("PRAGMA trusted_schema = OFF")
        _readonly_authorizer(conn, schema)
        deadline = time.monotonic() + 3
        budget = 5000

        def progress():
            nonlocal budget
            budget -= 1
            return int(not budget or time.monotonic() > deadline)

        conn.set_progress_handler(progress, 1000)
        try:
            rows = conn.execute(executed, parameters).fetchall()
        except sqlite3.Error as error:
            raise ValueError(f"Read-only SQLite query failed: {error}") from error
    result = []
    for row in rows[:limit]:
        values = dict(zip(compiled.columns, tuple(row)[:len(compiled.columns)], strict=True))
        citations = set()
        for table, raw in zip(compiled.tables, tuple(row)[len(compiled.columns):], strict=True):
            keys = json.loads(raw) if compiled.aggregated else [raw]
            citations.update(f"[SQL: {table}:{key}]" for key in keys if key is not None)
        result.append({"values": values, "citations": sorted(citations)})
    return {
        "status": "ok" if result else "empty", "columns": compiled.columns,
        "rows": result, "truncated": len(rows) > limit,
        "aggregate": compiled.aggregated,
        "sql": executed, "parameters": parameters, "result_limit": limit,
    }


def _projection(table: str, names: tuple[str, ...]) -> list[dict]:
    return [{"column": f"{table}.{name}", "alias": name} for name in names]


def _builtin(question: str) -> dict | None:
    normalized = question.casefold()
    identifiers = list(dict.fromkeys(ID_PATTERN.findall(question.upper())))
    prefixes = {key.split("-")[0] for key in identifiers}
    if set(prefixes) == {"PAY"}:
        base = {
            "from": "payouts", "where": [
                {"column": "payouts.payout_id", "op": "in", "value": identifiers},
            ],
        }
        if re.search(r"\b(combined|total|sum)\b", normalized) and "net" in normalized:
            return {**base, "select": [
                {"column": "payouts.net_inr", "aggregate": "sum", "alias": "total_net_inr"},
            ]}
        if re.search(r"\b(net|gross|fee|status|amount|paid|payout)\b", normalized):
            return {**base, "select": _projection(
                "payouts", ("payout_id", "creator_id", "net_inr", "gross_inr",
                            "platform_fee_inr", "status", "approved_by", "paid_at"),
            )}
    if prefixes == {"PRJ"} and re.search(r"\b(led|lead|owner|project|status)\b", normalized):
        return {
            "from": "projects",
            "joins": [{"table": "employees", "on": ["projects.lead_emp_id", "employees.emp_id"]}],
            "where": [{"column": "projects.project_id", "op": "in", "value": identifiers}],
            "select": _projection("projects", ("project_id", "lead_emp_id", "status", "target_date"))
            + [{"column": "employees.name", "alias": "lead_name"}],
        }
    if prefixes == {"STR"} and re.search(r"\b(strike|notice|claimant|creator|filed)\b", normalized):
        return {
            "from": "dmca_strikes",
            "joins": [{"table": "creators", "on": ["dmca_strikes.creator_id", "creators.creator_id"]}],
            "where": [{"column": "dmca_strikes.strike_id", "op": "in", "value": identifiers}],
            "select": _projection("dmca_strikes", ("strike_id", "claimant", "creator_id", "status"))
            + [{"column": "creators.handle", "alias": "creator_handle"}],
        }
    if prefixes == {"TXN"} and re.search(r"\b(transaction|status|amount|creators?|item)\b", normalized):
        return {
            "from": "transactions",
            "where": [{"column": "transactions.txn_id", "op": "in", "value": identifiers}],
            "select": _projection("transactions", ("txn_id", "creator_id", "amount_inr", "status", "item_type")),
        }
    count = re.fullmatch(
        r"(?:how many|count) (transactions|payouts|creators|employees|projects|incidents)"
        r"(?: are (?:in|recorded in) (?:the )?(?:database|dataset)| are there)?[? .]*", normalized.strip(),
    )
    if count:
        return {"from": count[1], "select": [{"column": "*", "aggregate": "count", "alias": "count"}]}
    return None


def _hosted_plan(question: str, schema: dict, model: str, correction: str | None) -> SQLPlan:
    catalog = {
        table: {field: info[field] for field in (
            "description", "columns", "foreign_keys", "logical_foreign_keys",
        )}
        for table, info in schema.items()
    }
    system = (
        "Turn the question into one JSON query plan. Output only JSON. Use qualified alias.column "
        "references and declared or listed logical FK joins. Use only this database schema. "
        "Avoid inventing relationships or facts. If the question cannot be answered from these tables, "
        "return {\"unsupported\":\"reason\"}. Values are bound by the executor. The plan schema is "
        + json.dumps(SQLPlan.model_json_schema(by_alias=True))
        + ". The database catalog is " + json.dumps(catalog)
    )
    payload = {
        "model": model, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ], "response_format": {"type": "json_object"},
    }
    if correction:
        payload["messages"].append({
            "role": "user", "content": "Your previous plan failed validation. Correct this error: " + correction[:400],
        })
    response = post_json("SQL", "/chat/completions", payload)
    try:
        result = json.loads(response["choices"][0]["message"]["content"])
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Hosted SQL planner returned an invalid JSON response.") from error
    if isinstance(result, dict) and isinstance(result.get("unsupported"), str):
        raise UnsupportedQuery(result["unsupported"])
    return SQLPlan.model_validate(result)


class UnsupportedQuery(ValueError):
    """A structured question falls outside the available relations."""


def query_database(
    database: Path,
    catalog: Path,
    *,
    question: str | None = None,
    plan: dict | None = None,
    row_limit: int = 50,
    fingerprint: str | None = None,
) -> dict:
    if (question is None) == (plan is None):
        raise ValueError("Provide exactly one question or JSON query plan.")
    schema = source_schema(catalog, fingerprint)
    if plan is not None:
        return {
            **execute_plan(SQLPlan.model_validate(plan), schema, database, row_limit=row_limit),
            "planner": "explicit",
        }
    if not question.strip() or len(question) > 12000:
        raise ValueError("Provide a nonempty question of at most 12,000 characters.")
    lowered = question.casefold()
    if re.search(r"\bpay-\d+\b", lowered) and "transaction" in lowered and (
        re.search(r"\b(fund|funded|linked?|attributed|correspond)\b", lowered)
    ):
        return {"status": "unsupported", "rows": [], "planner": "builtin",
                "reason": "The source schema has no transaction-to-payout key."}
    if builtin := _builtin(question):
        return {
            **execute_plan(SQLPlan.model_validate(builtin), schema, database, row_limit=row_limit),
            "planner": "builtin",
        }
    model = os.getenv("MWI_SQL_MODEL") or (groq_model("SQL") if groq_configured() else None)
    if not model:
        return {"status": "planner_required", "rows": [],
                "reason": "Set GROQ_API_KEY, or provide a JSON query plan."}
    error = None
    for _ in range(2):
        try:
            generated = _hosted_plan(question, schema, model, error)
            return {**execute_plan(generated, schema, database, row_limit=row_limit), "planner": "hosted"}
        except UnsupportedQuery as unsupported:
            return {"status": "unsupported", "rows": [], "planner": "hosted", "reason": str(unsupported)}
        except ValueError as invalid:
            error = str(invalid)
    raise ValueError(f"Hosted SQL planning failed after a correction: {error}")
