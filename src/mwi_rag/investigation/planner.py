"""Choose source tools and declare the values needed by dependent tasks."""

import json
import os
import re
from datetime import date
from pathlib import Path

from ..providers import groq_configured, groq_model, post_json
from ..retrieval.common import utc_bound, utc_text, utc_window
from ..retrieval.log_query import FILTER_FIELDS
from ..retrieval.sql_plan import SQLPlan, compile_plan
from ..retrieval.sql_query import source_schema
from .entities import Directory
from .models import Binding, Plan, Task


LOOKUPS = {
    "agencies": ("agency_id", "name", "commission_pct"),
    "creators": ("creator_id", "handle", "tier", "kyc_status", "agency_id"),
    "employees": ("emp_id", "name", "role", "department", "manager_id"),
    "incidents": ("incident_id", "title", "severity", "detected_at", "notified_at", "owner_id"),
    "projects": ("project_id", "lead_emp_id", "name", "status", "target_date"),
    "transactions": ("txn_id", "creator_id", "amount_inr", "status", "created_at"),
    "payouts": ("payout_id", "creator_id", "net_inr", "gross_inr", "status", "paid_at"),
    "dmca_strikes": ("strike_id", "creator_id", "claimant", "status", "issued_at"),
    "fraud_overrides": ("override_id", "creator_id", "analyst_id", "reason", "created_at"),
    "role_permissions": ("perm_id", "emp_id", "permission_scope", "granted_at", "revoked_at"),
}
DATE = re.compile(
    r"(?<![\w-])\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2}))?(?![\w-])"
)
COMMUNICATION = re.compile(r"\b(email|slack|message|said|discuss\w*|reported|notice|complaint)\b")
GATEWAY = re.compile(r"\b(gateway|captur\w*|webhook|settlement posted|chargeback|refund\w*)\b")
INDEPENDENT_CLAUSE = re.compile(
    r"\s*(?:;|\band\s+(?=(?:what|which|who|how|when|show|find|trace)\b))\s*", re.IGNORECASE,
)


def _lookup(table: str, keys: list[str] | None = None) -> SQLPlan:
    columns = LOOKUPS[table]
    return SQLPlan.model_validate({
        "from": table,
        "select": [{"column": f"{table}.{column}", "alias": column} for column in columns],
        "where": [{"column": f"{table}.{columns[0]}", "op": "in", "value": keys}] if keys else [],
    })


def _date_window(question: str) -> tuple[str | None, str | None]:
    dates = []
    prefixes = []
    for match in DATE.finditer(question):
        try:
            day = date.fromisoformat(match[0]).isoformat() if len(match[0]) == 10 else utc_text(utc_bound(match[0]))
        except ValueError:
            continue
        if day not in dates:
            dates.append(day)
            prefixes.append(question[:match.start()].casefold())
    if len(dates) >= 2:
        first, second = sorted(dates[:2], key=utc_bound)
        return first, second
    if dates:
        day = dates[0]
        prefix = prefixes[0]
        if re.search(r"\bafter\s*$", prefix):
            return utc_text(utc_bound(day, end=True) + (len(day) != 10)), None
        if re.search(r"\b(?:since|from)\s*$", prefix):
            return day, None
        if re.search(r"\b(?:until|through|before|as of)\s*$", prefix):
            if prefix.rstrip().endswith(("before", "until")):
                return None, utc_text(utc_bound(day))
            if len(day) != 10:
                return None, utc_text(utc_bound(day) + 1)
            return None, day
        return day, day if len(day) == 10 else utc_text(utc_bound(day) + 1)
    return None, None


def _log_filters(lower: str) -> dict[str, str]:
    fields = {"source_file": "payment_gateway.csv"}
    for phrase, event in (
        ("capture", "PAYMENT_CAPTURED"), ("webhook", "WEBHOOK_CONFIRMED"),
        ("settlement posted", "SETTLEMENT_POSTED"), ("chargeback", "CHARGEBACK_REVERSAL"),
        ("refund failed", "REFUND_FAILED"),
    ):
        if phrase in lower:
            fields["event_type"] = event
            break
    return fields


def _text_sources(lower: str) -> list:
    chosen = [source for source in ("email", "slack") if re.search(rf"\b{source}\b", lower)]
    return chosen or ["email", "slack", "attachment"]


def _local(question: str, entities: list[dict]) -> tuple[list[Task], bool]:
    lower = question.casefold()
    ids = list(dict.fromkeys(
        candidate["identifier"]
        for entity in entities if entity["status"] != "ambiguous"
        for candidate in entity["candidates"]
    ))
    selected = {prefix: [key for key in ids if key.startswith(prefix + "-")] for prefix in (
        "PRJ", "STR", "PAY", "TXN", "CR", "EMP", "AG", "INC", "OVR", "PERM", "VWR", "PGW",
    )}
    if selected["PAY"] and "transaction" in lower and re.search(r"\b(fund\w*|linked?|attribut\w*)\b", lower):
        return [
            Task(id="payout", tool="sql", sql_plan=_lookup("payouts", selected["PAY"]),
                 expected="Payout ledger row and the creator ID it provides."),
            Task(id="attribution", tool="sql", query=question,
                 expected="Check whether the source schema can support transaction attribution."),
        ], True
    if len(selected["PGW"]) == 1:
        tasks = [Task(
            id="gateway", tool="logs", use_window=True,
            log_filters={**_log_filters(lower), "gateway_ref": selected["PGW"][0]},
            expected="Gateway events and the transaction ID recorded on those lines.",
        )]
        if re.search(r"\b(transaction|creator|ledger|trace|follow)\b", lower):
            tasks.append(Task(
                id="transactions", tool="sql", depends_on=["gateway"],
                binding=Binding(task="gateway", field="txn_id", prefix="TXN-", limit=4),
                lookup_column="transactions.txn_id", sql_plan=_lookup("transactions"),
                expected="Ledger records for the transaction IDs found in gateway events.",
            ))
        if "creator" in lower:
            tasks.append(Task(
                id="creator", tool="sql", depends_on=["transactions"],
                binding=Binding(task="transactions", field="creator_id", prefix="CR-", limit=4),
                lookup_column="creators.creator_id", sql_plan=_lookup("creators"),
                expected="Creator directory rows for the IDs returned by the ledger.",
            ))
        return tasks, True
    if selected["TXN"] and GATEWAY.search(lower):
        key = selected["TXN"][0]
        if len(selected["TXN"]) == 1 and not re.search(r"\b(creator|ledger|trace|follow)\b", lower):
            return [Task(id="gateway", tool="logs", expected="Gateway event and physical line citation.",
                         log_filters={**_log_filters(lower), "txn_id": key}, use_window=True)], True
        tasks = [Task(id="transactions", tool="sql", sql_plan=_lookup("transactions", selected["TXN"]),
                      expected="Transaction IDs and creator references from the ledger.")]
        tasks.append(Task(
            id="gateway", tool="logs", depends_on=["transactions"],
            binding=Binding(task="transactions", field="txn_id", prefix="TXN-", limit=4),
            lookup_column="txn_id", log_filters=_log_filters(lower), use_window=True,
            expected="Gateway events for the transaction IDs returned by the ledger.",
        ))
        if "creator" in lower:
            tasks.append(Task(
                id="creator", tool="sql", depends_on=["transactions"],
                binding=Binding(task="transactions", field="creator_id", prefix="CR-", limit=4),
                lookup_column="creators.creator_id", sql_plan=_lookup("creators"),
                expected="Creator directory rows for the creator IDs on the transactions.",
            ))
        return tasks, True
    if selected["STR"]:
        key = selected["STR"][0]
        tasks = [Task(id="strike", tool="sql", sql_plan=_lookup("dmca_strikes", selected["STR"]),
                      expected="Strike claimant, creator ID, and strike status.")]
        if re.search(r"\bcreator\b", lower):
            tasks.append(Task(
                id="creator", tool="sql", depends_on=["strike"],
                binding=Binding(task="strike", field="creator_id", prefix="CR-", limit=4),
                lookup_column="creators.creator_id", sql_plan=_lookup("creators"),
                expected="Creator handles attached to the strike records.",
            ))
        if COMMUNICATION.search(lower) or "filed" in lower or "log" in lower:
            tasks.append(Task(id="moderation", tool="logs", log_id=key,
                              log_filters={"source_file": "moderation_audit.log"}, use_window=True,
                              expected="Original moderation audit lines for the strike."))
        if COMMUNICATION.search(lower) or "filed" in lower:
            tasks.append(Task(
                id="notice", tool="text", sources=["email", "attachment"], query=question,
                depends_on=["strike"], binding=Binding(task="strike", field="creator_id", prefix="CR-"),
                expected="Notice and attachment evidence linked to the creator and strike.",
            ))
        return tasks, True
    if selected["PRJ"]:
        keys = " ".join(selected["PRJ"])
        discussion = COMMUNICATION.search(lower) or re.search(r"\b(targets?|upgrades?|discussion)\b", lower)
        tasks = []
        if not discussion or re.search(r"\b(led|lead|owner|status|deadline|target date)\b", lower):
            tasks.append(Task(id="project", tool="sql", query=f"Who led {keys}?",
                              expected="Project and employee rows identifying the recorded project lead."))
        if discussion:
            tasks.append(Task(id="communications", tool="text", sources=(["email"] if "email" in lower
                                  else ["slack", "email"]), query=question, use_window=True,
                              expected="Contemporaneous messages that state the project target or discussion."))
        return tasks, True
    if selected["PAY"]:
        numbers = re.search(r"\b(combined|total|sum)\b", lower) and "net" in lower
        tasks = [Task(id="payout", tool="sql", query=question if numbers else None,
                      sql_plan=None if numbers else _lookup("payouts", selected["PAY"]),
                      expected="Matched payout amounts, statuses, and primary-key citations.")]
        if "kyc" in lower or COMMUNICATION.search(lower):
            tasks.append(Task(id="disbursement", tool="text",
                              sources=["email"] if "email" in lower or "kyc" in lower else _text_sources(lower),
                              query=question, use_window=True,
                              expected="Contemporaneous communications about the payout or KYC at disbursement."))
        return tasks, True
    if selected["CR"] and GATEWAY.search(lower):
        plan = _lookup("transactions").model_dump(by_alias=True)
        plan["where"] = [{"column": "transactions.creator_id", "op": "in", "value": selected["CR"]}]
        lower_bound, upper_bound = utc_window(*_date_window(question))
        for op, bound in ((">=", lower_bound), ("<", upper_bound)):
            if bound is not None:
                plan["where"].append({"column": "transactions.created_at", "op": op, "value": utc_text(bound)})
        plan["order_by"] = [{"column": "created_at", "direction": "desc"}]
        return [
            Task(id="transactions", tool="sql", sql_plan=SQLPlan.model_validate(plan), limit=4,
                 expected="Latest matched creator transactions in the requested window, up to four."),
            Task(id="gateway", tool="logs", depends_on=["transactions"],
                 binding=Binding(task="transactions", field="txn_id", prefix="TXN-", limit=4),
                 lookup_column="txn_id", log_filters=_log_filters(lower), use_window=True,
                 expected="Gateway events for the selected ledger transactions."),
        ], True
    if ids and not COMMUNICATION.search(lower):
        for prefix, key in (("TXN", "transactions"), ("CR", "creators"), ("EMP", "employees"),
                            ("AG", "agencies"), ("INC", "incidents"), ("OVR", "fraud_overrides"),
                            ("PERM", "role_permissions")):
            if selected[prefix]:
                tasks = [Task(id="record", tool="sql", sql_plan=_lookup(key, selected[prefix]),
                              expected="Directory or operational records matching the resolved ID.")]
                if re.search(r"\b(log|audit|timeline|history|happened)\w*\b", lower):
                    tasks.append(Task(id="events", tool="logs", log_id=selected[prefix][0], use_window=True,
                                      expected="Recorded events mentioning the matching ID."))
                return tasks, True
    if GATEWAY.search(lower) or re.search(r"\b(logs?|audit trail)\b", lower):
        return [Task(id="events", tool="logs", log_id=ids[0] if ids else None,
                     log_filters=_log_filters(lower) if GATEWAY.search(lower) else {}, use_window=True,
                     expected="Events that match the known identifier, date, and event filters.")], bool(ids)
    if re.search(r"\b(policy|sop|playbook|runbook|guidelines|handbook)\b", lower) and not COMMUNICATION.search(lower):
        return [Task(id="policy", tool="text", query=question, sources=["document"],
                     expected="Applicable policy or procedure page.")], True
    if re.match(r"\s*(?:how many|count) (?:transactions|payouts|creators|employees|projects|incidents)\b", lower):
        return [Task(id="count", tool="sql", query=question,
                     expected="Row count and contributing row keys.")], True
    sources = _text_sources(lower) if COMMUNICATION.search(lower) else []
    return [Task(id="evidence", tool="text", query=question, sources=sources, use_window=True,
                 expected="Text evidence relevant to the investigation question.")], False


def _validate_steps(plan: Plan, schema: dict) -> None:
    previous = {}
    for task in plan.tasks:
        if task.sql_plan:
            sql = task.sql_plan.model_dump(by_alias=True)
            if task.binding:
                sql["where"].append({"column": task.lookup_column, "op": "in", "value": ["example"]})
            compile_plan(SQLPlan.model_validate(sql), schema)
        if task.binding:
            source = previous[task.binding.task]
            field = task.binding.field
            if source.tool == "text" and field != "entities":
                raise ValueError("Text tasks expose explicit entities for bindings.")
            if source.tool == "logs" and field not in FILTER_FIELDS | {"entities", "evidence_id"}:
                raise ValueError(f"Log task does not expose binding field {field!r}.")
            if source.sql_plan and field not in {item.alias for item in source.sql_plan.select}:
                raise ValueError(f"SQL task lacks projection for binding field {field!r}.")
        previous[task.id] = task


def _independent_tasks(question: str, directory: Directory) -> list[Task]:
    clauses = [part.strip(" ,") for part in INDEPENDENT_CLAUSE.split(question)]
    if not 2 <= len(clauses) <= 4 or any(_date_window(part) != (None, None) for part in clauses):
        return []
    combined = []
    for index, clause in enumerate(clauses, 1):
        if not clause:
            return []
        tasks, recognized = _local(clause, directory.resolve(clause))
        if not recognized:
            return []
        prefix = f"q{index}_"
        for task in tasks:
            fields = task.model_dump(by_alias=True)
            fields["id"] = prefix + task.id
            fields["depends_on"] = [prefix + dependency for dependency in task.depends_on]
            if task.binding:
                fields["binding"]["task"] = prefix + task.binding.task
            combined.append(Task.model_validate(fields))
    return combined if len(combined) <= 16 else []


def prepare_plan(question: str, catalog: Path, mode: str = "auto") -> tuple[Plan, list[dict], str]:
    if not question.strip() or len(question) > 12000:
        raise ValueError("Provide a nonempty investigation question of at most 12,000 characters.")
    if mode not in ("local", "groq", "hosted", "auto"):
        raise ValueError("Planner mode must be local, groq, hosted, or auto.")
    directory = Directory(catalog)
    entities = directory.resolve(question)
    start, end = _date_window(question)
    tasks, recognized = _local(question, entities)
    if split_tasks := _independent_tasks(question, directory):
        tasks, recognized = split_tasks, True
    schema = source_schema(catalog)
    model = os.getenv("MWI_PLANNER_MODEL") or (
        groq_model("PLANNER") if mode == "groq" or groq_configured() else None
    )
    if mode in ("hosted", "groq") or (mode == "auto" and not recognized and model):
        if not model:
            raise ValueError("Set GROQ_API_KEY to use hosted planning.")
        summaries = {table: {"columns": [col["name"] for col in spec["columns"]],
                             "foreign_keys": spec["foreign_keys"] + spec.get("logical_foreign_keys", [])}
                     for table, spec in schema.items()}
        instructions = (
            "Return one JSON investigation plan. Orders are independent unless depends_on is set. "
            "Use a single task for a simple lookup. Split distinct source questions for cross-source work. "
            "Use typed SQL plans when a later task needs a projected field. When needed, bind an explicit "
            "ID produced by an earlier task using task, field, prefix and limit. Text tasks expose entities. "
            "Use appropriate source-specific tools. Preserve the supplied objective and UTC dates. "
            "Plan schema: " + json.dumps(Plan.model_json_schema(by_alias=True))
            + " Source schema: " + json.dumps(summaries)
        )
        response = post_json("PLANNER", "/chat/completions", {
            "model": model, "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(
                    {"question": question, "entities": entities, "start": start, "end": end}
                )},
            ],
        })
        try:
            plan = Plan.model_validate_json(response["choices"][0]["message"]["content"])
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("The hosted planner returned an invalid response.") from error
        if start is not None or end is not None:
            plan = Plan(objective=question, start=start, end=end, tasks=plan.tasks)
        else:
            plan = Plan(objective=question, start=plan.start, end=plan.end, tasks=plan.tasks)
        _validate_steps(plan, schema)
        return plan, entities, "groq" if mode == "groq" else "hosted"
    plan = Plan(objective=question, start=start, end=end, tasks=tasks)
    _validate_steps(plan, schema)
    return plan, entities, "local"
