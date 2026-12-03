"""Assess evidence coverage and compare claims with the same factual scope."""

import csv
import json
import re
from collections import defaultdict
from decimal import Decimal

from ..ingest.models import ID_PATTERN
from ..retrieval.hybrid import STOP, TOKEN
from .models import Plan, Task


AMOUNT = r"(\d[\d,]*(?:\.\d{1,2})?)"
NET = re.compile(r"\bnet(?: amount)? disbursed\s*:\s*(?:inr|₹)\s*" + AMOUNT, re.I)
KYC = re.compile(
    r"\bkyc(?: status)? at (?:the time of )?(?:disbursement|payout)\s*"
    r"(?::|=|was\b|is\b)\s*(pending|verified|rejected|unverified)\b", re.I,
)
TARGET = re.compile(r"\b\d[\d,]*\s+(?:qualified\s+)?(?:partner\s+)?upgrades?\b", re.I)
THREE_STRIKE = re.compile(r"\b(?:three|3) active(?: copyright)? strikes\b", re.I)
GENERIC = {"show", "find", "tell", "trace", "provide", "according", "using", "dataset", "evidence"}
SOURCE_CUES = {
    "email": re.compile(r"\b(?:according to|what did|from|in the|check|cite|compare)\b[^?;]{0,70}\bemails?\b", re.I),
    "slack": re.compile(r"\b(?:according to|what did|from|in|check|cite|compare)\b[^?;]{0,55}\bslack\b", re.I),
    "document": re.compile(r"\b(?:under|according to|per|cite|compare)\b[^?;]{0,55}\b(?:sop|policy|runbook)\b", re.I),
}


def wording(task: Task) -> tuple[str, tuple[str, ...]]:
    text = (task.expected + " " + (task.query or "")).casefold()
    if "kyc" in text and ("disbursement" in text or "payout" in text):
        return "kyc_at_disbursement", ("KYC status at disbursement PENDING VERIFIED",
                                       "Finance disbursement settlement KYC exception")
    if ("target" in text or "upgrade" in text) and "partner" in text:
        return "partner_upgrade_target", ("target qualified Partner upgrades", "Partnerships upgrade goal")
    if ("three" in text or re.search(r"\b3\b", text)) and "strike" in text:
        return "strike_policy", ("three active copyright strikes rolling 90-day channel suspension",
                                 "copyright repeat infringer automatic seven day suspension")
    if "claimant" in text or "takedown" in text or ("notice" in text and "strike" in text):
        return "copyright_notice", ("copyright takedown notice claimant rights holder",
                                     "DMCA infringement notification named claimant")
    return "topic", tuple()


def required_parts(plan: Plan) -> list[Task]:
    parts = list(plan.tasks)
    for source, cue in SOURCE_CUES.items():
        if cue.search(plan.objective) and not any(
            task.tool == "text" and task.sources == [source] for task in parts
        ):
            identifier = f"source_{source}"
            if any(task.id == identifier for task in parts):
                identifier = f"required_{source}"
            parts.append(Task(
                id=identifier, tool="text", query=plan.objective, sources=[source],
                expected=f"Evidence from the explicitly requested {source} source.",
            ))
    return parts


def related_traces(plan: Plan, task: Task, traces_by_part: dict[str, list[dict]]) -> list[dict]:
    traces = traces_by_part.get(task.id, [])
    if any(item.id == task.id for item in plan.tasks):
        return traces
    return traces + [
        trace for other in plan.tasks
        if other.tool == "text" and (not other.sources or task.sources[0] in other.sources)
        for trace in traces_by_part.get(other.id, [])
    ]


def _anchors(task: Task, traces: list[dict]) -> set[str]:
    expression = (task.query or "").upper()
    keys = set(ID_PATTERN.findall(expression))
    bound = {value["value"] for trace in traces for value in trace.get("bindings", [])}
    return keys | bound


def _tokens(value: str) -> set[str]:
    # Remove ID components so a lexical match requires actual subject matter.
    text = ID_PATTERN.sub(" ", value.upper()).casefold()
    return {word.rstrip("s") for word in TOKEN.findall(text)
            if len(word) >= 3 and word not in STOP and word not in GENERIC and not word.isnumeric()}


def _strong_text(task: Task, record: dict, anchors: set[str]) -> bool:
    if record["source_type"] not in (task.sources or ["document", "email", "slack", "attachment"]):
        return False
    original = " ".join((record.get("title") or "", record.get("content") or ""))
    observed = set(record.get("entities", ())) | {record["source_id"]}
    if anchors and not anchors.intersection(observed):
        return False
    content = " ".join(original.casefold().split())
    checks, _ = wording(task)
    if checks == "kyc_at_disbursement":
        return bool(KYC.search(content))
    if checks == "partner_upgrade_target":
        return "target" in content and bool(TARGET.search(content))
    if checks == "strike_policy":
        return bool(THREE_STRIKE.search(content)) and "90-day" in content and "suspension" in content
    if checks == "copyright_notice":
        return ("notice" in content or "takedown" in content) and any(
            label in content for label in ("claimant", "rights", "filed by", "apex audio")
        )
    if record["source_id"] in anchors:
        return True
    terms = _tokens(task.query or task.expected)
    return len(terms & _tokens(original)) >= min(3 if not anchors else 2, max(1, len(terms)))


def _sql_expected(task: Task) -> set[str]:
    if task.sql_plan:
        return {
            item
            for condition in task.sql_plan.where
            if condition.column.split(".")[-1] in {
                "payout_id", "txn_id", "strike_id", "emp_id", "project_id", "incident_id",
            } and condition.op in ("=", "in")
            for item in (condition.value if isinstance(condition.value, list) else [condition.value])
            if isinstance(item, str) and ID_PATTERN.fullmatch(item)
        }
    return set(ID_PATTERN.findall((task.query or "").upper()))


def _structured(task: Task, traces: list[dict], evidence: list[dict]) -> tuple[list[dict], str | None]:
    okay = [trace for trace in traces if trace["status"] == "ok"]
    expected_type = "sql" if task.tool == "sql" else "log"
    relevant = [record for record in evidence if record["source_type"] == expected_type]
    if task.tool == "sql" and okay:
        requested = _sql_expected(task)
        cited = {
            citation.removesuffix("]").rsplit(":", 1)[-1]
            for trace in okay for response in trace.get("results", ())
            for row in response.get("rows", ()) for citation in row["citations"]
        }
        if requested - cited:
            return relevant, "Missing structured rows for " + ", ".join(sorted(requested - cited)) + "."
        # A correctly scoped SQL count of zero has no contributing row IDs.
        if not relevant and any(
            response.get("aggregate") and response.get("sql", "").lstrip().upper().startswith("SELECT COUNT(")
            and any(0 in row["values"].values() for row in response.get("rows", ()))
            for trace in okay for response in trace.get("results", ())
        ):
            return [], None
    if task.tool == "logs" and okay:
        bound_ids = {binding["value"] for trace in traces for binding in trace.get("bindings", [])}
        observed_ids = {key for record in relevant for key in record["entities"]}
        if bound_ids - observed_ids:
            return relevant, "No matching event for " + ", ".join(sorted(bound_ids - observed_ids)) + "."
    if not relevant or not okay:
        return relevant, "The planned source did not return matching structured evidence."
    return relevant, None


def _facts(record: dict):
    source = record["source_type"]
    content = record["content"]
    if source == "sql" and record["metadata"].get("table") == "payouts":
        row = json.loads(content)
        yield row["payout_id"], "net_amount_inr", "payout", format(Decimal(str(row["net_inr"])).normalize(), "f")
    elif source in ("email", "slack"):
        identifiers = {identifier for identifier in ID_PATTERN.findall(content) if identifier.startswith("PAY-")}
        if len(identifiers) != 1:
            return
        identifier, = identifiers
        amounts = {Decimal(value.replace(",", "")).normalize() for value in NET.findall(content)}
        if len(amounts) == 1:
            yield identifier, "net_amount_inr", "payout", format(next(iter(amounts)), "f")
        statuses = {value.upper() for value in KYC.findall(content)}
        if len(statuses) == 1:
            yield identifier, "kyc_status", "at_disbursement", next(iter(statuses))
    elif source == "log" and record["source_id"] == "payment_gateway.csv":
        columns = next(csv.reader([content]))
        timestamp, transaction, _, event, amount, *_ = columns
        if event == "PAYMENT_CAPTURED" and amount:
            yield transaction, "captured_amount_inr", timestamp, format(Decimal(amount).normalize(), "f")


def _contradictions(evidence: list[dict], relevant_ids: set[str]) -> list[dict]:
    grouped = defaultdict(lambda: defaultdict(list))
    for record in evidence:
        for entity, field, scope, value in _facts(record):
            grouped[entity, field, scope][value].append({
                "evidence_id": record["evidence_id"], "citation": record["citation"],
            })
    conflicts = []
    for (entity, field, scope), values in sorted(grouped.items()):
        ids = {record["evidence_id"] for rows in values.values() for record in rows}
        if len(values) > 1 and ids.intersection(relevant_ids):
            conflicts.append({
                "entity": entity, "field": field, "scope": scope,
                "values": [{"value": value, "sources": rows} for value, rows in sorted(values.items())],
            })
    return conflicts


def assess(plan: Plan, evidence: list[dict], traces_by_part: dict[str, list[dict]]) -> dict:
    catalog = {record["evidence_id"]: record for record in evidence}
    parts = []
    for task in required_parts(plan):
        traces = related_traces(plan, task, traces_by_part)
        records = [catalog[key] for key in dict.fromkeys(
            item for trace in traces for item in trace.get("evidence_ids", ())
        ) if key in catalog]
        terminal = bool(traces) and traces[0].get("status") == "unsupported"
        reason = None
        if task.tool == "text":
            anchors = _anchors(task, traces)
            accepted = [record for record in records if _strong_text(task, record, anchors)]
            if not accepted:
                reason = "Retrieved text does not establish the requested fact." if records else "No text evidence was retrieved."
        else:
            accepted, reason = _structured(task, traces, records)
        if terminal:
            accepted = []
            reason = next(
                (response["reason"] for response in traces[0].get("results", ()) if response.get("reason")),
                "The requested relationship is unsupported by the source.",
            )
        parts.append({
            "task_id": task.id, "expected": task.expected, "tool": task.tool,
            "status": "unsupported" if terminal else "supported" if reason is None
            else "weak" if records else "missing",
            "reason": reason, "evidence_ids": [record["evidence_id"] for record in accepted],
            "citations": list(dict.fromkeys(record["citation"] for record in accepted)),
        })
    relevant = {key for part in parts for key in part["evidence_ids"]}
    conflicts = _contradictions(evidence, relevant)
    contested = {source["evidence_id"] for conflict in conflicts for value in conflict["values"]
                 for source in value["sources"]}
    for part in parts:
        if contested.intersection(part["evidence_ids"]):
            part["status"] = "conflicted"
            part["reason"] = "Comparable sources report different values for the same fact and scope."
    unresolved = [part["task_id"] for part in parts if part["status"] != "supported"]
    state = ("CORRECT" if not unresolved else "AMBIGUOUS"
             if relevant or any(part["status"] == "supported" for part in parts) else "INCORRECT")
    return {"state": state, "parts": parts, "unresolved_tasks": unresolved,
            "contradictions": conflicts,
            "relevant_evidence_ids": [key for key in catalog if key in relevant | contested]}
