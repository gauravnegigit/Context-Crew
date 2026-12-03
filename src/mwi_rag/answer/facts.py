"""Build deterministic observations from structured results and scoped evidence."""

import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal

from ..investigation.coverage import KYC
from ..retrieval.hybrid import STOP, TOKEN


UPGRADE_TARGET = re.compile(
    r"\btarget(?: for PRJ-\d+)?\s*(?:is|was|of|=|:)\s*"
    r"(\d[\d,]*)\s+qualified\s+partner\s+upgrades?\b", re.I,
)
SUSPENSION = re.compile(
    r"\b(?:three|3) active(?: copyright)? strikes within a rolling 90-day window"
    r".{0,105}?\b(immediate\s+)?(\d+)[ -]day\s+channel suspension\b", re.I,
)
CITATION_LIKE = re.compile(r"\[(?:DOC|EMAIL|SLACK|SQL|LOG)\s*:", re.I)


@dataclass(frozen=True)
class Observation:
    id: str
    text: str
    evidence_ids: tuple[str, ...]
    parts: tuple[str, ...]
    kind: str = "fact"
    lineage_count: int | None = None


def _money(raw) -> str:
    amount = Decimal(str(raw))
    return f"INR {amount:,.0f}" if amount == amount.to_integral_value() else f"INR {amount:,.2f}"


def _display(value) -> str:
    if value is None:
        return "unrecorded"
    if isinstance(value, str):
        return " ".join(value.split())
    return str(value)


def _traces(packet: dict) -> dict[str, list[dict]]:
    traces = {task["task_id"]: [task] for task in packet["task_results"]}
    for round_ in packet["correction_rounds"]:
        for action in round_["actions"]:
            traces.setdefault(action["covers"], []).append(action["result"])
    return traces


def _quoted_text(record: dict, question: str = "") -> str | None:
    # Preserve source wording and use a bounded excerpt for generic text questions.
    text = " ".join(record["content"].split())
    if not text or CITATION_LIKE.search(text):
        return None
    if len(text) > 300 and question:
        terms = {word for word in TOKEN.findall(question) if word not in STOP}
        text = max(re.split(r"(?<=[.!?])\s+", text),
                   key=lambda sentence: len(terms.intersection(TOKEN.findall(sentence.casefold()))))
    if len(text) <= 300:
        return text
    cut = text.rfind(" ", 0, 300)
    return text[:cut if cut > 0 else 300]


def observations(packet: dict) -> dict[str, Observation]:
    evidence = {record["evidence_id"]: record for record in packet["evidence"]}
    by_citation = {record["citation"]: key for key, record in evidence.items()
                   if record["source_type"] in ("sql", "log")}
    question = packet["question"].casefold()
    traces = _traces(packet)
    built: list[Observation] = []

    def add(body: str, ids, parts, kind: str = "fact", lineage_count: int | None = None):
        support = tuple(dict.fromkeys(ids))
        if support and all(key in evidence for key in support) and not CITATION_LIKE.search(body):
            if not any(existing.text == body and existing.parts == tuple(parts) for existing in built):
                built.append(Observation(f"obs{len(built) + 1}", body, support, tuple(parts), kind, lineage_count))

    for part in packet["coverage"]["parts"]:
        if part["status"] != "supported":
            continue
        identifier = part["task_id"]
        records = [evidence[key] for key in part["evidence_ids"] if key in evidence]
        if part["tool"] == "sql":
            for trace in traces.get(identifier, []):
                for result in trace.get("results", []):
                    for row in result.get("rows", [])[:5]:
                        values = row["values"]
                        citations = row["citations"]
                        ids = [by_citation[citation] for citation in citations if citation in by_citation]
                        if not ids or (not result.get("aggregate") and len(ids) != len(citations)):
                            continue
                        if "total_net_inr" in values and values["total_net_inr"] is not None:
                            contributors = [json.loads(evidence[key]["content"]) for key in ids]
                            amount = Decimal(str(values["total_net_inr"]))
                            if (len(ids) == len(citations)
                                    and all("net_inr" in original for original in contributors)
                                    and sum(Decimal(str(original["net_inr"])) for original in contributors) == amount):
                                add(f"The combined net payout was {_money(values['total_net_inr'])}.",
                                    ids, [identifier])
                            elif len(ids) < len(citations) and result.get("aggregate"):
                                add(f"The SQLite query calculated a combined net payout of {_money(amount)}.",
                                    ids[:3], [identifier], lineage_count=len(citations))
                            continue
                        if values.keys() == {"count"} and result.get("aggregate"):
                            add(f"The SQLite query counted {values['count']:,} matching rows.",
                                ids if len(ids) <= 8 else ids[:3], [identifier], lineage_count=len(citations))
                            continue
                        if "lead_name" in values and re.search(r"\b(led|lead|owner)\b", question):
                            add(f"{values['lead_name']} ({values['lead_emp_id']}) led {values['project_id']}.",
                                ids, [identifier])
                            if "target date" in question or "deadline" in question:
                                add(f"The recorded target date for {values['project_id']} is "
                                    f"{values['target_date']}.", ids, [identifier])
                            continue
                        if {"payout_id", "net_inr", "creator_id"} <= values.keys():
                            key = values["payout_id"]
                            if "funded" in question or "attribution" in identifier:
                                add(f"Payout {key} identifies creator {values['creator_id']}.", ids, [identifier])
                            elif "net" in question:
                                add(f"The net amount of {key} was {_money(values['net_inr'])}.", ids, [identifier])
                                if "gross" in question:
                                    add(f"The gross amount of {key} was {_money(values['gross_inr'])}.",
                                        ids, [identifier])
                            else:
                                add(f"Payout {key} for {values['creator_id']} records a net amount of "
                                    f"{_money(values['net_inr'])} and status {values['status']}.", ids, [identifier])
                            continue
                        if {"strike_id", "claimant", "creator_id"} <= values.keys():
                            claimant, creator = values["claimant"], values["creator_id"]
                            notices = [key for key, record in evidence.items()
                                      if record["source_type"] == "email"
                                      and f"submitted on behalf of {claimant}".casefold() in record["content"].casefold()
                                      and creator in record["content"]
                                      and "takedown notice" in record["content"].casefold()]
                            audit = [key for key, record in evidence.items()
                                     if record["source_type"] == "log" and values["strike_id"] in record["content"]
                                     and creator in record["content"] and "action=DMCA_STRIKE_LOGGED" in record["content"]
                                     and claimant.casefold() in record["content"].casefold()]
                            add(f"The claimant recorded for {values['strike_id']} was {claimant}.",
                                ids + notices[:1] + audit[:1], [identifier])
                            continue
                        if {"creator_id", "handle"} <= values.keys():
                            add(f"Creator {values['creator_id']} is listed as {values['handle']}.", ids, [identifier])
                            continue
                        if {"txn_id", "creator_id"} <= values.keys():
                            add(f"Transaction {values['txn_id']} lists creator ID {values['creator_id']}.",
                                ids, [identifier])
                            continue
                        summary = ", ".join(
                            f"{key.replace('_', ' ')} = {_display(value)}" for key, value in values.items()
                        )
                        selected = ids[:3] if result.get("aggregate") and len(ids) > 8 else ids
                        add(f"The SQLite query returned {summary}.", selected, [identifier],
                            lineage_count=len(citations) if result.get("aggregate") else None)
        elif part["tool"] == "logs":
            groups_added = False
            for trace in traces.get(identifier, []):
                for result in trace.get("results", []):
                    for group in result.get("groups", [])[:5]:
                        lineage = group["contributors"]
                        ids = [by_citation[row["citation"]] for row in lineage if row["citation"] in by_citation]
                        if not ids or len(lineage) != group["event_count"]:
                            continue
                        label = f" in group {group['group_value']}" if group.get("group_value") is not None else ""
                        statement = f"The log query counted {group['event_count']:,} matched events{label}"
                        if group.get("event_amount_paise") is not None:
                            amounts = [row["amount_paise"] for row in lineage if row["amount_paise"] is not None]
                            if sum(amounts) != group["event_amount_paise"]:
                                continue
                            statement += f" totaling {_money(Decimal(sum(amounts)) / 100)}"
                        add(statement + ".", ids if len(ids) <= 8 else ids[:3], [identifier],
                            lineage_count=len(lineage))
                        groups_added = True
            if groups_added:
                continue
            for record in records[:5]:
                if record["source_id"] == "payment_gateway.csv":
                    timestamp, txn, gateway, event, amount, *_ = next(csv.reader([record["content"]]))
                    if "trace" in question and "pgw-" in question:
                        statement = f"Gateway reference {gateway} identifies transaction {txn}."
                    elif event == "PAYMENT_CAPTURED":
                        statement = f"The gateway recorded a capture of {_money(amount)} for {txn} at {timestamp}."
                    else:
                        statement = f"The gateway recorded {event} for {txn} at {timestamp}."
                    add(statement, [record["evidence_id"]], [identifier])
                    if "trace" in question and "pgw-" in question:
                        break
                elif "notice" in question and (strike := re.search(
                    r"action=DMCA_STRIKE_LOGGED target=(CR-\d+) strike_id=(STR-\d+)", record["content"]
                )):
                    add(f"The moderation audit logged {strike[2]} against creator {strike[1]}.",
                        [record["evidence_id"]], [identifier])
                    break
                elif quoted := _quoted_text(record, question):
                    add(f'The log records “{quoted}”.', [record["evidence_id"]], [identifier], "quote")
                    break
        else:
            for record in records:
                text = " ".join(record["content"].split())
                key = record["evidence_id"]
                target = UPGRADE_TARGET.search(text)
                kyc = KYC.search(text)
                if "upgrade" in question and target:
                    add(f"The team targeted {target[1]} qualified Partner upgrades.", [key], [identifier], "reported")
                    break
                if "kyc" in question and kyc:
                    label = "email" if record["source_type"] == "email" else record["source_type"]
                    add(f"The {label} recorded KYC as {kyc[1].upper()} at disbursement.",
                        [key], [identifier], "reported")
                    break
                if record["source_type"] == "document" and (duration := SUSPENSION.search(text)):
                    urgency = "an immediate" if duration[1] else "a"
                    add(f"Three active copyright strikes within a rolling 90-day window trigger "
                        f"{urgency} {duration[2]}-day channel suspension.", [key], [identifier])
                    break
                if "notice" in question and re.search(r"formal DMCA takedown", text, re.I) and (
                    issuer := re.search(r"submitted on behalf of ([^.]+)", text, re.I)
                ):
                    add(f"The takedown notice was submitted on behalf of {issuer[1]}.", [key], [identifier], "reported")
                    break
            else:
                for record in records:
                    if quoted := _quoted_text(record, question):
                        add(f'The retrieved {record["source_type"]} states “{quoted}”.',
                            [record["evidence_id"]], [identifier], "quote")
                        break

    for conflict in packet["coverage"]["contradictions"]:
        scope = conflict["field"].replace("_", " ")
        for value in conflict["values"]:
            ids = [source["evidence_id"] for source in value["sources"] if source["evidence_id"] in evidence]
            add(f"For {conflict['entity']}, this source reports {scope} as {value['value']}.",
                ids, [], "conflicting_report")
    return {item.id: item for item in built}
