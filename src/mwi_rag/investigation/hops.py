"""Run a bounded plan and preserve evidence behind values passed between tasks."""

import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock

from ..ingest.models import ID_PATTERN
from ..ingest.sql import SOURCE_PATH
from ..retrieval.common import open_catalog
from ..retrieval.hybrid import SearchFilters, search_text
from ..retrieval.log_query import query_logs
from ..retrieval.sql_query import query_database, source_schema
from .models import Binding, Plan, Task
from .planner import prepare_plan


def binding_values(binding: Binding, responses: list[dict], tool: str) -> list[dict]:
    collected: dict[str, set[str]] = {}
    for response in responses:
        if tool == "sql":
            candidates = [(row["values"].get(binding.field), row["citations"])
                          for row in response.get("rows", [])]
        else:
            records = response.get("events", []) if tool == "logs" else response.get("hits", [])
            candidates = [(record.get(binding.field), [record["citation"]]) for record in records]
        for raw, citations in candidates:
            for item in raw if isinstance(raw, list) else [raw]:
                if not isinstance(item, str):
                    continue
                value = item.upper()
                if value.startswith(binding.prefix) and ID_PATTERN.fullmatch(value):
                    collected.setdefault(value, set()).update(citations)
    return [{"value": value, "citations": sorted(citations)}
            for value, citations in list(collected.items())[:binding.limit]]


def _invoke(
    task: Task, plan: Plan, values: list[str], *,
    database: Path, catalog: Path, index: Path, fingerprint: str, mode: str,
    text_lock: Lock,
) -> list[dict]:
    start, end = (plan.start, plan.end) if task.use_window else (None, None)
    if task.tool == "sql":
        sql_plan = task.sql_plan.model_dump(by_alias=True) if task.sql_plan else None
        if values:
            sql_plan["where"].append({"column": task.lookup_column, "op": "in", "value": values})
        return [query_database(
            database, catalog, question=task.query, plan=sql_plan,
            row_limit=task.limit, fingerprint=fingerprint,
        )]
    if task.tool == "logs":
        results = []
        for value in values or [None]:
            filters = dict(task.log_filters)
            identifier = task.log_id
            if value and task.lookup_column:
                filters[task.lookup_column] = value
            elif value:
                identifier = value
            results.append(query_logs(
                catalog, filters=filters, exact_id=identifier, start=start, end=end, limit=task.limit,
                group_by=task.group_by, sum_amounts=task.sum_amounts,
            ))
        return results
    with text_lock:
        return [
            search_text(
                " ".join(part for part in (task.query, value) if part), catalog, index,
                mode=task.text_mode or mode, filters=SearchFilters(tuple(task.sources), start, end),
                top=task.limit, context_limit=3,
            )
            for value in values or [None]
        ]


def _signature(task: Task, values: list[str], plan: Plan, mode: str) -> str:
    body = task.model_dump(
        by_alias=True, exclude={"id", "expected", "depends_on", "binding", "use_window", "text_mode"},
    )
    if task.query:
        body["query"] = " ".join(task.query.split())
    if task.tool == "text":
        body["sources"] = sorted(set(task.sources))
        body["text_mode"] = task.text_mode or mode
    return json.dumps([body, values, plan.start if task.use_window else None,
                       plan.end if task.use_window else None], sort_keys=True)


def _status(tool: str, responses: list[dict]) -> str:
    if tool == "sql":
        return responses[0]["status"]
    key = "hits" if tool == "text" else "matching_events"
    return "ok" if any(response.get(key) for response in responses) else "empty"


def _sources(tool: str, responses: list[dict]) -> list[str]:
    identifiers = []
    for response in responses:
        if tool == "sql":
            identifiers.extend(
                "sql:" + citation.removeprefix("[SQL: ").removesuffix("]")
                for row in response.get("rows", []) for citation in row["citations"]
            )
        elif tool == "logs":
            identifiers.extend(event["evidence_id"] for event in response["events"])
        else:
            identifiers.extend(hit["evidence_id"] for hit in response["hits"])
            identifiers.extend(item["evidence_id"]
                               for hit in response["hits"] for item in hit["context"])
    return list(dict.fromkeys(identifiers))


def _result_preview(tool: str, responses: list[dict]) -> list[dict]:
    if tool == "sql":
        return responses
    if tool == "logs":
        return [
            {
                "matching_events": result["matching_events"], "truncated": result["truncated"],
                "groups": result["groups"], "group_by": result["group_by"],
                "source_coverage_utc": result["source_coverage_utc"],
                "observations": [
                    {key: value for key, value in event.items()
                     if key not in {"raw_line", "fields", "source_path"}}
                    for event in result["events"]
                ],
            }
            for result in responses
        ]
    return [{"query": result["query"], "mode": result["mode"],
             "hits": [{"evidence_id": hit["evidence_id"], "ranks": hit["ranks"],
                       "context": [item["evidence_id"] for item in hit["context"]]}
                      for hit in result["hits"]]}
            for result in responses]


def _load_evidence(catalog: Path, identifiers: list[str]) -> list[dict]:
    if not identifiers:
        return []
    marks = ",".join("?" for _ in identifiers)
    with closing(open_catalog(catalog)) as conn:
        by_id = {row["evidence_id"]: dict(row) for row in conn.execute(
            f"""SELECT evidence_id,source_type,source_id,source_path,locator,content,citation,
                       timestamp_utc,title,thread_key,thread_position,parent_evidence_id,
                       metadata_json,entities_json FROM evidence WHERE evidence_id IN ({marks})""",
            identifiers,
        )}
    evidence = []
    for identifier in identifiers:
        if identifier in by_id:
            row = by_id[identifier]
            for field in ("metadata", "entities"):
                row[field] = json.loads(row.pop(f"{field}_json"))
            evidence.append(row)
    return evidence


def _entity_links(evidence: list[dict], schema: dict) -> tuple[list[dict], list[dict]]:
    references = defaultdict(list)
    relationships = []
    for item in evidence:
        source = {"evidence_id": item["evidence_id"], "citation": item["citation"]}
        for value in item["entities"]:
            references[value].append(source)
        if item["source_type"] == "sql":
            table = item["metadata"]["table"]
            record = json.loads(item["content"])
            spec = schema[table]
            for key in spec["foreign_keys"] + spec.get("logical_foreign_keys", []):
                if target := record.get(key["column"]):
                    relationships.append({
                        "source_table": table, "source_id": item["source_id"], "field": key["column"],
                        "target_table": key["target_table"], "target_id": target, **source,
                    })
    return ([{"entity": value, "mentions": refs} for value, refs in sorted(references.items())],
            relationships)


def _timeline(evidence: list[dict]) -> list[dict]:
    roles = {"email": "sent_at", "slack": "posted_at", "log": "event_time",
             "attachment": "parent_email_sent_at"}
    return sorted(
        ({
            "timestamp_utc": row["timestamp_utc"], "evidence_id": row["evidence_id"],
            "citation": row["citation"], "source_type": row["source_type"],
            "time_role": row["metadata"].get("timestamp_column") or roles.get(row["source_type"]),
        } for row in evidence if row["timestamp_utc"]),
        key=lambda row: (row["timestamp_utc"], row["evidence_id"]),
    )


def investigate(
    question: str, root: Path, catalog: Path, index: Path, snapshot: dict, *,
    planner: str = "auto", search_mode: str = "hybrid",
    request_limit: int = 24, evidence_limit: int = 100,
) -> dict:
    plan, entities, planning_mode = prepare_plan(question, catalog, planner)
    return execute_investigation_plan(
        plan, root, catalog, index, snapshot, entities=entities, planning_mode=planning_mode,
        search_mode=search_mode, request_limit=request_limit, evidence_limit=evidence_limit,
    )


def execute_investigation_plan(
    plan: Plan, root: Path, catalog: Path, index: Path, snapshot: dict, *,
    entities: list[dict], planning_mode: str, search_mode: str = "hybrid",
    request_limit: int = 24, evidence_limit: int = 100, seen_requests: set[str] | None = None,
) -> dict:
    if not 1 <= request_limit <= 64 or not 1 <= evidence_limit <= 500:
        raise ValueError("Use 1–64 tool requests and 1–500 evidence records.")
    if search_mode not in ("hybrid", "dense", "sparse", "exact"):
        raise ValueError("Search mode must be hybrid, dense, sparse, or exact.")
    fingerprint = snapshot["fingerprint_sha256"]
    schema = source_schema(catalog, fingerprint)
    pending = list(plan.tasks)
    task_by_id = {task.id: task for task in plan.tasks}
    traces: dict[str, dict] = {}
    products: dict[str, list[dict]] = {}
    executed = {}
    links = []
    spent = 0
    lock = Lock()
    with ThreadPoolExecutor(max_workers=4) as workers:
        while pending:
            ready = [task for task in pending if all(dep in traces for dep in task.depends_on)]
            pending = [task for task in pending if task not in ready]
            batch = {}
            for task in ready:
                trace = {"task_id": task.id, "tool": task.tool, "expected": task.expected,
                         "depends_on": task.depends_on, "bindings": []}
                traces[task.id] = trace
                if any(traces[dep]["status"] != "ok" for dep in task.depends_on):
                    trace.update(status="blocked", reason="A prerequisite returned no usable result.")
                    continue
                values = []
                if task.binding:
                    dependency = task.binding.task
                    bindings = binding_values(task.binding, products[dependency], task_by_id[dependency].tool)
                    trace["bindings"] = bindings
                    if not bindings:
                        trace.update(status="blocked", reason="The prerequisite returned no matching ID.")
                        continue
                    values = [binding["value"] for binding in bindings]
                signature = _signature(task, values, plan, search_mode)
                if signature in executed:
                    earlier, future = executed[signature]
                    trace["reused_from"] = earlier
                else:
                    if seen_requests is not None and signature in seen_requests:
                        trace.update(status="duplicate", reason="This search already ran in a previous round.")
                        continue
                    cost = len(values) if task.tool != "sql" and values else 1
                    if spent + cost > request_limit:
                        trace.update(status="blocked", reason="The tool request budget was reached.")
                        continue
                    spent += cost
                    if seen_requests is not None:
                        seen_requests.add(signature)
                    future = workers.submit(
                        _invoke, task, plan, values, database=root / SOURCE_PATH, catalog=catalog,
                        index=index, fingerprint=fingerprint, mode=search_mode, text_lock=lock,
                    )
                    executed[signature] = task.id, future
                if task.binding:
                    links.extend({
                        "from_task": task.binding.task, "to_task": task.id,
                        "field": task.binding.field, **binding,
                    } for binding in trace["bindings"])
                batch[task.id] = future
            for task_id, future in batch.items():
                trace = traces[task_id]
                try:
                    responses = future.result()
                except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
                    trace.update(status="error", reason=str(error))
                    continue
                products[task_id] = responses
                tool = task_by_id[task_id].tool
                trace.update(status=_status(tool, responses),
                             evidence_ids=_sources(tool, responses),
                             results=_result_preview(tool, responses))
    ordered = [traces[task.id] for task in plan.tasks]
    ids = list(dict.fromkeys(identifier for trace in ordered for identifier in trace.get("evidence_ids", [])))
    evidence = _load_evidence(catalog, ids[:evidence_limit])
    mentions, relationships = _entity_links(evidence, schema)
    return {
        "question": plan.objective, "planner": planning_mode, "plan": plan.model_dump(by_alias=True),
        "entities": entities, "task_results": ordered, "binding_links": links,
        "entity_mentions": mentions, "foreign_key_links": relationships, "timeline": _timeline(evidence),
        "tool_requests": spent, "evidence": evidence, "evidence_truncated": len(ids) > evidence_limit,
        "unresolved_tasks": [trace["task_id"] for trace in ordered if trace["status"] != "ok"],
    }
