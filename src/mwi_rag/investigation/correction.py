"""Choose targeted internal follow-ups and run bounded corrective retrieval."""

from dataclasses import dataclass, field
from pathlib import Path

from ..ingest.models import ID_PATTERN
from ..retrieval.hybrid import STOP, TOKEN
from ..retrieval.sql_plan import SQLPlan
from ..retrieval.sql_query import source_schema
from .coverage import assess, required_parts, wording
from .groq_coverage import review_coverage
from .hops import _entity_links, _timeline, binding_values, execute_investigation_plan
from .models import Plan, Task
from .planner import prepare_plan


ENTITY_FILTERS = ("txn_id", "creator_id", "actor_id", "strike_id", "incident_id", "override_id", "gateway_ref")


def _recovered_bindings(task: Task, traces_by_part: dict[str, list[dict]], evidence: dict) -> list[dict]:
    if not task.binding:
        return []
    already_bound = [
        binding for trace in traces_by_part.get(task.id, []) for binding in trace.get("bindings", [])
    ]
    dependency = traces_by_part.get(task.binding.task, [])
    responses = []
    for trace in dependency:
        if trace["status"] != "ok":
            continue
        if trace["tool"] == "sql":
            responses.extend(trace.get("results", []))
        elif trace["tool"] == "logs":
            responses.extend({"events": result["observations"]} for result in trace.get("results", []))
        else:
            responses.append({"hits": [evidence[key] for key in trace.get("evidence_ids", []) if key in evidence]})
    fresh = binding_values(task.binding, responses, dependency[0]["tool"]) if dependency else []
    unique = {entry["value"]: entry for entry in already_bound + fresh}
    return list(unique.values())[:task.binding.limit]


def _text_followup(task: Task, identifier: str, anchors: list[str], state: str,
                   round_number: int, initial_mode: str, groq_hint: str | None) -> Task:
    wording_key, hints = wording(task)
    terms = [
        word for word in TOKEN.findall(ID_PATTERN.sub(" ", (task.query or task.expected).upper()).casefold())
        if word not in STOP and len(word) > 2
    ]
    focus = (hints[min(round_number - 1, len(hints) - 1)] if hints
             else (" ".join(dict.fromkeys(terms[:12])) or task.expected))
    sources = list(task.sources)
    mode = "sparse"
    if round_number == 2 and anchors:
        mode = "exact"
        if not sources:
            sources = ["email", "slack", "attachment"]
    elif round_number == 3:
        if initial_mode in ("hybrid", "dense"):
            mode = "hybrid"
        if len(sources) > 1:
            sources = [source for source in sources if source == "attachment"] or sources[:1]
        if not sources:
            sources = ["document"]
    if wording_key == "strike_policy" and not sources:
        sources = ["document"]
    query = " ".join([*anchors, groq_hint or focus])
    if state == "conflicted":
        query += " original record"
    return Task(
        id=identifier, tool="text", query=query, sources=sources, use_window=task.use_window,
        expected=task.expected, text_mode=mode, limit=min(12, max(8, task.limit)),
    )


def propose(
    plan: Plan, assessment: dict, traces_by_part: dict[str, list[dict]], evidence: dict,
    number: int, search_mode: str,
) -> list[tuple[str, Task, str, list[dict]]]:
    by_id = {task.id: task for task in required_parts(plan)}
    batch = []
    for part in assessment["parts"]:
        if part["status"] in ("supported", "unsupported"):
            continue
        task = by_id[part["task_id"]]
        traces = traces_by_part.get(task.id, [])
        was_blocked = bool(traces) and traces[0]["status"] == "blocked"
        restored = _recovered_bindings(task, traces_by_part, evidence)
        values = [item["value"] for item in restored]
        if task.binding and not values:
            continue
        identifier = f"c{number}_{len(batch) + 1}"
        while identifier in by_id:
            identifier = "retry_" + identifier
        candidate = None
        rationale = ""
        if task.tool == "text":
            anchors = list(dict.fromkeys([
                *values, *ID_PATTERN.findall((task.query or "").upper()),
                *(conflict["entity"] for conflict in assessment["contradictions"]
                  if part["status"] == "conflicted"),
            ]))[:6]
            hint = assessment.get("groq_followups", {}).get(task.id)
            candidate = _text_followup(task, identifier, anchors, part["status"], number, search_mode, hint)
            rationale = ("Apply ChatGroq's wording with fixed source and time constraints." if hint else
                         "Search the requested sources with the relevant IDs and more specific wording.")
        elif task.tool == "logs":
            filters = dict(task.log_filters)
            key = task.log_id or (values[0] if values else None)
            for field in ENTITY_FILTERS:
                if field in filters:
                    key = key or filters.pop(field)
                    break
            # Keep the event type, source and time window. Fall back to an ID in the original line.
            if key and (values or filters != task.log_filters):
                candidate = Task(id=identifier, tool="logs", expected=task.expected,
                                 log_id=key, log_filters=filters, use_window=task.use_window,
                                 limit=task.limit, group_by=task.group_by, sum_amounts=task.sum_amounts)
                rationale = "Look for the exact ID in the original log while preserving event and time filters."
        elif was_blocked and restored and task.sql_plan:
            data = task.sql_plan.model_dump(by_alias=True)
            data["where"].append({"column": task.lookup_column, "op": "in", "value": values})
            candidate = Task(id=identifier, tool="sql", expected=task.expected,
                             sql_plan=SQLPlan.model_validate(data), limit=task.limit)
            rationale = "Resume the structured lookup with IDs recovered from its prerequisite."
        if candidate:
            batch.append((task.id, candidate, rationale, restored))
        if len(batch) == 6:
            break
    return batch


CorrectionAction = tuple[str, Task, str, list[dict]]


@dataclass(frozen=True)
class RetrievalConfig:
    root: Path
    catalog: Path
    index: Path
    snapshot: dict
    search_mode: str = "hybrid"
    request_limit: int = 24
    evidence_limit: int = 100
    max_corrections: int = 3
    crag: str = "groq"

    def __post_init__(self):
        if not 0 <= self.max_corrections <= 3:
            raise ValueError("Use between 0 and 3 corrective retrieval rounds.")
        if self.crag not in ("groq", "rules"):
            raise ValueError("CRAG evaluator must be groq or rules.")


@dataclass
class RetrievalRun:
    plan: Plan
    entities: list[dict]
    planning_mode: str
    config: RetrievalConfig
    seen_requests: set[str] = field(default_factory=set)
    initial_result: dict = field(default_factory=dict)
    evidence: dict[str, dict] = field(default_factory=dict)
    traces: dict[str, list[dict]] = field(default_factory=dict)
    binding_links: list[dict] = field(default_factory=list)
    rounds: list[dict] = field(default_factory=list)
    assessment: dict = field(default_factory=dict)
    initial_state: str = ""
    stop: str = ""
    requests: int = 0
    evidence_truncated: bool = False

    def retrieve(self, actions: list[CorrectionAction]) -> dict:
        config = self.config
        plan = self.plan
        if actions:
            plan = Plan(objective=plan.objective, start=plan.start, end=plan.end,
                        tasks=[task for _, task, _, _ in actions])
        return execute_investigation_plan(
            plan, config.root, config.catalog, config.index, config.snapshot,
            entities=self.entities, planning_mode=self.planning_mode, search_mode=config.search_mode,
            request_limit=config.request_limit - self.requests, evidence_limit=config.evidence_limit,
            seen_requests=self.seen_requests,
        )

    def merge(self, result: dict, actions: list[CorrectionAction]) -> None:
        self.requests += result["tool_requests"]
        self.evidence_truncated |= result["evidence_truncated"]
        added = [row["evidence_id"] for row in result["evidence"] if row["evidence_id"] not in self.evidence]
        self.evidence.update((row["evidence_id"], row) for row in result["evidence"])
        if not actions:
            self.initial_result = result
            self.traces = {trace["task_id"]: [trace] for trace in result["task_results"]}
            self.binding_links.extend(result["binding_links"])
            return
        originals = {task.id: task for task in required_parts(self.plan)}
        step_reports = []
        for (part, task, reason, bindings), trace in zip(actions, result["task_results"], strict=True):
            if bindings:
                trace["bindings"] = bindings
                original = originals[part]
                if trace["status"] not in ("duplicate", "blocked"):
                    self.binding_links.extend({
                        "from_task": original.binding.task, "to_task": task.id,
                        "field": original.binding.field, **entry,
                    } for entry in bindings)
            self.traces.setdefault(part, []).append(trace)
            step_reports.append({"covers": part, "reason": reason, "task": task.model_dump(by_alias=True),
                                 "result": trace})
        self.rounds.append({
            "round": len(self.rounds) + 1, "state_before": self.assessment["state"],
            "tool_requests": result["tool_requests"], "new_evidence_ids": added,
            "actions": step_reports,
        })

    def evaluate(self) -> None:
        self.assessment = assess(self.plan, list(self.evidence.values()), self.traces)
        if self.config.crag == "groq":
            self.assessment = review_coverage(self.plan, self.evidence, self.traces, self.assessment)
        else:
            self.assessment["evaluator"] = "rules"
        if self.rounds:
            self.rounds[-1]["state_after"] = self.assessment["state"]
        else:
            self.initial_state = self.assessment["state"]

    def stop_reason(self) -> str:
        if self.assessment["state"] == "CORRECT":
            return "sufficient_evidence"
        if self.requests >= self.config.request_limit:
            return "request_budget"
        if not self.config.max_corrections:
            return "correction_disabled"
        if len(self.rounds) >= self.config.max_corrections:
            return "duplicate_searches" if not self.rounds[-1]["tool_requests"] else "round_limit"
        return self.stop

    def next_actions(self) -> list[CorrectionAction]:
        if self.stop_reason():
            return []
        actions = propose(self.plan, self.assessment, self.traces, self.evidence,
                          len(self.rounds) + 1, self.config.search_mode)
        if not actions:
            self.stop = "no_safe_followup"
        return actions

    def packet(self) -> dict:
        limit = self.config.evidence_limit
        priority = dict.fromkeys([*self.assessment["relevant_evidence_ids"], *self.evidence])
        evidence = [self.evidence[key] for key in list(priority)[:limit]]
        schema = source_schema(self.config.catalog, self.config.snapshot["fingerprint_sha256"])
        mentions, relations = _entity_links(evidence, schema)
        return {
            **self.initial_result, "evidence": evidence, "timeline": _timeline(evidence),
            "entity_mentions": mentions, "foreign_key_links": relations,
            "binding_links": self.binding_links, "tool_requests": self.requests,
            "evidence_truncated": self.evidence_truncated or len(self.evidence) > limit,
            "unresolved_tasks": self.assessment["unresolved_tasks"],
            "coverage": self.assessment, "initial_state": self.initial_state,
            "correction_rounds": self.rounds, "correction_stop": self.stop_reason(),
        }


def investigate_correctively(
    question: str, root: Path, catalog: Path, index: Path, snapshot: dict, *,
    planner: str = "auto", search_mode: str = "hybrid", request_limit: int = 24,
    evidence_limit: int = 100, max_corrections: int = 3, crag: str = "rules",
) -> dict:
    config = RetrievalConfig(root, catalog, index, snapshot, search_mode, request_limit,
                             evidence_limit, max_corrections, crag)
    run = RetrievalRun(*prepare_plan(question, catalog, planner), config)
    actions = []
    while True:
        run.merge(run.retrieve(actions), actions)
        run.evaluate()
        if not (actions := run.next_actions()):
            return run.packet()
