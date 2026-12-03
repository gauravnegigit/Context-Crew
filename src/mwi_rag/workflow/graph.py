"""Connect the retrieval stages, correction branches, and answer validation."""

import os
from typing import TypedDict, NotRequired

from langgraph.graph import END, START, StateGraph

from ..answer.citations import Registry
from ..answer.facts import Observation, observations
from ..answer.generate import Draft, draft_answer, local_draft, render_answer, validate_answer
from ..investigation.correction import CorrectionAction, RetrievalConfig, RetrievalRun
from ..investigation.planner import prepare_plan
from ..providers import groq_configured
from ..retrieval.sql_query import source_schema


class State(TypedDict):
    question: str
    stages: list[str]
    run: NotRequired[RetrievalRun]
    actions: NotRequired[list[CorrectionAction]]
    routes: NotRequired[list[dict]]
    batch: NotRequired[dict]
    packet: NotRequired[dict]
    facts: NotRequired[dict[str, Observation]]
    registry: NotRequired[Registry]
    draft: NotRequired[Draft]
    answer_mode: NotRequired[str]
    draft_error: NotRequired[str | None]
    validation: NotRequired[dict]
    repairs: NotRequired[int]
    prior_failures: NotRequired[list[dict]]
    supplemental: NotRequired[list[dict]]
    output: NotRequired[dict]


def _stage(state: State, name: str, **changes) -> dict:
    return {"stages": [*state["stages"], name], **changes}


def build_workflow(config: RetrievalConfig, *, planner: str = "groq",
                   answer_mode: str = "groq", evidence_only: bool = False):
    if answer_mode not in ("auto", "local", "hosted", "groq"):
        raise ValueError("Answer mode must be auto, local, hosted, or groq.")
    if "groq" in (config.crag, planner, None if evidence_only else answer_mode) and not groq_configured():
        raise ValueError("Set GROQ_API_KEY for the ChatGroq workflow.")
    if not evidence_only and answer_mode == "hosted" and not (os.getenv("MWI_ANSWER_MODEL") or groq_configured()):
        raise ValueError("Set GROQ_API_KEY to use hosted drafting.")

    def plan_question(state: State):
        plan, entities, mode = prepare_plan(state["question"], config.catalog, planner)
        return _stage(state, "plan_question", run=RetrievalRun(plan, entities, mode, config),
                      actions=[], routes=[], repairs=0, prior_failures=[], supplemental=[])

    def route_retrieval(state: State):
        tasks = [entry[1] for entry in state["actions"]] if state["actions"] else state["run"].plan.tasks
        routes = [*state["routes"], {
            "round": len(state["run"].rounds) + bool(state["actions"]),
            "tasks": [{"id": task.id, "tool": task.tool, "depends_on": task.depends_on} for task in tasks],
        }]
        return _stage(state, "route_retrieval", routes=routes)

    def run_tools(state: State):
        # The shared executor runs independent routes in parallel and binds dependent IDs.
        result = state["run"].retrieve(state["actions"])
        return _stage(state, "run_tools", batch=result)

    def merge_evidence(state: State):
        state["run"].merge(state["batch"], state["actions"])
        return _stage(state, "merge_evidence", batch={})

    def assess_coverage(state: State):
        state["run"].evaluate()
        return _stage(state, "assess_coverage")

    def plan_correction(state: State):
        actions = state["run"].next_actions()
        return _stage(state, "plan_correction", actions=actions)

    def assemble_evidence(state: State):
        packet = state["run"].packet()
        if evidence_only:
            return _stage(state, "assemble_evidence", packet=packet)
        schema = source_schema(config.catalog, config.snapshot["fingerprint_sha256"])
        return _stage(state, "assemble_evidence", packet=packet, facts=observations(packet),
                      registry=Registry(config.root, packet["evidence"], schema))

    def draft_claims(state: State):
        try:
            draft, mode = draft_answer(state["question"], state["facts"], mode=answer_mode)
        except (ValueError, OSError) as error:
            return _stage(state, "draft_claims", draft=Draft(claims=[]), answer_mode="hosted",
                          draft_error=str(error))
        return _stage(state, "draft_claims", draft=draft, answer_mode=mode, draft_error=None)

    def validate_claims(state: State):
        result = validate_answer(
            state["draft"], state["facts"], state["registry"], state["packet"]["coverage"],
            hosted=state["answer_mode"] in ("hosted", "groq"),
        )
        if state["draft_error"]:
            result["failures"].append({"reason": state["draft_error"]})
        return _stage(state, "validate_claims", validation=result)

    def repair_claims(state: State):
        return _stage(state, "repair_claims", draft=local_draft(state["facts"]), answer_mode="local",
                      draft_error=None, repairs=state["repairs"] + 1,
                      supplemental=[claim for claim in state["validation"]["claims"] if claim["kind"] == "inference"],
                      prior_failures=[*state["prior_failures"], *state["validation"]["failures"]])

    def finish(state: State):
        output = {**state["packet"], "workflow": {
            "engine": "langgraph", "stages": [*state["stages"], "finish"], "routes": state["routes"],
        }}
        if not evidence_only:
            validation = {**state["validation"], "failures": [
                *state["prior_failures"], *state["validation"]["failures"],
            ], "claims": [*state["validation"]["claims"], *state["supplemental"]]}
            output["answer"] = render_answer(validation, state["answer_mode"], state["repairs"])
        return _stage(state, "finish", output=output)

    graph = StateGraph(State)
    for node in (plan_question, route_retrieval, run_tools, merge_evidence, assess_coverage,
                 plan_correction, assemble_evidence, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan_question")
    graph.add_edge("plan_question", "route_retrieval")
    graph.add_edge("route_retrieval", "run_tools")
    graph.add_edge("run_tools", "merge_evidence")
    graph.add_edge("merge_evidence", "assess_coverage")
    graph.add_conditional_edges(
        "assess_coverage", lambda state: "assemble" if state["run"].stop_reason() else "correct",
        {"assemble": "assemble_evidence", "correct": "plan_correction"},
    )
    graph.add_conditional_edges(
        "plan_correction", lambda state: "retry" if state["actions"] else "assemble",
        {"retry": "route_retrieval", "assemble": "assemble_evidence"},
    )
    if evidence_only:
        graph.add_edge("assemble_evidence", "finish")
    else:
        for node in (draft_claims, validate_claims, repair_claims):
            graph.add_node(node.__name__, node)
        graph.add_edge("assemble_evidence", "draft_claims")
        graph.add_edge("draft_claims", "validate_claims")
        graph.add_conditional_edges(
            "validate_claims",
            lambda state: "repair" if state["validation"]["failures"] and not state["repairs"] else "finish",
            {"repair": "repair_claims", "finish": "finish"},
        )
        graph.add_edge("repair_claims", "validate_claims")
    graph.add_edge("finish", END)
    return graph.compile()


def run_workflow(question: str, config: RetrievalConfig, **options) -> dict:
    graph = build_workflow(config, **options)
    return graph.invoke({"question": question, "stages": []}, config={"recursion_limit": 48})["output"]
