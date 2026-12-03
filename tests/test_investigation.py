"""Check source routing and evidence-backed hops on the pinned MWI data."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from qdrant_fixture import install_cloud_fixture
from mwi_rag.config import dataset_path
from mwi_rag.index.embeddings import Embedder, EmbeddingSpec
from mwi_rag.index.store import build_index
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.investigation.entities import Directory, Entity
from mwi_rag.investigation.hops import investigate
from mwi_rag.investigation.models import Plan, Task
from mwi_rag.investigation.planner import prepare_plan
from mwi_rag.snapshot import verify_snapshot


class InvestigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        install_cloud_fixture(cls, Path(directory.name))
        scratch = Path(directory.name)
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        data = Path(__file__).resolve().parents[1] / "data"
        cls.catalog = data / "derived/mwi_evidence.sqlite"
        cls.index = data / "index"
        if not cls.catalog.is_file():
            cls.catalog = scratch / "catalog.sqlite"
            build_catalog(cls.root, cls.snapshot, cls.catalog)
        if not (cls.index / "current.json").is_file():
            cls.index = scratch / "index"
            with patch.object(Embedder, "encode", side_effect=lambda records: [[1.0, 0.0] for _ in records]):
                build_index(cls.catalog, cls.index, EmbeddingSpec("local", "fixture"))

    def run_investigation(self, question, **settings):
        return investigate(
            question, self.root, self.catalog, self.index, self.snapshot,
            planner="local", search_mode="sparse", **settings,
        )

    def test_routes_single_lookup_and_independent_subquestions(self):
        questions = [
            ("For TXN-00001, what were the amount and timestamp of the payment capture?", ("logs",)),
            ("Who led PRJ-05, and how many qualified Partner upgrades did the team target?", ("sql", "text")),
            ("What did Slack say about PRJ-05?", ("text",)),
            ("Under the copyright SOP, what happens after three active strikes?", ("text",)),
        ]
        for question, expected in questions:
            with self.subTest(question=question):
                plan, _, mode = prepare_plan(question, self.catalog, "local")
                self.assertEqual(mode, "local")
                self.assertEqual(tuple(task.tool for task in plan.tasks), expected)
                self.assertTrue(all(not task.depends_on for task in plan.tasks))

    def test_utc_time_boundaries(self):
        plan, _, _ = prepare_plan(
            "Which gateway events for TXN-00001 were between 2026-10-01 and 2026-10-02?",
            self.catalog, "local",
        )
        self.assertEqual((plan.start, plan.end), ("2026-10-01", "2026-10-02"))
        outcome = self.run_investigation(
            "Show the gateway capture for TXN-00001 at 2026-10-01T06:38:50+05:30."
        )
        self.assertEqual(outcome["plan"]["start"], "2026-10-01T01:08:50Z")
        self.assertEqual([row["citation"] for row in outcome["evidence"]], ["[LOG: payment_gateway.csv:3]"])

    def test_resolves_aliases_and_preserves_ambiguous_candidates(self):
        directory = Directory(self.catalog)
        resolved = directory.resolve("Find @TurboArena. Ask u-001.")
        identities = {row["candidates"][0]["identifier"] for row in resolved if row["status"] == "resolved"}
        self.assertEqual(identities, {"CR-194", "EMP-001"})
        directory.aliases["same name"] = {
            key: Entity(key, "employees", f"[SQL: employees:{key}]") for key in ("EMP-001", "EMP-002")
        }
        ambiguous, = directory.resolve("Look up Same Name.")
        self.assertEqual(ambiguous["status"], "ambiguous")
        self.assertEqual([row["identifier"] for row in ambiguous["candidates"]], ["EMP-001", "EMP-002"])

    def test_ledger_to_gateway_and_creator_chain(self):
        investigation = self.run_investigation(
            "Trace TXN-00001 from the transaction ledger to the gateway capture and identify the creator."
        )
        self.assertEqual(investigation["tool_requests"], 3)
        self.assertEqual(investigation["unresolved_tasks"], [])
        self.assertEqual(
            [(link["to_task"], link["value"], link["citations"]) for link in investigation["binding_links"]],
            [
                ("gateway", "TXN-00001", ["[SQL: transactions:TXN-00001]"]),
                ("creator", "CR-194", ["[SQL: transactions:TXN-00001]"]),
            ],
        )
        values = next(task for task in investigation["task_results"] if task["task_id"] == "creator")
        self.assertEqual(values["results"][0]["rows"][0]["values"]["handle"], "TurboArena")
        self.assertIn("[LOG: payment_gateway.csv:3]", {row["citation"] for row in investigation["evidence"]})
        self.assertEqual(
            [row["time_role"] for row in investigation["timeline"]], ["event_time", "created_at"],
        )
        self.assertTrue(any(
            edge["source_id"] == "TXN-00001" and edge["target_id"] == "CR-194"
            for edge in investigation["foreign_key_links"]
        ))

    def test_payout_and_strike_paths(self):
        cases = [
            ("What was the net amount of PAY-8801, and what was the creator's KYC status at disbursement "
             "according to the Finance email?", {"[SQL: payouts:PAY-8801]", "[EMAIL: EM-0014]"}),
            ("Who filed the notice behind STR-022, and which creator was it issued against?",
             {"[SQL: dmca_strikes:STR-022]", "[SQL: creators:CR-512]", "[EMAIL: EM-0018]",
              "[LOG: moderation_audit.log:3842]"}),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                result = self.run_investigation(question)
                self.assertTrue(expected <= {row["citation"] for row in result["evidence"]})

    def test_independent_question_clauses_preserve_both_lookups(self):
        result = self.run_investigation("Who led PRJ-05, and what was the net amount of PAY-8801?")
        self.assertEqual([row["task_id"] for row in result["task_results"]], ["q1_project", "q2_payout"])
        self.assertTrue({
            "[SQL: projects:PRJ-05]", "[SQL: employees:EMP-001]", "[SQL: payouts:PAY-8801]",
        } <= {row["citation"] for row in result["evidence"]})

    def test_gateway_to_ledger_to_creator_uses_new_ids(self):
        question = "Trace gateway reference PGW-0000001 back to the transaction and identify the creator."
        result = self.run_investigation(question)
        self.assertEqual([(task["task_id"], task["status"]) for task in result["task_results"]], [
            ("gateway", "ok"), ("transactions", "ok"), ("creator", "ok"),
        ])
        first, second = result["binding_links"]
        self.assertNotIn(first["value"], question)
        self.assertEqual(first["value"], "TXN-00001")
        self.assertIn("[LOG: payment_gateway.csv:3]", first["citations"])
        self.assertEqual((second["value"], second["citations"]), (
            "CR-194", ["[SQL: transactions:TXN-00001]"],
        ))

    def test_unavailable_or_missing_join_does_not_widen_search(self):
        result = self.run_investigation("Which exact transaction IDs funded PAY-8801?")
        self.assertEqual(result["unresolved_tasks"], ["attribution"])
        self.assertEqual(result["task_results"][1]["status"], "unsupported")
        self.assertIn("[SQL: payouts:PAY-8801]", {row["citation"] for row in result["evidence"]})
        missing = self.run_investigation(
            "Trace TXN-99999 from the transaction ledger to the gateway capture and identify the creator."
        )
        self.assertEqual(missing["tool_requests"], 1)
        self.assertEqual([step["status"] for step in missing["task_results"]], ["empty", "blocked", "blocked"])
        self.assertEqual(missing["binding_links"], [])

    def test_request_budget_and_duplicate_searches(self):
        question = "Who led PRJ-05?"
        first = Task(id="first", tool="sql", query=question, expected="Project lead.")
        duplicate = Task(id="duplicate", tool="sql", query=question, expected="Same lookup.")
        extra = Task(id="extra", tool="logs", log_id="TXN-00001", expected="Extra lookup.")
        plan = Plan(objective=question, tasks=[first, duplicate, extra])
        with patch("mwi_rag.investigation.hops.prepare_plan", return_value=(plan, [], "local")):
            output = self.run_investigation(question, request_limit=1)
        self.assertEqual(output["tool_requests"], 1)
        self.assertEqual(output["task_results"][1]["reused_from"], "first")
        self.assertEqual(output["unresolved_tasks"], ["extra"])

    def test_dispatches_independent_tools_in_parallel(self):
        question = "Find independent row and event evidence."
        plan = Plan(objective=question, tasks=[
            Task(id="row", tool="sql", query="Who led PRJ-05?", expected="Row."),
            Task(id="event", tool="logs", log_id="TXN-00001", expected="Event."),
        ])
        barrier = Barrier(2, timeout=3)

        def both(task, *_, **__):
            barrier.wait()
            return [{"status": "empty", "rows": []}] if task.tool == "sql" else [{
                "matching_events": 0, "events": [], "groups": [],
                "group_by": None, "truncated": False, "source_coverage_utc": {},
            }]

        with (
            patch("mwi_rag.investigation.hops.prepare_plan", return_value=(plan, [], "local")),
            patch("mwi_rag.investigation.hops._invoke", side_effect=both),
        ):
            outcome = self.run_investigation(question)
        self.assertEqual([row["status"] for row in outcome["task_results"]], ["empty", "empty"])

    def test_hosted_plan_is_validated_before_dispatch(self):
        question = "Look up the project lead."
        task = {"id": "project", "tool": "sql", "query": "Who led PRJ-05?", "expected": "Lead."}

        def response(tasks):
            return {"choices": [{"message": {"content": json.dumps({"objective": question, "tasks": tasks})}}]}

        with (
            patch.dict("os.environ", {"MWI_PLANNER_MODEL": "test"}),
            patch("mwi_rag.investigation.planner.post_json", return_value=response([task])),
        ):
            plan, _, mode = prepare_plan(question, self.catalog, "hosted")
        self.assertEqual(mode, "hosted")
        self.assertEqual(plan.tasks[0].tool, "sql")
        with (
            patch.dict("os.environ", {"MWI_PLANNER_MODEL": "test"}),
            patch("mwi_rag.investigation.planner.post_json", return_value=response(
                [{**task, "depends_on": ["missing"]}],
            )),
            self.assertRaisesRegex(ValueError, "place each dependency"),
        ):
            prepare_plan(question, self.catalog, "hosted")


if __name__ == "__main__":
    unittest.main()
