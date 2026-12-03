"""Exercise the LangGraph branches and claim-level citations on MWI."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from mwi_rag.answer.citations import Registry
from mwi_rag.answer.facts import Observation
from mwi_rag.answer.generate import Draft, DraftClaim, validate_answer
from qdrant_fixture import install_cloud_fixture
from mwi_rag.config import dataset_path
from mwi_rag.index.embeddings import Embedder, EmbeddingSpec
from mwi_rag.index.store import build_index
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.investigation.correction import RetrievalConfig
from mwi_rag.investigation.hops import _load_evidence
from mwi_rag.profile import read_json
from mwi_rag.retrieval.common import open_catalog
from mwi_rag.retrieval.log_query import query_logs
from mwi_rag.retrieval.sql_query import source_schema
from mwi_rag.snapshot import verify_snapshot
from mwi_rag.workflow.graph import run_workflow


PROJECT = Path(__file__).resolve().parents[1]
CAPTURE = "For TXN-00001, what were the amount and timestamp of the payment capture?"
POLICY = "Under the copyright SOP, what suspension follows three active strikes in the rolling 90-day window?"


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        install_cloud_fixture(cls, Path(directory.name))
        scratch = Path(directory.name)
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        cls.catalog = PROJECT / "data/derived/mwi_evidence.sqlite"
        cls.index = PROJECT / "data/index"
        if not cls.catalog.is_file():
            cls.catalog = scratch / "catalog.sqlite"
            build_catalog(cls.root, cls.snapshot, cls.catalog)
        if not (cls.index / "current.json").is_file():
            cls.index = scratch / "index"
            with patch.object(Embedder, "encode", side_effect=lambda rows: [[1.0, 0.0] for _ in rows]):
                build_index(cls.catalog, cls.index, EmbeddingSpec("local", "fixture"))
        cls.schema = source_schema(cls.catalog)

    def investigate(self, question, *, mode="sparse", answer_mode="local", **options):
        config = RetrievalConfig(self.root, self.catalog, self.index, self.snapshot, search_mode=mode, crag="rules")
        return run_workflow(question, config, planner="local", answer_mode=answer_mode, **options)

    def test_graph_loops_on_coverage_and_validates_result(self):
        result = self.investigate(POLICY, mode="exact")
        self.assertEqual(result["workflow"]["engine"], "langgraph")
        stages = result["workflow"]["stages"]
        self.assertEqual(stages.count("run_tools"), 2)
        self.assertIn("plan_correction", stages)
        self.assertLess(stages.index("draft_claims"), stages.index("validate_claims"))
        self.assertEqual(result["coverage"]["state"], "CORRECT")
        self.assertIn("immediate 7-day channel suspension", result["answer"]["text"])

    def test_graph_evidence_only_path(self):
        output = self.investigate(CAPTURE, evidence_only=True)
        self.assertEqual(output["workflow"]["stages"][-2:], ["assemble_evidence", "finish"])
        self.assertEqual(output["workflow"]["routes"][0]["tasks"][0]["tool"], "logs")
        self.assertNotIn("answer", output)

    def test_graph_completes_three_bounded_rounds_and_drafts_from_recovered_evidence(self):
        lookups = 0

        def withhold_gateway(*args, **kwargs):
            nonlocal lookups
            lookups += 1
            if lookups == 1:
                return {"matching_events": 0, "truncated": False, "groups": [],
                        "group_by": None, "source_coverage_utc": {}, "events": []}
            return query_logs(*args, **kwargs)

        with patch("mwi_rag.investigation.hops.query_logs", side_effect=withhold_gateway):
            result = self.investigate(
                "Trace gateway reference PGW-0000001 back to the transaction and identify the creator."
            )
        self.assertEqual(len(result["correction_rounds"]), 3)
        self.assertEqual(result["workflow"]["stages"].count("run_tools"), 4)
        self.assertEqual(result["answer"]["status"], "complete")
        self.assertIn("TurboArena", result["answer"]["text"])
        self.assertIn("[SQL: creators:CR-194]", result["answer"]["validated_citations"])

    def test_starter_answers_use_the_expected_original_sources(self):
        for case in read_json(PROJECT / "evals/starter_cases.json"):
            with self.subTest(case=case["id"]):
                answer = self.investigate(case["question"])["answer"]
                self.assertTrue(set(case["citations"]) <= set(answer["validated_citations"]))
                self.assertTrue(all(claim["citations"] for claim in answer["claims"]))
                expected = "partial" if case["category"] == "insufficient-evidence" else "complete"
                self.assertEqual(answer["status"], expected)
                if expected == "partial":
                    self.assertIn("no transaction-to-payout key", answer["text"])
                if case["category"] == "sql-aggregate":
                    self.assertIn("INR 1,336,500", answer["text"])
                    self.assertFalse(answer["claims"][0]["sampled_citations"])

    def test_aggregate_can_show_sampled_citations_and_retain_full_lineage(self):
        output = self.investigate("How many transactions are in the database?")
        claim, = output["answer"]["claims"]
        self.assertIn("2,500", claim["text"])
        self.assertTrue(claim["sampled_citations"])
        self.assertEqual(claim["lineage_count"], 2500)
        self.assertEqual(len(output["task_results"][0]["results"][0]["rows"][0]["citations"]), 2500)

    def test_validates_original_sources_and_rejects_wrong_or_unretrieved_locators(self):
        with closing(open_catalog(self.catalog)) as catalog:
            examples = [
                catalog.execute(
                    """SELECT evidence_id FROM evidence WHERE source_path=? ORDER BY evidence_id LIMIT 1""",
                    (path,),
                ).fetchone()[0]
                for path in (
                    "documents/Creator_Onboarding_Checklist.docx",
                    "documents/internal_glossary_and_acronyms.md",
                    "emails/attachments/dmca_notice_apex_audio_vortex.txt",
                )
            ]
        evidence = _load_evidence(self.catalog, [*examples, "log:payment_gateway.csv:3", "slack:SL-0005"])
        registry = Registry(self.root, evidence, self.schema)
        for record in evidence:
            with self.subTest(identifier=record["evidence_id"]):
                self.assertEqual(registry.citation(record["evidence_id"]), record["citation"])
        with self.assertRaisesRegex(ValueError, "was not retrieved"):
            registry.citation("email:EM-0014")
        log = evidence[-2]
        tampered = Registry(self.root, [{**log, "citation": "[LOG: payment_gateway.csv:2]"}], self.schema)
        with self.assertRaisesRegex(ValueError, "Incorrect citation"):
            tampered.citation(log["evidence_id"])
        tampered = Registry(self.root, [{**log, "content": log["content"].replace("199.00", "999.00")}], self.schema)
        with self.assertRaisesRegex(ValueError, "does not match"):
            tampered.citation(log["evidence_id"])

    def test_hosted_claim_cannot_invent_numbers_or_citations(self):
        record, = _load_evidence(self.catalog, ["log:payment_gateway.csv:3"])
        registry = Registry(self.root, [record], self.schema)
        facts = {"obs1": Observation("obs1", "The gateway captured INR 199.", (record["evidence_id"],), ("gateway",))}
        draft = Draft(claims=[
            DraftClaim(kind="synthesis", observations=["obs1"], text="The gateway captured INR 999."),
            DraftClaim(kind="synthesis", observations=["obs1"], text="Captured INR 199. [LOG: payment_gateway.csv:4]"),
        ])
        with patch("mwi_rag.answer.generate._verify_synthesis") as verifier:
            result = validate_answer(draft, facts, registry, {"parts": []}, hosted=True)
        self.assertEqual(result["claims"], [])
        self.assertEqual(len(result["failures"]), 2)
        verifier.assert_not_called()

    def test_hosted_draft_with_invalid_support_gets_one_local_repair(self):
        bogus = Draft(claims=[DraftClaim(kind="select", observations=["fabricated"])])
        with patch("mwi_rag.workflow.graph.draft_answer", return_value=(bogus, "hosted")):
            result = self.investigate(CAPTURE)
        self.assertEqual(result["workflow"]["stages"].count("repair_claims"), 1)
        answer = result["answer"]
        self.assertEqual(answer["status"], "complete")
        self.assertEqual(answer["repair_attempts"], 1)
        self.assertIn("Unknown observation ID", answer["discarded_claims"][0]["reason"])
        self.assertEqual(answer["validated_citations"], ["[LOG: payment_gateway.csv:3]"])

    def test_invalid_source_after_repair_is_never_rendered(self):
        with patch.object(Registry, "citation", side_effect=ValueError("Invalid raw record.")):
            result = self.investigate(CAPTURE)
        self.assertEqual(result["workflow"]["stages"].count("repair_claims"), 1)
        self.assertEqual(result["answer"]["status"], "insufficient")
        self.assertEqual(result["answer"]["validated_citations"], [])
        self.assertNotIn("INR 199", result["answer"]["text"])

    def test_hosted_inference_is_independently_checked_and_labeled(self):
        proposed = {"claims": [{"kind": "inference", "observations": ["obs1"],
                                "text": "The observed event indicates that the gateway reached capture."}]}

        def response(content):
            return {"choices": [{"message": {"content": json.dumps(content)}}]}

        with (
            patch.dict("os.environ", {"MWI_ANSWER_MODEL": "answer-fixture"}),
            patch("mwi_rag.answer.generate.post_json",
                  side_effect=[response(proposed), response({"supported": [1]})]) as mocked,
        ):
            result = self.investigate(CAPTURE, answer_mode="hosted")
        self.assertEqual(mocked.call_count, 2)
        self.assertIn("Inference.", result["answer"]["text"])
        self.assertIn("INR 199", result["answer"]["text"])
        self.assertEqual(result["answer"]["repair_attempts"], 1)
        self.assertEqual(result["answer"]["validated_citations"], ["[LOG: payment_gateway.csv:3]"])

    def test_semantic_rejection_removes_unsupported_hosted_synthesis(self):
        record, = _load_evidence(self.catalog, ["log:payment_gateway.csv:3"])
        facts = {"obs1": Observation("obs1", "The gateway captured INR 199.", (record["evidence_id"],), ("gateway",))}
        draft = Draft(claims=[DraftClaim(
            kind="synthesis", observations=["obs1"], text="The gateway refunded INR 199.",
        )])
        with patch("mwi_rag.answer.generate._verify_synthesis", return_value=set()) as verification:
            result = validate_answer(draft, facts, Registry(self.root, [record], self.schema),
                                     {"parts": []}, hosted=True)
        verification.assert_called_once()
        self.assertEqual(result["claims"], [])


if __name__ == "__main__":
    unittest.main()
