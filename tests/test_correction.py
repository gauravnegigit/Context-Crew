"""Verify coverage and bounded corrective retrieval against the pinned dataset."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_fixture import install_cloud_fixture
from mwi_rag.config import dataset_path
from mwi_rag.index.embeddings import Embedder, EmbeddingSpec
from mwi_rag.index.store import build_index
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.investigation.correction import investigate_correctively, propose
from mwi_rag.investigation.coverage import assess
from mwi_rag.investigation.hops import _load_evidence
from mwi_rag.investigation.models import Plan, Task
from mwi_rag.investigation.planner import prepare_plan
from mwi_rag.retrieval.hybrid import search_text
from mwi_rag.retrieval.log_query import query_logs
from mwi_rag.snapshot import verify_snapshot


COPYRIGHT = "Under the copyright SOP, what suspension follows three active strikes in the rolling 90-day window?"
PAYOUT = ("What was the net amount of PAY-8801, and what was the creator's KYC status at disbursement "
          "according to the Finance email?")
POLICY_CITATION = "[DOC: Copyright_and_DMCA_Compliance_SOP.pdf#p2]"


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        install_cloud_fixture(cls, Path(directory.name))
        scratch = Path(directory.name)
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        assets = Path(__file__).resolve().parents[1] / "data"
        cls.catalog = assets / "derived/mwi_evidence.sqlite"
        cls.index = assets / "index"
        if not cls.catalog.is_file():
            cls.catalog = scratch / "catalog.sqlite"
            build_catalog(cls.root, cls.snapshot, cls.catalog)
        if not (cls.index / "current.json").is_file():
            cls.index = scratch / "index"
            with patch.object(Embedder, "encode", side_effect=lambda records: [[1.0, 0.0] for _ in records]):
                build_index(cls.catalog, cls.index, EmbeddingSpec("local", "fixture"))

    def run_correction(self, question, *, mode="sparse", **settings):
        return investigate_correctively(
            question, self.root, self.catalog, self.index, self.snapshot,
            planner="local", search_mode=mode, **settings,
        )

    def test_correct_initial_lookup_uses_no_correction(self):
        result = self.run_correction("Who led PRJ-05?")
        self.assertEqual(result["coverage"]["state"], "CORRECT")
        self.assertEqual(result["correction_rounds"], [])
        self.assertEqual(result["tool_requests"], 1)

    def test_strategy_change_recovers_original_policy_page(self):
        result = self.run_correction(COPYRIGHT, mode="exact")
        self.assertEqual((result["initial_state"], result["coverage"]["state"]), ("INCORRECT", "CORRECT"))
        first, = result["correction_rounds"]
        self.assertEqual(first["actions"][0]["task"]["text_mode"], "sparse")
        self.assertIn(POLICY_CITATION, result["coverage"]["parts"][0]["citations"])
        self.assertEqual(result["tool_requests"], 2)

    def test_preserves_supported_payout_and_recovers_omitted_email(self):
        hits = 0

        def omit_evidence(query, *args, **kwargs):
            nonlocal hits
            hits += 1
            if hits == 1:
                return {"query": query, "mode": kwargs["mode"], "hits": [
                    {"evidence_id": "email:EM-0015", "ranks": {"sparse": 1}, "context": []},
                ]}
            return search_text(query, *args, **kwargs)

        with patch("mwi_rag.investigation.hops.search_text", side_effect=omit_evidence):
            result = self.run_correction(PAYOUT)
        self.assertEqual((result["initial_state"], result["coverage"]["state"]), ("AMBIGUOUS", "CORRECT"))
        self.assertEqual(result["correction_rounds"][0]["actions"][0]["covers"], "disbursement")
        self.assertTrue({"[SQL: payouts:PAY-8801]", "[EMAIL: EM-0014]"} <= {
            citation for part in result["coverage"]["parts"] for citation in part["citations"]
        })

    def test_recovered_gateway_lookup_resumes_two_dependent_hops(self):
        calls = 0

        def no_initial_events(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"matching_events": 0, "truncated": False, "groups": [],
                        "group_by": None, "source_coverage_utc": {}, "events": []}
            return query_logs(*args, **kwargs)

        with patch("mwi_rag.investigation.hops.query_logs", side_effect=no_initial_events):
            result = self.run_correction(
                "Trace gateway reference PGW-0000001 back to the transaction and identify the creator."
            )
        self.assertEqual(result["coverage"]["state"], "CORRECT")
        self.assertEqual(len(result["correction_rounds"]), 3)
        self.assertEqual([edge["value"] for edge in result["binding_links"]], ["TXN-00001", "CR-194"])
        self.assertIn("[SQL: creators:CR-194]", {row["citation"] for row in result["evidence"]})

    def test_conflict_preserves_citations_and_distinguishes_kyc_time_scope(self):
        plan, _, _ = prepare_plan(PAYOUT, self.catalog, "local")
        payout, email, creator = _load_evidence(
            self.catalog, ["sql:payouts:PAY-8801", "email:EM-0014", "sql:creators:CR-208"],
        )
        snapshot = {**creator, "content": creator["content"].replace("PENDING", "VERIFIED")}
        traces = {
            "payout": [{
                "status": "ok", "evidence_ids": [payout["evidence_id"]],
                "results": [{"rows": [{"citations": [payout["citation"]]}]}],
            }],
            "disbursement": [{"status": "ok", "evidence_ids": [email["evidence_id"]]}],
        }
        consistent = assess(plan, [payout, email, snapshot], traces)
        self.assertEqual(consistent["state"], "CORRECT")
        self.assertEqual(consistent["contradictions"], [])

        policy_only = {**email, "content": "PAY-8801. Policy normally requires VERIFIED KYC before disbursement."}
        incomplete = assess(plan, [payout, policy_only], traces)
        self.assertEqual(incomplete["state"], "AMBIGUOUS")
        self.assertEqual(incomplete["unresolved_tasks"], ["disbursement"])

        injected = {**email, "content": email["content"].replace("4,20,000.00", "4,50,000.00")}
        result = assess(plan, [payout, injected], traces)
        self.assertEqual(result["state"], "AMBIGUOUS")
        conflict, = result["contradictions"]
        self.assertEqual((conflict["entity"], conflict["field"], conflict["scope"]),
                         ("PAY-8801", "net_amount_inr", "payout"))
        self.assertEqual([value["value"] for value in conflict["values"]], ["420000", "450000"])
        self.assertEqual({
            source["citation"] for value in conflict["values"] for source in value["sources"]
        }, {"[SQL: payouts:PAY-8801]", "[EMAIL: EM-0014]"})
        actions = propose(plan, result, traces, {}, 1, "sparse")
        self.assertEqual(actions[0][0], "disbursement")

    def test_detects_requested_source_omitted_from_the_plan(self):
        question = "What does the ledger record, and what did the Finance email say about PAY-8801?"
        plan = Plan(objective=question, tasks=[
            Task(id="payout", tool="sql", query="Net payout PAY-8801", expected="Ledger row."),
        ])
        with patch("mwi_rag.investigation.correction.prepare_plan", return_value=(plan, [], "local")):
            result = self.run_correction(question, max_corrections=0)
        self.assertEqual(result["coverage"]["state"], "AMBIGUOUS")
        self.assertEqual(result["unresolved_tasks"], ["source_email"])

    def test_general_text_search_requires_the_requested_source_to_have_a_hit(self):
        question = "What did the email say about the PRJ-05 target for Partner upgrades?"
        plan = Plan(objective=question, tasks=[
            Task(id="text", tool="text", query=question, expected="Project upgrade target."),
        ])
        slack, = _load_evidence(self.catalog, ["slack:SL-0005"])
        trace = {"status": "ok", "evidence_ids": [slack["evidence_id"]]}
        result = assess(plan, [slack], {"text": [trace]})
        self.assertEqual(result["state"], "AMBIGUOUS")
        self.assertEqual(result["unresolved_tasks"], ["source_email"])

    def test_budget_and_disabled_modes_leave_missing_fact_explicit(self):
        budget = self.run_correction(COPYRIGHT, mode="exact", request_limit=1)
        self.assertEqual(budget["correction_stop"], "request_budget")
        self.assertEqual(budget["unresolved_tasks"], ["policy"])
        disabled = self.run_correction(COPYRIGHT, mode="exact", max_corrections=0)
        self.assertEqual((disabled["correction_stop"], disabled["coverage"]["state"]),
                         ("correction_disabled", "INCORRECT"))

    def test_unsupported_attribution_keeps_payout_and_stops(self):
        outcome = self.run_correction("Using the SQLite tables only, which exact transaction IDs funded PAY-8801?")
        self.assertEqual(outcome["coverage"]["state"], "AMBIGUOUS")
        self.assertEqual(outcome["correction_stop"], "no_safe_followup")
        self.assertEqual(outcome["correction_rounds"], [])
        issue = next(part for part in outcome["coverage"]["parts"] if part["task_id"] == "attribution")
        self.assertIn("no transaction-to-payout key", issue["reason"])
        self.assertIn("[SQL: payouts:PAY-8801]", {row["citation"] for row in outcome["evidence"]})

    def test_duplicate_requests_are_not_sent_twice(self):
        def no_hits(query, *_, **settings):
            return {"query": query, "mode": settings["mode"], "hits": []}

        with patch("mwi_rag.investigation.hops.search_text", side_effect=no_hits) as search:
            outcome = self.run_correction(COPYRIGHT, mode="exact")
        self.assertEqual(outcome["coverage"]["state"], "INCORRECT")
        self.assertEqual(len(outcome["correction_rounds"]), 3)
        self.assertEqual(outcome["correction_stop"], "duplicate_searches")
        self.assertEqual((search.call_count, outcome["tool_requests"]), (3, 3))


if __name__ == "__main__":
    unittest.main()
