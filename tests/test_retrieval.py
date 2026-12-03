"""Check persistent indexes and the three evidence retrieval paths."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from qdrant_fixture import install_cloud_fixture
from mwi_rag.config import dataset_path
from mwi_rag.index.embeddings import Embedder, EmbeddingSpec
from mwi_rag.index.store import build_index, load_generation
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.retrieval.common import open_readonly
from mwi_rag.retrieval.hybrid import SearchFilters, search_text
from mwi_rag.retrieval.log_query import query_logs
from mwi_rag.retrieval.sql_query import _readonly_authorizer, query_database, source_schema
from mwi_rag.snapshot import verify_snapshot


def _test_vectors(texts, **_):
    """Small deterministic vectors keep the contract tests independent of model downloads."""
    return [[1.0, float("strike" in text.casefold()), float("payout" in text.casefold())] for text in texts]


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        install_cloud_fixture(cls, Path(directory.name))
        cls.scratch = Path(directory.name)
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        cls.database = cls.root / "database/mwi_enterprise.db"
        cls.catalog = Path(__file__).resolve().parents[1] / "data/derived/mwi_evidence.sqlite"
        if not cls.catalog.is_file():
            cls.catalog = cls.scratch / "catalog.sqlite"
            build_catalog(cls.root, cls.snapshot, cls.catalog)
        cls.index = cls.scratch / "index"
        cls.spec = EmbeddingSpec("local", "test-model")
        with patch.object(Embedder, "encode", side_effect=_test_vectors):
            cls.initial = build_index(cls.catalog, cls.index, cls.spec)

    def test_index_cache_and_compatible_generation(self):
        self.assertEqual(self.initial["text_records"], 1140)
        self.assertEqual(self.initial["dimension"], 3)
        with patch.object(Embedder, "encode", side_effect=AssertionError("cached vectors should be reused")):
            result = build_index(self.catalog, self.index, self.spec)
            self.assertTrue(result["reused_generation"])
            rebuilt = build_index(self.catalog, self.index, self.spec, rebuild=True)
            self.assertEqual(rebuilt["embeddings_generated"], 0)
            self.assertNotEqual(rebuilt["generation"], result["generation"])
        other = self.scratch / "old-catalog.sqlite"
        other.write_bytes(b"different catalog")
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_generation(self.index, other)

    def test_exact_rank_filters_and_context(self):
        result = search_text("em-0018", self.catalog, self.index, mode="exact", top=1)
        hit, = result["hits"]
        self.assertEqual(hit["citation"], "[EMAIL: EM-0018]")
        self.assertTrue(hit["exact"])
        self.assertTrue(any(row["source_type"] == "attachment" for row in hit["context"]))
        reply = search_text("SL-0002", self.catalog, self.index, mode="exact", top=1)["hits"][0]
        self.assertEqual(reply["context"][0]["citation"], "[SLACK: SL-0001]")
        self.assertEqual(
            search_text("SL-0243", self.catalog, self.index, mode="exact", top=1)["hits"][0]["citation"],
            "[SLACK: SL-0243]",
        )
        public = search_text(
            "SL-0243", self.catalog, self.index, mode="exact", top=5,
            filters=SearchFilters(sources=("slack",), public_only=True),
        )
        self.assertFalse(any(hit["citation"] == "[SLACK: SL-0243]" for hit in public["hits"]))
        bounded = search_text(
            "EM-0014", self.catalog, self.index, mode="exact",
            filters=SearchFilters(sources=("email",), start="2026-10-05", end="2026-10-05"),
        )
        self.assertEqual(bounded["hits"][0]["citation"], "[EMAIL: EM-0014]")

    def test_sparse_and_hybrid_branches(self):
        sparse = search_text(
            "three-strike policy automatic channel suspension", self.catalog, self.index,
            mode="sparse", filters=SearchFilters(sources=("document",)), top=6,
        )
        self.assertIn(
            "[DOC: Copyright_and_DMCA_Compliance_SOP.pdf#p2]",
            [hit["citation"] for hit in sparse["hits"]],
        )
        with patch.object(Embedder, "encode", side_effect=_test_vectors):
            result = search_text(
                "PRJ-05 qualified partner upgrades", self.catalog, self.index,
                filters=SearchFilters(sources=("slack",), channel="creator-partnerships", public_only=True),
            )
        self.assertEqual(result["hits"][0]["citation"], "[SLACK: SL-0005]")
        self.assertTrue(any("dense" in hit["ranks"] for hit in result["hits"]))
        self.assertTrue(all(hit["title"] == "#creator-partnerships" for hit in result["hits"]))

    def test_reranker_preserves_direct_identifier_hit(self):
        with (
            patch.object(Embedder, "encode", side_effect=_test_vectors),
            patch("mwi_rag.retrieval.hybrid._rerank", side_effect=lambda _, rows, _model: rows[::-1]) as rerank,
        ):
            result = search_text(
                "EM-0018 DMCA notice", self.catalog, self.index, reranker="test-reranker", top=3,
            )
        self.assertTrue(rerank.called)
        self.assertEqual(result["hits"][0]["citation"], "[EMAIL: EM-0018]")

    def test_sql_templates_and_aggregate_lineage(self):
        expected = self.snapshot["fingerprint_sha256"]
        result = query_database(
            self.database, self.catalog,
            question="What was the combined net INR amount of PAY-9101, PAY-9102, and PAY-9103?",
            row_limit=1, fingerprint=expected,
        )
        row, = result["rows"]
        self.assertEqual(row["values"]["total_net_inr"], 1336500)
        self.assertEqual(row["citations"], [f"[SQL: payouts:PAY-{key}]" for key in (9101, 9102, 9103)])
        result = query_database(self.database, self.catalog, question="Who led PRJ-05?")
        self.assertEqual(result["rows"][0]["values"]["lead_name"], "Siddharth Kapoor")
        self.assertIn("[SQL: employees:EMP-001]", result["rows"][0]["citations"])
        result = query_database(
            self.database, self.catalog,
            question="Using the SQLite tables only, which exact transaction IDs funded PAY-8801?",
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["rows"], [])

    def test_grouped_sql_and_read_only_guard(self):
        plan = {
            "from": "payouts",
            "select": [
                {"column": "payouts.status", "alias": "status"},
                {"column": "*", "alias": "payout_count", "aggregate": "count"},
            ],
            "group_by": ["payouts.status"],
        }
        rows = query_database(self.database, self.catalog, plan=plan)["rows"]
        self.assertEqual(sum(row["values"]["payout_count"] for row in rows), 300)
        self.assertTrue(all(len(row["citations"]) == row["values"]["payout_count"] for row in rows))
        with self.assertRaisesRegex(ValueError, "Unknown source table"):
            query_database(self.database, self.catalog, plan={**plan, "from": "sqlite_schema"})
        plan["where"] = [{"column": "payouts.status", "op": "=", "value": "PAID' OR 1=1 --"}]
        self.assertEqual(query_database(self.database, self.catalog, plan=plan)["status"], "empty")
        with closing(open_readonly(self.database)) as conn:
            _readonly_authorizer(conn, source_schema(self.catalog))
            for command in ("PRAGMA user_version", "UPDATE payouts SET status='PAID'",
                            "SELECT name FROM sqlite_schema"):
                with self.subTest(command=command), self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(command)

    def test_hosted_sql_validates_and_repairs_once(self):
        responses = [
            {"choices": [{"message": {"content": '{"from":"sqlite_schema","select":[{"column":"*","alias":"n","aggregate":"count"}]}'}}]},
            {"choices": [{"message": {"content": '{"from":"projects","select":[{"column":"*","alias":"n","aggregate":"count"}]}'}}]},
        ]
        with (
            patch.dict("os.environ", {"MWI_SQL_MODEL": "test-sql"}),
            patch("mwi_rag.retrieval.sql_query.post_json", side_effect=responses) as service,
        ):
            result = query_database(self.database, self.catalog, question="Report the number of project rows.")
        self.assertEqual(service.call_count, 2)
        self.assertEqual(result["planner"], "hosted")
        self.assertEqual(result["rows"][0]["values"]["n"], 15)

    def test_log_query_uses_full_matching_set(self):
        result = query_logs(
            self.catalog, filters={"txn_id": "TXN-00001"}, limit=1,
            start="2026-10-01", end="2026-10-01", group_by="event_type", sum_amounts=True,
        )
        self.assertEqual(result["matching_events"], 4)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["events"]), 1)
        capture = next(group for group in result["groups"] if group["group_value"] == "PAYMENT_CAPTURED")
        self.assertEqual(capture["event_amount_paise"], 19900)
        self.assertEqual(capture["contributors"][0]["citation"], "[LOG: payment_gateway.csv:3]")
        strike = query_logs(self.catalog, exact_id="STR-022", filters={"source_file": "moderation_audit.log"})
        self.assertGreater(strike["matching_events"], 0)
        self.assertIn("[LOG: moderation_audit.log:3842]", [row["citation"] for row in strike["events"]])
        with self.assertRaisesRegex(ValueError, "select an event type"):
            query_logs(self.catalog, sum_amounts=True)


if __name__ == "__main__":
    unittest.main()
