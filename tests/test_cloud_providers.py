"""Check provider request contracts and cloud-default orchestration without credentials."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_fixture import install_cloud_fixture
from mwi_rag.config import dataset_path
from mwi_rag.index.embeddings import Embedder, EmbeddingSpec, GEMINI_DIMENSION
from mwi_rag.index.store import build_index
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.investigation.correction import RetrievalConfig
from mwi_rag.providers import GROQ_MODEL
from mwi_rag.retrieval.hybrid import search_text
from mwi_rag.snapshot import verify_snapshot
from mwi_rag.workflow.graph import run_workflow


QUESTION = "Under the copyright SOP, what suspension follows three active strikes in the rolling 90-day window?"


class CloudProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        install_cloud_fixture(cls, Path(directory.name))
        cls.scratch = Path(directory.name)
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        data = Path(__file__).resolve().parents[1] / "data"
        cls.catalog = data / "derived/mwi_evidence.sqlite"
        if not cls.catalog.exists():
            cls.catalog = cls.scratch / "mwi_evidence.sqlite"
            build_catalog(cls.root, cls.snapshot, cls.catalog)
        cls.index = cls.scratch / "lexical-index"
        build_index(cls.catalog, cls.index, EmbeddingSpec.configured(), lexical_only=True)

    def test_gemini_uses_distinct_query_and_document_tasks(self):
        vector = [2.0] + [0.0] * (GEMINI_DIMENSION - 1)
        mocked = [{"embedding": {"values": vector}}, {"embeddings": [{"values": vector}] * 2}]
        with patch("mwi_rag.index.embeddings._gemini_request", side_effect=mocked) as request:
            model = Embedder(EmbeddingSpec.configured())
            self.assertEqual(model.encode(["find a policy"], query=True)[0][0], 1.0)
            self.assertEqual(len(model.encode(["first source", "second source"])), 2)
        query, documents = request.call_args_list
        self.assertTrue(query.args[0].endswith("gemini-embedding-001:embedContent"))
        self.assertEqual(query.args[1]["taskType"], "RETRIEVAL_QUERY")
        self.assertTrue(documents.args[0].endswith("gemini-embedding-001:batchEmbedContents"))
        self.assertEqual({item["taskType"] for item in documents.args[1]["requests"]},
                         {"RETRIEVAL_DOCUMENT"})
        self.assertEqual(documents.args[1]["requests"][0]["outputDimensionality"], 768)

    def test_lexical_archive_allows_sparse_and_requests_gemini_build_for_hybrid(self):
        self.assertTrue(search_text("copyright strike", self.catalog, self.index, mode="sparse")["hits"])
        with self.assertRaisesRegex(ValueError, "build Gemini vectors"):
            search_text("copyright strike", self.catalog, self.index)

    def test_gemini_build_upgrades_a_lexical_generation_and_serves_dense_queries(self):
        index = self.scratch / "gemini-index"
        spec = EmbeddingSpec.configured()
        build_index(self.catalog, index, spec, lexical_only=True)
        vector = [1.0] + [0.0] * (GEMINI_DIMENSION - 1)
        modes = set()

        def simulated_request(url, payload):
            if url.endswith(":batchEmbedContents"):
                modes.update(request["taskType"] for request in payload["requests"])
                return {"embeddings": [{"values": vector} for _ in payload["requests"]]}
            modes.add(payload["taskType"])
            return {"embedding": {"values": vector}}

        with patch("mwi_rag.index.embeddings._gemini_request", side_effect=simulated_request):
            manifest = build_index(self.catalog, index, spec)
            result = search_text("copyright policy", self.catalog, index, mode="dense")
        self.assertTrue(manifest["dense_ready"])
        self.assertEqual(manifest["vector_backend"], "qdrant_cloud")
        self.assertEqual(manifest["collection"], "mwi_text_" + manifest["generation"])
        self.assertFalse((index / manifest["generation"] / "qdrant").exists())
        self.assertEqual((manifest["text_records"], manifest["dimension"]), (1140, 768))
        self.assertTrue(result["hits"])
        self.assertEqual(modes, {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"})

    def test_chatgroq_plans_reviews_retrieval_and_drafts_in_langgraph(self):
        calls = []

        def invoke(messages):
            system, user = messages
            data = json.loads(user[1])
            if "JSON investigation plan" in system[1]:
                calls.append("plan")
                result = {
                    "objective": data["question"], "tasks": [{
                        "id": "policy", "tool": "text", "expected": "Three-strike policy page.",
                        "query": data["question"], "sources": ["document"],
                    }],
                }
            elif "evaluate evidence" in system[1]:
                calls.append("crag")
                ids = data["tasks"][0]["evidence_ids"]
                result = {"parts": [{
                    "task_id": "policy", "verdict": "sufficient" if ids else "irrelevant",
                    "evidence_ids": ids[:1], "followup_query": None if ids else "copyright three-strike 7-day suspension",
                }]}
            else:
                self.assertIn("Draft a concise answer", system[1])
                calls.append("answer")
                result = {"claims": [{"kind": "select", "observations": [data["observations"][0]["id"]]}]}
            return SimpleNamespace(content=json.dumps(result))

        config = RetrievalConfig(self.root, self.catalog, self.index, self.snapshot, search_mode="exact")
        with (
            patch.dict("os.environ", {"GROQ_API_KEY": "fixture"}),
            patch("langchain_groq.ChatGroq") as groq,
        ):
            groq.return_value.bind.return_value.invoke.side_effect = invoke
            result = run_workflow(QUESTION, config)
        self.assertEqual(calls, ["plan", "crag", "crag", "answer"])
        self.assertEqual(groq.call_args.kwargs["model"], GROQ_MODEL)
        self.assertEqual(result["planner"], "groq")
        self.assertEqual(result["coverage"]["evaluator"], "groq")
        self.assertIn("ChatGroq", result["correction_rounds"][0]["actions"][0]["reason"])
        self.assertEqual(result["answer"]["status"], "complete")
        self.assertIn("[DOC: Copyright_and_DMCA_Compliance_SOP.pdf#p2]",
                      result["answer"]["validated_citations"])

    def test_groq_cannot_introduce_unretrieved_crag_evidence(self):
        invalid = {"parts": [{"task_id": "policy", "verdict": "sufficient",
                              "evidence_ids": ["made-up"], "followup_query": None}]}
        response = {"choices": [{"message": {"content": json.dumps(invalid)}}]}
        config = RetrievalConfig(self.root, self.catalog, self.index, self.snapshot, search_mode="sparse")
        with (
            patch.dict("os.environ", {"GROQ_API_KEY": "fixture"}),
            patch("mwi_rag.investigation.groq_coverage.post_json", return_value=response),
            self.assertRaisesRegex(ValueError, "evidence outside its task"),
        ):
            run_workflow(QUESTION, config, planner="local", answer_mode="local")
