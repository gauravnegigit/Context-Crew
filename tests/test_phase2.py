"""Validate the derived catalog against the pinned source records."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mwi_rag.config import dataset_path
from mwi_rag.ingest.catalog import build_catalog
from mwi_rag.profile import read_json
from mwi_rag.snapshot import verify_snapshot


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.output = Path(directory.name) / "evidence.sqlite"
        cls.summary = build_catalog(cls.root, cls.snapshot, cls.output)
        cls.db = sqlite3.connect(cls.output.as_uri() + "?mode=ro", uri=True)
        cls.addClassCleanup(cls.db.close)
        cls.db.row_factory = sqlite3.Row

    def evidence(self, evidence_id):
        return self.db.execute(
            "SELECT * FROM evidence WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()

    def test_counts_and_integrity(self):
        counts = self.summary["evidence_counts"]
        self.assertEqual(counts["email"], 200)
        self.assertEqual(counts["slack"], 650)
        self.assertEqual(counts["sql"], 3299)
        self.assertEqual(counts["log"], 48000)
        self.assertEqual(self.summary["document_files"], 30)
        self.assertEqual(self.summary["pdf_pages"], 63)
        self.assertEqual(self.summary["docx_tables"], 17)
        self.assertEqual(self.summary["attachment_files"], 2)
        self.assertEqual(self.summary["sql_tables"], 11)
        self.assertEqual(self.summary["slack_users"], 60)
        self.assertEqual(self.summary["slack_channels"], 7)
        self.assertEqual(self.summary["log_parse_modes"], {
            "csv": 20000, "jsonl": 8000, "key_value": 12000, "narrative": 8000,
        })
        self.assertEqual(self.db.execute("PRAGMA quick_check").fetchone()[0], "ok")
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(verify_snapshot(self.root), self.snapshot)

    def test_document_citations_metadata_and_tables(self):
        rows = self.db.execute(
            """SELECT * FROM evidence
               WHERE source_id='Copyright_and_DMCA_Compliance_SOP.pdf' AND locator='p2'"""
        ).fetchall()
        policy = next(row for row in rows if "Three-Strike Policy" in row["title"])
        self.assertEqual(policy["citation"], "[DOC: Copyright_and_DMCA_Compliance_SOP.pdf#p2]")
        self.assertIn("immediate 7-day channel suspension", " ".join(policy["content"].split()))
        metadata = json.loads(policy["metadata_json"])
        self.assertEqual((metadata["page"], metadata["effective_date"]), (2, "2026-07-01"))
        table = self.db.execute(
            """SELECT rows_json FROM document_tables
               WHERE source_path = 'documents/Creator_Onboarding_Checklist.docx'
               ORDER BY block_number LIMIT 1"""
        ).fetchone()
        self.assertTrue(all(len(row) > 1 for row in json.loads(table[0])))
        markdown = self.db.execute(
            """SELECT locator, content FROM evidence
               WHERE source_id='internal_glossary_and_acronyms.md' AND content LIKE '%| Term / Acronym%'"""
        ).fetchone()
        self.assertEqual(markdown["locator"], "section-L11")
        self.assertIn("| Term / Acronym |", markdown["content"])
        maximum = self.db.execute(
            """SELECT max(json_extract(metadata_json, '$.estimated_tokens')) FROM evidence
               WHERE source_type IN ('document', 'attachment')"""
        ).fetchone()[0]
        self.assertLessEqual(maximum, 650)

    def test_email_and_attachment_round_trip(self):
        originals = read_json(self.root / "emails/emails.json")
        for row in self.db.execute("SELECT * FROM evidence WHERE source_type='email'"):
            metadata = json.loads(row["metadata_json"])
            original = originals[metadata["record_index"]]
            self.assertEqual(row["source_id"], original["email_id"])
            self.assertEqual(row["content"], original["body"])
            self.assertEqual(row["title"], original["subject"])
            self.assertEqual(metadata["attachments"], original["attachments"])
        self.assertEqual(self.evidence("email:EM-0020")["parent_evidence_id"], "email:EM-0018")
        for row in self.db.execute("SELECT * FROM evidence WHERE source_type='attachment'"):
            metadata = json.loads(row["metadata_json"])
            start, end = metadata["attachment_lines"]
            original = (self.root / row["source_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(row["content"], "\n".join(original[start - 1:end]).strip("\n"))
            parent = self.evidence(row["parent_evidence_id"])
            self.assertEqual(row["citation"], parent["citation"])
            self.assertIn(row["source_id"], json.loads(parent["metadata_json"])["attachments"])

    def test_slack_threads_and_metadata(self):
        originals = read_json(self.root / "slack/messages.json")
        standalone = set()
        for row in self.db.execute("SELECT * FROM evidence WHERE source_type='slack'"):
            metadata = json.loads(row["metadata_json"])
            original = originals[metadata["record_index"]]
            self.assertEqual(row["source_id"], original["message_id"])
            self.assertEqual(row["content"], original["text"])
            if original["thread_ts"] is None:
                self.assertIsNone(row["parent_evidence_id"])
                self.assertEqual(row["thread_position"], 1)
                standalone.add(row["thread_key"])
        self.assertEqual(len(standalone), 8)
        root = self.evidence("slack:SL-0001")
        reply = self.evidence("slack:SL-0002")
        self.assertEqual(reply["parent_evidence_id"], root["evidence_id"])
        self.assertEqual(reply["thread_key"], root["thread_key"])
        self.assertGreater(reply["thread_position"], root["thread_position"])
        channel = self.db.execute(
            "SELECT record_json FROM slack_channels WHERE channel_id='CH-01'"
        ).fetchone()
        self.assertEqual(json.loads(channel[0])["channel_name"], "#general")

    def test_every_log_locator_resolves_to_original_line(self):
        for filename, count in self.summary["log_files"].items():
            with self.subTest(filename=filename):
                originals = (self.root / "logs" / filename).read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                rows = self.db.execute(
                    """SELECT l.line_number, l.line_end, e.content, e.citation
                       FROM log_events l JOIN evidence e USING (evidence_id)
                       WHERE l.source_file=? ORDER BY l.line_number""", (filename,),
                ).fetchall()
                self.assertEqual(len(rows), count)
                for start, end, content, citation in rows:
                    self.assertEqual(start, end)
                    self.assertEqual(content, originals[start - 1])
                    self.assertEqual(citation, f"[LOG: {filename}:{start}]")

    def test_normalized_log_query(self):
        rows = self.db.execute(
            """SELECT line_number, event_type, amount_paise FROM log_events
               WHERE source_file='payment_gateway.csv' AND txn_id='TXN-00001'
               ORDER BY line_number"""
        ).fetchall()
        self.assertEqual([tuple(row) for row in rows], [
            (2, "AUTH_INIT", 19900), (3, "PAYMENT_CAPTURED", 19900),
            (4, "WEBHOOK_CONFIRMED", 19900), (24, "SETTLEMENT_POSTED", 19900),
        ])
        auth = self.db.execute(
            """SELECT actor_id, auth_method, status FROM log_events
               WHERE source_file='auth_access.log' AND line_number=1"""
        ).fetchone()
        self.assertEqual(tuple(auth), ("EMP-027", "GIT_SSH", "SUCCESS"))
        strike = self.db.execute(
            """SELECT creator_id, strike_id, json_extract(fields_json, '$.claimant')
               FROM log_events WHERE source_file='moderation_audit.log' AND line_number=3842"""
        ).fetchone()
        self.assertEqual(tuple(strike), ("CR-512", "STR-022", "Apex Audio Group"))
        acl = self.db.execute(
            """SELECT actor_id, status FROM log_events
               WHERE source_file='cloud_acl_audit.json' AND line_number=1"""
        ).fetchone()
        self.assertEqual(tuple(acl), ("EMP-007", "SUCCESS"))

    def test_sql_schema_and_row_provenance(self):
        schema_json, = self.db.execute(
            "SELECT schema_json FROM sql_schema WHERE table_name='payouts'"
        ).fetchone()
        schema = json.loads(schema_json)
        self.assertEqual(schema["rows"], 300)
        self.assertTrue(schema["create_sql"].startswith("CREATE TABLE payouts"))
        self.assertIn("Creator payouts", schema["description"])
        directory, = self.db.execute(
            "SELECT schema_json FROM sql_schema WHERE table_name='employees'"
        ).fetchone()
        self.assertEqual(json.loads(directory)["logical_foreign_keys"][0]["column"], "manager_id")
        payout = self.evidence("sql:payouts:PAY-8801")
        self.assertEqual(payout["citation"], "[SQL: payouts:PAY-8801]")
        original = json.loads(payout["content"])
        self.assertEqual((original["creator_id"], original["net_inr"]), ("CR-208", 420000))
        self.assertIn("CR-208", json.loads(payout["entities_json"]))

    def test_output_safety_and_atomic_failure(self):
        with self.assertRaisesRegex(ValueError, "outside the raw dataset"):
            build_catalog(self.root, self.snapshot, self.root / "README.md")
        unrelated = self.output.parent / "unrelated.txt"
        unrelated.write_text("keep this", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "outside the evidence format"):
            build_catalog(self.root, self.snapshot, unrelated)
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep this")
        original = self.output.read_bytes()
        with patch("mwi_rag.ingest.catalog._fill", side_effect=ValueError("failed parser")):
            with self.assertRaisesRegex(ValueError, "failed parser"):
                build_catalog(self.root, self.snapshot, self.output)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertFalse(list(self.output.parent.glob(".mwi-ingest-*")))


if __name__ == "__main__":
    unittest.main()
