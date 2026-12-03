"""Checks against the pinned MWI snapshot and its source locators."""

import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pypdf import PdfReader

from mwi_rag.config import dataset_path
from mwi_rag.profile import build_profile, read_json
from mwi_rag.report import render_markdown
from mwi_rag.snapshot import SnapshotError, verify_snapshot


PROJECT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = dataset_path()
        cls.snapshot = verify_snapshot(cls.root)
        cls.profile = build_profile(cls.root, cls.snapshot)

    def test_profile_reproduces_committed_report(self):
        self.assertEqual(self.snapshot["file_count"], 44)
        self.assertEqual(
            render_markdown(self.profile),
            (PROJECT / "docs/dataset_profile.md").read_text(encoding="utf-8"),
        )

    def test_database_and_cross_source_checks(self):
        database = self.profile["database"]
        tables = database["tables"]
        self.assertEqual(len(tables), 11)
        self.assertEqual(sum(table["rows"] for table in tables.values()), 3299)
        self.assertEqual(database["quick_check"], ["ok"])
        self.assertEqual(database["foreign_key_violations"], 0)
        self.assertIn(
            {"column": "creator_id", "target_table": "creators", "target_column": "creator_id"},
            tables["payouts"]["foreign_keys"],
        )
        relationships = self.profile["relationships"]
        self.assertEqual(relationships["slack_users_matching_employee_id_and_email"], 60)
        self.assertEqual(relationships["slack_message_author_mismatches"], 0)
        self.assertEqual(relationships["transaction_ids_in_both_database_and_gateway"], 2500)
        self.assertEqual(relationships["transaction_ids_gateway_only"], 0)
        self.assertEqual(relationships["transaction_ids_database_only"], 0)
        self.assertEqual(relationships["canonical_ids_in_communications"]["projects"]["both"], 15)

    def test_communications_and_log_shapes(self):
        sources = self.profile["communications"]
        self.assertEqual(sources["email"]["threads"], 40)
        self.assertCountEqual(
            [row["email_id"] for row in sources["email"]["attachments"] if row["exists"]],
            ["EM-0018", "EM-0070"],
        )
        self.assertEqual(sources["slack"]["messages"]["records"], 650)
        self.assertEqual(sources["slack"]["null_thread_messages"], 8)
        self.assertEqual(sources["slack"]["non_null_groups_without_exactly_one_root"], 0)
        logs = self.profile["logs"]
        self.assertEqual(sum(log["events"] for log in logs.values()), 48000)
        self.assertEqual(logs["cloud_acl_audit.json"]["format"], "JSON Lines")
        self.assertEqual(logs["payment_gateway.csv"]["physical_lines"], 10001)
        self.assertEqual(sum(doc.get("pages_with_text", 0) for doc in self.profile["documents"]), 63)

    def test_snapshot_accepts_lf_and_rejects_changed_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / "dataset"
            shutil.copytree(self.root, copy, ignore=shutil.ignore_patterns(".git"))
            readme = copy / "README.md"
            lf_text = readme.read_bytes().replace(b"\r\n", b"\n")
            readme.write_bytes(lf_text)
            self.assertEqual(verify_snapshot(copy), self.snapshot)
            readme.write_bytes(lf_text.replace(b"\n", b"\r\n"))
            self.assertEqual(verify_snapshot(copy), self.snapshot)
            readme.write_bytes(readme.read_bytes() + b"changed\n")
            (copy / "logs" / "extra.txt").touch()
            (copy / "slack" / "users.json").unlink()
            with self.assertRaises(SnapshotError) as caught:
                verify_snapshot(copy)
            for issue in ("changed README.md", "unexpected logs/extra.txt", "missing slack/users.json"):
                self.assertIn(issue, str(caught.exception))

    def test_cli_rejects_output_inside_dataset(self):
        readme = self.root / "README.md"
        digest = hashlib.sha256(readme.read_bytes()).digest()
        result = subprocess.run(
            [sys.executable, "-m", "mwi_rag", "profile", "--dataset", str(self.root),
             "--output", str(readme)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("outside the raw dataset", result.stderr)
        self.assertEqual(hashlib.sha256(readme.read_bytes()).digest(), digest)

    def test_starter_case_locators_resolve(self):
        cases = read_json(PROJECT / "evals/starter_cases.json")
        self.assertEqual(len({case["id"] for case in cases}), 7)
        emails = {row["email_id"] for row in read_json(self.root / "emails/emails.json")}
        slack = {row["message_id"] for row in read_json(self.root / "slack/messages.json")}
        database = (self.root / "database/mwi_enterprise.db").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database, uri=True)) as conn:
            for case in cases:
                for citation in case["citations"]:
                    with self.subTest(case=case["id"], citation=citation):
                        match = re.fullmatch(r"\[(DOC|EMAIL|LOG|SLACK|SQL): (.+)\]", citation)
                        self.assertIsNotNone(match)
                        kind, locator = match.groups()
                        if kind == "EMAIL":
                            self.assertIn(locator, emails)
                        elif kind == "SLACK":
                            self.assertIn(locator, slack)
                        elif kind == "LOG":
                            name, number = locator.rsplit(":", 1)
                            lines = (self.root / "logs" / name).read_text(encoding="utf-8").splitlines()
                            self.assertTrue(lines[int(number) - 1].strip())
                        elif kind == "DOC":
                            name, number = locator.rsplit("#p", 1)
                            with (self.root / "documents" / name).open("rb") as stream:
                                self.assertTrue(PdfReader(stream).pages[int(number) - 1].extract_text())
                        else:
                            name, key = locator.split(":", 1)
                            table = self.profile["database"]["tables"][name]
                            primary, = (c["name"] for c in table["columns"] if c["primary_key_position"])
                            self.assertIsNotNone(conn.execute(
                                f'SELECT 1 FROM "{name}" WHERE "{primary}" = ?', (key,)
                            ).fetchone())

    def test_starter_case_facts_match_source_records(self):
        database = (self.root / "database/mwi_enterprise.db").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database, uri=True)) as conn:
            self.assertEqual(conn.execute(
                """SELECT employees.name FROM projects JOIN employees ON emp_id = lead_emp_id
                   WHERE project_id = 'PRJ-05'"""
            ).fetchone(), ("Siddharth Kapoor",))
            self.assertEqual(conn.execute(
                "SELECT creator_id, net_inr FROM payouts WHERE payout_id = 'PAY-8801'"
            ).fetchone(), ("CR-208", 420000))
            self.assertEqual(conn.execute(
                """SELECT sum(net_inr) FROM payouts
                   WHERE payout_id IN ('PAY-9101', 'PAY-9102', 'PAY-9103')"""
            ).fetchone(), (1336500,))
            self.assertEqual(conn.execute(
                """SELECT claimant, handle, creators.creator_id FROM dmca_strikes
                   JOIN creators USING (creator_id) WHERE strike_id = 'STR-022'"""
            ).fetchone(), ("Apex Audio Group", "VortexPlays", "CR-512"))
            self.assertEqual(conn.execute(
                "SELECT count(*) FROM pragma_table_info('transactions') WHERE name = 'payout_id'"
            ).fetchone(), (0,))
        emails = {row["email_id"]: row["body"] for row in read_json(self.root / "emails/emails.json")}
        slack = {row["message_id"]: row["text"] for row in read_json(self.root / "slack/messages.json")}
        self.assertIn("25 qualified Partner upgrades", slack["SL-0005"])
        self.assertIn("KYC Status at Disbursement: PENDING", emails["EM-0014"])
        log = (self.root / "logs/payment_gateway.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(log[2].split(",")[:5], [
            "2026-10-01T01:08:50Z", "TXN-00001", "PGW-0000001", "PAYMENT_CAPTURED", "199.00",
        ])
        moderation = (self.root / "logs/moderation_audit.log").read_text(encoding="utf-8").splitlines()
        self.assertIn("strike_id=STR-022", moderation[3841])
        with (self.root / "documents/Copyright_and_DMCA_Compliance_SOP.pdf").open("rb") as stream:
            text = " ".join(PdfReader(stream).pages[1].extract_text().split())
        self.assertIn("3 active copyright strikes within a rolling 90-day window", text)
        self.assertIn("immediate 7-day channel suspension", text)


if __name__ == "__main__":
    unittest.main()
