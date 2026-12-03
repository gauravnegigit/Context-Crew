"""Validate claimed provenance directly against the unchanged raw snapshot."""

import json
import re
from contextlib import closing
from pathlib import Path

from ..ingest.documents import attachment_evidence, document_file
from ..ingest.models import Evidence
from ..ingest.sql import SOURCE_PATH
from ..profile import read_json
from ..retrieval.common import open_readonly


CITATION = re.compile(r"\[(?:DOC|EMAIL|SLACK|SQL|LOG): [^\]\r\n]+\]")


class Registry:
    def __init__(self, root: Path, evidence: list[dict], schema: dict):
        self.root = root.resolve()
        self.records = {record["evidence_id"]: record for record in evidence}
        self.schema = schema
        self._records_by_file = {}
        self._verified = {}

    def citation(self, identifier: str) -> str:
        if identifier not in self.records:
            raise ValueError(f"Evidence {identifier!r} was not retrieved.")
        if identifier not in self._verified:
            row = self.records[identifier]
            expected = self._match_original(row)
            if not CITATION.fullmatch(expected) or row["citation"] != expected:
                raise ValueError(f"Incorrect citation format or locator for {identifier!r}.")
            self._verified[identifier] = expected
        return self._verified[identifier]

    def _path(self, relative: str, directory: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root / directory) or not path.is_file():
            raise ValueError(f"Original evidence path is unavailable: {relative!r}.")
        return path

    def _messages(self, relative: str, key: str) -> dict:
        if relative not in self._records_by_file:
            self._records_by_file[relative] = {row[key]: row for row in read_json(self.root / relative)}
        return self._records_by_file[relative]

    def _match_original(self, row: dict) -> str:
        kind = row["source_type"]
        identifier = row["source_id"]
        locator = row["locator"]
        path = row["source_path"]
        if kind in ("email", "slack"):
            relative, key, field = (
                ("emails/emails.json", "email_id", "body") if kind == "email"
                else ("slack/messages.json", "message_id", "text")
            )
            original = self._messages(relative, key).get(identifier)
            if (path != relative or identifier != locator or row["evidence_id"] != f"{kind}:{identifier}"
                    or original is None or original[field] != row["content"]
                    or original["timestamp_utc"] != row["timestamp_utc"]):
                raise ValueError(f"Message {identifier!r} does not match the original record.")
            return f"[{kind.upper()}: {identifier}]"
        if kind == "log":
            original_path = self._path(path, "logs")
            if identifier != original_path.name or not re.fullmatch(r"[1-9]\d*", locator):
                raise ValueError("Invalid physical log locator.")
            if path not in self._records_by_file:
                self._records_by_file[path] = original_path.read_text(encoding="utf-8-sig").splitlines()
            lines = self._records_by_file[path]
            number = int(locator)
            if (number > len(lines) or lines[number - 1] != row["content"]
                    or row["evidence_id"] != f"log:{identifier}:{locator}"):
                raise ValueError(f"Log evidence does not match {identifier}:{locator}.")
            return f"[LOG: {identifier}:{locator}]"
        if kind == "sql":
            table = row["metadata"]["table"]
            if table not in self.schema or path != SOURCE_PATH or locator != f"{table}:{identifier}":
                raise ValueError("Invalid original SQLite locator.")
            primary, = (column["name"] for column in self.schema[table]["columns"]
                        if column["primary_key_position"])
            with closing(open_readonly(self.root / SOURCE_PATH)) as conn:
                original = conn.execute(
                    f'SELECT * FROM "{table}" WHERE "{primary}"=?', (identifier,),
                ).fetchone()
            if (original is None or dict(original) != json.loads(row["content"])
                    or row["evidence_id"] != f"sql:{locator}"):
                raise ValueError(f"SQLite evidence does not match {locator}.")
            return f"[SQL: {locator}]"
        if kind == "document":
            original_path = self._path(path, "documents")
            if path not in self._records_by_file:
                self._records_by_file[path] = {
                    item.evidence_id: item for item in document_file(self.root, original_path)
                    if isinstance(item, Evidence)
                }
            original = self._records_by_file[path].get(row["evidence_id"])
            if (original is None or original.locator != locator or original.source_id != identifier
                    or original.content != row["content"]):
                raise ValueError(f"Document evidence does not match {identifier}#{locator}.")
            return original.citation
        if kind == "attachment":
            original_path = self._path(path, "emails/attachments")
            parent = row["metadata"]["parent_email_id"]
            email = self._messages("emails/emails.json", "email_id").get(parent)
            if email is None or identifier != original_path.name or identifier not in email["attachments"]:
                raise ValueError("Attachment has no matching parent email.")
            cache_key = (path, parent)
            if cache_key not in self._records_by_file:
                email_evidence = Evidence(
                    f"email:{parent}", "email", "emails/emails.json", parent, parent, email["body"],
                    f"[EMAIL: {parent}]", timestamp_utc=email["timestamp_utc"],
                )
                self._records_by_file[cache_key] = {
                    item.evidence_id: item for item in attachment_evidence(self.root, identifier, email_evidence)
                }
            original = self._records_by_file[cache_key].get(row["evidence_id"])
            if original is None or original.content != row["content"] or original.locator != locator:
                raise ValueError("Attachment evidence does not match its source lines.")
            return original.citation
        raise ValueError(f"Unknown source kind: {kind!r}.")
