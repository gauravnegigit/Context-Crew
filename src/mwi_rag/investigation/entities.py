"""Resolve identifiers and aliases without inventing fuzzy joins."""

import json
import re
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..ingest.models import ID_PATTERN
from ..retrieval.common import open_catalog


ID_TABLE = {
    "AG": "agencies", "CR": "creators", "EMP": "employees", "INC": "incidents",
    "OVR": "fraud_overrides", "PAY": "payouts", "PERM": "role_permissions",
    "PRJ": "projects", "STR": "dmca_strikes", "TXN": "transactions",
}
ALIAS_FIELDS = {
    "agencies": ("name", "contact_email"), "creators": ("handle",),
    "employees": ("name", "email"), "projects": ("name",),
}


@dataclass(frozen=True)
class Entity:
    identifier: str
    source: str | None
    citation: str | None = None


class Directory:
    def __init__(self, catalog: Path):
        self.ids = {}
        self.aliases = defaultdict(dict)
        with closing(open_catalog(catalog)) as conn:
            for row in conn.execute(
                """SELECT source_id,title,citation,content FROM evidence
                   WHERE source_type='sql' AND title!='channel_status'"""
            ):
                original = json.loads(row["content"])
                entity = Entity(row["source_id"], row["title"], row["citation"])
                self.ids[entity.identifier] = entity
                for key in ALIAS_FIELDS.get(row["title"], ()):
                    if text := original.get(key):
                        self.aliases[text.casefold()][entity.identifier] = entity
            for (record,) in conn.execute("SELECT record_json FROM slack_users"):
                user = json.loads(record)
                employee = self.ids.get(user["emp_id"])
                if employee and user.get("display_name"):
                    self.aliases[user["display_name"].casefold()][employee.identifier] = employee
                if employee:
                    self.aliases[user["user_id"].casefold()][employee.identifier] = employee

    def resolve(self, text: str) -> list[dict]:
        explicit = dict.fromkeys(ID_PATTERN.findall(text.upper()))
        matches = []
        for key in explicit:
            if key.startswith("U-") and len(self.aliases.get(key.casefold(), {})) == 1:
                identity, = self.aliases[key.casefold()].values()
                matches.append(self._match(key, "slack_user_id", [identity]))
            else:
                entry = self.ids.get(key) or Entity(key, ID_TABLE.get(key.split("-")[0]))
                matches.append(self._match(key, "identifier", [entry]))
        already_reported = set(explicit)
        lowered = text.casefold()
        for alias, entries in sorted(self.aliases.items(), key=lambda pair: (-len(pair[0]), pair[0])):
            if len(alias) < 4 or alias.upper() in already_reported:
                continue
            # Exact spans allow creator handles and longer names while excluding substrings.
            if alias in lowered and re.search(
                r"(?<![\w@.-])@?" + re.escape(alias) + r"(?![\w@-]|\.[\w])", lowered,
            ):
                matches.append(self._match(alias, "alias", list(entries.values())))
        return matches

    @staticmethod
    def _match(expression: str, method: str, entries: list[Entity]) -> dict:
        return {
            "expression": expression, "method": method,
            "status": "ambiguous" if len(entries) > 1 else "resolved" if entries[0].citation else "observed",
            "candidates": [
                {"identifier": item.identifier, "source": item.source, "citation": item.citation}
                for item in sorted(entries, key=lambda item: item.identifier)
            ],
        }
