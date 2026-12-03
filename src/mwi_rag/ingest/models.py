"""Common evidence records and deterministic source locators."""

import re
from dataclasses import dataclass, field
from typing import Literal


SourceType = Literal["document", "attachment", "email", "slack", "log", "sql"]
ID_PATTERN = re.compile(
    r"\b(?:INC-\d{4}-\d+|(?:EMP|CR|AG|PRJ|PAY|TXN|PGW|STR|OVR|PERM|VWR|"
    r"THR|EM|SL|CH|U)-\d+)\b"
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def entity_mentions(*texts: str) -> list[str]:
    """Keep explicit IDs and email addresses as observed mentions."""
    found = set()
    for text in texts:
        found.update(ID_PATTERN.findall(text))
        found.update(email.casefold() for email in EMAIL_PATTERN.findall(text))
    return sorted(found)


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    source_type: SourceType
    source_path: str
    source_id: str
    locator: str
    content: str
    citation: str
    timestamp_utc: str | None = None
    title: str | None = None
    thread_key: str | None = None
    thread_position: int | None = None
    parent_evidence_id: str | None = None
    metadata: dict = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
