"""Normalize the six log formats while retaining original physical lines."""

import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from ..profile import UTC_PREFIX
from .models import Evidence, entity_mentions


LOG_BODY = re.compile(r"^(?:\[([^]]+)\] )?(.*)$")
KEY_VALUE = re.compile(r"""(?:^|\s)([A-Za-z_]\w*)=(?:"([^"]*)"|'([^']*)'|(\S+))""")
CLOUD_ACTOR = re.compile(r"\b(?:executed by |^IAM policy denied \w+ for )([\w-]+)")
SERVICE_NODE = re.compile(r"^(ingest-[\w-]+)\s")
CREATOR_FIELD = re.compile(r"CR-\d+")
EXPLICIT_CREATOR = re.compile(r"\b(?:creator|channel) (CR-\d+)\b")
EXPLICIT_AUTH_USER = re.compile(r"\b(?:for(?: user)?|user) (EMP-\d+)\b")
EXPLICIT_AUTH_IP = re.compile(r"\bfrom(?: workstation)? (\d{1,3}(?:\.\d{1,3}){3})\b")


@dataclass(frozen=True, slots=True)
class LogEvent:
    evidence: Evidence
    line_number: int
    line_end: int
    parse_mode: str
    fields: dict
    normalized: dict


def _paise(amount: str | None) -> int | None:
    if amount in (None, ""):
        return None
    value = Decimal(amount) * 100
    if value != value.to_integral_value():
        raise ValueError(f"Amount cannot be represented in paise: {amount}")
    return int(value)


def _event(
    path: str, start: int, end: int, raw: str, fields: dict, mode: str,
    *, timestamp: str, level: str | None = None,
) -> LogEvent:
    filename = Path(path).name
    creator = fields.get("creator_id") or fields.get("target") or fields.get("channel_id")
    creator = creator if creator and CREATOR_FIELD.fullmatch(creator) else None
    actor = fields.get("emp_id") or fields.get("actor")
    actor_ip = fields.get("actor_ip") or fields.get("ip")
    node = fields.get("node")
    if filename == "cloud_acl_audit.json" and (match := CLOUD_ACTOR.search(fields["details"])):
        actor = match[1]
    if mode == "narrative":
        if filename == "auth_access.log":
            if match := EXPLICIT_AUTH_USER.search(raw):
                actor = actor or match[1]
            if match := EXPLICIT_AUTH_IP.search(raw):
                actor_ip = actor_ip or match[1]
        elif filename in {"moderation_audit.log", "rtmp_ingest.log"}:
            if match := EXPLICIT_CREATOR.search(raw):
                creator = creator or match[1]
            if match := SERVICE_NODE.match(raw.split(" ", 1)[1]):
                node = node or match[1]
    normalized = {
        "timestamp_utc": timestamp,
        "level": level,
        "event_type": (
            fields.get("event_type") or fields.get("event") or fields.get("action")
            or fields.get("item_type") or (level if level == "AUTH" else None)
        ),
        "actor_id": actor,
        "actor_ip": actor_ip,
        "creator_id": creator,
        "viewer_id": fields.get("viewer_id"),
        "viewer_created_at": fields.get("viewer_created_at"),
        "viewer_ip": fields.get("viewer_ip"),
        "txn_id": fields.get("txn_id"),
        "gateway_ref": fields.get("gateway_ref"),
        "resource": fields.get("resource"),
        "node": node,
        "status": fields.get("status"),
        "error_code": fields.get("error_code") or None,
        "amount_paise": _paise(fields.get("amount_inr")),
        "item_type": fields.get("item_type"),
        "auth_method": fields.get("method"),
        "target": fields.get("target"),
        "strike_id": fields.get("strike_id"),
        "override_id": fields.get("override_id"),
        "incident_id": fields.get("incident"),
    }
    evidence = Evidence(
        f"log:{filename}:{start}", "log", path, filename, str(start), raw,
        f"[LOG: {filename}:{start}]", timestamp_utc=timestamp, title=filename,
        metadata={"line_start": start, "line_end": end, "parse_mode": mode},
        entities=entity_mentions(raw),
    )
    return LogEvent(evidence, start, end, mode, fields, normalized)


def log_events(root: Path):
    for path in sorted((root / "logs").iterdir(), key=lambda file: file.name):
        relative = path.relative_to(root).as_posix()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            lines = stream.readlines()
        if path.suffix == ".csv":
            reader = csv.DictReader(lines)
            _ = reader.fieldnames
            end = reader.line_num
            for row in reader:
                start = end + 1
                end = reader.line_num
                # The pinned CSVs have no blank lines and use one line per row.
                raw = "".join(lines[start - 1:end]).rstrip("\r\n")
                yield _event(relative, start, end, raw, row, "csv", timestamp=row["timestamp_utc"])
            continue
        for line_number, original in enumerate(lines, 1):
            raw = original.rstrip("\r\n")
            if not raw.strip():
                continue
            if path.suffix == ".json":
                fields = json.loads(raw)
                yield _event(
                    relative, line_number, line_number, raw, fields, "jsonl",
                    timestamp=fields["timestamp_utc"],
                )
                continue
            timestamp = UTC_PREFIX.match(raw)
            if timestamp is None:
                raise ValueError(f"Expected UTC timestamp at {relative}:{line_number}")
            match = LOG_BODY.fullmatch(raw[timestamp.end():])
            level, body = match.groups()
            fields = {}
            for field in KEY_VALUE.finditer(body):
                key, *values = field.groups()
                fields[key] = next(value for value in values if value is not None)
            mode = "key_value" if KEY_VALUE.match(body) else "narrative"
            yield _event(
                relative, line_number, line_number, raw, fields, mode,
                timestamp=timestamp[1], level=level,
            )
