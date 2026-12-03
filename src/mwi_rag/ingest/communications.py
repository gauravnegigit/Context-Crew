"""Email and Slack evidence, including original records and thread ordering."""

from collections import defaultdict
from pathlib import Path

from ..profile import read_json
from .documents import attachment_evidence
from .models import Evidence, entity_mentions


def email_evidence(root: Path):
    relative_path = "emails/emails.json"
    records = read_json(root / relative_path)
    rows = defaultdict(list)
    for index, record in enumerate(records):
        rows[record["thread_id"]].append((index, record))
    for thread_id, members in rows.items():
        time_order = sorted(members, key=lambda pair: (pair[1]["timestamp_utc"], pair[1]["email_id"]))
        first_id = time_order[0][1]["email_id"]
        for position, (index, record) in enumerate(time_order, 1):
            email_id = record["email_id"]
            evidence_id = f"email:{email_id}"
            evidence = Evidence(
                evidence_id, "email", relative_path, email_id, email_id,
                record["body"], f"[EMAIL: {email_id}]",
                timestamp_utc=record["timestamp_utc"],
                title=record["subject"],
                thread_key=f"email:{thread_id}",
                thread_position=position,
                parent_evidence_id=f"email:{first_id}" if position > 1 else None,
                metadata={
                    "record_index": index, "thread_id": thread_id,
                    "sender": record["sender"], "recipients": record["recipients"],
                    "cc": record["cc"], "attachments": record["attachments"],
                },
                entities=entity_mentions(
                    email_id, thread_id, record["subject"], record["body"], record["sender"],
                    *record["recipients"], *record["cc"],
                ),
            )
            yield evidence
            for filename in record["attachments"]:
                yield from attachment_evidence(root, filename, evidence)


def slack_evidence(messages: list[dict], users: list[dict], channels: list[dict]):
    channel_by_id = {row["channel_id"]: row for row in channels}
    user_by_id = {row["user_id"]: row for row in users}
    groups = defaultdict(list)
    for index, record in enumerate(messages):
        channel_id = record["channel_id"]
        parent_timestamp = record["thread_ts"]
        key = (
            f"slack:{channel_id}:{parent_timestamp}" if parent_timestamp
            else f"slack:{record['message_id']}"
        )
        groups[key].append((index, record))
    for key, members in groups.items():
        roots = [row["message_id"] for _, row in members if not row["is_thread_reply"]]
        if len(roots) != 1:
            raise ValueError(f"Expected one Slack root for {key}, found {len(roots)}")
        parent = roots[0]
        time_order = sorted(members, key=lambda pair: (pair[1]["timestamp_utc"], pair[1]["message_id"]))
        for position, (index, record) in enumerate(time_order, 1):
            message_id = record["message_id"]
            channel = channel_by_id[record["channel_id"]]
            user = user_by_id[record["user_id"]]
            yield Evidence(
                f"slack:{message_id}", "slack", "slack/messages.json", message_id,
                message_id, record["text"], f"[SLACK: {message_id}]",
                timestamp_utc=record["timestamp_utc"],
                title=channel["channel_name"],
                thread_key=key,
                thread_position=position,
                parent_evidence_id=f"slack:{parent}" if record["is_thread_reply"] else None,
                metadata={
                    "record_index": index, "channel_id": record["channel_id"],
                    "channel_name": record["channel_name"], "is_private": channel["is_private"],
                    "thread_ts": record["thread_ts"], "is_thread_reply": record["is_thread_reply"],
                    "user_id": record["user_id"], "emp_id": record["emp_id"],
                },
                entities=entity_mentions(
                    message_id, record["channel_id"], record["user_id"], record["emp_id"],
                    user["email"], record["text"],
                ),
            )
