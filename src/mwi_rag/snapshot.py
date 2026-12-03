"""Verify a dataset checkout against the bytes in the pinned Git tree."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path


class SnapshotError(ValueError):
    """The dataset directory does not match the pinned snapshot."""


def verify_snapshot(root: Path) -> dict:
    manifest = json.loads(
        files("mwi_rag").joinpath("dataset_manifest.json").read_text(encoding="utf-8")
    )
    expected = manifest["files"]
    if not root.is_dir():
        raise SnapshotError(f"Dataset directory does not exist: {root}")

    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }
    problems = [
        *(f"missing {name}" for name in sorted(expected.keys() - observed)),
        *(f"unexpected {name}" for name in sorted(observed - expected.keys())),
    ]
    for name in sorted(expected.keys() & observed):
        path = root / name
        entry = expected[name]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() == entry["sha256"]:
            continue
        # Git for Windows can check text out as CRLF. Match the canonical blob
        # after undoing that conversion only for files marked as text.
        if entry["text"]:
            canonical = content.replace(b"\r\n", b"\n")
            if hashlib.sha256(canonical).hexdigest() == entry["sha256"]:
                continue
        problems.append(f"changed {name}")

    if problems:
        shown = "; ".join(problems[:8])
        if len(problems) > 8:
            shown += f"; and {len(problems) - 8} more"
        raise SnapshotError(f"Snapshot {manifest['commit'][:7]} mismatch: {shown}")

    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    return {
        "repository": manifest["repository"],
        "commit": manifest["commit"],
        "fingerprint_sha256": hashlib.sha256(encoded).hexdigest(),
        "file_count": len(expected),
        "bytes": sum(entry["bytes"] for entry in expected.values()),
    }
