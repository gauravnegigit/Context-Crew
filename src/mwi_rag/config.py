"""Runtime configuration shared by the CLI and integration tests."""

import os
from pathlib import Path


def dataset_path(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    configured = os.environ.get("MWI_DATASET_PATH") or "data/raw/mwi_dataset"
    return Path(configured).expanduser().resolve()
