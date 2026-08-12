"""Offline enforcement for `train`, `eval`, and `analyze` (I-014).

Those stages must not touch the network: a multi-day grid that dies mid-flight
because a hub call timed out is exactly the failure the constraint exists to
prevent. Model availability is therefore a *precondition*, checked before any
work, not an error discovered at step 1.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..errors import MissingInputError

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}


def enforce_offline() -> None:
    """Pin the Hugging Face stack to its local cache for the rest of the process."""
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value


def require_local_model(local_dir: Path) -> Path:
    if not local_dir.exists():
        raise MissingInputError(
            f"model.local_dir {local_dir} does not exist; the offline stages cannot "
            "fetch it (I-014)."
        )
    if not (local_dir / "config.json").exists():
        raise MissingInputError(
            f"model.local_dir {local_dir} has no config.json; it is not a usable model directory."
        )
    return local_dir


def require_cached_hub_model(hub_id: str) -> None:
    """Fail early and legibly when a hub model is not already in the local cache."""
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        hit = try_to_load_from_cache(hub_id, "config.json")
    except LocalEntryNotFoundError:  # pragma: no cover - defensive
        hit = None
    if not isinstance(hit, str):
        raise MissingInputError(
            f"model {hub_id!r} is not in the local Hugging Face cache and train/eval run "
            f"offline (I-014). Pre-fetch it once with:\n"
            f'  python -c "from transformers import WhisperForConditionalGeneration, '
            f"WhisperProcessor; WhisperForConditionalGeneration.from_pretrained('{hub_id}'); "
            f"WhisperProcessor.from_pretrained('{hub_id}')\""
        )
