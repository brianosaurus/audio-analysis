"""Device selection and determinism flags (D-08, B-013).

`--device auto` resolves CUDA > MPS > CPU. An explicit `--device` naming an
unavailable backend is a precondition failure, never a silent downgrade: a
silent CPU downgrade on a multi-day grid is a failure disguised as success.
"""

from __future__ import annotations

import contextlib
import os
import random
from typing import Literal

from ..errors import DeviceUnavailableError

DeviceName = Literal["auto", "cuda", "mps", "cpu"]


def available_devices() -> list[str]:
    import torch

    out = ["cpu"]
    if torch.cuda.is_available():
        out.insert(0, "cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        out.insert(-1, "mps")
    return out


def resolve_device(requested: str) -> str:
    avail = available_devices()
    if requested == "auto":
        for candidate in ("cuda", "mps", "cpu"):
            if candidate in avail:
                return candidate
        return "cpu"  # pragma: no cover - cpu is always available
    if requested not in avail:
        raise DeviceUnavailableError(
            f"--device {requested} was requested but is not available on this machine; "
            f"available devices: {', '.join(avail)}. Use --device auto to pick the best "
            "available backend (D-08, B-013)."
        )
    return requested


def precision_for(device: str, precision: dict[str, str]) -> str:
    return precision.get(device, "fp32")


def seed_everything(seed: int) -> None:
    """Seed every RNG a training run touches, and enable deterministic kernels."""
    import numpy as np
    import torch

    seed32 = seed % (2**31 - 1)
    os.environ["PYTHONHASHSEED"] = str(seed32)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed32)
    np.random.seed(seed32)
    torch.manual_seed(seed32)
    if torch.cuda.is_available():  # pragma: no cover - no CUDA in CI
        torch.cuda.manual_seed_all(seed32)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # backend dependent; warn_only keeps non-deterministic kernels usable
    with contextlib.suppress(RuntimeError, AttributeError):
        torch.use_deterministic_algorithms(True, warn_only=True)
