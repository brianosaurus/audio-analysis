"""Seeds, markers, drift, locks, device selection — I-003, I-007, I-008, I-009, B-008, B-010, B-013."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest

from audio_data_value.domain.hashing import canonical_json, derive_seed, sha256_hex
from audio_data_value.errors import DeviceUnavailableError, DriftError, LockHeldError
from audio_data_value.runtime import markers
from audio_data_value.runtime.atomic import atomic_path, write_json_atomic
from audio_data_value.runtime.device import resolve_device
from audio_data_value.runtime.locks import unit_lock
from audio_data_value.runtime.paths import Workspace, marker_path

# --------------------------------------------------------------------- seeds


def test_derive_seed_is_deterministic_and_order_independent() -> None:
    """I-007: per-clip seeds make parallel and serial runs identical."""
    a = [derive_seed("exp", "cell", 0, c) for c in ("c1", "c2", "c3")]
    b = [derive_seed("exp", "cell", 0, c) for c in ("c3", "c2", "c1")][::-1]
    assert a == b
    assert len(set(a)) == 3
    assert all(0 <= s < 2**64 for s in a)


def test_derive_seed_distinguishes_replicates() -> None:
    """I-023: replicates must not collapse onto one realisation."""
    seeds = {derive_seed("exp", "cell", r, "clip") for r in range(5)}
    assert len(seeds) == 5


def test_canonical_json_is_key_order_insensitive() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert sha256_hex({"b": [1, 2]}) == sha256_hex({"b": [1, 2]})


# ------------------------------------------------------------------- atomic


def test_atomic_write_leaves_no_partial_file_on_failure() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "out.json"
        with pytest.raises(RuntimeError), atomic_path(target) as staging:
            staging.write_text("partial")
            raise RuntimeError("boom")
        assert not target.exists()
        assert list(Path(tmp).iterdir()) == []


# ------------------------------------------------------------------ markers


def marker_for(unit: str = "u", params_hash: str = "p") -> markers.Marker:
    return markers.Marker(
        experiment_hash="E", unit_params_hash=params_hash, unit_kind="pool", unit_id=unit
    )


def test_marker_protocol_writes_last(tmp_path: Path) -> None:
    """I-008: absence of the marker means interrupted."""
    unit = tmp_path / "unit"
    unit.mkdir()
    (unit / "payload.txt").write_text("data")
    assert markers.is_complete(unit) is False
    markers.finalize(unit, marker_for())
    assert markers.is_complete(unit) is True
    assert json.loads(marker_path(unit).read_text())["experiment_hash"] == "E"


def test_interrupted_unit_is_rebuilt_not_trusted(tmp_path: Path) -> None:
    unit = tmp_path / "unit"
    unit.mkdir()
    (unit / "half-written").write_text("x")
    assert markers.check_drift(unit, marker_for()) is False


def test_unreadable_marker_counts_as_interrupted(tmp_path: Path) -> None:
    unit = tmp_path / "unit"
    unit.mkdir()
    marker_path(unit).write_text("{not json")
    assert markers.check_drift(unit, marker_for()) is False


def test_drift(tmp_path: Path) -> None:
    """B-008: a changed configuration refuses, it never silently rebuilds."""
    unit = tmp_path / "unit"
    unit.mkdir()
    markers.finalize(unit, marker_for(params_hash="old"))
    with pytest.raises(DriftError) as exc:
        markers.check_drift(unit, marker_for(params_hash="new"))
    message = str(exc.value)
    assert "unit_params_hash" in message
    assert "--force" in message
    assert marker_path(unit).exists()  # outputs untouched


def test_force_rebuilds_a_complete_unit(tmp_path: Path) -> None:
    unit = tmp_path / "unit"
    unit.mkdir()
    markers.finalize(unit, marker_for())
    assert markers.check_drift(unit, marker_for(), force=True) is False


# -------------------------------------------------------------------- locks


def _hold(path: str, ready, release) -> None:  # pragma: no cover - child process
    with unit_lock(Path(path), "unit"):
        ready.set()
        release.wait(timeout=30)


def test_locks_refuse_a_second_holder(tmp_path: Path) -> None:
    """B-010: the second invocation is refused and the first is unaffected."""
    lock = tmp_path / ".lock"
    ctx = mp.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_hold, args=(str(lock), ready, release))
    proc.start()
    try:
        assert ready.wait(timeout=30)
        with pytest.raises(LockHeldError) as exc, unit_lock(lock, "unit"):
            pass
        message = str(exc.value)
        assert "pid" in message and str(lock) in message
    finally:
        release.set()
        proc.join(timeout=30)


def test_lock_is_reentrant_after_release(tmp_path: Path) -> None:
    lock = tmp_path / ".lock"
    with unit_lock(lock, "u"):
        pass
    with unit_lock(lock, "u"):
        pass


# ------------------------------------------------------------------ devices


def test_device_auto_never_fails() -> None:
    assert resolve_device("auto") in {"cuda", "mps", "cpu"}


def test_device_cpu_is_always_available() -> None:
    assert resolve_device("cpu") == "cpu"


def test_explicit_unavailable_device_is_a_precondition_failure() -> None:
    """B-013 / D-08: never a silent downgrade."""
    import torch

    if torch.cuda.is_available():  # pragma: no cover - CI has no CUDA
        pytest.skip("CUDA present; the refusal path needs an absent backend")
    with pytest.raises(DeviceUnavailableError) as exc:
        resolve_device("cuda")
    assert "available devices" in str(exc.value)


# ------------------------------------------------------------------- paths


def test_paths_always_carry_the_replicate(tmp_path: Path) -> None:
    """I-023: distinct instances can never share a path."""
    ws = Workspace(tmp_path)
    assert ws.instance("cell", 0) != ws.instance("cell", 1)
    assert ws.run_dir("cell", 0) != ws.run_dir("cell", 1)
    assert ws.clip_file("cell", 0, "t") != ws.clip_file("cell", 1, "t")
    assert ws.instance("cell", 2).name == "r2"


def test_result_key_encoding_round_trips(tmp_path: Path) -> None:
    from audio_data_value.adapters.results import decode_key

    ws = Workspace(tmp_path)
    path = ws.row_file("axis-level-5h-abcd1234", 2, "test-clean")
    assert decode_key(path.stem) == ("axis-level-5h-abcd1234", 2, "test-clean")


def test_write_json_atomic_is_durable(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.json"
    write_json_atomic(target, {"k": 1})
    assert json.loads(target.read_text()) == {"k": 1}
    assert not any(p.name.endswith(".tmp") for p in target.parent.iterdir())
    assert os.path.getsize(target) > 0
