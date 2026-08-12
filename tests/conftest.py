"""Shared fixtures.

Everything reads the vendored fixture corpus (D-12); a session-wide
socket-blocking guard is available to assert the offline constraint (I-014).
Integration tests share one *reduced* smoke experiment built once per session so
the suite stays fast without giving up end-to-end coverage.
"""

from __future__ import annotations

import copy
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from audio_data_value.manifest import Manifest, load_manifest
from audio_data_value.pipeline.context import Context
from audio_data_value.runtime.paths import Workspace
from audio_data_value.runtime.provenance import Provenance

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO


@pytest.fixture(scope="session")
def smoke_manifest_path(repo_root: Path) -> Path:
    return repo_root / "experiments.smoke.yaml"


def _absolutise(raw: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Re-root every relative path so a generated manifest can live anywhere."""
    raw = copy.deepcopy(raw)
    raw["hypotheses"]["path"] = str(repo_root / raw["hypotheses"]["path"])
    for split in raw["splits"].values():
        if split["source"]["kind"] == "local":
            split["source"]["path"] = str(repo_root / split["source"]["path"])
    if raw["model"].get("local_dir"):
        raw["model"]["local_dir"] = str(repo_root / raw["model"]["local_dir"])
    return raw


def write_manifest(raw: dict[str, Any], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(raw, sort_keys=False))
    return target


@pytest.fixture(scope="session")
def smoke_raw(smoke_manifest_path: Path, repo_root: Path) -> dict[str, Any]:
    return _absolutise(yaml.safe_load(smoke_manifest_path.read_text()), repo_root)


@pytest.fixture
def manifest_factory(smoke_raw: dict[str, Any], tmp_path: Path):
    """Build a manifest in ``tmp_path`` from the smoke manifest plus edits."""

    def factory(mutate: Any = None, name: str = "experiments.test.yaml") -> Manifest:
        raw = copy.deepcopy(smoke_raw)
        raw["workspace_root"] = str(tmp_path / "ws")
        if mutate is not None:
            mutate(raw)
        return load_manifest(write_manifest(raw, tmp_path / name))

    return factory


def context_for(man: Manifest, device: str = "cpu", force: bool = False) -> Context:
    return Context(
        man=man,
        ws=Workspace(man.root),
        prov=Provenance.capture(REPO),
        device=device,
        force=force,
        workers=1,
    )


def reduce_grid(raw: dict[str, Any]) -> None:
    """Trim the smoke grid to the smallest thing that still exercises every stage."""
    raw["experiment_id"] = "adv-test"
    # keep the stress set: it is a whole prepare code path (D-11, I-010) and two
    # test sets are enough to exercise per-test-set keying
    raw["eval_protocol"]["test_sets"] = ["mini-test-a", "mini-stress-snr5"]
    raw["analysis"]["bootstrap_resamples"] = 25
    for name in ("diversity",):
        raw["axes"].pop(name, None)
    raw["axes"]["acoustic"]["levels"] = [
        lv for lv in raw["axes"]["acoustic"]["levels"] if lv["id"] == "snr5"
    ]
    raw["pools"] = [p for p in raw["pools"] if p["id"] != "s2_spk2"]


@pytest.fixture(scope="session")
def built(tmp_path_factory: pytest.TempPathFactory, smoke_raw: dict[str, Any]) -> Context:
    """A workspace with prepare, perturb, train, and eval already complete."""
    from audio_data_value.pipeline import evaluate as eval_stage
    from audio_data_value.pipeline import perturb as perturb_stage
    from audio_data_value.pipeline import prepare as prepare_stage
    from audio_data_value.pipeline import train as train_stage

    root = tmp_path_factory.mktemp("built")
    raw = copy.deepcopy(smoke_raw)
    reduce_grid(raw)
    raw["workspace_root"] = str(root / "ws")
    man = load_manifest(write_manifest(raw, root / "experiments.test.yaml"))
    ctx = context_for(man)
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)
    train_stage.run(ctx)
    eval_stage.run(ctx)
    return ctx


@pytest.fixture(scope="session", autouse=True)
def fixtures_are_immutable() -> Iterator[None]:
    """Fail the session if any test wrote to the vendored fixture tree.

    `fixtures/` is committed input: the smoke manifest pins
    `HYPOTHESES.smoke.md` by blob hash (D-19), so a test that edits it in place
    breaks the pre-registration binding for every later test and, worse, leaves
    the repository altered. Tests must copy a fixture before mutating it.
    """
    import hashlib

    def digest() -> dict[str, str]:
        out = {}
        for path in sorted((REPO / "fixtures").rglob("*")):
            if path.is_file():
                out[str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return out

    before = digest()
    yield
    after = digest()
    changed = sorted(
        name for name in set(before) | set(after) if before.get(name) != after.get(name)
    )
    assert not changed, f"tests mutated committed fixtures: {changed}"


@pytest.fixture
def no_network() -> Iterator[None]:
    """Fail any attempt to open a socket for the duration of the test (I-014)."""
    original = socket.socket

    class Blocked(socket.socket):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("network access attempted while offline enforcement is active")

    socket.socket = Blocked  # type: ignore[misc,assignment]
    try:
        yield
    finally:
        socket.socket = original  # type: ignore[misc]
