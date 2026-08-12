"""The startup smoke chain (§14 smoke tier, R-009, B-005).

Runs the five subcommands through the real console entry point, in a subprocess,
against the shipped smoke manifest and the vendored fixture corpus — the same
command a reader of the README would type on a clean checkout. Asserted under a
900 s budget; R-009's own budget is 15 min on CPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.slow, pytest.mark.smoke]

STAGES = ("prepare", "perturb", "train", "eval", "analyze")
BUDGET_S = 900.0


def run_stage(stage: str, cwd: Path, manifest: Path) -> tuple[float, str]:
    """Invoke one stage exactly as the CLI contract documents it."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_data_value.cli",
            stage,
            "--manifest",
            str(manifest),
            "--smoke",
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    elapsed = time.perf_counter() - started
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"{stage} exited {proc.returncode}:\n{combined[-4000:]}"
    return elapsed, combined


def test_smoke_chain(tmp_path: Path, repo_root: Path) -> None:
    """R-009, B-005: all five subcommands end to end, printing `SMOKE OK`, offline."""
    # a workspace outside the repo, so the chain cannot touch committed state
    manifest_path = tmp_path / "experiments.smoke.yaml"
    raw = yaml.safe_load((repo_root / "experiments.smoke.yaml").read_text())
    raw["workspace_root"] = str(tmp_path / "smoke-ws")
    raw["hypotheses"]["path"] = str(repo_root / raw["hypotheses"]["path"])
    for split in raw["splits"].values():
        if split["source"]["kind"] == "local":
            split["source"]["path"] = str(repo_root / split["source"]["path"])
    raw["model"]["local_dir"] = str(repo_root / raw["model"]["local_dir"])
    manifest_path.write_text(yaml.safe_dump(raw, sort_keys=False))

    timings: dict[str, float] = {}
    for stage in STAGES:
        elapsed, output = run_stage(stage, tmp_path, manifest_path)
        timings[stage] = elapsed
        assert "SMOKE OK" in output, f"{stage} did not print SMOKE OK:\n{output[-2000:]}"
        assert f"stage={stage}" in output
    total = sum(timings.values())
    assert total < BUDGET_S, f"smoke chain took {total:.1f}s (budget {BUDGET_S:.0f}s): {timings}"

    # the chain actually produced the artifacts the definition of done names
    ws = Path(raw["workspace_root"])
    assert (ws / "data" / "pools").is_dir()
    assert list((ws / "data" / "cells").iterdir())
    assert list((ws / "runs").iterdir())
    rows = sorted((ws / "results" / "rows").glob("*.parquet"))
    clips = sorted((ws / "results" / "clips").glob("*.parquet"))
    assert rows and len(rows) == len(clips)
    analysis = ws / "results" / "analysis"
    for name in ("dose_response.parquet", "clean_hour_equivalence.parquet", "summary.md"):
        assert (analysis / name).exists(), name
    assert list(analysis.glob("*.png")) and list(analysis.glob("*.svg"))
    assert (ws / "results" / "published" / "MANIFEST.sha256").exists()
    assert (ws / "results" / "results.parquet").exists()

    print(f"smoke chain: {total:.1f}s " + " ".join(f"{k}={v:.1f}s" for k, v in timings.items()))


def test_smoke_chain_is_resumable(tmp_path: Path, repo_root: Path) -> None:
    """R-006, B-003: re-running the whole chain is cheap and changes no result bytes."""
    manifest_path = tmp_path / "experiments.smoke.yaml"
    raw = yaml.safe_load((repo_root / "experiments.smoke.yaml").read_text())
    raw["workspace_root"] = str(tmp_path / "smoke-ws")
    raw["hypotheses"]["path"] = str(repo_root / raw["hypotheses"]["path"])
    for split in raw["splits"].values():
        if split["source"]["kind"] == "local":
            split["source"]["path"] = str(repo_root / split["source"]["path"])
    raw["model"]["local_dir"] = str(repo_root / raw["model"]["local_dir"])
    manifest_path.write_text(yaml.safe_dump(raw, sort_keys=False))

    for stage in STAGES:
        run_stage(stage, tmp_path, manifest_path)
    ws = Path(raw["workspace_root"])
    before = {p.name: p.read_bytes() for p in sorted((ws / "results" / "rows").glob("*.parquet"))}
    assert before

    for stage in STAGES:
        _, output = run_stage(stage, tmp_path, manifest_path)
        assert "SMOKE OK" in output
    after = {p.name: p.read_bytes() for p in sorted((ws / "results" / "rows").glob("*.parquet"))}
    assert after == before, "a re-run must not rewrite a completed result key (I-013)"


def test_smoke_chain_refuses_a_missing_upstream_stage(tmp_path: Path, repo_root: Path) -> None:
    """B-002: `train` before `perturb` refuses with exit 2 and names the fix."""
    manifest_path = tmp_path / "experiments.smoke.yaml"
    raw = yaml.safe_load((repo_root / "experiments.smoke.yaml").read_text())
    raw["workspace_root"] = str(tmp_path / "smoke-ws")
    raw["hypotheses"]["path"] = str(repo_root / raw["hypotheses"]["path"])
    for split in raw["splits"].values():
        if split["source"]["kind"] == "local":
            split["source"]["path"] = str(repo_root / split["source"]["path"])
    raw["model"]["local_dir"] = str(repo_root / raw["model"]["local_dir"])
    manifest_path.write_text(yaml.safe_dump(raw, sort_keys=False))

    run_stage("prepare", tmp_path, manifest_path)  # deliberately no perturb
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_data_value.cli",
            "train",
            "--manifest",
            str(manifest_path),
            "--smoke",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    combined = proc.stdout + proc.stderr
    assert "audio-data-value perturb" in combined
    assert "SMOKE OK" not in combined


def test_entry_point_runs() -> None:
    """B-005: the documented entry point is importable and reports its version.

    `shutil.which("audio-data-value")` is deliberately not asserted: the console
    script exists only in an installed environment, while the module entry point
    is what a clean checkout can always run.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "audio_data_value.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "audio-data-value" in proc.stdout
