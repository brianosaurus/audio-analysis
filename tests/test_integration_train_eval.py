"""`train` and `eval` on the fixture corpus and the tiny fixture model (§14).

Covers R-003, R-004, R-006, R-010, R-013, B-002, B-003, B-012, B-014, B-016,
B-017, B-020, and the invariants that make cross-cell comparison meaningful: the
frozen recipe with no runtime override (I-002, I-026), atomic paired result
writes (I-005, I-013), offline enforcement (I-014), the frozen evaluation
protocol (I-021), and aggregate-equals-clips (I-024).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest

from audio_data_value.adapters import modeling
from audio_data_value.adapters import results as results_io
from audio_data_value.domain import scoring
from audio_data_value.errors import (
    MissingInputError,
    OutOfMemoryFailureError,
    RuntimeFailureError,
)
from audio_data_value.pipeline import evaluate as eval_stage
from audio_data_value.pipeline import perturb as perturb_stage
from audio_data_value.pipeline import prepare as prepare_stage
from audio_data_value.pipeline import train as train_stage
from audio_data_value.runtime import markers

from .conftest import context_for, reduce_grid

pytestmark = pytest.mark.slow


def minimal_trainable(raw: dict[str, Any]) -> None:
    """One trained cell plus the zero-shot baseline: the cheapest train+eval slice."""
    reduce_grid(raw)
    raw["axes"].pop("acoustic", None)
    raw["axes"].pop("label_noise", None)
    raw["eval_protocol"]["test_sets"] = ["mini-test-a"]


def first_trained_run(ctx: Any) -> Any:
    return next(r for r in ctx.man.runs() if r.cell.train)


# --- B-002 -----------------------------------------------------------------


def test_train_guard(manifest_factory: Any) -> None:
    """B-002: `train` refuses a missing instance, names it and the `perturb` command."""
    ctx = context_for(manifest_factory(minimal_trainable))
    prepare_stage.run(ctx)  # deliberately no `perturb`
    run = first_trained_run(ctx)

    with pytest.raises(MissingInputError) as exc:
        train_stage.train_one(ctx, run)
    message = str(exc.value)
    assert str(ctx.ws.instance(run.cell_id, run.replicate)) in message
    assert "audio-data-value perturb" in message
    assert f"--cell {run.cell_id}" in message
    assert f"--replicate {run.replicate}" in message
    # B-002: no run directory is created
    assert not ctx.ws.run_dir(run.cell_id, run.replicate).exists()


def test_guard_message_is_runnable(manifest_factory: Any) -> None:
    """MC-14 in miniature: the command the guard suggests actually unblocks the run."""
    ctx = context_for(manifest_factory(minimal_trainable))
    prepare_stage.run(ctx)
    run = first_trained_run(ctx)
    with pytest.raises(MissingInputError):
        train_stage.train_one(ctx, run)

    # the suggested command, executed through the same entry point the message names
    summary = perturb_stage.run(ctx, run.cell_id, run.replicate)
    assert not summary.failures
    assert train_stage.train_one(ctx, run).n_steps >= 1


# --- I-002, I-026, B-020 ---------------------------------------------------


def test_recipe_identical(built: Any) -> None:
    """I-002: every completed run records the same `recipe_hash` as the manifest."""
    ctx = built
    hashes = set()
    for run in ctx.man.runs():
        if not run.cell.train:
            continue
        marker = markers.read_marker(ctx.ws.run_dir(run.cell_id, run.replicate))
        assert marker is not None
        hashes.add(marker["recipe_hash"])
    assert hashes == {ctx.man.recipe_hash}, "runs disagree on the recipe they trained under"


def test_no_runtime_recipe_override(manifest_factory: Any) -> None:
    """I-026: `recipe_hash` comes from the runtime-resolved recipe, so drift is caught."""
    ctx = context_for(manifest_factory(minimal_trainable))
    resolved = modeling.resolve_recipe(ctx.man.m.recipe, ctx.device)

    # the honest case: the runtime value reproduces the manifest hash
    assert train_stage.assert_recipe_conformity(ctx, resolved) == ctx.man.recipe_hash

    # every knob that could make one run incomparable is checked, not just batch size
    for field, value in (
        ("per_device_batch_size", resolved.per_device_batch_size + 1),
        ("grad_accum", resolved.grad_accum + 1),
        ("lr", resolved.lr * 2),
        ("epochs", resolved.epochs + 1),
        ("gradient_checkpointing", not resolved.gradient_checkpointing),
    ):
        tampered = dataclasses.replace(resolved, **{field: value})
        with pytest.raises(RuntimeFailureError) as exc:
            train_stage.assert_recipe_conformity(ctx, tampered)
        assert "I-002" in str(exc.value) or "I-026" in str(exc.value), field


def test_oom_no_fallback() -> None:
    """B-020: OOM aborts with no fallback, naming the resolved recipe and its hash."""
    from audio_data_value.manifest import Recipe

    resolved = modeling.resolve_recipe(
        Recipe.model_validate(
            {
                "optimizer": "adamw",
                "lr": 1.0e-5,
                "betas": [0.9, 0.999],
                "weight_decay": 0.0,
                "lr_schedule": "linear",
                "warmup_ratio": 0.1,
                "epochs": 2,
                "per_device_batch_size": 8,
                "grad_accum": 2,
                "max_audio_s": 30.0,
                "max_grad_norm": 1.0,
                "label_smoothing": 0.0,
                "gradient_checkpointing": True,
                "precision": {"cuda": "bf16", "mps": "fp32", "cpu": "fp32"},
                "max_label_tokens": 448,
            }
        ),
        "cpu",
    )
    with pytest.raises(OutOfMemoryFailureError) as exc:
        modeling.assert_no_oom_fallback(RuntimeError("CUDA out of memory"), "deadbeef", resolved)
    message = str(exc.value)
    assert "batch=8" in message and "grad_accum=2" in message
    assert "recipe_hash=deadbeef" in message
    assert "no fallback" in message
    assert "experiments.yaml:recipe" in message


# --- B-003, R-006, B-016, R-013 --------------------------------------------


def test_resume_all_stages(manifest_factory: Any) -> None:
    """B-003, R-006: a run without its marker is retrained; a complete one is skipped."""
    ctx = context_for(manifest_factory(minimal_trainable))
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)
    first = train_stage.run(ctx)
    assert first.runs and all(not r.skipped for r in first.runs)

    again = train_stage.run(ctx)
    assert all(r.skipped for r in again.runs), "a complete run must be skipped, not retrained"

    run = first_trained_run(ctx)
    run_dir = ctx.ws.run_dir(run.cell_id, run.replicate)
    markers.marker_path(run_dir).unlink()  # a kill between the last write and the marker
    resumed = train_stage.run(ctx, run.cell_id, run.replicate)
    assert len(resumed.runs) == 1
    assert not resumed.runs[0].skipped
    assert markers.is_complete(run_dir)


def test_checkpoint_pruning_and_ledger(manifest_factory: Any) -> None:
    """B-016, R-013: only the last checkpoint survives, and the ledger records the cost."""
    ctx = context_for(manifest_factory(minimal_trainable))
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)
    summary = train_stage.run(ctx)

    run = first_trained_run(ctx)
    run_dir = ctx.ws.run_dir(run.cell_id, run.replicate)
    stale = run_dir / "checkpoint-000"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "junk.bin").write_bytes(b"stale")
    kept, size_mb = train_stage.prune_checkpoints(run_dir, "last")
    assert not stale.exists()
    assert Path(kept) == ctx.ws.checkpoint_last(run.cell_id, run.replicate)
    assert size_mb > 0

    # R-013 ledger schema
    ledger = json.loads((run_dir / "ledger.json").read_text())
    for field in ("n_steps", "wall_clock_s", "device_hours", "device"):
        assert field in ledger, field
    assert ledger["n_steps"] >= 1
    assert ledger["wall_clock_s"] > 0.0
    assert ledger["device_hours"] >= 0.0
    row = next(r for r in summary.runs if r.cell_id == run.cell_id)
    assert row.n_steps == ledger["n_steps"]
    assert "ckpt_MB" in summary.render()


def test_ledger_schema(built: Any) -> None:
    """R-013: every trained run carries a cost ledger."""
    ctx = built
    for run in ctx.man.runs():
        if not run.cell.train:
            continue
        ledger = json.loads(
            (ctx.ws.run_dir(run.cell_id, run.replicate) / "ledger.json").read_text()
        )
        assert set(ledger) >= {"n_steps", "wall_clock_s", "device_hours", "device"}


# --- I-014 -----------------------------------------------------------------


def test_offline(built: Any, no_network: Any) -> None:
    """I-014: `train`, `eval`, and `analyze` complete with sockets blocked."""
    from audio_data_value.pipeline import analyze as analyze_stage
    from audio_data_value.runtime.offline import OFFLINE_ENV, enforce_offline

    ctx = built
    enforce_offline()
    import os

    for key, value in OFFLINE_ENV.items():
        assert os.environ[key] == value

    # every unit is already complete, so these are the resume paths — which is
    # what a long offline grid actually runs
    assert all(r.skipped for r in train_stage.run(ctx).runs)
    assert eval_stage.run(ctx).skipped > 0
    assert analyze_stage.run(ctx).n_rows > 0


# --- B-012, B-017, I-005, I-013 --------------------------------------------


def test_eval_guard(manifest_factory: Any) -> None:
    """B-012: `eval` refuses a trained cell with no checkpoint and writes nothing."""
    ctx = context_for(manifest_factory(minimal_trainable))
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)  # deliberately no `train`
    run = first_trained_run(ctx)

    with pytest.raises(MissingInputError) as exc:
        eval_stage.require_checkpoint(ctx, run)
    message = str(exc.value)
    assert str(ctx.ws.run_dir(run.cell_id, run.replicate)) in message
    assert "audio-data-value train" in message
    assert not ctx.ws.clips_dir.exists() or not list(ctx.ws.clips_dir.glob("*.parquet"))
    assert not ctx.ws.rows_dir.exists() or not list(ctx.ws.rows_dir.glob("*.parquet"))


def test_zeroshot_needs_no_checkpoint(built: Any) -> None:
    """D-25: the baseline cell is evaluated with no training run, by a declared rule."""
    ctx = built
    baseline = next((r for r in ctx.man.runs() if not r.cell.train), None)
    assert baseline is not None, "the grid declares no `train: false` cell"
    assert eval_stage.require_checkpoint(ctx, baseline) is None
    # `eval` takes a per-run lock, so the directory may exist; what must not
    # exist is a checkpoint or a training marker
    run_dir = ctx.ws.run_dir(baseline.cell_id, baseline.replicate)
    assert not ctx.ws.checkpoint_last(baseline.cell_id, baseline.replicate).exists()
    assert not markers.is_complete(run_dir)
    assert {p.name for p in run_dir.iterdir()} <= {".lock"} if run_dir.exists() else True
    # ...and it still produced result rows
    for test_set in ctx.man.m.eval_protocol.test_sets:
        assert ctx.ws.row_file(baseline.cell_id, baseline.replicate, test_set).exists()


def test_eval_atomicity(built: Any) -> None:
    """I-005, I-013, B-017: the clip file and the row file exist as a pair, write-once."""
    ctx = built
    keys = 0
    for run in ctx.man.runs():
        for test_set in ctx.man.m.eval_protocol.test_sets:
            clip_file = ctx.ws.clip_file(run.cell_id, run.replicate, test_set)
            row_file = ctx.ws.row_file(run.cell_id, run.replicate, test_set)
            assert clip_file.exists() == row_file.exists(), f"unpaired {run.key}/{test_set}"
            keys += clip_file.exists()
    assert keys == len(ctx.man.runs()) * len(ctx.man.m.eval_protocol.test_sets)
    # no temporary files survived
    assert not list(ctx.ws.results.rglob("*.tmp"))
    # I-013: a second eval of the same key is skipped, not rewritten
    before = {p: p.read_bytes() for p in ctx.ws.rows_dir.glob("*.parquet")}
    summary = eval_stage.run(ctx)
    assert summary.skipped == keys
    assert {p: p.read_bytes() for p in ctx.ws.rows_dir.glob("*.parquet")} == before


def test_results_append_only_refuses_a_rewrite(built: Any) -> None:
    """I-013: writing an existing key is refused rather than silently overwritten."""
    ctx = built
    run = ctx.man.runs()[0]
    test_set = ctx.man.m.eval_protocol.test_sets[0]
    row = pq.read_table(ctx.ws.row_file(run.cell_id, run.replicate, test_set)).to_pandas()
    clips = pq.read_table(ctx.ws.clip_file(run.cell_id, run.replicate, test_set)).to_pandas()
    with pytest.raises(results_io.ResultsExistError, match="write-once"):
        results_io.write_pair(
            ctx.ws,
            run.cell_id,
            run.replicate,
            test_set,
            clips.to_dict("records"),
            row.to_dict("records")[0],
        )


# --- R-010, I-021, I-024 ---------------------------------------------------


def test_results_schema(built: Any) -> None:
    """R-010, D-16: every aggregate row carries the full provenance schema."""
    ctx = built
    rows = results_io.read_rows(results_io.list_row_files(ctx.ws))
    assert not rows.empty
    for column in results_io.ROW_COLUMNS:
        assert column in rows.columns, column
    for column in (
        "git_sha",
        "package_versions",
        "device",
        "experiment_hash",
        "manifest_hash" if "manifest_hash" in rows.columns else "experiment_hash",
        "recipe_hash",
        "eval_protocol_hash",
        "hypotheses_hash",
        "perturb_seed",
        "train_seed",
        "wall_clock_s",
    ):
        assert rows[column].notna().all(), column
    # keys are unique (I-013)
    keys = list(zip(rows["cell_id"], rows["replicate"], rows["test_set"], strict=True))
    assert len(keys) == len(set(keys))
    # WER/CER are proportions
    assert ((rows["wer"] >= 0.0) & (rows["wer"] <= 1.0 + 1e-9)).all()
    assert (rows["n_clips"] > 0).all()
    assert (rows["n_ref_words"] > 0).all()


def test_eval_protocol_hash(built: Any) -> None:
    """I-021: one frozen protocol identifies every row, and it matches the manifest."""
    ctx = built
    rows = results_io.read_rows(results_io.list_row_files(ctx.ws))
    assert set(rows["eval_protocol_hash"]) == {ctx.man.eval_protocol_hash}
    assert set(rows["experiment_hash"]) == {ctx.man.experiment_hash}
    assert set(rows["hypotheses_hash"]) == {ctx.man.hypotheses_hash}


def test_aggregate_matches_clips(built: Any) -> None:
    """I-024: the per-clip table is authoritative — every row recomputes from it."""
    ctx = built
    rows = results_io.read_rows(results_io.list_row_files(ctx.ws))
    checked = 0
    for row in rows.itertuples():
        clips = pq.read_table(
            ctx.ws.clip_file(str(row.cell_id), int(row.replicate), str(row.test_set))
        ).to_pandas()
        assert len(clips) == int(row.n_clips)
        wer = scoring.aggregate_wer(
            int(clips["sub"].sum()),
            int(clips["del"].sum()),
            int(clips["ins"].sum()),
            int(clips["n_ref_words"].sum()),
        )
        cer = scoring.aggregate_cer(
            int(clips["csub"].sum()),
            int(clips["cdel"].sum()),
            int(clips["cins"].sum()),
            int(clips["n_ref_chars"].sum()),
        )
        assert wer == pytest.approx(float(row.wer), abs=1e-12)
        assert cer == pytest.approx(float(row.cer), abs=1e-12)
        assert int(clips["n_ref_words"].sum()) == int(row.n_ref_words)
        checked += 1
    assert checked > 0


def test_clip_results_schema(built: Any) -> None:
    """D-16: the authoritative clip table carries the counts a bootstrap needs."""
    ctx = built
    frame = results_io.read_clips(results_io.list_clip_files(ctx.ws))
    for column in results_io.CLIP_COLUMNS:
        assert column in frame.columns, column
    assert {"cell_id", "replicate", "test_set"} <= set(frame.columns)
    counts = ["sub", "del", "ins", "hit", "csub", "cdel", "cins"]
    assert (frame[counts] >= 0).all().all()
    assert (frame["n_ref_words"] > 0).all(), "empty references are excluded (D-20)"
    assert frame["reference"].notna().all()
    assert frame["hypothesis"].notna().all()
    # hits plus errors account for every reference word
    assert (frame["hit"] + frame["sub"] + frame["del"] == frame["n_ref_words"]).all()


# --- B-014 -----------------------------------------------------------------


def test_provenance(built: Any) -> None:
    """B-014, R-010: markers and rows agree on the same provenance values."""
    ctx = built
    rows = results_io.read_rows(results_io.list_row_files(ctx.ws))
    run = first_trained_run(ctx)
    marker = markers.read_marker(ctx.ws.run_dir(run.cell_id, run.replicate))
    assert marker is not None
    assert marker["git_sha"] == ctx.prov.git_sha
    assert set(rows["git_sha"]) == {ctx.prov.git_sha}
    assert marker["experiment_hash"] == ctx.man.experiment_hash
    assert marker["package_versions"]
    assert marker["platform"]
    subset: pd.DataFrame = rows[rows["cell_id"] == run.cell_id]
    assert set(subset["recipe_hash"]) == {marker["recipe_hash"]}
    # exact, not rounded: a 19-digit seed must survive the round trip (R-010)
    assert {int(v) for v in subset["train_seed"]} == {int(marker["train_seed"])}
    assert {int(v) for v in subset["perturb_seed"]} == {int(marker["perturb_seed"])}
