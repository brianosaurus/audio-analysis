"""`perturb` on the vendored fixture corpus (§14 integration tier).

Covers R-002, R-008, R-011, B-011, and the invariants that decide whether the
axes measure what they claim: order-independence (I-007), achieved SNR measured
post-write (I-012), the corpus edit budget and alignment replay (I-015), and
replicate isolation (I-023).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from audio_data_value.adapters import audio as au
from audio_data_value.domain import labelnoise, qc
from audio_data_value.domain.labelnoise import tokenize
from audio_data_value.pipeline import context as ctx_mod
from audio_data_value.pipeline import perturb as perturb_stage
from audio_data_value.pipeline import prepare as prepare_stage
from audio_data_value.pipeline.corpus import read_transcripts, read_unit_manifest
from audio_data_value.runtime import markers
from audio_data_value.runtime.atomic import read_jsonl

from .conftest import context_for, reduce_grid

pytestmark = pytest.mark.slow

SNR_TOLERANCE_DB = 1.0
TOLERANCE_PP = 0.005  # I-015(a) at corpus scope


def acoustic_only(raw: dict[str, Any]) -> None:
    """Keep every acoustic level so each codec path is exercised (I-012, MC-15)."""
    reduce_grid(raw)
    raw["axes"].pop("label_noise", None)
    raw["axes"]["acoustic"]["levels"] = [
        lv for lv in raw["axes"]["acoustic"]["levels"] if lv["id"] in {"snr5", "mp3_32k", "ds8k"}
    ]


def label_noise_replicates(raw: dict[str, Any], n: int = 3) -> None:
    """A label-noise cell with several replicates: the AR-001 collision case."""
    reduce_grid(raw)
    raw["axes"].pop("acoustic", None)
    raw["axes"]["label_noise"]["replicates"] = {"0.002": n}


def instance_digest(path: Path, strip: Path | None = None) -> str:
    """Digest an instance's outputs, excluding the marker and the lock file.

    ``strip`` factors out a workspace root: instance manifests record absolute
    `audio_path` values, so two workspaces at different roots are comparable only
    once the root is removed.
    """
    parts = []
    for item in sorted(path.rglob("*")):
        if not item.is_file() or item.name in {"_COMPLETE", ".lock"}:
            continue
        raw = item.read_bytes()
        if strip is not None:
            raw = raw.replace(str(strip).encode(), b"<WORKSPACE>")
        parts.append(f"{item.relative_to(path)}:{hashlib.sha256(raw).hexdigest()}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


# --- B-011 -----------------------------------------------------------------


def test_perturb_integration(built: Any) -> None:
    """B-011, R-002, R-008: an instance per (cell, replicate), skipped when complete."""
    ctx = built
    summary = perturb_stage.run(ctx)
    assert not summary.failures
    trained = [r for r in ctx.man.runs() if r.cell.train]
    assert len(summary.instances) == len(trained)
    assert all(row.skipped for row in summary.instances), "a complete instance must be skipped"

    text = summary.render()
    for row in summary.instances:
        assert row.cell_id in text
        instance = ctx.ws.instance(row.cell_id, row.replicate)
        assert markers.is_complete(instance)
        assert (instance / "manifest.jsonl").exists()
        assert (instance / "transcripts.jsonl").exists()
        assert (instance / "qc.parquet").exists()  # R-008: QC per instance
        clips = read_unit_manifest(instance / "manifest.jsonl")
        assert clips
        assert set(read_transcripts(instance / "transcripts.jsonl")) == {c.clip_id for c in clips}


def test_reference_only_instances_materialise_no_audio(built: Any) -> None:
    """D-13: only acoustic instances write audio; the rest reference the pool."""
    ctx = built
    seen_kinds = set()
    for run in ctx.man.runs():
        if not run.cell.train:
            continue
        instance = ctx.ws.instance(run.cell_id, run.replicate)
        kind = perturb_stage.instance_kind(run.cell)
        seen_kinds.add(kind)
        has_audio = (instance / "audio").exists()
        assert has_audio == (kind == "acoustic"), f"{run.key} kind={kind}"
        if not has_audio:
            # every clip points back into the immutable pool tree (I-006)
            for clip in read_unit_manifest(instance / "manifest.jsonl"):
                assert ctx.ws.cells not in Path(clip.audio_path).parents
    assert "acoustic" in seen_kinds or "reference" in seen_kinds


# --- I-023 ------------------------------------------------------------------


def test_replicate_isolation(manifest_factory: Any) -> None:
    """I-023, D-15: replicates share no path, no transcript, and no seed."""
    ctx = context_for(manifest_factory(label_noise_replicates))
    prepare_stage.run(ctx)
    summary = perturb_stage.run(ctx)
    assert not summary.failures

    cell = next(c for c in ctx.man.cells() if c.axis == "label_noise")
    assert cell.n_replicates == 3
    paths, transcripts, seeds = [], [], []
    for replicate in range(cell.n_replicates):
        instance = ctx.ws.instance(cell.cell_id, replicate)
        assert markers.is_complete(instance)
        paths.append(instance)
        transcripts.append((instance / "transcripts.jsonl").read_bytes())
        marker = markers.read_marker(instance)
        assert marker is not None
        seeds.append(marker["perturb_seed"])

    assert len(set(paths)) == 3
    assert len(set(seeds)) == 3, "each replicate must draw its own corruption realization"
    assert len(set(transcripts)) == 3, "three realizations collapsed to fewer distinct datasets"
    # ...and each is stable across a rebuild
    before = [instance_digest(p) for p in paths]
    perturb_stage.run(ctx)
    assert [instance_digest(p) for p in paths] == before


# --- I-007 ------------------------------------------------------------------


def test_order_independence(manifest_factory: Any, tmp_path: Path) -> None:
    """I-007: output is independent of worker count and of the resumption point."""

    def base(raw: dict[str, Any]) -> None:
        label_noise_replicates(raw)
        acoustic = raw["axes"].get("acoustic")
        assert acoustic is None  # label-noise only: cheap and still stochastic

    digests: list[dict[str, str]] = []
    for label, workers, partial in (("w1", 1, False), ("w4", 4, False), ("resumed", 2, True)):

        def mutate(raw: dict[str, Any], label: str = label) -> None:
            base(raw)
            raw["workspace_root"] = str(tmp_path / label)

        man = manifest_factory(mutate, name=f"experiments.{label}.yaml")
        ctx = context_for(man)
        object.__setattr__(ctx, "workers", workers)
        prepare_stage.run(ctx)
        cell = next(c for c in man.cells() if c.axis == "label_noise")
        if partial:
            # build one replicate, then let a second invocation finish the rest
            perturb_stage.run(ctx, cell.cell_id, 0)
        perturb_stage.run(ctx)
        digests.append(
            {
                f"r{r}": instance_digest(ctx.ws.instance(cell.cell_id, r), strip=ctx.ws.root)
                for r in range(cell.n_replicates)
            }
        )
    assert digests[0] == digests[1] == digests[2]


# --- I-015, R-011 -----------------------------------------------------------


def test_labelnoise_instance_dose_and_alignment(manifest_factory: Any) -> None:
    """I-015: corpus rate within ±0.5 pp, and `alignment.jsonl` replays exactly (R-011)."""
    ctx = context_for(manifest_factory(label_noise_replicates))
    prepare_stage.run(ctx)
    summary = perturb_stage.run(ctx)
    assert not summary.failures

    cell = next(c for c in ctx.man.cells() if c.axis == "label_noise")
    target = cell.level.rate
    assert target is not None
    for replicate in range(cell.n_replicates):
        instance = ctx.ws.instance(cell.cell_id, replicate)
        rows = list(read_jsonl(instance / "alignment.jsonl"))
        assert rows, "R-011 requires a word-level alignment log"
        corrupted = read_transcripts(instance / "transcripts.jsonl")
        source = {
            c.clip_id: c.transcript
            for c in read_unit_manifest(ctx.ws.pool(str(cell.pool_id)) / "manifest.jsonl")
        }

        by_clip: dict[str, list[Any]] = {}
        for row in rows:
            by_clip.setdefault(str(row["clip_id"]), []).append(row)
        total_words = 0
        edits = 0
        for clip_id, clip_rows in by_clip.items():
            records = [
                labelnoise.AlignmentRecord(
                    int(r["word_index"]), r["original"], r["corrupted"], str(r["op"])
                )
                for r in clip_rows
            ]
            # I-015(b): exact replay of both directions, per clip
            assert labelnoise.replay(records) == tokenize(corrupted[clip_id])
            assert labelnoise.replay_original(records) == tokenize(source[clip_id])
            total_words += sum(1 for r in records if r.op != "ins")
            edits += sum(1 for r in records if r.op != "keep")

        # D-22's guarantee at any corpus size: the edit count is the exact budget.
        assert edits == round(target * total_words), (
            f"replicate {replicate}: {edits} edits over {total_words} words "
            f"is not the exact budget {round(target * total_words)}"
        )
        # I-015(a) at corpus scope. The budget is integral, so the smallest
        # achievable step is 1/total_words; the fixture corpus is far below the
        # ~200 words at which ±0.5 pp becomes arithmetically reachable, and the
        # domain suite pins that case (test_labelnoise_corpus_rate_on_short_clips).
        realised = labelnoise.realised_rate(edits, total_words)
        assert abs(realised - target) <= max(TOLERANCE_PP, 1.0 / total_words), (
            f"replicate {replicate}: realised {realised:.4f} vs target {target:.4f}"
        )
        summary_row = next(
            r for r in summary.instances if r.cell_id == cell.cell_id and r.replicate == replicate
        )
        assert summary_row.realised_rate == pytest.approx(realised, abs=1e-9)


# --- I-012 -----------------------------------------------------------------


def test_snr_post_decode(manifest_factory: Any) -> None:
    """I-012, D-23: achieved SNR is measured by decoding the written file, per codec path."""
    ctx = context_for(manifest_factory(acoustic_only))
    prepare_stage.run(ctx)
    summary = perturb_stage.run(ctx)
    assert not summary.failures

    checked_snr = 0
    for cell in ctx.man.cells():
        if cell.axis != "acoustic":
            continue
        instance = ctx.ws.instance(cell.cell_id, 0)
        frame = ctx_mod.read_qc(instance / "qc.parquet")
        assert len(frame) > 0
        clips = read_unit_manifest(instance / "manifest.jsonl")
        # every acoustic instance materialised its own audio, and it decodes
        for clip in clips:
            decoded = au.read_audio(Path(clip.audio_path))
            assert decoded.samples.size > 0
            if cell.level.sr_hz is not None:
                # ds8k round-trips back to the training rate, band-limited
                assert decoded.sample_rate == au.TARGET_SR

        if cell.level.snr_db is None:
            assert frame["snr_db_achieved"].isna().all()
            continue
        target = cell.level.snr_db
        rows = frame[~frame["snr_undefined"].astype(bool) & frame["snr_db_achieved"].notna()]
        assert len(rows) > 0, f"{cell.cell_id}: no clip with a defined achieved SNR"
        for _, row in rows.iterrows():
            assert abs(float(row["snr_db_achieved"]) - target) <= SNR_TOLERANCE_DB, (
                f"{cell.cell_id}/{row['clip_id']}: achieved {row['snr_db_achieved']} "
                f"vs target {target}"
            )
            checked_snr += 1
        # independent re-measurement of the written bytes (MC-15 in miniature)
        for clip in clips:
            decoded = au.read_audio(Path(clip.audio_path))
            _, undefined = qc.estimate_snr_db(decoded.samples, decoded.sample_rate)
            assert isinstance(undefined, bool)
    assert checked_snr > 0


def test_snr_undefined_clips_are_flagged_and_counted(manifest_factory: Any, tmp_path: Path) -> None:
    """D-23: a silent clip is `snr_undefined`, excluded from I-012, and counted."""
    import shutil

    import numpy as np
    import soundfile as sf

    corpus = tmp_path / "silent-corpus"
    source = Path(str(manifest_factory(acoustic_only).m.splits["mini-train"].source.path))
    shutil.copytree(source, corpus)
    for flac in sorted(corpus.rglob("*.flac")):
        flac.chmod(0o644)
        sf.write(str(flac), np.zeros(8 * 16_000, dtype="float32"), 16_000, format="FLAC")

    def mutate(raw: dict[str, Any]) -> None:
        acoustic_only(raw)
        raw["splits"]["mini-train"]["source"]["path"] = str(corpus)

    ctx = context_for(manifest_factory(mutate, name="experiments.silent.yaml"))
    prepare_stage.run(ctx)
    summary = perturb_stage.run(ctx)
    assert not summary.failures

    cell = next(c for c in ctx.man.cells() if c.axis == "acoustic" and c.level.snr_db is not None)
    frame = ctx_mod.read_qc(ctx.ws.instance(cell.cell_id, 0) / "qc.parquet")
    assert frame["snr_undefined"].astype(bool).any(), "a digitally silent clip has no active speech"
    undefined = frame[frame["snr_undefined"].astype(bool)]
    assert undefined["snr_db_achieved"].isna().all(), "an undefined clip must claim no dose"


# --- resumability -----------------------------------------------------------


def test_perturb_rebuilds_an_interrupted_instance(manifest_factory: Any) -> None:
    """R-006, I-008: an instance without its marker is rebuilt, not trusted."""
    ctx = context_for(manifest_factory(label_noise_replicates))
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)

    cell = next(c for c in ctx.man.cells() if c.axis == "label_noise")
    instance = ctx.ws.instance(cell.cell_id, 0)
    good = instance_digest(instance)
    # simulate a kill between the last write and the marker
    markers.marker_path(instance).unlink()
    (instance / "transcripts.jsonl").write_text('{"clip_id": "junk", "transcript": "JUNK"}\n')

    summary = perturb_stage.run(ctx)
    assert not summary.failures
    assert markers.is_complete(instance)
    assert instance_digest(instance) == good, "the rebuild must reproduce the original bytes"


def test_marker_records_seeds_and_platform(built: Any) -> None:
    """§6, D-10: every instance marker carries the keys later stages bind to."""
    ctx = built
    run = next(r for r in ctx.man.runs() if r.cell.train)
    marker = markers.read_marker(ctx.ws.instance(run.cell_id, run.replicate))
    assert marker is not None
    for field in (
        "experiment_hash",
        "unit_params_hash",
        "replicate",
        "perturb_seed",
        "train_seed",
        "hypotheses_hash",
        "git_sha",
        "package_versions",
        "platform",
        "finished_at",
        "output_count",
        "output_digest",
    ):
        assert field in marker, field
    assert marker["experiment_hash"] == ctx.man.experiment_hash
    assert json.dumps(marker)  # the marker is JSON-serialisable by construction
