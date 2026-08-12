"""`analyze` on real evaluation output (§14 integration + contract tiers).

Covers R-005, R-012, B-004, B-015, B-018, B-022, B-023, and the invariants that
decide whether the published artifact means anything: purity of the analysis
(I-018), snapshot completeness (I-020), protocol uniformity (I-021),
aggregate-equals-clips under the bootstrap (I-024), hypotheses binding (I-025),
and single-writer compaction (I-027).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest

from audio_data_value.adapters import results as results_io
from audio_data_value.errors import HypothesesBindingError, ProtocolMismatchError
from audio_data_value.pipeline import analyze as analyze_stage
from audio_data_value.runtime.paths import Workspace

from .conftest import context_for, write_manifest

pytestmark = pytest.mark.slow

REQUIRED_ANALYSIS_FILES = (
    "dose_response.parquet",
    "dose_response.csv",
    "powerlaw_fits.parquet",
    "clean_hour_equivalence.parquet",
    "clean_hour_equivalence.csv",
    "hypothesis_verdicts.parquet",
    "hypothesis_verdicts.md",
    "summary.md",
)


@pytest.fixture
def analyzed(built: Any, tmp_path: Path) -> Any:
    """A private copy of the built workspace *and* of its hypotheses file.

    Several tests here edit `HYPOTHESES.md` to exercise B-015/B-018. The
    committed fixture must never be the thing they edit, so the copy owns its own
    hypotheses path; the declared `blob_sha256` still matches because the bytes
    are identical.
    """
    import copy

    from audio_data_value.manifest import load_manifest

    root = tmp_path / "ws"
    shutil.copytree(built.ws.root, root, symlinks=True)
    hypotheses = tmp_path / built.man.hypotheses_path.name
    shutil.copy2(built.man.hypotheses_path, hypotheses)

    raw = copy.deepcopy(yaml_of(built))
    raw["workspace_root"] = str(root)
    raw["hypotheses"]["path"] = str(hypotheses)
    man = load_manifest(write_manifest(raw, tmp_path / "experiments.copy.yaml"))
    ctx = context_for(man)
    assert ctx.man.hypotheses_path == hypotheses
    return ctx


def yaml_of(ctx: Any) -> dict[str, Any]:
    import yaml

    loaded = yaml.safe_load(ctx.man.path.read_text())
    assert isinstance(loaded, dict)
    return loaded


def analysis_files(ws: Workspace) -> set[str]:
    return {str(p.relative_to(ws.analysis)) for p in ws.analysis.rglob("*") if p.is_file()}


# --- R-005, B-022 -----------------------------------------------------------


def test_analyze_writes_every_required_artifact(analyzed: Any) -> None:
    """R-005, R-012, B-022: tables, fits, figures, verdicts, and the snapshot."""
    summary = analyze_stage.run(analyzed)
    ws = analyzed.ws
    assert summary.n_rows > 0
    assert summary.analysis_dir == ws.analysis
    assert summary.published_dir == ws.published

    present = analysis_files(ws)
    for name in REQUIRED_ANALYSIS_FILES:
        assert name in present, name
    # one dose-response figure per axis per test set, in both formats (R-005)
    for axis in analyzed.man.m.axes:
        for test_set in analyzed.man.m.eval_protocol.test_sets:
            for ext in ("png", "svg"):
                assert f"dose_response_{axis}__{test_set}.{ext}" in present

    dose = pd.read_parquet(ws.analysis / "dose_response.parquet")
    for column in ("axis", "level", "hours", "test_set", "wer", "ci_low_pct", "ci_high_pct"):
        assert column in dose.columns, column
    assert (dose["ci_low_pct"] <= dose["wer_pct"] + 1e-9).all()
    assert (dose["wer_pct"] <= dose["ci_high_pct"] + 1e-9).all()

    # the derived convenience view is written by `analyze` alone (I-027)
    assert ws.results_view.exists()
    view = pd.read_parquet(ws.results_view)
    assert len(view) == summary.n_rows
    assert "POST-HOC" not in (ws.analysis / "summary.md").read_text()


def test_published_snapshot(analyzed: Any) -> None:
    """B-022, I-020: the snapshot holds its exact inputs plus verifiable checksums."""
    summary = analyze_stage.run(analyzed)
    published = analyzed.ws.published

    rows = sorted(p.name for p in (published / "rows").glob("*.parquet"))
    clips = sorted(p.name for p in (published / "clips").glob("*.parquet"))
    assert rows and rows == sorted(p.name for p in results_io.list_row_files(analyzed.ws))
    assert clips == sorted(p.name for p in results_io.list_clip_files(analyzed.ws))
    assert len(rows) == summary.n_keys

    assert (published / analyzed.man.path.name).exists()
    assert (published / "HYPOTHESES.smoke.md").exists()
    provenance = json.loads((published / "provenance.json").read_text())
    for field in ("git_sha", "experiment_hash", "eval_protocol_hash", "recipe_hash", "post_hoc"):
        assert field in provenance, field
    assert provenance["experiment_hash"] == analyzed.man.experiment_hash
    assert provenance["post_hoc"] is False

    # MC-13: every recorded digest matches the bytes actually published
    lines = (published / "MANIFEST.sha256").read_text().strip().splitlines()
    assert lines
    for line in lines:
        digest, _, rel = line.partition("  ")
        target = published / rel
        assert target.exists(), rel
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, rel
    listed = {line.split("  ", 1)[1] for line in lines}
    on_disk = {
        str(p.relative_to(published))
        for p in published.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    }
    assert listed == on_disk, "the snapshot manifest must cover every published file"


def test_published_snapshot_is_compressed(analyzed: Any) -> None:
    """RSK-14: clip payloads are zstd-compressed Parquet, which is what keeps the
    committed snapshot inside its size budget.

    The fixture publishes four clips per file, so per-file Parquet overhead
    dominates and no useful bytes-per-clip figure can be extrapolated from it; the
    real budget is checked against whatever the repository actually commits
    (`test_published_snapshot_size` in the hygiene suite) and by MC-09.
    """
    analyze_stage.run(analyzed)
    published_clips = sorted((analyzed.ws.published / "clips").glob("*.parquet"))
    assert published_clips
    for path in published_clips:
        meta = pq.ParquetFile(path).metadata
        codecs = {
            meta.row_group(g).column(c).compression
            for g in range(meta.num_row_groups)
            for c in range(meta.num_columns)
        }
        assert codecs <= {"ZSTD"}, f"{path.name}: {codecs}"


# --- I-018, I-020 -----------------------------------------------------------


def test_analyze_pure(analyzed: Any) -> None:
    """I-018: `results/analysis/` is a pure function of its inputs — regenerating is stable."""
    analyze_stage.run(analyzed)
    first = {
        name: (analyzed.ws.analysis / name).read_bytes()
        for name in analysis_files(analyzed.ws)
        if name.endswith(".parquet")
    }
    analyze_stage.run(analyzed)
    second = {
        name: (analyzed.ws.analysis / name).read_bytes()
        for name in analysis_files(analyzed.ws)
        if name.endswith(".parquet")
    }
    assert set(first) == set(second)
    for name in first:
        # the bootstrap is seeded from experiment_hash, so backing data is byte-stable
        assert first[name] == second[name], name


def test_regenerate_from_published(analyzed: Any, tmp_path: Path) -> None:
    """I-020, MC-11: the analysis regenerates from `results/published/` and nothing else."""
    import copy

    from audio_data_value.manifest import load_manifest

    analyze_stage.run(analyzed)
    original = {
        name: (analyzed.ws.analysis / name).read_bytes()
        for name in analysis_files(analyzed.ws)
        if name.endswith(".parquet")
    }

    # a clean workspace holding only what the repo commits
    clone_root = tmp_path / "clone"
    clone = Workspace(clone_root)
    clone.rows_dir.mkdir(parents=True)
    clone.clips_dir.mkdir(parents=True)
    for name in ("rows", "clips"):
        for src in (analyzed.ws.published / name).glob("*.parquet"):
            shutil.copy2(src, (clone.rows_dir if name == "rows" else clone.clips_dir) / src.name)

    raw = copy.deepcopy(yaml_of(analyzed))
    raw["workspace_root"] = str(clone_root)
    man = load_manifest(write_manifest(raw, tmp_path / "experiments.clone.yaml"))
    ctx = context_for(man)
    summary = analyze_stage.run(ctx)

    assert summary.n_rows > 0
    assert not summary.unpaired
    regenerated = {
        name: (clone.analysis / name).read_bytes()
        for name in analysis_files(clone)
        if name.endswith(".parquet")
    }
    assert set(regenerated) == set(original)
    for name in original:
        assert regenerated[name] == original[name], name


def test_bootstrap_from_real_eval(analyzed: Any) -> None:
    """I-024, D-06: intervals are computed from the per-clip dataset, not from aggregates."""
    analyze_stage.run(analyzed)
    dose = pd.read_parquet(analyzed.ws.analysis / "dose_response.parquet")
    assert not dose.empty
    assert dose["n_clips"].gt(0).all(), "a clip bootstrap needs per-clip rows"
    assert (dose["ci_high_pct"] - dose["ci_low_pct"] >= 0).all()
    # the point estimate is the aggregate WER of the same keys, in percent
    assert (dose["wer_pct"] - dose["wer"] * 100.0).abs().max() < 1e-6

    verdicts = pd.read_parquet(analyzed.ws.analysis / "hypothesis_verdicts.parquet")
    assert not verdicts.empty
    for column in ("hyp_id", "estimate", "ci_low", "ci_high", "verdict", "negligible", "post_hoc"):
        assert column in verdicts.columns, column
    assert set(verdicts["verdict"]) <= {"supported", "refuted", "inconclusive"}
    assert not verdicts["post_hoc"].any()


# --- B-004 -----------------------------------------------------------------


def test_analyze_missing_runs(analyzed: Any) -> None:
    """B-004: missing keys are listed explicitly, exit 0, and never interpolated."""
    victim = sorted(results_io.list_row_files(analyzed.ws))[0]
    cell_id, replicate, test_set = results_io.decode_key(victim.stem)
    victim.unlink()
    analyzed.ws.clip_file(cell_id, replicate, test_set).unlink()

    summary = analyze_stage.run(analyzed)
    assert summary.missing == [f"{cell_id}/r{replicate}/{test_set}"]
    text = summary.render()
    assert cell_id in text or "missing" in text
    # outputs still exist for the completed runs, with no row for the missing key
    dose = pd.read_parquet(analyzed.ws.analysis / "dose_response.parquet")
    assert not dose.empty
    assert f"{cell_id}/r{replicate}/{test_set}" in (analyzed.ws.analysis / "summary.md").read_text()


def test_analyze_reports_an_unpaired_row(analyzed: Any) -> None:
    """§12: a row with no clip file is dropped with a named warning, not silently used."""
    victim = sorted(results_io.list_clip_files(analyzed.ws))[0]
    cell_id, replicate, test_set = results_io.decode_key(victim.stem)
    victim.unlink()

    summary = analyze_stage.run(analyzed)
    assert summary.unpaired == [f"{cell_id}/r{replicate}/{test_set}"]
    assert any("clip_bootstrap_unavailable" in w for w in summary.warnings)


def test_analyze_with_no_rows_writes_nothing(manifest_factory: Any) -> None:
    """B-004 at the limit: no results at all is a warning, not a crash or a fake table."""
    from .test_integration_train_eval import minimal_trainable

    ctx = context_for(manifest_factory(minimal_trainable))
    summary = analyze_stage.run(ctx)
    assert summary.n_rows == 0
    assert summary.missing
    assert any("run `eval` first" in w for w in summary.warnings)
    assert not ctx.ws.analysis.exists()


# --- B-015, B-018, I-025 ---------------------------------------------------


def test_analyze_no_hypotheses(analyzed: Any) -> None:
    """B-015: an absent hypotheses file omits only the verdict table."""
    analyzed.man.hypotheses_path.rename(analyzed.man.hypotheses_path.with_suffix(".moved"))
    summary = analyze_stage.run(analyzed)
    assert summary.verdicts == 0
    assert any("omitted" in w for w in summary.warnings)
    present = analysis_files(analyzed.ws)
    assert "dose_response.parquet" in present
    assert "hypothesis_verdicts.parquet" not in present


def test_analyze_unparseable_hypotheses(manifest_factory: Any, tmp_path: Path) -> None:
    """B-015: an unparseable hypotheses file is a warning, not a failure.

    The binding check (B-018) fires before the parse, so the rows must have been
    produced under this very blob; the whole chain therefore runs against it.
    """
    from audio_data_value.pipeline import evaluate as eval_stage
    from audio_data_value.pipeline import perturb as perturb_stage
    from audio_data_value.pipeline import prepare as prepare_stage
    from audio_data_value.pipeline import train as train_stage

    from .test_integration_train_eval import minimal_trainable

    broken = tmp_path / "HYPOTHESES.broken.md"
    broken.write_text("# not a hypotheses document\n\nno yaml block here\n")

    def mutate(raw: dict[str, Any]) -> None:
        minimal_trainable(raw)
        raw["hypotheses"]["path"] = str(broken)
        raw["hypotheses"]["blob_sha256"] = hashlib.sha256(broken.read_bytes()).hexdigest()

    ctx = context_for(manifest_factory(mutate, name="experiments.broken.yaml"))
    prepare_stage.run(ctx)
    perturb_stage.run(ctx)
    train_stage.run(ctx)
    eval_stage.run(ctx)

    summary = analyze_stage.run(ctx)
    assert summary.verdicts == 0
    assert any("omitted" in w or "parse" in w for w in summary.warnings)
    assert "dose_response.parquet" in analysis_files(ctx.ws)
    assert "hypothesis_verdicts.parquet" not in analysis_files(ctx.ws)


def test_hypotheses_binding(analyzed: Any) -> None:
    """B-018, I-025: changed hypotheses refuse analysis unless `--post-hoc`, which stamps."""
    path = analyzed.man.hypotheses_path
    path.write_text(path.read_text() + "\n<!-- edited after the results existed -->\n")

    with pytest.raises(HypothesesBindingError) as exc:
        analyze_stage.run(analyzed)
    message = str(exc.value)
    assert analyzed.man.hypotheses_hash[:12] in message or "hypotheses_hash" in message
    assert "--post-hoc" in message
    assert not analyzed.ws.analysis.exists(), "B-018: no analysis is written on refusal"

    summary = analyze_stage.run(analyzed, post_hoc=True)
    assert summary.post_hoc
    assert analyze_stage.POST_HOC_STAMP in (analyzed.ws.analysis / "summary.md").read_text()
    assert (
        analyze_stage.POST_HOC_STAMP
        in (analyzed.ws.analysis / "hypothesis_verdicts.md").read_text()
    )
    verdicts = pd.read_parquet(analyzed.ws.analysis / "hypothesis_verdicts.parquet")
    assert verdicts["post_hoc"].all()
    assert json.loads((analyzed.ws.published / "provenance.json").read_text())["post_hoc"] is True


def test_hypotheses_readonly(analyzed: Any) -> None:
    """I-004: `analyze` never edits `HYPOTHESES.md`."""
    path = analyzed.man.hypotheses_path
    before = path.read_bytes()
    analyze_stage.run(analyzed)
    assert path.read_bytes() == before


# --- B-023 -----------------------------------------------------------------


def test_analyze_rejects_mixed_protocols(analyzed: Any) -> None:
    """B-023, I-021: rows from two protocols are never combined."""
    victim = sorted(results_io.list_row_files(analyzed.ws))[0]
    frame = pq.read_table(victim).to_pandas()
    frame["eval_protocol_hash"] = "0" * 64
    pq.write_table(
        __import__("pyarrow").Table.from_pandas(
            frame, schema=results_io.ROW_SCHEMA, preserve_index=False
        ),
        victim,
        compression=results_io.COMPRESSION,
    )

    with pytest.raises(ProtocolMismatchError) as exc:
        analyze_stage.run(analyzed)
    message = str(exc.value)
    assert "eval_protocol_hash" in message
    assert "0" * 64 in message
    assert not analyzed.ws.analysis.exists()


# --- I-027 -----------------------------------------------------------------


def test_compaction_single_writer_view_matches_rows(analyzed: Any) -> None:
    """I-027: `results.parquet` is derived, regenerable, and never an input."""
    analyze_stage.run(analyzed)
    view = pd.read_parquet(analyzed.ws.results_view)
    rows = results_io.read_rows(results_io.list_row_files(analyzed.ws))
    assert len(view) == len(rows)
    keys = sorted(zip(view["cell_id"], view["replicate"], view["test_set"], strict=True))
    assert keys == sorted(zip(rows["cell_id"], rows["replicate"], rows["test_set"], strict=True))
    # seeds survive compaction exactly (R-010)
    assert view["train_seed"].dtype.kind in "ui"

    # deleting the derived view costs nothing: the next analyze rebuilds it
    analyzed.ws.results_view.unlink()
    analyze_stage.run(analyzed)
    assert analyzed.ws.results_view.exists()
    rebuilt = pd.read_parquet(analyzed.ws.results_view)
    assert len(rebuilt) == len(view)
