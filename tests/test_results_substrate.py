"""The write-once results substrate — D-16, I-005, I-013, I-024, I-027, B-017."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from audio_data_value.adapters import results as results_io
from audio_data_value.domain.scoring import CLIP_COLUMNS, score_clip
from audio_data_value.runtime.locks import unit_lock
from audio_data_value.runtime.paths import Workspace


def clip_rows(n: int = 3) -> list[dict[str, Any]]:
    return [
        score_clip(f"c{i}", "the quick brown fox", "the quick brown ox").to_dict() for i in range(n)
    ]


def row(
    cell_id: str = "cell", replicate: int = 0, test_set: str = "t", **over: Any
) -> dict[str, Any]:
    base: dict[str, Any] = dict.fromkeys(results_io.ROW_COLUMNS, None)
    base.update(
        cell_id=cell_id,
        axis="quantity",
        level="clean",
        hours=5.0,
        hours_actual=5.0,
        replicate=replicate,
        test_set=test_set,
        wer=0.25,
        cer=0.1,
        n_clips=3,
        n_ref_words=12,
        n_ref_chars=60,
        n_steps=1,
        n_empty_refs=0,
        perturb_seed=1,
        train_seed=2,
        recipe_hash="R",
        eval_protocol_hash="P",
        experiment_hash="E",
        hypotheses_hash="H",
        git_sha="g",
        package_versions="{}",
        device="cpu",
        wall_clock_s=1.0,
        device_hours=0.0,
        evaluated_at="2026-08-11T00:00:00+00:00",
    )
    base.update(over)
    return base


def test_clip_results_schema(tmp_path: Path) -> None:
    """B-017: the clip table carries the columns the bootstrap needs (D-16)."""
    ws = Workspace(tmp_path)
    clip_path, row_path = results_io.write_pair(ws, "cell", 0, "t", clip_rows(), row())
    table = pq.read_table(clip_path)
    assert tuple(table.column_names) == CLIP_COLUMNS
    assert table.num_rows == 3
    assert tuple(pq.read_table(row_path).column_names) == results_io.ROW_COLUMNS


def test_results_pairing(tmp_path: Path) -> None:
    """I-013: the clip file and the row file are always written together."""
    ws = Workspace(tmp_path)
    results_io.write_pair(ws, "cell", 0, "t", clip_rows(), row())
    assert ws.clip_file("cell", 0, "t").exists()
    assert ws.row_file("cell", 0, "t").exists()


def test_results_append_only(tmp_path: Path) -> None:
    """I-013: re-eval refuses without --force."""
    ws = Workspace(tmp_path)
    results_io.write_pair(ws, "cell", 0, "t", clip_rows(), row())
    with pytest.raises(results_io.ResultsExistError, match="write-once"):
        results_io.write_pair(ws, "cell", 0, "t", clip_rows(), row())
    results_io.write_pair(ws, "cell", 0, "t", clip_rows(2), row(n_clips=2), force=True)
    assert pq.read_table(ws.clip_file("cell", 0, "t")).num_rows == 2


def test_replicates_never_share_a_result_path(tmp_path: Path) -> None:
    """I-023: two replicates of one cell coexist."""
    ws = Workspace(tmp_path)
    results_io.write_pair(ws, "cell", 0, "t", clip_rows(), row(replicate=0))
    results_io.write_pair(ws, "cell", 1, "t", clip_rows(), row(replicate=1))
    assert len(results_io.list_row_files(ws)) == 2


def _write(tmp: str, replicate: int) -> None:  # pragma: no cover - child process
    ws = Workspace(Path(tmp))
    results_io.write_pair(ws, "cell", replicate, "t", clip_rows(), row(replicate=replicate))


def test_concurrent_eval_union(tmp_path: Path) -> None:
    """AR-004: concurrent evaluators produce the exact union, with no lost updates."""
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_write, args=(str(tmp_path), r)) for r in range(4)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    ws = Workspace(tmp_path)
    row_files = results_io.list_row_files(ws)
    assert len(row_files) == 4
    frame = results_io.compact(ws, row_files)
    assert pq.read_table(frame).num_rows == 4


def test_compaction_single_writer(tmp_path: Path) -> None:
    """I-027: `results.parquet` is derived, written by analyze alone, under the lock."""
    ws = Workspace(tmp_path)
    for replicate in range(3):
        results_io.write_pair(ws, "cell", replicate, "t", clip_rows(), row(replicate=replicate))
    assert not ws.results_view.exists()  # eval never writes it

    with unit_lock(ws.results_lock, "results"):
        results_io.compact(ws, results_io.list_row_files(ws))
    frame = pq.read_table(ws.results_view).to_pandas()
    assert len(frame) == 3
    assert list(frame["replicate"]) == [0, 1, 2]  # deterministic order


def test_read_clips_reattaches_the_key(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    results_io.write_pair(ws, "some-cell", 2, "test-clean", clip_rows(), row(replicate=2))
    frame = results_io.read_clips(results_io.list_clip_files(ws))
    assert set(frame["cell_id"]) == {"some-cell"}
    assert set(frame["replicate"]) == {2}
    assert set(frame["test_set"]) == {"test-clean"}


def test_aggregate_matches_clips(tmp_path: Path) -> None:
    """I-024: the row equals the recomputation from its clip file."""
    from audio_data_value.domain.scoring import aggregate_wer

    ws = Workspace(tmp_path)
    rows = clip_rows(5)
    expected = aggregate_wer(
        sum(r["sub"] for r in rows),
        sum(r["del"] for r in rows),
        sum(r["ins"] for r in rows),
        sum(r["n_ref_words"] for r in rows),
    )
    results_io.write_pair(ws, "cell", 0, "t", rows, row(wer=expected))
    stored = pq.read_table(ws.row_file("cell", 0, "t")).to_pandas().iloc[0]
    recomputed = pq.read_table(ws.clip_file("cell", 0, "t")).to_pandas()
    assert stored["wer"] == pytest.approx(
        aggregate_wer(
            int(recomputed["sub"].sum()),
            int(recomputed["del"].sum()),
            int(recomputed["ins"].sum()),
            int(recomputed["n_ref_words"].sum()),
        )
    )


def test_empty_hypothesis_scores_as_all_deletions() -> None:
    """D-20: an empty hypothesis is legal."""
    score = score_clip("c", "one two three", "")
    assert score.delete == 3 and score.sub == 0 and score.ins == 0
    assert score.n_ref_words == 3


def test_wer_fixtures() -> None:
    """R-004: hand-checked edit counts."""
    score = score_clip("c", "the cat sat on the mat", "the cat sat on a mat")
    assert (score.sub, score.delete, score.ins) == (1, 0, 0)
    score = score_clip("c", "a b c", "a b c d")
    assert (score.sub, score.delete, score.ins) == (0, 0, 1)
    score = score_clip("c", "a b c", "a c")
    assert (score.sub, score.delete, score.ins) == (0, 1, 0)
