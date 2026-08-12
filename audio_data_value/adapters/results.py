"""The results substrate (D-16, I-005, I-013, I-024, I-027).

Two writers compacting a shared Parquet file lose rows, so there is no shared
writer: every evaluation owns exactly two key-encoded files, written once,
atomically, as a pair. `results/results.parquet` is a *derived convenience
view* produced only by `analyze` under a global lock, and nothing ever reads it
as authoritative.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..domain.scoring import CLIP_COLUMNS
from ..errors import PreconditionError, RuntimeFailureError
from ..runtime.atomic import atomic_path
from ..runtime.paths import Workspace

ROW_COLUMNS = (
    "cell_id",
    "axis",
    "level",
    "hours",
    "hours_actual",
    "replicate",
    "test_set",
    "wer",
    "cer",
    "n_clips",
    "n_ref_words",
    "n_ref_chars",
    "n_steps",
    "n_empty_refs",
    "perturb_seed",
    "train_seed",
    "recipe_hash",
    "eval_protocol_hash",
    "experiment_hash",
    "hypotheses_hash",
    "git_sha",
    "package_versions",
    "device",
    "wall_clock_s",
    "device_hours",
    "evaluated_at",
)

COMPRESSION = "zstd"

#: Explicit schemas, because inference is not a contract. A `derive_seed` value
#: spans the whole unsigned 64-bit range, so pyarrow infers `int64` for the
#: values that happen to fit and `uint64` for the rest. Concatenating files with
#: those two schemas promotes the column to `float64`, which silently rounds a
#: 19-digit seed and makes the audit trail (R-010, I-023) ambiguous. Pinning the
#: type keeps every key's provenance exact and makes the schema assertable.
ROW_SCHEMA = pa.schema(
    [
        ("cell_id", pa.string()),
        ("axis", pa.string()),
        ("level", pa.string()),
        ("hours", pa.float64()),
        ("hours_actual", pa.float64()),
        ("replicate", pa.int32()),
        ("test_set", pa.string()),
        ("wer", pa.float64()),
        ("cer", pa.float64()),
        ("n_clips", pa.int64()),
        ("n_ref_words", pa.int64()),
        ("n_ref_chars", pa.int64()),
        ("n_steps", pa.int64()),
        ("n_empty_refs", pa.int64()),
        ("perturb_seed", pa.uint64()),
        ("train_seed", pa.uint64()),
        ("recipe_hash", pa.string()),
        ("eval_protocol_hash", pa.string()),
        ("experiment_hash", pa.string()),
        ("hypotheses_hash", pa.string()),
        ("git_sha", pa.string()),
        ("package_versions", pa.string()),
        ("device", pa.string()),
        ("wall_clock_s", pa.float64()),
        ("device_hours", pa.float64()),
        ("evaluated_at", pa.string()),
    ]
)

CLIP_SCHEMA = pa.schema(
    [
        ("clip_id", pa.string()),
        ("n_ref_words", pa.int64()),
        ("sub", pa.int64()),
        ("del", pa.int64()),
        ("ins", pa.int64()),
        ("hit", pa.int64()),
        ("n_ref_chars", pa.int64()),
        ("csub", pa.int64()),
        ("cdel", pa.int64()),
        ("cins", pa.int64()),
        ("chit", pa.int64()),
        ("reference", pa.string()),
        ("hypothesis", pa.string()),
    ]
)

assert tuple(ROW_SCHEMA.names) == ROW_COLUMNS
assert tuple(CLIP_SCHEMA.names) == CLIP_COLUMNS


class ResultsExistError(PreconditionError):
    """Refusing to overwrite an already-written result key (I-013)."""


def _write_parquet(target: Path, table: pa.Table) -> None:
    with atomic_path(target, suffix=".parquet.tmp") as tmp:
        pq.write_table(table, tmp, compression=COMPRESSION)


def write_pair(
    ws: Workspace,
    cell_id: str,
    replicate: int,
    test_set: str,
    clip_rows: Sequence[Mapping[str, Any]],
    row: Mapping[str, Any],
    force: bool = False,
) -> tuple[Path, Path]:
    """Commit the clip file and the aggregate row as one write-once pair.

    The clip file lands first and the row file last, both by ``os.replace``, so
    an interruption leaves the key either fully present or fully absent as far
    as any reader is concerned: `analyze` only ever consumes keys whose *row*
    file exists, and drops a clip file with no row with a named warning.
    """
    clip_path = ws.clip_file(cell_id, replicate, test_set)
    row_path = ws.row_file(cell_id, replicate, test_set)
    if not force and (clip_path.exists() or row_path.exists()):
        raise ResultsExistError(
            f"results for ({cell_id}, r{replicate}, {test_set}) already exist at "
            f"{row_path.name}; result files are write-once (I-013). Re-run with --force "
            "to replace them deliberately."
        )
    missing = [c for c in CLIP_COLUMNS if clip_rows and c not in clip_rows[0]]
    if missing:
        raise RuntimeFailureError(f"clip rows are missing required columns: {missing}")

    clip_table = pa.Table.from_pandas(
        pd.DataFrame(list(clip_rows), columns=list(CLIP_COLUMNS)),
        schema=CLIP_SCHEMA,
        preserve_index=False,
    )
    row_table = pa.Table.from_pandas(
        pd.DataFrame([dict(row)], columns=list(ROW_COLUMNS)),
        schema=ROW_SCHEMA,
        preserve_index=False,
    )
    _write_parquet(clip_path, clip_table)
    _write_parquet(row_path, row_table)
    return clip_path, row_path


def has_result(ws: Workspace, cell_id: str, replicate: int, test_set: str) -> bool:
    return ws.row_file(cell_id, replicate, test_set).exists()


def read_rows(paths: Iterable[Path]) -> pd.DataFrame:
    frames = [pq.read_table(p).to_pandas() for p in paths]
    if not frames:
        return pd.DataFrame(columns=list(ROW_COLUMNS))
    combined: pd.DataFrame = pd.concat(frames, ignore_index=True)
    return combined


def read_clips(paths: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pq.read_table(path).to_pandas()
        cell_id, replicate, test_set = decode_key(path.stem)
        frame["cell_id"] = cell_id
        frame["replicate"] = replicate
        frame["test_set"] = test_set
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=[*CLIP_COLUMNS, "cell_id", "replicate", "test_set"])
    combined: pd.DataFrame = pd.concat(frames, ignore_index=True)
    return combined


def decode_key(stem: str) -> tuple[str, int, str]:
    cell_id, _, rest = stem.partition("__r")
    replicate_str, _, test_set = rest.partition("__")
    return cell_id, int(replicate_str), test_set


def list_row_files(ws: Workspace) -> list[Path]:
    if not ws.rows_dir.exists():
        return []
    return sorted(ws.rows_dir.glob("*.parquet"))


def list_clip_files(ws: Workspace) -> list[Path]:
    if not ws.clips_dir.exists():
        return []
    return sorted(ws.clips_dir.glob("*.parquet"))


def compact(ws: Workspace, row_files: Sequence[Path]) -> Path:
    """Rebuild `results/results.parquet` from the write-once rows (I-027).

    Callers must already hold `results/.lock`; `analyze` is the sole writer.
    """
    frame = read_rows(row_files)
    frame = frame.sort_values(["cell_id", "replicate", "test_set"]).reset_index(drop=True)
    _write_parquet(ws.results_view, pa.Table.from_pandas(frame, preserve_index=False))
    return ws.results_view
