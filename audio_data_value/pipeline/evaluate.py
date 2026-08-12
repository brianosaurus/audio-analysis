"""`eval`: score one run on every declared test set under the frozen protocol.

Covers R-004, R-010, B-012, B-017 and enforces I-001, I-005, I-010, I-013,
I-021, I-024.

The per-clip table is the authoritative output (D-16): aggregate WER cannot
support a clip bootstrap, so the row is *derived* from the clips in the same
pass and both are committed as one write-once pair.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..adapters import audio as au
from ..adapters import modeling
from ..adapters import results as results_io
from ..domain import scoring
from ..domain.coerce import as_float, as_int
from ..domain.text import config_from_manifest, normalize
from ..errors import MissingInputError
from ..manifest import Run
from ..runtime import markers
from ..runtime.device import resolve_device, seed_everything
from ..runtime.locks import unit_lock
from ..runtime.log import get
from ..runtime.offline import enforce_offline
from ..runtime.paths import lock_path
from .context import Context
from .corpus import UnitClip, read_unit_manifest
from .perturb import perturb_seed_for, train_seed_for

log = get("eval")


@dataclass
class EvalSummary:
    rows: list[dict[str, object]] = field(default_factory=list)
    skipped: int = 0

    def render(self) -> str:
        lines = [
            "",
            "cell                                       r  test_set        wer      cer  clips",
        ]
        for row in self.rows:
            lines.append(
                f"{row['cell_id']!s:<42} {row['replicate']:<2} {row['test_set']!s:<14} "
                f"{as_float(row['wer']):>7.4f} {as_float(row['cer']):>8.4f} {row['n_clips']:>6}"
            )
        if self.skipped:
            lines.append(f"({self.skipped} already-written result keys skipped)")
        return "\n".join(lines)


def test_set_dir(ctx: Context, test_set: str) -> Path:
    if test_set == ctx.man.m.stress.id:
        return ctx.ws.stress_set(test_set)
    return ctx.ws.data / "testsets" / test_set


def load_test_set(ctx: Context, test_set: str) -> list[UnitClip]:
    unit = test_set_dir(ctx, test_set)
    if not markers.is_complete(unit):
        raise MissingInputError(
            f"test set {test_set!r} is missing or incomplete at {unit}. Build it with:\n"
            f"  audio-data-value prepare --manifest {ctx.man.path.name}"
        )
    return sorted(read_unit_manifest(unit / "manifest.jsonl"), key=lambda c: c.clip_id)


def require_checkpoint(ctx: Context, run: Run) -> Path | None:
    """B-012. A trainable cell must have a completed run before it can be evaluated."""
    if not run.cell.train:
        return None
    run_dir = ctx.ws.run_dir(run.cell_id, run.replicate)
    checkpoint = ctx.ws.checkpoint_last(run.cell_id, run.replicate)
    if not markers.is_complete(run_dir) or not checkpoint.exists():
        raise MissingInputError(
            f"no completed training run for ({run.cell_id}, r{run.replicate}) at {run_dir}. "
            f"Train it with:\n"
            f"  audio-data-value train --manifest {ctx.man.path.name} "
            f"--cell {run.cell_id} --replicate {run.replicate}"
        )
    return checkpoint


@torch.no_grad()
def transcribe(
    ctx: Context, model: object, processor: object, clips: list[UnitClip], unit_id: str
) -> dict[str, str]:
    """Greedy, sampling-free decoding in fixed `clip_id` order (D-20, §13)."""
    decoding = ctx.man.m.eval_protocol.decoding
    batch_size = ctx.man.m.eval_protocol.batch_size
    out: dict[str, str] = {}
    for start in range(0, len(clips), batch_size):
        batch = clips[start : start + batch_size]
        features = []
        for clip in batch:
            decoded = au.read_pool_clip(
                Path(clip.audio_path), clip.audio_sha256, unit_id, clip.clip_id
            )
            samples = decoded.samples
            if decoded.sample_rate != modeling.SAMPLE_RATE:
                samples = au.resample(decoded, modeling.SAMPLE_RATE).samples
            features.append(
                processor.feature_extractor(  # type: ignore[attr-defined]
                    np.asarray(samples, dtype=np.float32),
                    sampling_rate=modeling.SAMPLE_RATE,
                    return_tensors="pt",
                ).input_features[0]
            )
        tensor = torch.stack(features).to(ctx.device)
        generated = model.generate(  # type: ignore[attr-defined]
            tensor,
            num_beams=decoding.num_beams,
            do_sample=decoding.do_sample,
            max_new_tokens=decoding.max_new_tokens,
            return_timestamps=decoding.return_timestamps,
            language=decoding.language,
            task=decoding.task,
        )
        texts = processor.batch_decode(generated, skip_special_tokens=True)  # type: ignore[attr-defined]
        for clip, text in zip(batch, texts, strict=True):
            out[clip.clip_id] = text
    return out


def evaluate_one(ctx: Context, run: Run, test_set: str) -> dict[str, object] | None:
    """Score one `(cell, replicate, test_set)` and commit the clip+row pair (B-017)."""
    if results_io.has_result(ctx.ws, run.cell_id, run.replicate, test_set) and not ctx.force:
        log.info("result %s/%s: already written, skipping (I-013)", run.key, test_set)
        return None
    checkpoint = require_checkpoint(ctx, run)
    clips = load_test_set(ctx, test_set)
    normalizer = config_from_manifest(ctx.man.m.eval_protocol.normalizer.model_dump(mode="json"))

    seed_everything(train_seed_for(ctx, run))
    processor = modeling.load_processor(ctx.man)
    model = modeling.load_model(ctx.man, checkpoint)
    modeling.ensure_generation_ready(
        model, ctx.man.m.eval_protocol.decoding.language, ctx.man.m.eval_protocol.decoding.task
    )
    model.to(ctx.device)
    model.eval()

    started = time.perf_counter()
    hypotheses = transcribe(ctx, model, processor, clips, f"testset:{test_set}")
    wall = time.perf_counter() - started

    clip_rows: list[dict[str, object]] = []
    empty_refs = 0
    for clip in clips:
        reference = normalize(clip.transcript, normalizer)
        if not reference.strip():
            empty_refs += 1  # excluded and counted (D-20)
            continue
        hypothesis = normalize(hypotheses.get(clip.clip_id, ""), normalizer)
        clip_rows.append(scoring.score_clip(clip.clip_id, reference, hypothesis).to_dict())

    n_ref_words = sum(as_int(r["n_ref_words"]) for r in clip_rows)
    n_ref_chars = sum(as_int(r["n_ref_chars"]) for r in clip_rows)
    wer = scoring.aggregate_wer(
        sum(as_int(r["sub"]) for r in clip_rows),
        sum(as_int(r["del"]) for r in clip_rows),
        sum(as_int(r["ins"]) for r in clip_rows),
        n_ref_words,
    )
    cer = scoring.aggregate_cer(
        sum(as_int(r["csub"]) for r in clip_rows),
        sum(as_int(r["cdel"]) for r in clip_rows),
        sum(as_int(r["cins"]) for r in clip_rows),
        n_ref_chars,
    )

    ledger = _ledger(ctx, run)
    row: dict[str, object] = {
        "cell_id": run.cell_id,
        "axis": run.cell.axis,
        "level": run.cell.level.id,
        "hours": run.cell.hours,
        "hours_actual": _hours_actual(ctx, run),
        "replicate": run.replicate,
        "test_set": test_set,
        "wer": wer,
        "cer": cer,
        "n_clips": len(clip_rows),
        "n_ref_words": n_ref_words,
        "n_ref_chars": n_ref_chars,
        "n_steps": as_int(ledger.get("n_steps", 0)),
        "n_empty_refs": empty_refs,
        "perturb_seed": perturb_seed_for(ctx, run),
        "train_seed": train_seed_for(ctx, run),
        "recipe_hash": ctx.man.recipe_hash,
        "eval_protocol_hash": ctx.man.eval_protocol_hash,
        "experiment_hash": ctx.man.experiment_hash,
        "hypotheses_hash": ctx.man.hypotheses_hash,
        "git_sha": ctx.prov.git_sha,
        "package_versions": _versions(ctx),
        "device": ctx.device,
        "wall_clock_s": wall,
        "device_hours": wall / 3600.0,
        "evaluated_at": _now(),
    }
    results_io.write_pair(
        ctx.ws, run.cell_id, run.replicate, test_set, clip_rows, row, force=ctx.force
    )
    log.info(
        "eval %s/%s: WER=%.4f CER=%.4f clips=%d ref_words=%d",
        run.key,
        test_set,
        wer,
        cer,
        len(clip_rows),
        n_ref_words,
    )
    return row


def _hours_actual(ctx: Context, run: Run) -> float:
    unit = ctx.ws.instance(run.cell_id, run.replicate)
    manifest_path = unit / "manifest.jsonl"
    if not manifest_path.exists():
        return 0.0
    return sum(c.duration_s for c in read_unit_manifest(manifest_path)) / 3600.0


def _ledger(ctx: Context, run: Run) -> dict[str, object]:
    from .train import _read_ledger

    return _read_ledger(ctx.ws.run_dir(run.cell_id, run.replicate))


def _versions(ctx: Context) -> str:
    from ..domain.hashing import canonical_json

    return canonical_json(ctx.prov.package_versions)


def _now() -> str:
    from ..runtime.provenance import utc_now

    return utc_now()


def run(ctx: Context, cell_id: str | None = None, replicate: int | None = None) -> EvalSummary:
    enforce_offline()
    ctx.device = resolve_device(ctx.device)
    summary = EvalSummary()
    for item in ctx.man.runs():
        if cell_id is not None and item.cell_id != cell_id:
            continue
        if replicate is not None and item.replicate != replicate:
            continue
        run_dir = ctx.ws.run_dir(item.cell_id, item.replicate)
        run_dir.mkdir(parents=True, exist_ok=True)
        with unit_lock(lock_path(run_dir), f"eval:{item.key}"):
            for test_set in ctx.man.m.eval_protocol.test_sets:
                row = evaluate_one(ctx, item, test_set)
                if row is None:
                    summary.skipped += 1
                else:
                    summary.rows.append(row)
    return summary
