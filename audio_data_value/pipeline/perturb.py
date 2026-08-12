"""`perturb`: materialise one dataset instance per `(cell_id, replicate)`.

Covers R-002, R-008, R-011, B-006, B-011, B-019 and enforces I-003, I-006,
I-007, I-012, I-015, I-022, I-023.

Instances are **copy-on-perturb, keyed per replicate** (D-13, D-15). An instance
whose perturbation does not alter audio bytes — quantity, label noise,
diversity — stores digest-bearing *references* into the immutable pool plus its
own transcripts, so it physically cannot write pool audio (I-006). Only acoustic
instances materialise audio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..adapters import audio as au
from ..domain import acoustic, labelnoise, qc
from ..domain.hashing import derive_seed, sha256_blob, sha256_hex
from ..errors import AudioDataValueError, MissingInputError, RuntimeFailureError
from ..manifest import Cell, Run
from ..runtime import markers
from ..runtime.atomic import write_jsonl_atomic
from ..runtime.locks import unit_lock
from ..runtime.log import get
from ..runtime.paths import lock_path
from .context import (
    Context,
    enforce_quarantine_limit,
    make_read_only,
    remove_tree,
    write_qc,
)
from .corpus import UnitClip, read_unit_manifest, write_transcripts, write_unit_manifest

log = get("perturb")


@dataclass
class InstanceSummary:
    cell_id: str
    replicate: int
    kind: str
    clips: int
    hours: float
    quarantined: int
    megabytes: float
    skipped: bool = False
    realised_rate: float | None = None
    error: str | None = None


@dataclass
class PerturbSummary:
    instances: list[InstanceSummary] = field(default_factory=list)
    failures: list[InstanceSummary] = field(default_factory=list)

    def render(self) -> str:
        head = (
            "cell                                            r  kind          "
            "clips    hours  quar     MB"
        )
        lines = ["", head]
        for row in self.instances:
            lines.append(
                f"{row.cell_id:<47} {row.replicate:<2} {row.kind:<12} {row.clips:>6} "
                f"{row.hours:>8.4f} {row.quarantined:>5} {row.megabytes:>6.1f}"
                + ("  (skipped)" if row.skipped else "")
            )
        for row in self.failures:
            lines.append(f"{row.cell_id:<47} {row.replicate:<2} FAILED: {row.error}")
        return "\n".join(lines)


def data_replicate(cell: Cell, replicate: int) -> int:
    """Which replicate index the *dataset* depends on (D-15).

    ``train_only`` axes share one dataset realisation across replicates and vary
    only the training seed; ``data_and_train`` axes vary the corruption
    realization and the training seed together, because the realization is part
    of the data-generating process under study and holding it fixed would
    understate uncertainty.
    """
    scope = cell.params["replicate_scope"]
    return replicate if scope == "data_and_train" else 0


def perturb_seed_for(ctx: Context, run: Run) -> int:
    return derive_seed(
        ctx.man.experiment_hash, run.cell_id, data_replicate(run.cell, run.replicate), "perturb"
    )


def train_seed_for(ctx: Context, run: Run) -> int:
    return derive_seed(ctx.man.experiment_hash, run.cell_id, run.replicate, "train")


def instance_kind(cell: Cell) -> str:
    axis_kind = str(cell.params["axis"])
    return "acoustic" if axis_kind == "acoustic" else "reference"


def _pool_clips(ctx: Context, cell: Cell) -> list[UnitClip]:
    pool_id = cell.pool_id
    if pool_id is None:
        raise MissingInputError(f"cell {cell.cell_id} has no pool; it is not a training cell")
    manifest_path = ctx.ws.pool(pool_id) / "manifest.jsonl"
    if not manifest_path.exists():
        raise MissingInputError(
            f"pool {pool_id!r} for cell {cell.cell_id} is missing at {manifest_path}. "
            f"Create it with:\n  audio-data-value prepare --manifest {ctx.man.path.name}"
        )
    return read_unit_manifest(manifest_path)


# --------------------------------------------------------------------------- kinds


def _label_noise(
    ctx: Context, run: Run, clips: list[UnitClip], seed: int
) -> tuple[dict[str, str], list[dict[str, object]], float, int]:
    """Corrupt transcripts under a corpus-level edit budget (D-22, I-015)."""
    rate = float(run.cell.level.rate or 0.0)
    weights_raw = run.cell.params["op_weights"] or {}
    weights = {
        "sub": float(weights_raw.get("sub", 0.0)),
        "del": float(weights_raw.get("del", 0.0)),
        "ins": float(weights_raw.get("ins", 0.0)),
    }
    vocabulary = labelnoise.build_vocabulary([c.transcript for c in clips])
    word_counts = {c.clip_id: len(labelnoise.tokenize(c.transcript)) for c in clips}
    budget = labelnoise.allocate_budget(word_counts, rate, [seed, run.cell_id])

    transcripts: dict[str, str] = {}
    alignment_rows: list[dict[str, object]] = []
    total_edits = 0
    total_words = sum(word_counts.values())
    for clip in clips:
        words = labelnoise.tokenize(clip.transcript)
        result = labelnoise.corrupt(
            words, budget[clip.clip_id], weights, vocabulary, [seed, clip.clip_id]
        )
        transcripts[clip.clip_id] = labelnoise.detokenize(result.words)
        total_edits += result.n_edits
        for record in result.alignment:
            row = record.to_json()
            row["clip_id"] = clip.clip_id
            alignment_rows.append(row)
    return (
        transcripts,
        alignment_rows,
        labelnoise.realised_rate(total_edits, total_words),
        total_edits,
    )


def _apply_acoustic(
    ctx: Context, run: Run, clip: UnitClip, decoded: au.Audio, out_path: Path, seed: int
) -> qc.QCRecord:
    """Apply one acoustic level and re-measure the achieved dose post-write (D-23)."""
    level = run.cell.level
    scope = f"cell:{run.key}"
    if level.snr_db is not None:
        family = level.noise_family or "pink"
        noise_seed = derive_seed(seed, "noise", clip.clip_id)
        signal_power = acoustic.active_power(decoded.samples, decoded.sample_rate)
        if signal_power is None:
            au.write_flac(out_path, decoded)
            record = qc.compute(
                scope, clip.clip_id, decoded.samples, decoded.sample_rate, clip.transcript
            )
            record.snr_undefined = True
            record.reason = "no active speech; written unmixed and excluded from I-012"
            return record
        noise = acoustic.generate_noise(family, len(decoded.samples), noise_seed)
        gain = acoustic.solve_gain(signal_power, float((noise**2).mean()), level.snr_db)
        mixed = acoustic.mix(decoded.samples, noise, gain)
        au.write_flac(out_path, au.Audio(mixed.audio, decoded.sample_rate))
        written = au.read_audio(out_path)
        achieved = acoustic.measure_achieved_snr(
            decoded.samples, written.samples, decoded.sample_rate, mixed.peak_scale
        )
        record = qc.compute(
            scope, clip.clip_id, written.samples, written.sample_rate, clip.transcript
        )
        record.snr_db_achieved = achieved
        record.peak_scaled = mixed.peak_scaled
        record.snr_undefined = achieved is None
        return record

    if level.codec == "mp3":
        degraded = au.transcode_mp3(decoded, int(level.bitrate_kbps or 32))
    elif level.sr_hz is not None:
        degraded = au.downsample_roundtrip(decoded, int(level.sr_hz))
    else:  # pragma: no cover - manifest validation rejects this
        raise RuntimeFailureError(f"acoustic level {level.id!r} declares no degradation")
    au.write_flac(out_path, degraded)
    written = au.read_audio(out_path)
    return qc.compute(scope, clip.clip_id, written.samples, written.sample_rate, clip.transcript)


# --------------------------------------------------------------------------- instance


def build_instance(ctx: Context, run: Run) -> InstanceSummary:
    """Build one `(cell_id, replicate)` dataset instance, or skip a complete one."""
    unit = ctx.ws.instance(run.cell_id, run.replicate)
    seed = perturb_seed_for(ctx, run)
    train_seed = train_seed_for(ctx, run)
    marker = ctx.marker(
        "instance",
        run.key,
        run.unit_params,
        replicate=run.replicate,
        perturb_seed=seed,
        train_seed=train_seed,
    )
    kind = instance_kind(run.cell)
    if markers.check_drift(unit, marker, ctx.force):
        clips = read_unit_manifest(unit / "manifest.jsonl")
        log.info("instance %s: complete, skipping", run.key)
        return InstanceSummary(
            run.cell_id,
            run.replicate,
            kind,
            len(clips),
            sum(c.duration_s for c in clips) / 3600.0,
            0,
            _megabytes(unit),
            skipped=True,
        )

    pool_clips = _pool_clips(ctx, run.cell)
    remove_tree(unit)
    unit.mkdir(parents=True, exist_ok=True)

    transcripts = {c.clip_id: c.transcript for c in pool_clips}
    alignment_rows: list[dict[str, object]] = []
    realised: float | None = None
    if str(run.cell.params["axis"]) == "label_noise":
        transcripts, alignment_rows, realised, _ = _label_noise(ctx, run, pool_clips, seed)
        write_jsonl_atomic(unit / "alignment.jsonl", alignment_rows)

    audio_dir = unit / "audio"
    if kind == "acoustic":
        audio_dir.mkdir(parents=True, exist_ok=True)

    kept: list[UnitClip] = []
    records: list[qc.QCRecord] = []
    quarantined = 0
    scope = f"cell:{run.key}"
    for clip in pool_clips:
        decoded = au.read_pool_clip(
            Path(clip.audio_path), clip.audio_sha256, str(run.cell.pool_id), clip.clip_id
        )
        transcript = transcripts[clip.clip_id]
        if kind == "acoustic":
            out_path = audio_dir / f"{clip.clip_id}.flac"
            record = _apply_acoustic(ctx, run, clip, decoded, out_path, seed)
            audio_path = out_path.resolve()
            digest = sha256_blob(out_path.read_bytes())
            duration = au.read_audio(out_path).duration_s
        else:
            record = qc.compute(
                scope, clip.clip_id, decoded.samples, decoded.sample_rate, transcript
            )
            audio_path = Path(clip.audio_path)
            digest = clip.audio_sha256
            duration = clip.duration_s
        records.append(record)
        kept.append(
            UnitClip(
                clip_id=clip.clip_id,
                speaker_id=clip.speaker_id,
                chapter_id=clip.chapter_id,
                audio_path=str(audio_path),
                audio_sha256=digest,
                duration_s=duration,
                transcript=transcript,
                source_pool=run.cell.pool_id if kind != "acoustic" else None,
            )
        )
    enforce_quarantine_limit(ctx.man, run.key, quarantined, len(pool_clips))

    write_unit_manifest(unit / "manifest.jsonl", kept)
    write_transcripts(unit / "transcripts.jsonl", [(c.clip_id, c.transcript) for c in kept])
    write_qc(unit / "qc.parquet", records)

    marker.output_count = len(kept)
    marker.output_digest = sha256_hex([c.audio_sha256 for c in kept] + [c.transcript for c in kept])
    marker.extra = {
        "kind": kind,
        "realised_label_noise_rate": realised,
        "snr_undefined": sum(1 for r in records if r.snr_undefined),
    }
    markers.finalize(unit, marker)
    if kind == "acoustic":
        make_read_only(audio_dir)
    return InstanceSummary(
        run.cell_id,
        run.replicate,
        kind,
        len(kept),
        sum(c.duration_s for c in kept) / 3600.0,
        quarantined,
        _megabytes(unit),
        realised_rate=realised,
    )


def _megabytes(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def run(ctx: Context, cell_id: str | None = None, replicate: int | None = None) -> PerturbSummary:
    """B-011. Build every missing instance; a failure aborts only its own instance."""
    summary = PerturbSummary()
    for item in ctx.man.runs():
        if cell_id is not None and item.cell_id != cell_id:
            continue
        if replicate is not None and item.replicate != replicate:
            continue
        if not item.cell.train:
            continue  # baseline/zeroshot has no dataset (D-25)
        try:
            with unit_lock(
                lock_path(ctx.ws.instance(item.cell_id, item.replicate).parent), item.key
            ):
                summary.instances.append(build_instance(ctx, item))
        except AudioDataValueError as exc:
            remove_tree(ctx.ws.instance(item.cell_id, item.replicate))
            log.error("instance %s failed: %s", item.key, exc)
            summary.failures.append(
                InstanceSummary(item.cell_id, item.replicate, "?", 0, 0.0, 0, 0.0, error=str(exc))
            )
    return summary
