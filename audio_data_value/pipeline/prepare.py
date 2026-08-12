"""`prepare`: acquire splits, index them, build pools, test sets, and the stress set.

Covers R-001, R-008, B-001, B-006, B-009 and enforces I-001, I-003, I-006,
I-010, I-011, I-019, I-022.

Two things here carry most of the scientific weight:

* **Nested pools** (D-18): one deterministic speaker-round-robin ordering per
  `(split, speaker filter)`, with every pool a prefix of it, so a quantity
  effect is not confounded with a composition effect (I-019).
* **Per-clip digests** (D-21): quarantine happens *only* before a pool's
  `_COMPLETE` marker; after that, readers verify digests and a mismatch is an
  integrity failure rather than a silent shrink (I-006, I-022).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..adapters import audio as au
from ..adapters import download as dl
from ..domain import acoustic, qc
from ..domain.hashing import derive_seed, sha256_blob, sha256_hex
from ..domain.pools import achievable_hours, build_ordering, prefix_for_hours
from ..errors import CapacityError, MissingInputError
from ..manifest import LocalSource, Manifest, OpenSLRSource, Pool, enabled_noise_families
from ..runtime import markers
from ..runtime.atomic import write_json_atomic
from ..runtime.locks import unit_lock
from ..runtime.log import get
from ..runtime.paths import lock_path
from .context import (
    Context,
    enforce_quarantine_limit,
    make_read_only,
    quarantine,
    remove_tree,
    write_qc,
)
from .corpus import (
    SplitClip,
    UnitClip,
    read_split_index,
    scan_librispeech,
    write_split_index,
    write_unit_manifest,
)

log = get("prepare")


@dataclass
class PoolSummary:
    pool_id: str
    hours_target: float
    hours_actual: float
    clips: int
    speakers: int
    quarantined: int
    skipped: bool = False


@dataclass
class PrepareSummary:
    pools: list[PoolSummary] = field(default_factory=list)
    test_sets: list[PoolSummary] = field(default_factory=list)
    stress: PoolSummary | None = None
    snr_undefined: int = 0
    donor_built: bool = False

    def render(self) -> str:
        lines = [
            "",
            "pool                              hours_target  hours_actual  "
            "clips  speakers  quarantined",
        ]
        for row in [*self.pools, *self.test_sets] + ([self.stress] if self.stress else []):
            lines.append(
                f"{row.pool_id:<33} {row.hours_target:>12.4f} {row.hours_actual:>13.4f} "
                f"{row.clips:>6} {row.speakers:>9} {row.quarantined:>12}"
            )
        lines.append(f"snr_undefined clips: {self.snr_undefined}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- splits


def acquire_split(ctx: Context, name: str) -> Path:
    """Download+verify+extract, or copy a local fixture split, once (R-001, D-09, D-12)."""
    split = ctx.man.m.splits[name]
    target = ctx.ws.raw_split(name)
    params = {"source": split.source.model_dump(mode="json")}
    marker = ctx.marker("raw_split", name, params)
    if markers.check_drift(target, marker, ctx.force):
        log.info("raw split %s: complete, skipping", name)
        return target
    remove_tree(target)

    source = split.source
    if isinstance(source, LocalSource):
        local = ctx.man.resolve(source.path)
        if not local.exists():
            raise MissingInputError(
                f"splits.{name}.source.path: {local} does not exist "
                "(the vendored fixture corpus is required for --smoke, D-12)"
            )
        shutil.copytree(local, target, dirs_exist_ok=True)
    else:
        assert isinstance(source, OpenSLRSource)
        archive = ctx.ws.raw / f"{name}.tar.gz"
        dl.fetch(source.url, archive)
        dl.verify(archive, source.md5, source.checksum_source_url, source.local_sha256)
        dl.extract(archive, target, source.archive_subdir)

    markers.finalize(target, marker)
    return target


def index_split(ctx: Context, name: str) -> list[SplitClip]:
    """Scan a split once and cache the index (durations dominate `prepare` otherwise)."""
    unit = ctx.ws.data / "index" / name
    manifest_path = unit / "manifest.jsonl"
    params = {"split": name, "source": ctx.man.m.splits[name].source.model_dump(mode="json")}
    marker = ctx.marker("split_index", name, params)
    if markers.check_drift(unit, marker, ctx.force) and manifest_path.exists():
        return read_split_index(manifest_path)
    remove_tree(unit)
    clips = scan_librispeech(ctx.ws.raw_split(name))
    write_split_index(manifest_path, clips)
    marker.output_count = len(clips)
    marker.output_digest = sha256_hex([c.clip_id for c in clips])
    markers.finalize(unit, marker)
    log.info(
        "split %s: indexed %d clips (%.3f h)",
        name,
        len(clips),
        sum(c.duration_s for c in clips) / 3600.0,
    )
    return clips


# --------------------------------------------------------------------------- units


def _materialise_clips(
    ctx: Context,
    scope: str,
    unit_dir: Path,
    split: str,
    clips: list[SplitClip],
) -> tuple[list[UnitClip], list[qc.QCRecord], int]:
    """Digest + QC every clip of a unit, quarantining undecodable ones (B-006)."""
    raw_root = ctx.ws.raw_split(split)
    kept: list[UnitClip] = []
    records: list[qc.QCRecord] = []
    quarantined = 0
    for clip in clips:
        path = raw_root / clip.rel_path
        try:
            decoded = au.read_audio(path)
        except au.DecodeError as exc:
            quarantine(ctx.ws, scope, clip.clip_id, path, str(exc))
            records.append(qc.quarantine_record(scope, clip.clip_id, str(exc)))
            quarantined += 1
            continue
        records.append(
            qc.compute(scope, clip.clip_id, decoded.samples, decoded.sample_rate, clip.transcript)
        )
        kept.append(
            UnitClip(
                clip_id=clip.clip_id,
                speaker_id=clip.speaker_id,
                chapter_id=clip.chapter_id,
                audio_path=str(path.resolve()),
                audio_sha256=sha256_blob(path.read_bytes()),
                duration_s=decoded.duration_s,
                transcript=clip.transcript,
            )
        )
    enforce_quarantine_limit(ctx.man, scope, quarantined, len(clips))
    _ = unit_dir
    return kept, records, quarantined


def build_pool(ctx: Context, pool: Pool, index: list[SplitClip]) -> PoolSummary:
    """Build one immutable training pool as a prefix of its family ordering (D-18)."""
    unit = ctx.ws.pool(pool.id)
    params = {
        "pool": pool.model_dump(mode="json"),
        "seed": ctx.man.m.seed,
        "split_digest": sha256_hex([c.clip_id for c in index]),
    }
    marker = ctx.marker("pool", pool.id, params)
    if markers.check_drift(unit, marker, ctx.force):
        existing = read_split_index_hours(unit)
        log.info("pool %s: complete, skipping", pool.id)
        return PoolSummary(pool.id, pool.hours, existing[0], existing[1], existing[2], 0, True)

    refs = [c.as_ref() for c in index]
    available, n_speakers = achievable_hours(
        refs, ctx.man.experiment_hash, pool.split, pool.speaker_filter
    )
    if available + 1e-9 < pool.hours:
        raise CapacityError(
            f"pools[{pool.id}]: asks for {pool.hours:g} h from split {pool.split!r} at "
            f"speaker_filter={pool.speaker_filter!r}, but that selection supplies only "
            f"{available:.3f} h across {n_speakers} speakers. Lower `hours`, widen "
            f"`speaker_filter`, or choose a larger split (B-009)."
        )

    ordering = build_ordering(refs, ctx.man.experiment_hash, pool.split, pool.speaker_filter)
    selected = set(prefix_for_hours(ordering, pool.hours))
    chosen = [c for c in index if c.clip_id in selected]

    remove_tree(unit)
    unit.mkdir(parents=True, exist_ok=True)
    kept, records, quarantined = _materialise_clips(
        ctx, f"pool:{pool.id}", unit, pool.split, chosen
    )
    write_unit_manifest(unit / "manifest.jsonl", kept)
    write_qc(unit / "qc.parquet", records)
    write_json_atomic(
        unit / "ordering.json",
        {
            "ordering_hash": ordering.ordering_hash,
            "speaker_filter": pool.speaker_filter,
            "split": pool.split,
            "prefix_len": len(selected),
            "total_available_hours": available,
        },
    )
    hours_actual = sum(c.duration_s for c in kept) / 3600.0
    marker.output_count = len(kept)
    marker.output_digest = sha256_hex([c.audio_sha256 for c in kept])
    marker.extra = {
        "hours_actual": hours_actual,
        "ordering_hash": ordering.ordering_hash,
        "quarantined": quarantined,
    }
    markers.finalize(unit, marker)
    make_read_only(unit)
    return PoolSummary(
        pool.id,
        pool.hours,
        hours_actual,
        len(kept),
        len({c.speaker_id for c in kept}),
        quarantined,
    )


def read_split_index_hours(unit: Path) -> tuple[float, int, int]:
    from .corpus import read_unit_manifest

    clips = read_unit_manifest(unit / "manifest.jsonl")
    return (
        sum(c.duration_s for c in clips) / 3600.0,
        len(clips),
        len({c.speaker_id for c in clips}),
    )


def build_test_set(ctx: Context, split: str, index: list[SplitClip]) -> PoolSummary:
    """Index a test/dev split with digests. Never subsetted, never perturbed (I-001)."""
    unit = ctx.ws.data / "testsets" / split
    params = {"split": split, "role": ctx.man.m.splits[split].role}
    marker = ctx.marker("test_set", split, params)
    if markers.check_drift(unit, marker, ctx.force):
        hours, clips, speakers = read_split_index_hours(unit)
        return PoolSummary(split, hours, hours, clips, speakers, 0, True)
    remove_tree(unit)
    unit.mkdir(parents=True, exist_ok=True)
    kept, records, quarantined = _materialise_clips(ctx, f"test:{split}", unit, split, index)
    write_unit_manifest(unit / "manifest.jsonl", kept)
    write_qc(unit / "qc.parquet", records)
    hours = sum(c.duration_s for c in kept) / 3600.0
    marker.output_count = len(kept)
    marker.output_digest = sha256_hex([c.audio_sha256 for c in kept])
    markers.finalize(unit, marker)
    make_read_only(unit)
    return PoolSummary(
        split, hours, hours, len(kept), len({c.speaker_id for c in kept}), quarantined
    )


def build_stress_set(ctx: Context, index: list[SplitClip]) -> tuple[PoolSummary, int]:
    """Build the degraded stress set once, read-only, from test-clean (D-11, I-010)."""
    stress = ctx.man.m.stress
    unit = ctx.ws.stress_set(stress.id)
    params = {"stress": stress.model_dump(mode="json")}
    marker = ctx.marker("stress_set", stress.id, params)
    if markers.check_drift(unit, marker, ctx.force):
        hours, clips, speakers = read_split_index_hours(unit)
        return PoolSummary(stress.id, hours, hours, clips, speakers, 0, True), 0

    remove_tree(unit)
    audio_dir = unit / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_root = ctx.ws.raw_split(stress.source_split)
    kept: list[UnitClip] = []
    records: list[qc.QCRecord] = []
    undefined = 0
    quarantined = 0
    for clip in index:
        src = raw_root / clip.rel_path
        try:
            decoded = au.read_audio(src)
        except au.DecodeError as exc:
            quarantine(ctx.ws, f"stress:{stress.id}", clip.clip_id, src, str(exc))
            records.append(qc.quarantine_record(f"stress:{stress.id}", clip.clip_id, str(exc)))
            quarantined += 1
            continue
        out_path = audio_dir / f"{clip.clip_id}.flac"
        record, wrote = _mix_to_file(
            ctx,
            f"stress:{stress.id}",
            clip.clip_id,
            decoded,
            out_path,
            stress.snr_db,
            stress.noise_family,
            derive_seed(ctx.man.experiment_hash, "stress", stress.id, clip.clip_id),
            clip.transcript,
        )
        records.append(record)
        if record.snr_undefined:
            undefined += 1
        kept.append(
            UnitClip(
                clip_id=clip.clip_id,
                speaker_id=clip.speaker_id,
                chapter_id=clip.chapter_id,
                audio_path=str(wrote.resolve()),
                audio_sha256=sha256_blob(wrote.read_bytes()),
                duration_s=decoded.duration_s,
                transcript=clip.transcript,
            )
        )
    enforce_quarantine_limit(ctx.man, f"stress:{stress.id}", quarantined, len(index))
    write_unit_manifest(unit / "manifest.jsonl", kept)
    write_qc(unit / "qc.parquet", records)
    hours = sum(c.duration_s for c in kept) / 3600.0
    marker.output_count = len(kept)
    marker.output_digest = sha256_hex([c.audio_sha256 for c in kept])
    marker.extra = {"snr_undefined": undefined}
    markers.finalize(unit, marker)
    make_read_only(unit)
    return (
        PoolSummary(
            stress.id, hours, hours, len(kept), len({c.speaker_id for c in kept}), quarantined
        ),
        undefined,
    )


def _mix_to_file(
    ctx: Context,
    scope: str,
    clip_id: str,
    decoded: au.Audio,
    out_path: Path,
    snr_db: float,
    family: str,
    seed: int,
    transcript: str,
) -> tuple[qc.QCRecord, Path]:
    """Mix noise at a target SNR, write, then measure the achieved dose (D-23, I-012)."""
    signal_power = acoustic.active_power(decoded.samples, decoded.sample_rate)
    if signal_power is None:
        au.write_flac(out_path, decoded)
        record = qc.compute(scope, clip_id, decoded.samples, decoded.sample_rate, transcript)
        record.snr_undefined = True
        record.reason = "no active speech; clip written unmixed and excluded from I-012"
        return record, out_path

    noise = acoustic.generate_noise(family, len(decoded.samples), seed)
    noise_power = float((noise**2).mean())
    gain = acoustic.solve_gain(signal_power, noise_power, snr_db)
    mixed = acoustic.mix(decoded.samples, noise, gain)
    au.write_flac(out_path, au.Audio(mixed.audio, decoded.sample_rate))

    written = au.read_audio(out_path)
    achieved = acoustic.measure_achieved_snr(
        decoded.samples, written.samples, decoded.sample_rate, mixed.peak_scale
    )
    record = qc.compute(scope, clip_id, written.samples, written.sample_rate, transcript)
    record.snr_db_achieved = achieved
    record.peak_scaled = mixed.peak_scaled
    record.snr_undefined = achieved is None
    _ = ctx
    return record, out_path


def build_donor(ctx: Context, index: list[SplitClip], pool_clip_ids: set[str]) -> bool:
    """Noise-donor partition, built only when a babble level is enabled (D-01, I-011)."""
    if "babble" not in enabled_noise_families(ctx.man):
        return False
    unit = ctx.ws.noise_donor  # pragma: no cover - no babble level in the v1 manifest
    marker = ctx.marker("noise_donor", "noise_donor", {"families": ["babble"]})
    if markers.check_drift(unit, marker, ctx.force):
        return True
    remove_tree(unit)
    unit.mkdir(parents=True, exist_ok=True)
    donors = [c for c in index if c.clip_id not in pool_clip_ids]
    write_split_index(unit / "manifest.jsonl", donors)
    marker.output_count = len(donors)
    markers.finalize(unit, marker)
    return True


# --------------------------------------------------------------------------- entry


def run(ctx: Context) -> PrepareSummary:
    """B-001. Build every declared unit that is missing, skip the complete ones."""
    man: Manifest = ctx.man
    summary = PrepareSummary()

    needed_splits = sorted(
        {p.split for p in man.m.pools}
        | {a.split for a in man.m.axes.values() if a.split}
        | {man.m.stress.source_split}
        | {t for t in man.m.eval_protocol.test_sets if t in man.m.splits}
    )
    indexes: dict[str, list[SplitClip]] = {}
    for name in needed_splits:
        acquire_split(ctx, name)
        indexes[name] = index_split(ctx, name)

    pool_clip_ids: set[str] = set()
    for pool in man.m.pools:
        with unit_lock(lock_path(ctx.ws.pools), f"pool:{pool.id}"):
            row = build_pool(ctx, pool, indexes[pool.split])
        summary.pools.append(row)
        manifest_path = ctx.ws.pool(pool.id) / "manifest.jsonl"
        if manifest_path.exists():
            from .corpus import read_unit_manifest

            pool_clip_ids.update(c.clip_id for c in read_unit_manifest(manifest_path))

    for name in man.m.eval_protocol.test_sets:
        if name in man.m.splits:
            summary.test_sets.append(build_test_set(ctx, name, indexes[name]))

    if man.m.stress.id in man.m.eval_protocol.test_sets:
        stress_row, undefined = build_stress_set(ctx, indexes[man.m.stress.source_split])
        summary.stress = stress_row
        summary.snr_undefined += undefined

    train_split = next(iter(sorted({p.split for p in man.m.pools})), None)
    if train_split:
        summary.donor_built = build_donor(ctx, indexes[train_split], pool_clip_ids)
    return summary
