"""`prepare` on the vendored fixture corpus (§14 integration tier).

Covers R-001, R-008, B-001, B-006, B-009, B-019, and the invariants that make
every later stage trustworthy: no test leakage (I-001), bit-reproducibility
(I-003), pool immutability and integrity-on-read (I-006, I-022), the write-last
marker protocol (I-008), the stress set (I-010), the conditional donor partition
(I-011), and pool nesting (I-019).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from audio_data_value.errors import CapacityError, IntegrityError
from audio_data_value.manifest import enabled_noise_families
from audio_data_value.pipeline import context as ctx_mod
from audio_data_value.pipeline import perturb as perturb_stage
from audio_data_value.pipeline import prepare as prepare_stage
from audio_data_value.pipeline.corpus import read_unit_manifest
from audio_data_value.runtime import markers

from .conftest import context_for, reduce_grid

pytestmark = pytest.mark.slow


def light_grid(raw: dict[str, Any]) -> None:
    """The cheapest grid `prepare` can legally build: quantity only.

    The quantity axis keeps its three hour levels because it is the declared
    `analysis.equivalence_axis`, and a `powerlaw` axis needs three (B-021, D-17).
    """
    reduce_grid(raw)
    raw["axes"].pop("acoustic", None)
    raw["axes"].pop("label_noise", None)


def tree_digest(root: Path, strip: Path | None = None) -> dict[str, str]:
    """SHA-256 of every file under ``root``, keyed by relative path.

    ``strip`` replaces occurrences of that prefix inside JSON/JSONL payloads with
    a placeholder. On-disk manifests record absolute `audio_path` values, so two
    workspaces at different roots are byte-identical only once the root is
    factored out; that is the scope I-003 claims (a fixed manifest, one platform).
    """
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if strip is not None and path.suffix in {".json", ".jsonl"}:
            raw = raw.replace(str(strip).encode(), b"<WORKSPACE>")
        out[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
    return out


# --- B-001, R-008 ----------------------------------------------------------


def test_prepare_integration(manifest_factory: Any) -> None:
    """B-001, R-001, R-008: pools, test sets, stress set, QC Parquet, printable summary."""
    man = manifest_factory(light_grid)
    ctx = context_for(man)
    summary = prepare_stage.run(ctx)

    assert {p.pool_id for p in summary.pools} == {p.id for p in man.m.pools}
    pool = next(p for p in summary.pools if p.pool_id == "s2")
    assert pool.clips > 0
    assert pool.speakers >= 1
    assert pool.hours_actual >= pool.hours_target
    assert pool.quarantined == 0

    unit = ctx.ws.pool("s2")
    assert (unit / "manifest.jsonl").exists()
    assert (unit / "qc.parquet").exists()
    assert (unit / "ordering.json").exists()
    assert markers.is_complete(unit)

    qc = ctx_mod.read_qc(unit / "qc.parquet")
    assert len(qc) == pool.clips
    for column in ("snr_db_est", "duration_s", "silence_ratio", "length_ratio_flag", "n_words"):
        assert column in qc.columns
    assert (qc["duration_s"] > 0).all()

    # every declared test set is indexed, and the summary renders as a table (B-001)
    assert {p.pool_id for p in summary.test_sets} >= {"mini-test-a"}
    assert summary.stress is not None
    text = summary.render()
    assert "hours_actual" in text and "s2" in text


def test_prepare_is_resumable_and_skips_complete_units(manifest_factory: Any) -> None:
    """R-006: a second `prepare` skips every complete unit and rebuilds nothing."""
    man = manifest_factory(light_grid)
    ctx = context_for(man)
    prepare_stage.run(ctx)
    before = tree_digest(ctx.ws.pool("s2"))

    again = prepare_stage.run(ctx)
    assert all(p.skipped for p in again.pools)
    assert tree_digest(ctx.ws.pool("s2")) == before


# --- I-003 -----------------------------------------------------------------


def test_determinism(manifest_factory: Any, tmp_path: Path) -> None:
    """I-003: for a fixed (manifest, seed), `prepare` output is bit-reproducible."""
    digests = []
    for i in range(2):

        def mutate(raw: dict[str, Any], i: int = i) -> None:
            light_grid(raw)
            raw["workspace_root"] = str(tmp_path / f"tree{i}")

        ctx = context_for(manifest_factory(mutate, name=f"experiments.det{i}.yaml"))
        prepare_stage.run(ctx)
        digests.append(
            {
                # markers record wall-clock time and provenance, and lock files
                # record the holding PID, by design. Compare the data outputs,
                # which are what I-003 actually claims.
                name: digest
                for name, digest in tree_digest(ctx.ws.data, strip=ctx.ws.root).items()
                if not name.endswith(("_COMPLETE", ".lock"))
            }
        )
    assert digests[0] == digests[1]
    assert digests[0], "expected at least one output file"


# --- I-001 -----------------------------------------------------------------


def test_no_test_leakage(built: Any) -> None:
    """I-001: no test/dev clip appears in any pool or trained instance."""
    ctx = built
    test_ids: set[str] = set()
    for split, spec in ctx.man.m.splits.items():
        if spec.role == "train":
            continue
        unit = ctx.ws.data / "testsets" / split
        if not (unit / "manifest.jsonl").exists():
            continue  # `prepare` indexes only the test sets the protocol evaluates
        test_ids |= {c.clip_id for c in read_unit_manifest(unit / "manifest.jsonl")}
    assert test_ids, "no test split was indexed"

    for pool in ctx.man.m.pools:
        pool_ids = {c.clip_id for c in read_unit_manifest(ctx.ws.pool(pool.id) / "manifest.jsonl")}
        assert pool_ids.isdisjoint(test_ids)

    for run in ctx.man.runs():
        if not run.cell.train:
            continue
        instance = ctx.ws.instance(run.cell_id, run.replicate)
        instance_ids = {c.clip_id for c in read_unit_manifest(instance / "manifest.jsonl")}
        assert instance_ids.isdisjoint(test_ids), run.key
        # and every source split of a pool is a train split
        pool = next(p for p in ctx.man.m.pools if p.id == run.cell.pool_id)
        assert ctx.man.m.splits[pool.split].role == "train"


def test_stress_set(built: Any) -> None:
    """I-010, D-11: the stress set is a derived, marker-guarded copy of a test split."""
    ctx = built
    unit = ctx.ws.stress_set(ctx.man.m.stress.id)
    assert markers.is_complete(unit)
    stress_clips = read_unit_manifest(unit / "manifest.jsonl")
    source = read_unit_manifest(
        ctx.ws.data / "testsets" / ctx.man.m.stress.source_split / "manifest.jsonl"
    )
    assert {c.clip_id for c in stress_clips} == {c.clip_id for c in source}
    # derived, not the same bytes: the stress set is degraded audio
    assert {c.audio_sha256 for c in stress_clips}.isdisjoint({c.audio_sha256 for c in source})
    # and it lives outside the pool tree, so it can never be a training source (I-001)
    assert ctx.ws.pools not in unit.parents


def test_donor_disjoint(built: Any) -> None:
    """I-011 (conditional): no donor partition exists while no babble level is declared (D-01)."""
    ctx = built
    if "babble" not in enabled_noise_families(ctx.man):
        assert not ctx.ws.noise_donor.exists()
        pytest.skip("no babble level declared; the donor partition is conditional (D-01)")
    donor_ids = {  # pragma: no cover - v1 declares no babble level
        c.clip_id for c in read_unit_manifest(ctx.ws.noise_donor / "manifest.jsonl")
    }
    for pool in ctx.man.m.pools:  # pragma: no cover - v1 declares no babble level
        pool_ids = {c.clip_id for c in read_unit_manifest(ctx.ws.pool(pool.id) / "manifest.jsonl")}
        assert donor_ids.isdisjoint(pool_ids)


# --- I-019 -----------------------------------------------------------------


def test_pool_nesting_on_disk(built: Any) -> None:
    """I-019, D-18: each smaller quantity pool is an exact prefix-subset of the next larger."""
    ctx = built
    families: dict[tuple[str, object], list[tuple[float, set[str], str]]] = {}
    for pool in ctx.man.m.pools:
        unit = ctx.ws.pool(pool.id)
        clips = {c.clip_id for c in read_unit_manifest(unit / "manifest.jsonl")}
        ordering = json.loads((unit / "ordering.json").read_text())
        families.setdefault((pool.split, pool.speaker_filter), []).append(
            (pool.hours, clips, ordering["ordering_hash"])
        )
    checked = 0
    for members in families.values():
        members.sort(key=lambda m: m[0])
        # one ordering per family, so prefixes are comparable at all (D-18)
        assert len({m[2] for m in members}) == 1
        for smaller, larger in itertools.pairwise(members):
            assert smaller[1] < larger[1] or smaller[1] == larger[1]
            assert smaller[1] <= larger[1]
            assert smaller[1].issubset(larger[1])
            checked += 1
    assert checked >= 1, "expected at least one nested pool pair in the reduced grid"


# --- B-009 -----------------------------------------------------------------


def test_pools_capacity_refuses_an_over_asking_manifest(manifest_factory: Any) -> None:
    """B-009: asking for more hours than the split supplies fails before any pool is written."""

    hours = [500.0, 600.0, 700.0]

    def mutate(raw: dict[str, Any]) -> None:
        light_grid(raw)
        for pool, value in zip(raw["pools"], hours, strict=True):
            pool["hours"] = value
        raw["axes"]["quantity"]["hours"] = hours
        raw["axes"]["quantity"]["replicates"] = {f"{h:g}": 1 for h in hours}

    ctx = context_for(manifest_factory(mutate))
    with pytest.raises(CapacityError) as exc:
        prepare_stage.run(ctx)
    message = str(exc.value)
    assert "supplies only" in message and "speakers" in message
    assert not markers.is_complete(ctx.ws.pool("s2"))


# --- B-006 -----------------------------------------------------------------


def test_quarantine(manifest_factory: Any, tmp_path: Path) -> None:
    """B-006: an undecodable clip is quarantined pre-completion and the run continues.

    The corrupt clip has to be one the pool actually selects, so the corpus is
    built clean first, the smallest pool's own selection is read back, and only
    then is one of its clips destroyed.
    """
    import shutil

    corpus = tmp_path / "corpus"
    source = Path(str(manifest_factory(light_grid).m.splits["mini-train"].source.path))
    shutil.copytree(source, corpus)

    def mutate(raw: dict[str, Any]) -> None:
        light_grid(raw)
        raw["splits"]["mini-train"]["source"]["path"] = str(corpus)
        raw["limits"]["max_quarantine_frac"] = 0.5

    clean = context_for(manifest_factory(mutate, name="experiments.clean.yaml"))
    prepare_stage.run(clean)
    selected = read_unit_manifest(clean.ws.pool("s2") / "manifest.jsonl")
    victim_id = selected[0].clip_id
    victim = next(p for p in corpus.rglob(f"{victim_id}.flac"))
    victim.chmod(0o644)  # the vendored fixtures are read-only on disk
    victim.write_bytes(b"not a flac file at all")

    def mutate_dirty(raw: dict[str, Any]) -> None:
        mutate(raw)
        raw["workspace_root"] = str(tmp_path / "ws-dirty")

    ctx = context_for(manifest_factory(mutate_dirty, name="experiments.dirty.yaml"))
    summary = prepare_stage.run(ctx)

    pool = next(p for p in summary.pools if p.pool_id == "s2")
    assert pool.quarantined >= 1
    assert "quarantined" in summary.render()
    assert list(ctx.ws.quarantine.rglob("*")), "quarantined clip was not copied aside"
    qc = ctx_mod.read_qc(ctx.ws.pool("s2") / "qc.parquet")
    flagged = qc[qc["quarantined"]]
    assert victim_id in set(flagged["clip_id"])
    assert flagged["reason"].notna().all()
    # the run still completed, and the pool holds only decodable clips
    assert markers.is_complete(ctx.ws.pool("s2"))
    kept = read_unit_manifest(ctx.ws.pool("s2") / "manifest.jsonl")
    assert victim_id not in {c.clip_id for c in kept}


# --- I-006, I-022, B-019 ---------------------------------------------------


def test_pool_immutable(built: Any) -> None:
    """I-006: `perturb` writes only instance directories; pool bytes are untouched."""
    ctx = built
    before = {p.id: tree_digest(ctx.ws.pool(p.id)) for p in ctx.man.m.pools}
    perturb_stage.run(ctx)
    for pool_id, digests in before.items():
        assert tree_digest(ctx.ws.pool(pool_id)) == digests


def test_pool_corruption_after_complete(manifest_factory: Any) -> None:
    """B-019, I-022: a digest mismatch fails the unit without mutating or re-quarantining."""
    ctx = context_for(manifest_factory(light_grid))
    prepare_stage.run(ctx)

    unit = ctx.ws.pool("s2")
    clips = read_unit_manifest(unit / "manifest.jsonl")
    victim = Path(clips[0].audio_path)
    victim.chmod(0o644)
    victim.write_bytes(victim.read_bytes() + b"\x00tampered")
    manifest_before = (unit / "manifest.jsonl").read_bytes()
    quarantine_before = sorted(p.name for p in ctx.ws.quarantine.rglob("*"))

    summary = perturb_stage.run(ctx)
    assert summary.failures, "a corrupt pool clip must fail its instance"
    failure = summary.failures[0]
    assert failure.error is not None
    assert clips[0].clip_id in failure.error
    assert "immutable" in failure.error or "digest" in failure.error

    # nothing mutated, nothing quarantined, no marker for the failed instance (§12)
    assert (unit / "manifest.jsonl").read_bytes() == manifest_before
    assert sorted(p.name for p in ctx.ws.quarantine.rglob("*")) == quarantine_before
    assert markers.is_complete(unit)
    failed_keys = {(f.cell_id, f.replicate) for f in summary.failures}
    for cell_id, replicate in failed_keys:
        assert not markers.is_complete(ctx.ws.instance(cell_id, replicate))


def test_read_pool_clip_raises_integrity_error_directly() -> None:
    """I-022: the digest check is the reader's job, so it cannot be bypassed by a caller."""
    from audio_data_value.adapters import audio as au

    with pytest.raises(IntegrityError, match="could not be read"):
        au.read_pool_clip(Path("/nonexistent/clip.flac"), "0" * 64, "s2", "1-2-3")
