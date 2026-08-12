"""Manifest schema, validation, hashing, and grid enumeration — R-007, B-007, B-021."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from audio_data_value.domain.hashing import sha256_blob
from audio_data_value.errors import ManifestError
from audio_data_value.manifest import (
    enabled_noise_families,
    load_manifest,
    verify_hypotheses_binding,
)

from .conftest import write_manifest


def build(raw: dict[str, Any], tmp_path: Path):
    return load_manifest(write_manifest(raw, tmp_path / "experiments.test.yaml"))


# --------------------------------------------------------------- shipped files


@pytest.mark.parametrize("name", ["experiments.yaml", "experiments.smoke.yaml"])
def test_shipped_manifest_valid(repo_root: Path, name: str) -> None:
    """R-007: the shipped grid is executable without code edits."""
    man = load_manifest(repo_root / name)
    assert man.m.schema_version == 1
    assert verify_hypotheses_binding(man) == man.hypotheses_hash


def test_shipped_grid_matches_the_approved_plan(repo_root: Path) -> None:
    """UPDATED_PROJECT_PLAN.md section 4: 35 runs x 3 test sets = 105 rows."""
    man = load_manifest(repo_root / "experiments.yaml")
    runs = man.runs()
    assert len(runs) == 35
    assert len(runs) * len(man.m.eval_protocol.test_sets) == 105
    per_axis = {a: sum(1 for r in runs if r.cell.axis == a) for a in man.m.axes}
    assert per_axis == {
        "baseline": 1,
        "quantity": 12,
        "label_noise": 15,
        "acoustic": 5,
        "diversity": 2,
    }


def test_babble_absent_in_v1(repo_root: Path) -> None:
    """D-01: babble stays declarable but is not enabled, so no donor partition is built."""
    man = load_manifest(repo_root / "experiments.yaml")
    assert "babble" not in enabled_noise_families(man)


def test_checksum_provenance_fields(repo_root: Path) -> None:
    """D-09: MD5 is the published digest; any SHA-256 is labelled locally computed."""
    man = load_manifest(repo_root / "experiments.yaml")
    for name, split in man.m.splits.items():
        source = split.source
        assert source.kind == "openslr", name
        assert len(source.md5) == 32
        assert source.checksum_source_url.startswith("https://")
        assert source.checksum_retrieved
        field_names = type(source).model_fields
        assert "local_sha256" in field_names and "md5" in field_names


# --------------------------------------------------------------- validation


def test_manifest_validation_reports_the_field_path(smoke_raw, tmp_path: Path) -> None:
    """B-007: field path, received value, expectation; no traceback."""
    raw = copy.deepcopy(smoke_raw)
    raw["recipe"]["lr"] = "fast"
    with pytest.raises(ManifestError) as exc:
        build(raw, tmp_path)
    assert "recipe.lr" in str(exc.value)
    assert "fast" in str(exc.value)


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda r: r["recipe"].__setitem__("epochs", -1), "recipe.epochs"),
        (lambda r: r["recipe"].__setitem__("unknown_key", 1), "recipe.unknown_key"),
        (lambda r: r["recipe"].pop("lr"), "recipe.lr"),
        (
            lambda r: r["axes"]["label_noise"]["levels"][0].__setitem__("rate", 2.0),
            "axes.label_noise.levels.0.rate",
        ),
        (lambda r: r.__setitem__("schema_version", 2), "schema_version"),
    ],
)
def test_manifest_validation_matrix(smoke_raw, tmp_path: Path, mutate, needle: str) -> None:
    raw = copy.deepcopy(smoke_raw)
    mutate(raw)
    with pytest.raises(ManifestError, match=needle.replace(".", r"\.")):
        build(raw, tmp_path)


def test_manifest_fit_support(smoke_raw, tmp_path: Path) -> None:
    """B-021: `fit: powerlaw` with fewer than three hour levels is a manifest error."""
    raw = copy.deepcopy(smoke_raw)
    raw["axes"]["label_noise"]["fit"] = "powerlaw"  # declares a single hour level
    with pytest.raises(ManifestError) as exc:
        build(raw, tmp_path)
    message = str(exc.value)
    assert "axes.label_noise.fit" in message
    assert "at least 3" in message
    assert "0.002" in message


def test_pool_from_a_test_split_is_rejected(smoke_raw, tmp_path: Path) -> None:
    """I-001: test/dev splits may never be pool sources."""
    raw = copy.deepcopy(smoke_raw)
    raw["pools"][0]["split"] = "mini-test-a"
    with pytest.raises(ManifestError, match="I-001"):
        build(raw, tmp_path)


def test_stress_source_must_be_a_test_split(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["stress"]["source_split"] = "mini-train"
    with pytest.raises(ManifestError, match=r"stress\.source_split"):
        build(raw, tmp_path)


def test_missing_pool_for_a_declared_cell_is_named(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["pools"] = [p for p in raw["pools"] if p["id"] != "s4"]
    with pytest.raises(ManifestError, match="no pool declared"):
        build(raw, tmp_path)


def test_equivalence_axis_must_be_fittable(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["analysis"]["equivalence_axis"] = "acoustic"
    raw["analysis"]["equivalence_level"] = "snr5"
    with pytest.raises(ManifestError, match="requires fit: powerlaw"):
        build(raw, tmp_path)


def test_acoustic_level_must_declare_exactly_one_degradation(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["axes"]["acoustic"]["levels"][0]["sr_hz"] = 8000
    with pytest.raises(ManifestError, match="exactly one of snr_db"):
        build(raw, tmp_path)


# --------------------------------------------------------------- hashes, keys


def test_experiment_and_analysis_hashes_are_separate(smoke_raw, tmp_path: Path) -> None:
    """D-19: editing hypotheses must not invalidate trained runs."""
    base = build(copy.deepcopy(smoke_raw), tmp_path)
    changed = copy.deepcopy(smoke_raw)
    changed["hypotheses"]["blob_sha256"] = "f" * 64
    other = build(changed, tmp_path / "b")
    assert other.experiment_hash == base.experiment_hash
    assert other.analysis_hash != base.analysis_hash

    recipe_changed = copy.deepcopy(smoke_raw)
    recipe_changed["recipe"]["lr"] = 2.0e-5
    third = build(recipe_changed, tmp_path / "c")
    assert third.experiment_hash != base.experiment_hash


def test_hash_is_insensitive_to_yaml_formatting(smoke_raw, tmp_path: Path) -> None:
    a = build(copy.deepcopy(smoke_raw), tmp_path / "a")
    reordered = {k: copy.deepcopy(smoke_raw[k]) for k in reversed(list(smoke_raw))}
    b = build(reordered, tmp_path / "b")
    assert a.experiment_hash == b.experiment_hash


def test_cell_ids_are_unique_and_stable(smoke_raw, tmp_path: Path) -> None:
    """I-023: distinct configurations get distinct keys, stably."""
    man = build(copy.deepcopy(smoke_raw), tmp_path)
    ids = [c.cell_id for c in man.cells()]
    assert len(ids) == len(set(ids))
    again = build(copy.deepcopy(smoke_raw), tmp_path / "again")
    assert ids == [c.cell_id for c in again.cells()]


def test_run_keys_carry_the_replicate(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["axes"]["label_noise"]["replicates"] = {"0.002": 3}
    man = build(raw, tmp_path)
    keys = [r.key for r in man.runs() if r.cell.axis == "label_noise"]
    assert len(keys) == 3
    assert len(set(keys)) == 3
    assert all(k.endswith(f"__r{i}") for i, k in enumerate(sorted(keys)))


def test_hypotheses_binding_mismatch_is_actionable(smoke_raw, tmp_path: Path) -> None:
    raw = copy.deepcopy(smoke_raw)
    raw["hypotheses"]["blob_sha256"] = "a" * 64
    man = build(raw, tmp_path)
    with pytest.raises(ManifestError, match=r"hypotheses\.blob_sha256"):
        verify_hypotheses_binding(man)


def test_hypotheses_blob_hash_matches_the_committed_file(repo_root: Path) -> None:
    """I-004 / repo hygiene: the manifest records the real blob hash."""
    for name in ("experiments.yaml", "experiments.smoke.yaml"):
        raw = yaml.safe_load((repo_root / name).read_text())
        path = repo_root / raw["hypotheses"]["path"]
        assert sha256_blob(path.read_bytes()) == raw["hypotheses"]["blob_sha256"], name
