"""Repo-hygiene tier (§14): the repository is publishable as-is.

Covers I-004, I-017, I-020, R-007, D-09, D-12 and the "repo is intended to be
public" constraint: no credentials, no absolute local paths, licences present,
the shipped manifest valid, and the hypotheses binding intact.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from audio_data_value.domain import hypotheses as hyp_mod
from audio_data_value.manifest import (
    enabled_noise_families,
    load_manifest,
    verify_hypotheses_binding,
)

MANIFESTS = ("experiments.yaml", "experiments.smoke.yaml")

#: Substrings that would mean a credential leaked into a tracked file.
SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(
        r"(?i)\b(api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token)\s*[:=]\s*['\"][^'\"]{8,}"
    ),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\bhf_[A-Za-z0-9]{34,}"),
    re.compile(r"(?i)\bghp_[A-Za-z0-9]{36,}"),
)

#: Absolute paths that would pin the repository to one machine.
ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Z]:\\\\Users\\\\"),
    re.compile(r"/private/var/folders/"),
)

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".txt",
    ".cfg",
    ".ini",
    ".json",
    ".sh",
    "",
}


def tracked_files(repo_root: Path) -> list[Path]:
    """Files git would publish. Falls back to a walk when nothing is committed yet."""
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:  # pragma: no cover - git always present in dev
        pytest.skip("git is unavailable")
    names = [n for n in result.stdout.split("\0") if n]
    return [repo_root / n for n in names if (repo_root / n).is_file()]


def text_files(repo_root: Path) -> list[Path]:
    return [
        p
        for p in tracked_files(repo_root)
        if p.suffix in TEXT_SUFFIXES and ".workflow" not in p.parts
    ]


# --- I-017 -----------------------------------------------------------------


def test_publishable_has_no_credentials(repo_root: Path) -> None:
    """I-017: no credential appears in any publishable file."""
    offenders = []
    for path in text_files(repo_root):
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # pragma: no cover - binary with a text suffix
            continue
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(content):
                offenders.append(
                    f"{path.relative_to(repo_root)}: {pattern.pattern[:30]} {match.group()[:12]}"
                )
    assert not offenders, f"credentials in tracked files: {offenders}"


def test_publishable_has_no_absolute_local_paths(repo_root: Path) -> None:
    """I-017: no committed file pins the repository to one machine."""
    offenders = []
    for path in text_files(repo_root):
        if path.name == Path(__file__).name:
            continue  # this file necessarily contains the patterns themselves
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # pragma: no cover
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            for pattern in ABSOLUTE_PATH_PATTERNS:
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(repo_root)}:{lineno}: {line.strip()[:80]}")
    assert not offenders, f"absolute local paths in tracked files: {offenders}"


def test_licences_and_attribution_are_present(repo_root: Path) -> None:
    """I-017, RSK-08, D-12: the vendored corpus is attributed where it is used."""
    for name in ("LICENSE", "NOTICE", "fixtures/LICENSE"):
        path = repo_root / name
        assert path.exists(), name
        assert path.read_text().strip(), f"{name} is empty"

    notice = (repo_root / "NOTICE").read_text()
    assert "LibriSpeech" in notice
    assert "CC BY 4.0" in notice or "Creative Commons" in notice

    fixture_licence = (repo_root / "fixtures" / "LICENSE").read_text()
    assert "CC BY 4.0" in fixture_licence or "Creative Commons" in fixture_licence
    attribution = (repo_root / "fixtures" / "librispeech-mini" / "ATTRIBUTION.md").read_text()
    # the specific utterance ids that were redistributed
    ids = {p.stem for p in (repo_root / "fixtures" / "librispeech-mini").rglob("*.flac")}
    assert ids
    missing = sorted(i for i in ids if i not in attribution)
    assert not missing, f"unattributed fixture utterances: {missing}"


def test_gitignore_protects_workspace_but_not_published(repo_root: Path) -> None:
    """§6: `data/`, `runs/`, and working results are ignored; the artifact is not."""
    ignore = (repo_root / ".gitignore").read_text()
    for pattern in ("data/", "runs/", "results/*"):
        assert pattern in ignore, pattern
    for pattern in ("!results/analysis/", "!results/published/"):
        assert pattern in ignore, pattern


# --- R-007, D-09 -----------------------------------------------------------


@pytest.mark.parametrize("name", MANIFESTS)
def test_shipped_manifest_valid(repo_root: Path, name: str) -> None:
    """R-007: every shipped manifest loads and cross-validates as-is."""
    man = load_manifest(repo_root / name)
    assert man.m.schema_version == 1
    assert man.experiment_hash and man.analysis_hash
    assert man.recipe_hash and man.eval_protocol_hash
    assert man.cells() and man.runs()
    # D-01: babble stays declarable but is not enabled in v1
    assert "babble" not in enabled_noise_families(man)


def test_checksum_provenance_fields(repo_root: Path) -> None:
    """D-09, AR-007: a downloaded split declares a *published* MD5 with its source."""
    raw = yaml.safe_load((repo_root / "experiments.yaml").read_text())
    checked = 0
    for name, split in raw["splits"].items():
        source = split["source"]
        if source["kind"] != "openslr":
            continue
        for field in ("url", "md5", "checksum_source_url", "checksum_retrieved"):
            assert field in source, f"splits.{name}.source.{field}"
            assert source[field], f"splits.{name}.source.{field} is empty"
        assert re.fullmatch(r"[0-9a-f]{32}", source["md5"]), f"splits.{name}: md5 is not an MD5"
        if source.get("local_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", source["local_sha256"])
        assert "openslr.org" in source["checksum_source_url"], name
        checked += 1
    assert checked >= 1, "experiments.yaml declares no downloaded split"


def test_shipped_grid_matches_the_approved_plan(repo_root: Path) -> None:
    """§4, RC-05: the v1 grid is the 35 runs the approved plan describes."""
    man = load_manifest(repo_root / "experiments.yaml")
    runs = man.runs()
    per_axis: dict[str, int] = {}
    for run in runs:
        per_axis[run.cell.axis] = per_axis.get(run.cell.axis, 0) + 1
    assert per_axis == {
        "baseline": 1,
        "quantity": 12,
        "label_noise": 15,
        "acoustic": 5,
        "diversity": 2,
    }, per_axis
    assert len(runs) == 35
    assert len(runs) * len(man.m.eval_protocol.test_sets) == 105


# --- I-004, I-025 ----------------------------------------------------------


@pytest.mark.parametrize("name", MANIFESTS)
def test_hypotheses_binding_is_intact(repo_root: Path, name: str) -> None:
    """I-004, D-19: the declared blob hash equals the committed file's hash."""
    man = load_manifest(repo_root / name)
    path = man.hypotheses_path
    assert path.exists(), path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == man.m.hypotheses.blob_sha256, (
        f"{name}: HYPOTHESES blob hash drifted; run scripts/sync_hypotheses_hash.py"
    )
    assert verify_hypotheses_binding(man) == digest
    assert man.hypotheses_hash == digest


@pytest.mark.parametrize("name", MANIFESTS)
def test_hypotheses_parse_and_map_to_manifest_axes(repo_root: Path, name: str) -> None:
    """R-012: every `hyp_id` names a declared axis and resolvable levels."""
    man = load_manifest(repo_root / name)
    parsed = hyp_mod.parse(man.hypotheses_path.read_text(encoding="utf-8"))
    assert parsed, f"{name}: no hypotheses parsed"
    assert len({h.hyp_id for h in parsed}) == len(parsed), "duplicate hyp_id"

    axes = set(man.m.axes)
    test_sets = set(man.m.eval_protocol.test_sets)
    for hyp in parsed:
        assert hyp.axis in axes, f"{hyp.hyp_id}: axis {hyp.axis!r} is not declared"
        assert hyp.predicted_sign in {"positive", "negative"}, hyp.hyp_id
        assert hyp.prose.strip(), f"{hyp.hyp_id}: no prose"
        effect = hyp.effect
        for ref in getattr(effect, "refs", ()):
            assert ref.axis in axes, f"{hyp.hyp_id}: effect names axis {ref.axis!r}"
        assert effect.test_set in test_sets, f"{hyp.hyp_id}: {effect.test_set!r} is not evaluated"


def test_root_hypotheses_covers_every_fittable_axis(repo_root: Path) -> None:
    """R-012: the pre-registration makes a prediction for each axis under study."""
    man = load_manifest(repo_root / "experiments.yaml")
    parsed = hyp_mod.parse(man.hypotheses_path.read_text(encoding="utf-8"))
    predicted = {h.axis for h in parsed}
    under_study = {name for name, axis in man.m.axes.items() if axis.kind != "baseline"}
    assert under_study <= predicted, f"axes with no hypothesis: {sorted(under_study - predicted)}"


# --- I-020 -----------------------------------------------------------------


def test_published_snapshot_size(repo_root: Path) -> None:
    """RSK-14: whatever the repository commits under `results/published/` stays small."""
    published = repo_root / "results" / "published"
    if not published.exists():
        pytest.skip(
            "no published snapshot is committed yet (the full grid is a stretch goal, D-05)"
        )
    total = sum(p.stat().st_size for p in published.rglob("*") if p.is_file())
    assert total <= 25 * 1024 * 1024, f"published snapshot is {total / 1e6:.1f} MB (budget 25 MB)"
    manifest = published / "MANIFEST.sha256"
    assert manifest.exists(), "a published snapshot must carry MANIFEST.sha256 (I-020)"
    for line in manifest.read_text().strip().splitlines():
        digest, _, rel = line.partition("  ")
        target = published / rel
        assert target.exists(), rel
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, rel


def test_readme_documents_every_subcommand(repo_root: Path) -> None:
    """Definition of done: per-subcommand usage documentation exists."""
    readme = (repo_root / "README.md").read_text()
    for stage in ("prepare", "perturb", "train", "eval", "analyze"):
        assert f"audio-data-value {stage}" in readme, stage
    for flag in ("--manifest", "--cell", "--replicate", "--smoke", "--device", "--force"):
        assert flag in readme, flag
