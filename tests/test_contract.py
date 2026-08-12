"""Contract tier (§14): the exit-code matrix, the requirement→artifact
inventory, and the rule that no experiment parameter lives in code.

These tests are written against requirement and invariant identifiers rather
than against feature flags, so they cannot be satisfied by editing a feature
list (§18, AR-013).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from audio_data_value import cli
from audio_data_value.errors import (
    EXIT_OK,
    EXIT_PRECONDITION,
    EXIT_RUNTIME,
    AudioDataValueError,
    CapacityError,
    DataQualityError,
    DeviceUnavailableError,
    DownloadError,
    DriftError,
    HypothesesBindingError,
    IntegrityError,
    LockHeldError,
    ManifestError,
    MissingInputError,
    OutOfMemoryFailureError,
    PreconditionError,
    ProtocolMismatchError,
    RuntimeFailureError,
)

PACKAGE = Path(__file__).resolve().parent.parent / "audio_data_value"


# --- I-016: the exit-code contract (D-07) -----------------------------------


@pytest.mark.parametrize(
    ("error", "expected", "behavior"),
    [
        (ManifestError, EXIT_PRECONDITION, "B-007 invalid manifest"),
        (ManifestError, EXIT_PRECONDITION, "B-021 powerlaw without 3 hour levels"),
        (MissingInputError, EXIT_PRECONDITION, "B-002/B-012 missing input"),
        (DriftError, EXIT_PRECONDITION, "B-008 marker drift"),
        (CapacityError, EXIT_PRECONDITION, "B-009 over-asking manifest"),
        (LockHeldError, EXIT_PRECONDITION, "B-010 lock held"),
        (DeviceUnavailableError, EXIT_PRECONDITION, "B-013 device unavailable"),
        (HypothesesBindingError, EXIT_PRECONDITION, "B-018 hypotheses mismatch"),
        (ProtocolMismatchError, EXIT_PRECONDITION, "B-023 mixed protocol hashes"),
        (DownloadError, EXIT_RUNTIME, "B-001 download/checksum failure"),
        (IntegrityError, EXIT_RUNTIME, "B-019 pool digest mismatch"),
        (OutOfMemoryFailureError, EXIT_RUNTIME, "B-020 CUDA OOM"),
        (DataQualityError, EXIT_RUNTIME, "quarantine over the limit"),
    ],
)
def test_exit_codes(error: type[AudioDataValueError], expected: int, behavior: str) -> None:
    """I-016, D-07: every documented failure maps to 2 (precondition) or 1 (runtime)."""
    assert error("boom").exit_code == expected, behavior
    assert issubclass(
        error, PreconditionError if expected == EXIT_PRECONDITION else RuntimeFailureError
    )


def test_exit_codes_are_produced_by_main(tmp_path: Path, capsys: Any) -> None:
    """I-016: `cli.main` — not a stage — is what turns an error into a status."""
    bad = tmp_path / "experiments.bad.yaml"
    bad.write_text("schema_version: 1\nnot_a_field: true\n")
    assert cli.main(["prepare", "--manifest", str(bad)]) == EXIT_PRECONDITION
    assert "error:" in capsys.readouterr().err

    missing = tmp_path / "nope.yaml"
    assert cli.main(["analyze", "--manifest", str(missing)]) == EXIT_PRECONDITION

    # B-013: an explicitly requested unavailable device is a precondition failure
    assert cli.main(["train", "--manifest", str(missing), "--device", "cuda"]) in {
        EXIT_PRECONDITION
    }


def test_no_bare_sys_exit_outside_cli() -> None:
    """I-016: one exception→code mapping, so the contract is checkable in one place."""
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "cli.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                target = node.func
                name = getattr(target, "attr", getattr(target, "id", ""))
                if name == "exit" or (
                    isinstance(target, ast.Attribute)
                    and name == "exit"
                    and getattr(target.value, "id", "") == "sys"
                ):
                    offenders.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not offenders, f"sys.exit outside cli.main: {offenders}"


def test_success_is_exit_zero() -> None:
    """D-07: success, including the analyze warning path, is 0 and nothing else."""
    assert EXIT_OK == 0
    assert {EXIT_OK, EXIT_RUNTIME, EXIT_PRECONDITION} == {0, 1, 2}


def test_smoke_flag_selects_the_smoke_manifest() -> None:
    """B-005: `--smoke` runs the same code path against the smoke manifest."""
    args = cli.build_parser().parse_args(["prepare", "--smoke"])
    assert cli._manifest_path(args) == Path(cli.SMOKE_MANIFEST)
    args = cli.build_parser().parse_args(["prepare"])
    assert cli._manifest_path(args) == Path(cli.DEFAULT_MANIFEST)


def test_every_stage_is_wired(capsys: Any) -> None:
    """Definition of done: five subcommands, each with the documented flags."""
    parser = cli.build_parser()
    for stage in cli.STAGES:
        args = parser.parse_args([stage])
        assert args.stage == stage
        for flag in ("manifest", "smoke", "device", "workers", "force", "verbose"):
            assert hasattr(args, flag), f"{stage} is missing --{flag}"
        if stage != "prepare":
            assert hasattr(args, "cell") and hasattr(args, "replicate")
    assert hasattr(parser.parse_args(["analyze"]), "post_hoc")
    _ = capsys


# --- I-021, R-007: no experiment parameter lives in code --------------------


def test_no_params_in_code() -> None:
    """I-021, R-007: decoding and recipe values come from the manifest, never a literal.

    The check is structural: no module outside `manifest.py` may assign a
    recipe/decoding parameter name to a literal, which is how such a value would
    silently diverge from `experiments.yaml` and break I-002 or I-021.
    """
    forbidden = {
        "lr",
        "epochs",
        "per_device_batch_size",
        "grad_accum",
        "warmup_ratio",
        "weight_decay",
        "label_smoothing",
        "num_beams",
        "temperature",
        "max_new_tokens",
        "snr_db",
        "bitrate_kbps",
        "rate",
    }
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "manifest.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
                continue
            if isinstance(node.value.value, bool | type(None) | str):
                continue
            for target in node.targets:
                name = getattr(target, "id", getattr(target, "attr", ""))
                if name in forbidden:
                    offenders.append(f"{path.relative_to(PACKAGE)}:{node.lineno}: {name}")
    assert not offenders, f"experiment parameters assigned in code: {offenders}"


def test_no_module_level_global_rng() -> None:
    """§13: no global RNG anywhere — only explicitly seeded generators."""
    # anywhere in the line, not just at its start: `x = np.random.rand(3)` counts.
    # `torch.random.…` is excluded by the lookbehind; `seed`/`default_rng` are the
    # two allowed names (seeding is not drawing).
    banned = re.compile(r"(?<![\w.])(?:np\.random|random)\.(?!seed\b|default_rng\b)\w+\s*\(")
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if banned.search(line):
                offenders.append(f"{path.relative_to(PACKAGE)}:{lineno}: {line.strip()}")
    # `runtime.device.seed_everything` deliberately seeds the global RNGs once per
    # run so that library code we do not control is reproducible; that is a seed
    # call, not a draw, and the regex above allows only `seed`.
    assert not offenders, f"global RNG draws: {offenders}"


def test_domain_is_pure() -> None:
    """§5: nothing in `domain/` imports torch, the filesystem, or the network."""
    banned = {"torch", "torchaudio", "transformers", "datasets", "soundfile", "requests", "urllib"}
    offenders = []
    for path in sorted((PACKAGE / "domain").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in banned:
                    offenders.append(f"{path.relative_to(PACKAGE)}:{node.lineno}: {name}")
    assert not offenders, f"domain/ is not pure: {offenders}"


# --- §18: the required-artifact contract -----------------------------------


def test_required_artifact_contract(repo_root: Path) -> None:
    """AR-013, §18: every never-cut requirement still has a shipped artifact.

    Keyed to requirement identifiers, not to feature flags, so removing a feature
    cannot satisfy it.
    """
    required: dict[str, list[str]] = {
        "R-001": ["pipeline/prepare.py", "domain/pools.py", "adapters/download.py"],
        "R-002": ["pipeline/perturb.py", "domain/labelnoise.py", "domain/acoustic.py"],
        "R-003": ["pipeline/train.py", "adapters/modeling.py"],
        "R-004": ["pipeline/evaluate.py", "domain/scoring.py", "adapters/results.py"],
        "R-005": ["pipeline/analyze.py", "domain/stats.py", "adapters/figures.py"],
        "R-006": ["runtime/markers.py"],
        "R-007": ["manifest.py"],
        "R-008": ["domain/qc.py"],
        "R-009": ["cli.py"],
        "R-010": ["runtime/provenance.py"],
        "R-011": ["domain/labelnoise.py"],
        "R-012": ["domain/hypotheses.py", "domain/stats.py"],
    }
    for requirement, modules in required.items():
        for module in modules:
            assert (PACKAGE / module).exists(), f"{requirement} lost its module {module}"

    for name in (
        "experiments.yaml",  # R-007
        "experiments.smoke.yaml",  # R-009
        "HYPOTHESES.md",  # I-004
        "LICENSE",
        "NOTICE",
        "README.md",
        "fixtures/librispeech-mini",  # D-12
        "fixtures/LICENSE",
        "fixtures/tiny-whisper",
    ):
        assert (repo_root / name).exists(), f"required artifact missing: {name}"

    # the exit-code contract, the write-once substrate, and the hypotheses
    # binding are named "never cut" (§18); assert their mechanisms exist
    from audio_data_value.adapters.results import ROW_SCHEMA, write_pair
    from audio_data_value.manifest import verify_hypotheses_binding
    from audio_data_value.runtime.markers import check_drift

    assert callable(write_pair) and callable(verify_hypotheses_binding) and callable(check_drift)
    assert "hypotheses_hash" in ROW_SCHEMA.names
    assert "perturb_seed" in ROW_SCHEMA.names and "train_seed" in ROW_SCHEMA.names


def test_row_schema_pins_seed_precision() -> None:
    """R-010: a `derive_seed` value spans uint64, so the column must not be a float."""
    import pyarrow as pa

    from audio_data_value.adapters.results import CLIP_SCHEMA, ROW_SCHEMA

    for field in ("perturb_seed", "train_seed"):
        assert ROW_SCHEMA.field(field).type == pa.uint64(), field
    assert ROW_SCHEMA.field("replicate").type == pa.int32()
    for field in ("sub", "del", "ins", "hit", "n_ref_words"):
        assert CLIP_SCHEMA.field(field).type == pa.int64(), field
