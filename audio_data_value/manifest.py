"""`experiments.yaml` schema, validation, hashing, and grid enumeration.

The manifest is the sole authority for every experiment parameter (R-007). No
default in this module may supply a value that belongs in the YAML: optional
fields exist only where the *absence* of the field is itself the meaning.

Validation failures surface as :class:`~audio_data_value.errors.ManifestError`
carrying the YAML field path, the received value, and the expectation (B-007),
which `cli.main` maps to exit 2.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .domain.hashing import canonical_json, sha256_blob, sha256_hex, short
from .errors import ManifestError

MIN_HOUR_LEVELS_FOR_POWERLAW = 3
"""A power law has two free parameters; fitting one needs at least three points (D-17)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- splits


class OpenSLRSource(_Model):
    """A split downloaded from OpenSLR and verified against its published MD5 (D-09)."""

    kind: Literal["openslr"]
    url: str
    md5: str = Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")
    checksum_source_url: str
    checksum_retrieved: str
    local_sha256: str | None = Field(
        default=None, description="Locally computed after MD5 verification; NOT published."
    )
    archive_subdir: str = Field(
        description="Path inside the archive holding the split, e.g. LibriSpeech/dev-clean"
    )


class LocalSource(_Model):
    """A split already present on disk (the vendored fixture corpus, D-12)."""

    kind: Literal["local"]
    path: str


Source = OpenSLRSource | LocalSource


class Split(_Model):
    role: Literal["train", "test", "dev"]
    source: Source = Field(discriminator="kind")


# --------------------------------------------------------------------------- pools


class Pool(_Model):
    id: str
    hours: float = Field(gt=0)
    split: str
    speaker_filter: Literal["all"] | int = Field(
        description="'all', or the number of speakers to draw from"
    )

    @field_validator("speaker_filter")
    @classmethod
    def _positive(cls, v: str | int) -> str | int:
        if isinstance(v, int) and v < 1:
            raise ValueError("speaker_filter must be 'all' or a positive integer")
        return v


# --------------------------------------------------------------------------- model


class ModelSpec(_Model):
    """Where the acoustic model comes from.

    ``hub_id`` is the production path (`openai/whisper-small`). ``local_dir``
    plus ``init: random`` is the smoke path: it needs no network and no
    pretrained weights, so `--smoke` runs offline on a clean checkout (R-009).
    """

    hub_id: str | None = None
    local_dir: str | None = None
    init: Literal["pretrained", "random"]
    init_seed: int | None = None

    @field_validator("init")
    @classmethod
    def _check(cls, v: str) -> str:
        return v


# --------------------------------------------------------------------------- recipe


class Precision(_Model):
    cuda: Literal["bf16", "fp16", "fp32"]
    mps: Literal["fp32"]
    cpu: Literal["fp32"]


class Recipe(_Model):
    """Frozen training hyperparameters (D-02).

    Byte-identical for every run of one experiment (I-002). No code path may
    override any field of this model, for any reason, including OOM (B-020).
    """

    optimizer: Literal["adamw"]
    lr: float = Field(gt=0)
    betas: tuple[float, float]
    weight_decay: float = Field(ge=0)
    lr_schedule: Literal["linear"]
    warmup_ratio: float = Field(ge=0, le=1)
    epochs: float = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    grad_accum: int = Field(gt=0)
    max_audio_s: float = Field(gt=0)
    max_grad_norm: float = Field(gt=0)
    label_smoothing: float = Field(ge=0, lt=1)
    gradient_checkpointing: bool
    precision: Precision
    max_steps: int | None = Field(
        default=None, description="Hard step cap; the smoke manifest sets 1 (R-009)"
    )
    max_label_tokens: int = Field(gt=0)


# --------------------------------------------------------------------------- eval


class Normalizer(_Model):
    """Frozen text normalisation (D-20). Every field is hashed into every row."""

    unicode_form: Literal["NFKC", "NFC", "NFD", "NFKD"]
    lowercase: bool
    strip_punctuation: bool
    keep_intra_word_apostrophe: bool
    collapse_whitespace: bool
    digit_expansion: dict[str, str]


class Decoding(_Model):
    num_beams: int = Field(ge=1)
    do_sample: bool
    temperature: float = Field(ge=0)
    language: str
    task: Literal["transcribe", "translate"]
    return_timestamps: bool
    condition_on_prev_tokens: bool
    max_new_tokens: int = Field(gt=0)


class EvalProtocol(_Model):
    normalizer: Normalizer
    decoding: Decoding
    batch_size: int = Field(gt=0)
    test_sets: list[str] = Field(min_length=1)


# --------------------------------------------------------------------------- stress


class StressSet(_Model):
    """The single derived degraded test set (D-11, I-010)."""

    id: str
    source_split: str
    snr_db: float
    noise_family: Literal["pink", "white", "babble"]


# --------------------------------------------------------------------------- axes


class Level(_Model):
    """A point on an axis. Which fields are populated depends on the axis kind."""

    id: str
    rate: float | None = Field(default=None, ge=0, le=1)
    snr_db: float | None = None
    noise_family: Literal["pink", "white", "babble"] | None = None
    codec: Literal["mp3"] | None = None
    bitrate_kbps: int | None = Field(default=None, gt=0)
    sr_hz: int | None = Field(default=None, gt=0)
    speaker_filter: Literal["all"] | int | None = None


class OpWeights(_Model):
    sub: float = Field(ge=0)
    delete: float = Field(ge=0, alias="del")
    ins: float = Field(ge=0)

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Axis(_Model):
    kind: Literal["baseline", "quantity", "label_noise", "acoustic", "diversity"]
    fit: Literal["powerlaw", "pointwise", "excluded"]
    replicate_scope: Literal["train_only", "data_and_train"]
    train: bool
    split: str | None = None
    hours: list[float] = Field(min_length=1)
    replicates: dict[str, int]
    levels: list[Level] = Field(min_length=1)
    op_weights: OpWeights | None = None


# --------------------------------------------------------------------------- misc


class Hypotheses(_Model):
    path: str
    blob_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Analysis(_Model):
    bootstrap_resamples: int = Field(gt=0)
    ci: float = Field(gt=0, lt=1)
    negligible_wer_points: float = Field(ge=0)
    equivalence_axis: str
    equivalence_level: str


class Limits(_Model):
    max_quarantine_frac: float = Field(ge=0, le=1)
    keep_checkpoints: Literal["last", "none"]


class ManifestModel(_Model):
    schema_version: int
    experiment_id: str
    workspace_root: str
    seed: int
    hypotheses: Hypotheses
    splits: dict[str, Split]
    model: ModelSpec
    recipe: Recipe
    eval_protocol: EvalProtocol
    stress: StressSet
    pools: list[Pool]
    axes: dict[str, Axis]
    analysis: Analysis
    limits: Limits


# --------------------------------------------------------------------------- grid


class Cell:
    """One grid configuration: `(axis, level, hours)` plus its resolved parameters."""

    __slots__ = ("axis", "hours", "level", "n_replicates", "params", "pool_id", "train")

    def __init__(
        self,
        axis: str,
        level: Level,
        hours: float,
        pool_id: str | None,
        params: dict[str, Any],
        n_replicates: int,
        train: bool,
    ) -> None:
        self.axis = axis
        self.level = level
        self.hours = hours
        self.pool_id = pool_id
        self.params = params
        self.n_replicates = n_replicates
        self.train = train

    @property
    def params_hash(self) -> str:
        return sha256_hex(self.params)

    @property
    def cell_id(self) -> str:
        """`f"{axis}-{level}-{hours}h-{params_hash[:8]}"` (D-15)."""
        hours = f"{self.hours:g}"
        return f"{self.axis}-{self.level.id}-{hours}h-{short(self.params_hash)}"

    def replicates(self) -> range:
        return range(self.n_replicates)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Cell({self.cell_id})"


class Run:
    """One `(cell_id, replicate)` instance: a dataset, a training run, a result key."""

    __slots__ = ("cell", "replicate")

    def __init__(self, cell: Cell, replicate: int) -> None:
        self.cell = cell
        self.replicate = replicate

    @property
    def cell_id(self) -> str:
        return self.cell.cell_id

    @property
    def key(self) -> str:
        return f"{self.cell_id}__r{self.replicate}"

    @property
    def unit_params(self) -> dict[str, Any]:
        return {"cell": self.cell.params, "replicate": self.replicate}

    @property
    def unit_params_hash(self) -> str:
        return sha256_hex(self.unit_params)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Run({self.key})"


# --------------------------------------------------------------------------- manifest


class Manifest:
    """A validated manifest plus everything derived from it."""

    def __init__(self, model: ManifestModel, path: Path, raw: Mapping[str, Any]) -> None:
        self.m = model
        self.path = path
        self.raw = dict(raw)
        self.root = Path(model.workspace_root)
        if not self.root.is_absolute():
            self.root = (path.parent / self.root).resolve()

    # -- hashes ------------------------------------------------------------

    @property
    def experiment_hash(self) -> str:
        """Hash over everything that affects data or training (D-19)."""
        payload = {
            "schema_version": self.m.schema_version,
            "experiment_id": self.m.experiment_id,
            "seed": self.m.seed,
            "splits": _dump(self.m.splits),
            "model": _dump(self.m.model),
            "recipe": _dump(self.m.recipe),
            "eval_protocol": _dump(self.m.eval_protocol),
            "stress": _dump(self.m.stress),
            "pools": _dump(self.m.pools),
            "axes": _dump(self.m.axes),
            "limits": _dump(self.m.limits),
        }
        return sha256_hex(payload)

    @property
    def analysis_hash(self) -> str:
        """Hash over the hypotheses binding and analysis configuration (D-19)."""
        return sha256_hex(
            {"hypotheses": self.m.hypotheses.blob_sha256, "analysis": _dump(self.m.analysis)}
        )

    @property
    def recipe_hash(self) -> str:
        return sha256_hex(_dump(self.m.recipe))

    @property
    def eval_protocol_hash(self) -> str:
        return sha256_hex(_dump(self.m.eval_protocol))

    @property
    def hypotheses_hash(self) -> str:
        return self.m.hypotheses.blob_sha256

    # -- paths -------------------------------------------------------------

    @property
    def hypotheses_path(self) -> Path:
        return self.path.parent / self.m.hypotheses.path

    def resolve(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else (self.path.parent / p).resolve()

    # -- grid --------------------------------------------------------------

    def train_splits(self) -> list[str]:
        return sorted(n for n, s in self.m.splits.items() if s.role == "train")

    def pool_for(self, split: str, speaker_filter: str | int, hours: float) -> Pool:
        for pool in self.m.pools:
            if (
                pool.split == split
                and pool.speaker_filter == speaker_filter
                and abs(pool.hours - hours) < 1e-9
            ):
                return pool
        raise ManifestError(
            f"pools: no pool declared for split={split!r} "
            f"speaker_filter={speaker_filter!r} hours={hours:g}; "
            f"declared pools: {[p.id for p in self.m.pools]}"
        )

    def cells(self) -> list[Cell]:
        out: list[Cell] = []
        for axis_name in sorted(self.m.axes):
            axis = self.m.axes[axis_name]
            for level in axis.levels:
                for hours in axis.hours:
                    out.append(self._cell(axis_name, axis, level, hours))
        return out

    def runs(self) -> list[Run]:
        return [Run(c, r) for c in self.cells() for r in c.replicates()]

    def cell_by_id(self, cell_id: str) -> Cell:
        for cell in self.cells():
            if cell.cell_id == cell_id:
                return cell
        raise ManifestError(
            f"--cell {cell_id!r} is not in the grid defined by {self.path.name}; "
            f"known cells: {[c.cell_id for c in self.cells()]}"
        )

    def _cell(self, axis_name: str, axis: Axis, level: Level, hours: float) -> Cell:
        pool_id: str | None = None
        if axis.train and hours > 0:
            split = axis.split
            if split is None:
                raise ManifestError(f"axes.{axis_name}.split is required for a training axis")
            speaker_filter = level.speaker_filter if level.speaker_filter is not None else "all"
            pool_id = self.pool_for(split, speaker_filter, hours).id
        params = {
            "axis": axis.kind,
            "level": _dump(level),
            "hours": hours,
            "pool_id": pool_id,
            "op_weights": _dump(axis.op_weights) if axis.op_weights else None,
            "replicate_scope": axis.replicate_scope,
            "train": axis.train,
        }
        n_rep = _replicates_for(axis_name, axis, hours)
        return Cell(axis_name, level, hours, pool_id, params, n_rep, axis.train)


def _replicates_for(axis_name: str, axis: Axis, hours: float) -> int:
    key = f"{hours:g}"
    if key not in axis.replicates:
        raise ManifestError(
            f"axes.{axis_name}.replicates: no entry for hours={key}; "
            f"declared hour levels are {sorted(axis.replicates)}"
        )
    return axis.replicates[key]


def _dump(value: Any) -> Any:
    """Recursively convert pydantic models to plain JSON-safe structures."""
    if isinstance(value, BaseModel):
        return _dump(value.model_dump(mode="json", by_alias=True))
    if isinstance(value, Mapping):
        return {str(k): _dump(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(v) for v in value]
    return value


# --------------------------------------------------------------------------- loading


def load_manifest(path: Path) -> Manifest:
    """Read, validate, and cross-check `experiments.yaml` before any work starts."""
    if not path.exists():
        raise ManifestError(f"manifest not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError(
            f"{path}: expected a YAML mapping at the top level, got {type(raw).__name__}"
        )
    try:
        model = ManifestModel.model_validate(raw)
    except ValidationError as exc:
        raise ManifestError(_format_validation_error(path, exc)) from exc
    manifest = Manifest(model, path, raw)
    _cross_validate(manifest)
    return manifest


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"{path.name}: {exc.error_count()} validation error(s)"]
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        got = err.get("input")
        got_repr = repr(got)
        if len(got_repr) > 80:
            got_repr = got_repr[:77] + "..."
        lines.append(f"  {loc}: {err['msg']} (received {got_repr})")
    return "\n".join(lines)


def _cross_validate(man: Manifest) -> None:
    """Checks that need more than one field: references, fit support, invariants."""
    m = man.m
    if m.schema_version != 1:
        raise ManifestError(
            f"schema_version: expected 1, received {m.schema_version}; "
            "this build understands schema version 1 only"
        )

    # Split references resolve.
    for pool in m.pools:
        if pool.split not in m.splits:
            raise ManifestError(
                f"pools[{pool.id}].split: {pool.split!r} is not declared in `splits` "
                f"(declared: {sorted(m.splits)})"
            )
        if m.splits[pool.split].role != "train":
            raise ManifestError(
                f"pools[{pool.id}].split: {pool.split!r} has role "
                f"{m.splits[pool.split].role!r}; pools may only draw from a train "
                "split (I-001)"
            )
    if m.stress.source_split not in m.splits:
        raise ManifestError(
            f"stress.source_split: {m.stress.source_split!r} is not declared in `splits`"
        )
    if m.splits[m.stress.source_split].role != "test":
        raise ManifestError(
            f"stress.source_split: {m.stress.source_split!r} must be a test split (I-001)"
        )

    known_test_sets = {n for n, s in m.splits.items() if s.role == "test"} | {m.stress.id}
    for name in m.eval_protocol.test_sets:
        if name not in known_test_sets:
            raise ManifestError(
                f"eval_protocol.test_sets: {name!r} is neither a declared test split "
                f"nor the stress set (available: {sorted(known_test_sets)})"
            )

    # Axis-level checks.
    for axis_name in sorted(m.axes):
        axis = m.axes[axis_name]
        _validate_axis(man, axis_name, axis)

    if m.analysis.equivalence_axis not in m.axes:
        raise ManifestError(
            f"analysis.equivalence_axis: {m.analysis.equivalence_axis!r} is not a declared axis"
        )
    eq_axis = m.axes[m.analysis.equivalence_axis]
    if eq_axis.fit != "powerlaw":
        raise ManifestError(
            f"analysis.equivalence_axis: axis {m.analysis.equivalence_axis!r} declares "
            f"fit={eq_axis.fit!r}; clean-hour equivalence inverts a power law and "
            "requires fit: powerlaw (D-17)"
        )
    if all(lv.id != m.analysis.equivalence_level for lv in eq_axis.levels):
        raise ManifestError(
            f"analysis.equivalence_level: {m.analysis.equivalence_level!r} is not a level "
            f"of axis {m.analysis.equivalence_axis!r}"
        )

    # Cell-id uniqueness and pool resolution (raises with a field path if broken).
    seen: dict[str, str] = {}
    for cell in man.cells():
        if cell.cell_id in seen:
            raise ManifestError(
                f"axes: cell id {cell.cell_id!r} is produced twice "
                f"(by {seen[cell.cell_id]} and {cell.axis}.{cell.level.id}); "
                "cell ids must be unique (I-023)"
            )
        seen[cell.cell_id] = f"{cell.axis}.{cell.level.id}"


def _validate_axis(man: Manifest, axis_name: str, axis: Axis) -> None:
    distinct_hours = sorted({float(h) for h in axis.hours})
    if len(distinct_hours) != len(axis.hours):
        raise ManifestError(f"axes.{axis_name}.hours: duplicate hour levels {axis.hours}")

    # B-021: a power law cannot be fitted through fewer than three hour levels.
    if axis.fit == "powerlaw" and len(distinct_hours) < MIN_HOUR_LEVELS_FOR_POWERLAW:
        raise ManifestError(
            f"axes.{axis_name}.fit: 'powerlaw' requires at least "
            f"{MIN_HOUR_LEVELS_FOR_POWERLAW} distinct hour levels, but "
            f"axes.{axis_name}.hours declares {len(distinct_hours)} ({distinct_hours}); "
            "declare fit: pointwise or add hour levels (D-17, B-021)"
        )

    for hours in distinct_hours:
        _replicates_for(axis_name, axis, hours)
    for key in axis.replicates:
        if not any(abs(float(key) - h) < 1e-9 for h in distinct_hours):
            raise ManifestError(
                f"axes.{axis_name}.replicates: entry {key!r} does not match any hour "
                f"level in axes.{axis_name}.hours ({distinct_hours})"
            )

    if axis.train:
        if axis.split is None:
            raise ManifestError(f"axes.{axis_name}.split: required when train is true")
        if axis.split not in man.m.splits:
            raise ManifestError(
                f"axes.{axis_name}.split: {axis.split!r} is not declared in `splits`"
            )
        if man.m.splits[axis.split].role != "train":
            raise ManifestError(
                f"axes.{axis_name}.split: {axis.split!r} is not a train split (I-001)"
            )
    if axis.kind == "label_noise":
        if axis.op_weights is None:
            raise ManifestError(f"axes.{axis_name}.op_weights: required for a label_noise axis")
        total = axis.op_weights.sub + axis.op_weights.delete + axis.op_weights.ins
        if total <= 0:
            raise ManifestError(
                f"axes.{axis_name}.op_weights: weights must sum to a positive number, got {total}"
            )
        for level in axis.levels:
            if level.rate is None:
                raise ManifestError(
                    f"axes.{axis_name}.levels[{level.id}].rate: required for a label_noise level"
                )
    if axis.kind == "acoustic":
        for level in axis.levels:
            declared = [f for f in ("snr_db", "codec", "sr_hz") if getattr(level, f) is not None]
            if len(declared) != 1:
                raise ManifestError(
                    f"axes.{axis_name}.levels[{level.id}]: an acoustic level must declare "
                    f"exactly one of snr_db / codec / sr_hz, got {declared or 'none'}"
                )
            if level.snr_db is not None and level.noise_family is None:
                raise ManifestError(
                    f"axes.{axis_name}.levels[{level.id}].noise_family: required alongside snr_db"
                )
            if level.codec == "mp3" and level.bitrate_kbps is None:
                raise ManifestError(
                    f"axes.{axis_name}.levels[{level.id}].bitrate_kbps: required for codec mp3"
                )
    if axis.kind == "diversity":
        for level in axis.levels:
            if level.speaker_filter is None:
                raise ManifestError(
                    f"axes.{axis_name}.levels[{level.id}].speaker_filter: required for a "
                    "diversity level"
                )
    if not axis.train:
        for hours in distinct_hours:
            if hours != 0:
                raise ManifestError(
                    f"axes.{axis_name}.hours: an axis with train: false must declare "
                    f"hours: [0], got {distinct_hours}"
                )


def enabled_noise_families(man: Manifest) -> set[str]:
    """Noise families the manifest actually asks for (drives the D-01 donor branch)."""
    families: set[str] = {man.m.stress.noise_family}
    for axis in man.m.axes.values():
        for level in axis.levels:
            if level.noise_family is not None:
                families.add(level.noise_family)
    return families


def verify_hypotheses_binding(man: Manifest) -> str:
    """Return the on-disk `HYPOTHESES.md` blob hash, checking it against the manifest.

    Raises :class:`ManifestError` when the file is missing or its hash differs
    from ``manifest.hypotheses.blob_sha256`` (I-004, D-19).
    """
    path = man.hypotheses_path
    if not path.exists():
        raise ManifestError(f"hypotheses.path: {man.m.hypotheses.path!r} does not exist at {path}")
    actual = sha256_blob(path.read_bytes())
    if actual != man.m.hypotheses.blob_sha256:
        raise ManifestError(
            f"hypotheses.blob_sha256: {man.m.hypotheses.path} hashes to {actual} but the "
            f"manifest records {man.m.hypotheses.blob_sha256}; update the manifest "
            "deliberately (this re-binds pre-registration, D-19)"
        )
    return actual


def iter_runs(man: Manifest, cell_id: str | None, replicate: int | None) -> Iterator[Run]:
    """Runs selected by the CLI's `--cell` / `--replicate` filters."""
    for run in man.runs():
        if cell_id is not None and run.cell_id != cell_id:
            continue
        if replicate is not None and run.replicate != replicate:
            continue
        yield run


def manifest_summary(man: Manifest) -> str:
    cells = man.cells()
    runs = man.runs()
    return (
        f"{man.path.name}: experiment_id={man.m.experiment_id} "
        f"experiment_hash={short(man.experiment_hash)} "
        f"cells={len(cells)} runs={len(runs)} "
        f"test_sets={len(man.m.eval_protocol.test_sets)}"
    )


def canonical_manifest_json(man: Manifest) -> str:
    return canonical_json(_dump(man.m))


__all__: Sequence[str] = (
    "Axis",
    "Cell",
    "Level",
    "Manifest",
    "ManifestModel",
    "Pool",
    "Recipe",
    "Run",
    "Split",
    "canonical_manifest_json",
    "enabled_noise_families",
    "iter_runs",
    "load_manifest",
    "manifest_summary",
    "verify_hypotheses_binding",
)
