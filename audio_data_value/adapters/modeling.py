"""Model, processor, and dataset wiring for Whisper fine-tuning and decoding.

`train` runs an explicit loop rather than `Seq2SeqTrainer` so that every
hyperparameter that reaches the optimiser is one this repository read out of
`experiments.yaml`. That is what makes I-026 checkable: the runtime-resolved
recipe can be compared, field by field, against the manifest recipe before step
one, instead of being entangled with a framework's defaults.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..domain.hashing import sha256_hex
from ..errors import MissingInputError, RuntimeFailureError
from ..manifest import Manifest, ModelSpec, Recipe
from ..runtime.offline import require_cached_hub_model, require_local_model
from . import audio as au

SAMPLE_RATE = 16_000


def _source(man: Manifest) -> tuple[str, ModelSpec]:
    spec = man.m.model
    if spec.local_dir:
        return str(require_local_model(man.resolve(spec.local_dir))), spec
    if spec.hub_id:
        require_cached_hub_model(spec.hub_id)
        return spec.hub_id, spec
    raise MissingInputError("model: declare either hub_id or local_dir")


def load_processor(man: Manifest) -> Any:
    from transformers import WhisperProcessor

    source, _ = _source(man)
    return WhisperProcessor.from_pretrained(
        source,
        language=man.m.eval_protocol.decoding.language,
        task=man.m.eval_protocol.decoding.task,
    )


def load_model(man: Manifest, checkpoint: Path | None = None) -> Any:
    """Load a fine-tuned checkpoint, a pretrained model, or a seeded random init."""
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    source, spec = _source(man)
    if checkpoint is not None:
        return WhisperForConditionalGeneration.from_pretrained(str(checkpoint))
    if spec.init == "pretrained":
        return WhisperForConditionalGeneration.from_pretrained(source)
    # Random init: the smoke path. Deterministic in the declared seed so a smoke
    # run is reproducible without shipping weights (D-12).
    config = WhisperConfig.from_pretrained(source)
    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(spec.init_seed if spec.init_seed is not None else 0)
        model = WhisperForConditionalGeneration(config)
    finally:
        torch.random.set_rng_state(generator_state)
    from transformers import GenerationConfig

    # the fixture always ships a generation config; a hub model may not
    with contextlib.suppress(OSError):
        model.generation_config = GenerationConfig.from_pretrained(source)
    return model


def model_identity(man: Manifest) -> str:
    spec = man.m.model
    return sha256_hex(
        {
            "hub_id": spec.hub_id,
            "local_dir": spec.local_dir,
            "init": spec.init,
            "init_seed": spec.init_seed,
        }
    )


# --------------------------------------------------------------------------- data


@dataclass
class Example:
    clip_id: str
    audio_path: str
    audio_sha256: str
    transcript: str


class ClipDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """Log-mel features plus tokenised labels, read straight off disk.

    Every read verifies the recorded content digest (I-022), so training on a
    tampered or truncated clip is impossible rather than merely unlikely.
    """

    def __init__(
        self,
        examples: list[Example],
        processor: Any,
        max_audio_s: float,
        max_label_tokens: int,
        unit_id: str,
    ) -> None:
        self.examples = examples
        self.processor = processor
        self.max_audio_s = max_audio_s
        self.max_label_tokens = max_label_tokens
        self.unit_id = unit_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        clip = au.read_pool_clip(
            Path(example.audio_path), example.audio_sha256, self.unit_id, example.clip_id
        )
        samples = clip.samples
        if clip.sample_rate != SAMPLE_RATE:
            samples = au.resample(clip, SAMPLE_RATE).samples
        limit = int(self.max_audio_s * SAMPLE_RATE)
        samples = samples[:limit]
        features = self.processor.feature_extractor(
            np.asarray(samples, dtype=np.float32),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        ).input_features[0]
        labels = self.processor.tokenizer(
            example.transcript, truncation=True, max_length=self.max_label_tokens
        ).input_ids
        return {"input_features": features, "labels": labels, "clip_id": example.clip_id}


def collate(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    features = torch.stack([b["input_features"] for b in batch])
    longest = max(len(b["labels"]) for b in batch)
    labels = torch.full((len(batch), longest), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        labels[i, : len(item["labels"])] = torch.tensor(item["labels"], dtype=torch.long)
    _ = pad_token_id
    return {
        "input_features": features,
        "labels": labels,
        "clip_ids": [b["clip_id"] for b in batch],
    }


# --------------------------------------------------------------------------- recipe


@dataclass(frozen=True)
class ResolvedRecipe:
    """The hyperparameters that actually reach the optimiser (I-026)."""

    optimizer: str
    lr: float
    betas: tuple[float, float]
    weight_decay: float
    lr_schedule: str
    warmup_ratio: float
    epochs: float
    per_device_batch_size: int
    grad_accum: int
    max_audio_s: float
    max_grad_norm: float
    label_smoothing: float
    gradient_checkpointing: bool
    precision: str
    max_steps: int | None
    max_label_tokens: int

    def as_manifest_shape(self, device: str, declared_precision: dict[str, str]) -> dict[str, Any]:
        precision = dict(declared_precision)
        precision[device] = self.precision
        return {
            "optimizer": self.optimizer,
            "lr": self.lr,
            "betas": list(self.betas),
            "weight_decay": self.weight_decay,
            "lr_schedule": self.lr_schedule,
            "warmup_ratio": self.warmup_ratio,
            "epochs": self.epochs,
            "per_device_batch_size": self.per_device_batch_size,
            "grad_accum": self.grad_accum,
            "max_audio_s": self.max_audio_s,
            "max_grad_norm": self.max_grad_norm,
            "label_smoothing": self.label_smoothing,
            "gradient_checkpointing": self.gradient_checkpointing,
            "precision": precision,
            "max_steps": self.max_steps,
            "max_label_tokens": self.max_label_tokens,
        }


def resolve_recipe(recipe: Recipe, device: str) -> ResolvedRecipe:
    """Resolve the manifest recipe for ``device`` without altering any value.

    The only device-dependent field is precision, and its value per device is
    itself declared in the manifest. Nothing else may vary, for any reason,
    including OOM (D-02, B-020).
    """
    precision = getattr(recipe.precision, device, "fp32")
    return ResolvedRecipe(
        optimizer=recipe.optimizer,
        lr=recipe.lr,
        betas=recipe.betas,
        weight_decay=recipe.weight_decay,
        lr_schedule=recipe.lr_schedule,
        warmup_ratio=recipe.warmup_ratio,
        epochs=recipe.epochs,
        per_device_batch_size=recipe.per_device_batch_size,
        grad_accum=recipe.grad_accum,
        max_audio_s=recipe.max_audio_s,
        max_grad_norm=recipe.max_grad_norm,
        label_smoothing=recipe.label_smoothing,
        gradient_checkpointing=recipe.gradient_checkpointing,
        precision=precision,
        max_steps=recipe.max_steps,
        max_label_tokens=recipe.max_label_tokens,
    )


def autocast_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":  # pragma: no cover - not used by the shipped manifest
        return torch.float16
    return None


def lr_at(step: int, total_steps: int, peak_lr: float, warmup_ratio: float) -> float:
    """Linear warmup over ``warmup_ratio`` of the run, then linear decay to zero (D-02)."""
    if total_steps <= 0:
        return peak_lr
    warmup = max(1, round(warmup_ratio * total_steps))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    remaining = total_steps - warmup
    if remaining <= 0:
        return peak_lr
    return peak_lr * max(0.0, (total_steps - step) / remaining)


def assert_no_oom_fallback(exc: BaseException, recipe_hash: str, resolved: ResolvedRecipe) -> None:
    """B-020: OOM aborts the run. There is deliberately no batch-size fallback."""
    from ..errors import OutOfMemoryFailureError

    raise OutOfMemoryFailureError(
        f"out of memory during training ({exc}). The resolved recipe was "
        f"batch={resolved.per_device_batch_size} grad_accum={resolved.grad_accum} "
        f"precision={resolved.precision} gradient_checkpointing="
        f"{resolved.gradient_checkpointing} (recipe_hash={recipe_hash}). This run is "
        "aborted with no fallback: silently shrinking the batch would make exactly one "
        "run numerically incomparable while recipe_hash still claimed conformity (I-002). "
        "To fit, edit experiments.yaml:recipe — which invalidates every prior run of this "
        "experiment via drift (B-008)."
    ) from exc


def ensure_generation_ready(model: Any, language: str, task: str) -> None:
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:  # pragma: no cover - defensive
        raise RuntimeFailureError("model has no generation_config; cannot decode reproducibly")
    generation_config.language = language
    generation_config.task = task
