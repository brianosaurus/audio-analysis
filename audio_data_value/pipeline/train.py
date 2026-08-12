"""`train`: fine-tune one run under the single frozen recipe.

Covers R-003, R-013, B-002, B-003, B-016, B-020 and enforces I-002, I-014,
I-023, I-026.

The loop is explicit rather than framework-driven so that the hyperparameters
reaching the optimiser are exactly the ones read from `experiments.yaml`. Before
step one the runtime-resolved recipe is hashed and compared with the manifest
recipe hash; a mismatch aborts (I-026). There is no OOM fallback of any kind
(B-020).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..adapters import modeling
from ..domain.coerce import as_float, as_int
from ..domain.hashing import sha256_hex
from ..errors import MissingInputError, RuntimeFailureError
from ..manifest import Run
from ..runtime import markers
from ..runtime.atomic import write_json_atomic
from ..runtime.device import resolve_device, seed_everything
from ..runtime.locks import unit_lock
from ..runtime.log import get
from ..runtime.offline import enforce_offline
from ..runtime.paths import lock_path
from .context import Context, remove_tree
from .corpus import read_unit_manifest
from .perturb import perturb_seed_for, train_seed_for

log = get("train")

CHECKPOINT_VALID = "_VALID"


@dataclass
class RunSummary:
    cell_id: str
    replicate: int
    n_steps: int = 0
    wall_clock_s: float = 0.0
    device_hours: float = 0.0
    skipped: bool = False
    checkpoint: str = ""
    checkpoint_mb: float = 0.0


@dataclass
class TrainSummary:
    runs: list[RunSummary] = field(default_factory=list)

    def render(self) -> str:
        lines = ["", "cell                                            r  steps    wall_s  ckpt_MB"]
        for row in self.runs:
            lines.append(
                f"{row.cell_id:<47} {row.replicate:<2} {row.n_steps:>5} {row.wall_clock_s:>9.1f} "
                f"{row.checkpoint_mb:>8.1f}" + ("  (skipped)" if row.skipped else "")
            )
        return "\n".join(lines)


def require_instance(ctx: Context, run: Run) -> Path:
    """B-002. Refuse to start when the run's dataset instance does not exist."""
    unit = ctx.ws.instance(run.cell_id, run.replicate)
    if not markers.is_complete(unit):
        raise MissingInputError(
            f"cell dataset for ({run.cell_id}, r{run.replicate}) is missing or incomplete at "
            f"{unit}. Create it with:\n"
            f"  audio-data-value perturb --manifest {ctx.man.path.name} "
            f"--cell {run.cell_id} --replicate {run.replicate}"
        )
    return unit


def assert_recipe_conformity(ctx: Context, resolved: modeling.ResolvedRecipe) -> str:
    """I-026. `recipe_hash` is computed from the runtime value, never the manifest text."""
    declared = ctx.man.m.recipe.precision.model_dump(mode="json")
    runtime_shape = resolved.as_manifest_shape(ctx.device, declared)
    runtime_hash = sha256_hex(runtime_shape)
    if runtime_hash != ctx.man.recipe_hash:
        raise RuntimeFailureError(
            "the runtime-resolved recipe differs from experiments.yaml:recipe "
            f"(runtime {runtime_hash} vs manifest {ctx.man.recipe_hash}). No run may train "
            "under an altered recipe (I-002, I-026)."
        )
    return runtime_hash


def _checkpoint_state(path: Path) -> dict[str, object] | None:
    state_file = path / "state.json"
    if not (path / CHECKPOINT_VALID).exists() or not state_file.exists():
        return None
    try:
        return dict(json.loads(state_file.read_text()))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - corrupt checkpoint
        return None


def _save_checkpoint(
    path: Path, model: object, optimizer: torch.optim.Optimizer, step: int, epoch: float
) -> None:
    """Write a checkpoint whose `_VALID` sentinel lands last (same protocol as I-008)."""
    tmp = path.with_name(path.name + ".writing")
    remove_tree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp)  # type: ignore[attr-defined]
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    write_json_atomic(tmp / "state.json", {"step": step, "epoch": epoch})
    (tmp / CHECKPOINT_VALID).write_text("ok\n")
    remove_tree(path)
    tmp.replace(path)


def prune_checkpoints(run_dir: Path, keep: str) -> tuple[str, float]:
    """B-016. Keep only the last checkpoint; a pruning failure is a warning."""
    last = run_dir / "checkpoint-last"
    for path in sorted(run_dir.glob("checkpoint-*")):
        if path == last:
            continue
        try:
            remove_tree(path)
        except OSError as exc:  # pragma: no cover - best effort
            log.warning("could not prune %s: %s", path, exc)
    if keep == "none":
        remove_tree(last)
        return "", 0.0
    size = sum(p.stat().st_size for p in last.rglob("*") if p.is_file()) / 1e6
    return str(last), size


def train_one(ctx: Context, run: Run) -> RunSummary:
    unit = require_instance(ctx, run)
    run_dir = ctx.ws.run_dir(run.cell_id, run.replicate)
    resolved = modeling.resolve_recipe(ctx.man.m.recipe, ctx.device)
    recipe_hash = assert_recipe_conformity(ctx, resolved)

    marker = ctx.marker(
        "run",
        run.key,
        run.unit_params,
        replicate=run.replicate,
        perturb_seed=perturb_seed_for(ctx, run),
        train_seed=train_seed_for(ctx, run),
    )
    marker.recipe_hash = recipe_hash
    if markers.check_drift(run_dir, marker, ctx.force):
        log.info("run %s: complete, skipping", run.key)
        ledger = _read_ledger(run_dir)
        return RunSummary(
            run.cell_id,
            run.replicate,
            as_int(ledger.get("n_steps", 0)),
            as_float(ledger.get("wall_clock_s", 0.0)),
            as_float(ledger.get("device_hours", 0.0)),
            skipped=True,
            checkpoint=str(ctx.ws.checkpoint_last(run.cell_id, run.replicate)),
        )

    train_seed = train_seed_for(ctx, run)
    seed_everything(train_seed)

    processor = modeling.load_processor(ctx.man)
    clips = read_unit_manifest(unit / "manifest.jsonl")
    examples = [
        modeling.Example(c.clip_id, c.audio_path, c.audio_sha256, c.transcript) for c in clips
    ]
    dataset = modeling.ClipDataset(
        examples, processor, resolved.max_audio_s, resolved.max_label_tokens, run.key
    )
    generator = torch.Generator()
    generator.manual_seed(train_seed % (2**31 - 1))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=resolved.per_device_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=lambda b: modeling.collate(b, processor.tokenizer.pad_token_id),
        drop_last=False,
    )

    batches_per_epoch = max(1, math.ceil(len(dataset) / resolved.per_device_batch_size))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / resolved.grad_accum))
    total_steps = max(1, round(steps_per_epoch * resolved.epochs))
    if resolved.max_steps is not None:
        total_steps = min(total_steps, resolved.max_steps)

    checkpoint = ctx.ws.checkpoint_last(run.cell_id, run.replicate)
    state = _checkpoint_state(checkpoint)
    start_step = as_int(state["step"]) if state else 0
    model = modeling.load_model(ctx.man, checkpoint if state else None)
    model.config.use_cache = False
    if resolved.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(ctx.device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=resolved.lr,
        betas=resolved.betas,
        weight_decay=resolved.weight_decay,
    )
    if state and (checkpoint / "optimizer.pt").exists():
        try:
            optimizer.load_state_dict(
                torch.load(checkpoint / "optimizer.pt", map_location=ctx.device)
            )
            log.info("run %s: resumed from step %d (B-003)", run.key, start_step)
        except (RuntimeError, EOFError) as exc:  # pragma: no cover - corrupt optimiser state
            log.warning("run %s: optimiser state unusable (%s); restarting the run", run.key, exc)
            start_step = 0
            model = modeling.load_model(ctx.man, None)
            model.config.use_cache = False
            if resolved.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            model.to(ctx.device)
            model.train()
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=resolved.lr,
                betas=resolved.betas,
                weight_decay=resolved.weight_decay,
            )

    dtype = modeling.autocast_dtype(resolved.precision)
    log_path = run_dir / "train_log.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    step = start_step
    micro = 0
    accumulated = 0.0
    log_lines: list[str] = []

    try:
        while step < total_steps:
            for batch in loader:
                if step >= total_steps:
                    break
                lr = modeling.lr_at(step, total_steps, resolved.lr, resolved.warmup_ratio)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                features = batch["input_features"].to(ctx.device)
                labels = batch["labels"].to(ctx.device)
                if dtype is not None:  # pragma: no cover - CUDA-only path
                    with torch.autocast(device_type=ctx.device, dtype=dtype):
                        loss = model(input_features=features, labels=labels).loss
                else:
                    loss = model(input_features=features, labels=labels).loss
                (loss / resolved.grad_accum).backward()
                accumulated += float(loss.detach())
                micro += 1
                if micro % resolved.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), resolved.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    log_lines.append(
                        json.dumps(
                            {
                                "step": step,
                                "loss": accumulated / resolved.grad_accum,
                                "lr": lr,
                                "epoch": step / steps_per_epoch,
                            }
                        )
                    )
                    accumulated = 0.0
            if micro == 0:  # pragma: no cover - empty dataset guarded upstream
                break
    except torch.cuda.OutOfMemoryError as exc:  # pragma: no cover - no CUDA in CI
        remove_tree(run_dir)
        modeling.assert_no_oom_fallback(exc, recipe_hash, resolved)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            remove_tree(run_dir)
            modeling.assert_no_oom_fallback(exc, recipe_hash, resolved)
        raise

    wall = time.perf_counter() - started
    _save_checkpoint(checkpoint, model, optimizer, step, step / steps_per_epoch)
    log_path.write_text("\n".join(log_lines) + ("\n" if log_lines else ""))
    kept, size_mb = prune_checkpoints(run_dir, ctx.man.m.limits.keep_checkpoints)

    ledger = {
        "n_steps": step,
        "total_steps_planned": total_steps,
        "wall_clock_s": wall,
        "device_hours": wall / 3600.0,
        "device": ctx.device,
        "n_examples": len(dataset),
        "steps_per_epoch": steps_per_epoch,
    }
    write_json_atomic(run_dir / "ledger.json", ledger)

    marker.output_count = step
    marker.output_digest = sha256_hex({"steps": step, "examples": len(dataset)})
    marker.extra = {"ledger": ledger, "checkpoint": kept}
    markers.finalize(run_dir, marker)
    return RunSummary(
        run.cell_id,
        run.replicate,
        step,
        wall,
        wall / 3600.0,
        checkpoint=kept,
        checkpoint_mb=size_mb,
    )


def _read_ledger(run_dir: Path) -> dict[str, object]:
    path = run_dir / "ledger.json"
    if not path.exists():
        return {}
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError):  # pragma: no cover
        return {}


def run(ctx: Context, cell_id: str | None = None, replicate: int | None = None) -> TrainSummary:
    enforce_offline()
    ctx.device = resolve_device(ctx.device)
    summary = TrainSummary()
    for item in ctx.man.runs():
        if cell_id is not None and item.cell_id != cell_id:
            continue
        if replicate is not None and item.replicate != replicate:
            continue
        if not item.cell.train:
            log.info("run %s: declared train: false, no training required (D-25)", item.key)
            continue
        run_dir = ctx.ws.run_dir(item.cell_id, item.replicate)
        run_dir.mkdir(parents=True, exist_ok=True)
        with unit_lock(lock_path(run_dir), item.key):
            summary.runs.append(train_one(ctx, item))
    return summary


def free_disk_mb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / 1e6
