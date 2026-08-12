"""`audio-data-value` command-line entry point.

This module owns two things and nothing else: flag parsing, and the single
mapping from exceptions to process exit codes (D-07, I-016). No other module
calls `sys.exit`, so the exit-code contract is checkable in one place:

* **0** success, including the `analyze`-with-missing-runs warning path (B-004)
* **1** runtime failure — download, decode, OOM, out-of-disk, integrity
* **2** precondition failure — invalid manifest, missing input, drift, lock
  held, unavailable device, hypotheses mismatch
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import EXIT_OK, EXIT_RUNTIME, AudioDataValueError
from .manifest import Manifest, load_manifest, manifest_summary
from .pipeline import analyze as analyze_stage
from .pipeline import evaluate as eval_stage
from .pipeline import perturb as perturb_stage
from .pipeline import prepare as prepare_stage
from .pipeline import train as train_stage
from .pipeline.context import Context, default_workers
from .runtime import log as logging_setup
from .runtime.paths import Workspace
from .runtime.provenance import Provenance

DEFAULT_MANIFEST = "experiments.yaml"
SMOKE_MANIFEST = "experiments.smoke.yaml"

STAGES = ("prepare", "perturb", "train", "eval", "analyze")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-data-value",
        description=(
            "Quantify how audio training-data quality trades against word error rate, "
            "under a pre-registered, resumable experiment grid."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="stage", required=True)

    def common(sub: argparse.ArgumentParser, cell: bool = True) -> None:
        sub.add_argument(
            "--manifest",
            default=None,
            help=f"experiment manifest (default: {DEFAULT_MANIFEST}, or {SMOKE_MANIFEST} "
            "with --smoke)",
        )
        if cell:
            sub.add_argument("--cell", default=None, help="restrict to one cell id")
            sub.add_argument(
                "--replicate", type=int, default=None, help="restrict to one replicate index"
            )
        sub.add_argument(
            "--smoke",
            action="store_true",
            help="run the end-to-end smoke grid on the vendored fixture corpus (R-009)",
        )
        sub.add_argument(
            "--device",
            default="auto",
            choices=("auto", "cuda", "mps", "cpu"),
            help="compute device; 'auto' resolves CUDA > MPS > CPU (D-08)",
        )
        sub.add_argument("--workers", type=int, default=None, help="parallel clip workers")
        sub.add_argument(
            "--force",
            action="store_true",
            help="destroy and rebuild units that are complete or have drifted (B-008)",
        )
        sub.add_argument("--verbose", action="store_true", help="debug logging")

    for name, help_text in (
        ("prepare", "download splits, build pools, test sets, and the stress set (R-001)"),
        ("perturb", "materialise one dataset instance per (cell, replicate) (R-002)"),
        ("train", "fine-tune one run under the frozen recipe (R-003)"),
        ("eval", "score runs on every declared test set (R-004)"),
        ("analyze", "tables, fits, figures, verdicts, published snapshot (R-005)"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        common(sub, cell=name != "prepare")
        if name == "analyze":
            sub.add_argument(
                "--post-hoc",
                action="store_true",
                help="proceed despite a hypotheses-hash mismatch, stamping every artifact "
                "POST-HOC (B-018)",
            )
    return parser


def _manifest_path(args: argparse.Namespace) -> Path:
    if args.manifest:
        return Path(args.manifest)
    return Path(SMOKE_MANIFEST if args.smoke else DEFAULT_MANIFEST)


def _context(args: argparse.Namespace, man: Manifest) -> Context:
    return Context(
        man=man,
        ws=Workspace(man.root),
        prov=Provenance.capture(man.path.parent),
        device=args.device,
        force=bool(args.force),
        workers=args.workers if args.workers else default_workers(),
        smoke=bool(args.smoke),
    )


def _run_stage(args: argparse.Namespace, ctx: Context) -> str:
    stage = args.stage
    cell = getattr(args, "cell", None)
    replicate = getattr(args, "replicate", None)
    if stage == "prepare":
        return prepare_stage.run(ctx).render()
    if stage == "perturb":
        summary = perturb_stage.run(ctx, cell, replicate)
        text = summary.render()
        if summary.failures:
            print(text)
            raise SystemExit(EXIT_RUNTIME)
        return text
    if stage == "train":
        return train_stage.run(ctx, cell, replicate).render()
    if stage == "eval":
        return eval_stage.run(ctx, cell, replicate).render()
    if stage == "analyze":
        return analyze_stage.run(ctx, post_hoc=bool(getattr(args, "post_hoc", False))).render()
    raise AssertionError(f"unknown stage {stage!r}")  # pragma: no cover


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging_setup.configure(verbose=bool(args.verbose))
    log = logging_setup.get("cli")
    started = time.perf_counter()
    try:
        man = load_manifest(_manifest_path(args))
        ctx = _context(args, man)
        log.info("%s", manifest_summary(man))
        text = _run_stage(args, ctx)
    except SystemExit as exc:  # raised by a stage that already printed its table
        return int(exc.code or EXIT_RUNTIME)
    except AudioDataValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("interrupted; no _COMPLETE marker was written", file=sys.stderr)
        return EXIT_RUNTIME
    except Exception as exc:
        log.exception("unhandled failure in stage %s", args.stage)
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    elapsed = time.perf_counter() - started
    print(text)
    print(
        f"\n[{args.stage}] git={ctx.prov.git_sha} experiment_hash={man.experiment_hash[:12]} "
        f"hypotheses_hash={man.hypotheses_hash[:12]} device={ctx.device} "
        f"wall_clock={elapsed:.2f}s"
    )
    if args.smoke:
        print(f"SMOKE OK  stage={args.stage}  seconds={elapsed:.2f}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
