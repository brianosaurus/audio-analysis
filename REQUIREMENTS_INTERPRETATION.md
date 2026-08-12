# Requirements Interpretation

Source: README.md ("Project brief" for `audio-data-value`), as of repository
state on 2026-08-11. No source code, tests, or prior implementation exist yet;
this document interprets the brief only.

## 1. Required functionality

Derived from README "Functional requirements" table, Must-priority rows, and
"Scope":

- R-001 `prepare`: download LibriSpeech (train-clean-100, dev-clean,
  test-clean, test-other), verify against published checksums, build
  hour-denominated training pools (5/10/25/50 h) with a fixed seed.
- R-002 `perturb`: materialize a grid cell's dataset from a pool plus
  perturbation parameters, deterministically per seed, without mutating the
  source pool. Perturbation modules:
  - label noise (word substitute/delete/insert at 5/10/20%),
  - acoustic degradation (additive noise at 20/10/5 dB SNR; 32 kbps MP3
    transcode; 8 kHz downsample/upsample),
  - speaker diversity (fixed-hours pools from 10 speakers vs. max available).
- R-003 `train`: fine-tune `openai/whisper-small` on one cell with a single
  fixed recipe (optimizer, LR schedule, epochs, batch size, defined once in
  the manifest), writing checkpoints and a training log per cell.
- R-004 `eval`: compute WER/CER (via `jiwer`) on test-clean, test-other, and a
  held-out stress set (test-clean at 5 dB SNR) for a trained cell; append one
  row per (cell, seed, test set) to `results/results.parquet`.
- R-005 `analyze`: produce per-axis dose-response tables, power-law fits of
  WER vs. hours per quality level, bootstrap confidence intervals over seeds
  and test clips, a "clean-hour equivalence" table, and figures (PNG+SVG,
  underlying data as Parquet) — from `results.parquet` alone.
- R-006 Every stage is resumable: reruns skip complete cells and finish
  interrupted ones.
- R-007 The full experiment grid lives in one versioned manifest
  (`experiments.yaml`); no cell parameters live in code.
- R-008 QC metrics (per-clip SNR estimate, duration, silence ratio,
  label-audio length-ratio flag) computed for every pool and every perturbed
  cell, stored as Parquet.
- R-009 `--smoke` runs all five subcommands end-to-end on a reduced corpus
  (≤10 min audio, 1 training step/cell) in ≤15 min on CPU, exercising every
  perturbation type.
- R-010 Every run records git SHA, manifest hash, seed, package versions, and
  device into its results row.
- Data-QC module (Scope bullet, overlaps R-008).
- A CLI entry point `audio-data-value` with the five subcommands and the
  shared flags listed in "Interfaces."
- `experiments.yaml` schema owned by the project, validated on load with
  actionable error messages.
- `HYPOTHESES.md`: pre-registered directional hypotheses per axis, committed
  before any result exists (also I-004).

## 2. Optional functionality

Should/Could-priority rows and explicitly optional scope items:

- R-011 (Should): label-noise corruption preserves a word-level alignment log
  so injected errors are auditable per clip.
- R-012 (Should): `analyze` emits a per-hypothesis verdict table keyed to
  `HYPOTHESES.md` IDs (supported/refuted/inconclusive with CI bounds).
- R-013 (Could): a cost/time ledger accumulating wall-clock and device-hours
  per cell.
- Common Voice or other license-gated datasets — documented optional
  extension only, not in the required path (per Non-goals).
- Choice of additive-noise source (vendored CC0 noise vs. generated
  pink/babble) — README defaults to generated unless decided otherwise at
  plan stage (see Ambiguities/Open questions).

## 3. Constraints

From README "Constraints" and "Scope"/"Non-goals" where they bound
implementation choices:

- Python 3.11+; PyTorch + Hugging Face `transformers`/`datasets`; `jiwer` for
  WER; `soundfile`/`torchaudio` for audio I/O; `pandas`+`pyarrow` for results;
  `matplotlib` for figures. No proprietary dependencies.
- Must run a full non-smoke cell on one NVIDIA GPU, 16 GB VRAM; `--smoke` must
  run CPU-only, including on macOS.
- Single-device only; no multi-GPU or distributed training (Non-goals).
- No hyperparameter search; recipe values are fixed inputs (Non-goals).
- No novel model architectures; no SOTA WER claims (Non-goals).
- No generative audio/TTS/speech synthesis of any kind (Non-goals).
- No serving API, web UI, or dashboard; outputs are files only (Non-goals).
- Disk budget ≤120 GB total across raw data, pools, cells, checkpoints;
  intermediate checkpoints beyond the last per cell are pruned.
- No network access during `train`/`eval`/`analyze` once models/data are
  cached (offline-friendly for long runs); downloads only from LibriSpeech
  (OpenSLR) URLs declared in the manifest.
- Repository must be publishable: no credentials, no absolute local paths in
  committed files, license file included.
- Verification tooling constraint: `ruff check`, `ruff format --check`, and
  `mypy` must be clean; `pytest` suite required with specific coverage areas
  (see Verification section of README).

## 4. User-visible behaviors

Transcribed from README "User-visible behavior" table (B-001…B-006), with the
`--smoke` flag and `--device` selector from "Interfaces" as additional visible
surface.

| ID | Trigger | Expected result | Failure behavior | Verification |
|---|---|---|---|---|
| B-001 | `audio-data-value prepare --manifest experiments.yaml` | Pools built under `data/pools/`, QC Parquet written, summary table printed (pool, hours, clips, speakers) | Non-zero exit naming the failed download/checksum and the file; partial pools removed or marked incomplete | Manual: run `prepare` on a clean checkout; automated: pytest checksum/subsetting determinism tests |
| B-002 | `audio-data-value train --cell <id>` when that cell's dataset is missing | Refuses to start; names the missing cell dataset and the `perturb` command that creates it | Exit 2, no checkpoint directory created | Manual: invoke `train` before `perturb`; automated: unit test on the guard check |
| B-003 | Interrupt `train` mid-cell, then re-run the same command | Training resumes from last checkpoint or restarts the cell cleanly; already-completed cells skipped with a log line each | — (this row defines the recovery path, not a failure) | Manual: kill-and-rerun test; automated: pytest resumability test (kill and re-run completes a cell) |
| B-004 | `audio-data-value analyze` with fewer completed cells than the manifest defines | Produces outputs for completed cells; prints explicit list of missing cells; exits 0 with a warning | — (partial-data path is itself the defined behavior) | Manual: run `analyze` with an artificially incomplete `results.parquet`; automated: schema/warning-path test |
| B-005 | Run any subcommand with `--smoke` | Same code path runs on the reduced corpus; prints `SMOKE OK` with per-stage timings on success | Non-zero exit naming the first failed stage | Automated: startup smoke chain (`prepare --smoke && perturb --smoke && train --smoke && eval --smoke && analyze --smoke`) |
| B-006 | A corrupt or undecodable audio file appears in a pool | Clip quarantined to `data/quarantine/` with a reason row in the QC Parquet; run continues; run summary states the quarantine count | — (quarantine-and-continue is the defined non-failure path) | Manual: inject a corrupt fixture clip; automated: pytest QC fixture test |

## 5. System behaviors

Internal/non-directly-user-facing behaviors implied by the invariants,
architecture notes, and data layout in README:

- Filesystem is the sole authoritative state; nothing is held only in memory
  across a run (per "Data and state").
- Layout: `data/raw/`, `data/pools/`, `data/cells/<cell-id>/`,
  `runs/<cell-id>/<seed>/`, `results/results.parquet`, `results/analysis/`.
  `experiments.yaml` and `HYPOTHESES.md` are versioned in git; `data/`,
  `runs/`, `results/` are gitignored except `results/analysis/`.
- Completion protocol: a stage-specific `_COMPLETE` marker is written last for
  each unit of work; absence of the marker means the unit is treated as
  interrupted and is rebuilt on the next run (backs R-006, B-003, B-004).
- Concurrency guard: a lock file per cell detects and refuses a second
  concurrent invocation on the same cell with a clear message.
- `results/results.parquet` is append-only; a row is written only after its
  evaluation fully completes (I-005) — implies eval writes must be atomic
  with respect to process interruption.
- `data/pools/` is immutable once written by `prepare`; `perturb` writes only
  new cell directories, never touches pool sources (I-006).
- Test/dev sets are never perturbed, subsetted, or used for training; the
  stress set is a read-only derived copy of test-clean (I-001).
- For a fixed (manifest, seed), `prepare` and `perturb` are bit-reproducible
  on the same platform (I-003).
- Every grid cell uses byte-identical recipe hyperparameters; only data and
  seed vary between cells (I-002).
- `experiments.yaml` is validated on load, before any work begins, against an
  actionable-error schema.
- `HYPOTHESES.md` must exist, committed, before the first `analyze` output is
  produced, and `analyze` never edits it (I-004).

## 6. Failure behaviors

From README "Failure behavior" section and the B-table's failure columns:

- Invalid manifest: fail at load time with the field path and expected type,
  before any work starts.
- Download failure or checksum mismatch: fail that pool entirely; leave no
  partial pool marked complete; continue processing other pools ("prepare is
  all-or-nothing per pool").
- Undecodable/corrupt clip: quarantine and continue (B-006), not a hard
  failure.
- Interrupted training: resume per B-003, not a hard failure.
- Concurrent invocation on the same cell: detected via lock file; second
  invocation refused with a clear message (distinct from a crash).
- Out-of-disk during any stage: fail loudly, naming the path; the
  `_COMPLETE` marker protocol guarantees the partial output is discarded and
  rebuilt on rerun.
- `analyze` with missing cells: visible warning, exit 0, never silent
  interpolation of missing data (B-004) — explicitly not a failure state.
- `train --cell <id>` on a cell with no perturbed dataset: refuse to start,
  exit 2, name the missing dataset and the command to create it (B-002).

## 7. Ambiguities

Points in README that are flagged as open, or that are underspecified for an
implementer:

- Additive-noise source for SNR mixing (vendored CC0 real noise vs. generated
  pink/babble only) is explicitly unresolved in "Open questions"; README
  states a default (generated) "unless decided otherwise," which reads as a
  provisional default pending an explicit decision, not a final one.
- Exact fixed recipe values (LR, epochs, effective batch size) are explicitly
  "proposed at plan stage," i.e., not yet fixed by this brief.
- Whether `train` uses parameter-efficient fine-tuning (LoRA) vs. full
  fine-tuning to fit the 16 GB VRAM budget is explicitly deferred to plan
  stage.
- Diversity-axis hour counts (whether train-clean-100's speaker distribution
  actually supports 50 h from 10 speakers) are explicitly flagged as needing
  computation and possible adjustment at plan stage.
- "Definition of done" says "the full grid... is executable... at least the
  smoke grid has actually been executed end-to-end" — it is ambiguous whether
  the full (non-smoke) grid must actually be executed and produce real result
  figures for the write-up, or whether executability alone (smoke-verified)
  satisfies done. The write-up itself is explicitly out of scope, which
  suggests the latter, but "result tables and figures for a write-up" in the
  Summary implies real results are a goal, not just a side effect.
- R-012's verdict categories ("supported / refuted / inconclusive") are named
  but the decision rule (e.g., CI excludes zero effect, threshold on effect
  size) is not specified.
- B-002's failure behavior says "Exit 2" specifically, while other failure
  paths (B-001, B-005) only say "non-zero exit" — unclear if exit-code values
  are meant to be a stable, enforced contract across all subcommands or just
  illustrative for B-002.
- "device_hours" for R-013 (Could) is not defined precisely (wall-clock only,
  or GPU-utilization-weighted); low priority given it's Could.

## 8. Assumptions

Reasonable readings adopted where README is silent, to be confirmed at plan
stage:

- "Published checksums" in R-001 refers to the official OpenSLR-published
  checksums for the LibriSpeech tarballs; these are fetched or hardcoded from
  the manifest's declared URLs, not independently sourced.
- "Fixed seed" for subsetting in R-001 is a single manifest-level seed
  (distinct from the per-axis seeds used in perturbation/training), applied
  deterministically to speaker/utterance selection per pool.
- `--device auto` selects the best available device in the order
  CUDA > MPS > CPU, consistent with common tooling convention; README does
  not state the order explicitly.
- Exit code conventions beyond B-002's explicit "Exit 2" follow a simple
  scheme (0 = success/warning-only, 1 = generic failure, 2 = precondition
  failure such as missing input), to be made concrete at plan stage.
- "Same platform" in I-003 (bit-reproducibility) means same OS/CPU
  architecture combination; cross-platform floating-point/library differences
  are out of scope for the reproducibility guarantee.
- The stress set (test-clean at 5 dB SNR) is built once, read-only from
  test-clean, and cached — not regenerated per cell — since I-001 forbids
  perturbing test-clean itself and README frames it as a single derived
  artifact.
- "results/analysis/" being the one non-gitignored subpath under
  `results/` means generated tables/figures are meant to be committed as the
  public research artifact; `results.parquet` itself (under `results/`) is
  gitignored and regenerated locally.

## 9. Explicit non-goals

Directly from README "Non-goals":

- No generative audio, TTS, or speech synthesis of any kind.
- No multi-GPU or distributed training; single-device only.
- No hyperparameter search; the recipe is a fixed input, not a tuned output.
- No novel model architectures and no claims of state-of-the-art WER.
- No serving API, web UI, or dashboard; outputs are files.
- No Common Voice or other license-gated datasets in the required path (may
  be documented as an optional extension only).
- The write-up prose itself is out of scope; the pipeline produces numbers
  and figures, not the essay.

## 10. Definition of done

Directly from README "Definition of done," restated as a checklist:

- All Must-priority requirements (R-001–R-010) implemented; `--smoke` prints
  `SMOKE OK` end-to-end on a clean checkout on CPU.
- The full grid in the shipped `experiments.yaml` (quantity baseline × 4
  levels; label noise × 3 levels × 3 seeds; acoustic × 3 perturbations;
  diversity × 2 levels) is executable without code edits; at minimum the
  smoke grid has actually been executed end-to-end by the pipeline.
- `analyze` produces: one dose-response figure per axis, the clean-hour
  equivalence table, and the hypothesis verdict table (R-012), all
  regenerable from `results.parquet` alone.
- `HYPOTHESES.md` and `experiments.yaml` are committed; per-subcommand usage
  documentation exists in the README; the test suite is green; the repo is
  publishable as-is per the Constraints' credential/path/license bullet.
