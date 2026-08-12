# Project brief

## Summary

`audio-data-value`: a controlled ablation framework that fine-tunes a small
open ASR model under systematically degraded training data and quantifies, with
confidence intervals, how each data-quality dimension (label accuracy, acoustic
quality, speaker diversity, quantity) trades against word error rate. Built for
a single engineer-researcher (Brian) as a public research artifact; the
deliverables are a reproducible experiment pipeline and the result tables and
figures for a write-up titled "What is an hour of audio data worth?"

## Problem

AI labs and data vendors assert that audio data quality matters, but there is
no public, quantified exchange rate between quality dimensions and model
performance (e.g., how many hours of noisy-labeled audio equal one clean hour).
Today, answering this requires ad-hoc scripts per experiment, with no
guarantee that runs are comparable, resumable, or statistically defensible.
Once this exists, one command materializes a pre-registered experiment grid,
executes every fine-tune/evaluation cell deterministically and resumably on a
single GPU, and emits dose-response curves with uncertainty that support or
refute each pre-registered hypothesis.

## Scope

- A manifest-driven pipeline with five subcommands: `prepare`, `perturb`,
  `train`, `eval`, `analyze`.
- Dataset preparation from LibriSpeech (train-clean-100, dev-clean, test-clean,
  test-other), downloaded and verified by checksum, with fixed-seed subsetting
  into hour-denominated training pools (5/10/25/50 h).
- Perturbation modules, each parameterized and seedable:
  - Label noise: word-level transcript corruption (substitute/delete/insert) at
    5%, 10%, 20% of words.
  - Acoustic degradation: additive noise mixed at target SNRs of 20/10/5 dB;
    MP3 transcoding at 32 kbps; downsampling to 8 kHz and back.
  - Speaker diversity: fixed-hours pools drawn from 10 speakers vs. the maximum
    available speaker count.
- Fine-tuning of `openai/whisper-small` with one fixed recipe (optimizer, LR
  schedule, epochs, batch size defined once in the manifest) for every grid
  cell; 3 seeds for the label-noise and quantity axes, 1 seed elsewhere.
- Evaluation: WER and CER on test-clean and test-other, computed with `jiwer`,
  plus WER on a held-out degraded stress set (test-clean at 5 dB SNR).
- A data-QC module producing per-clip SNR estimate, duration, silence ratio,
  and a label-audio length-ratio sanity flag, written alongside each pool.
- Analysis: per-axis dose-response tables; power-law fits of WER vs. hours per
  quality level; bootstrap confidence intervals over seeds and test clips; a
  computed "clean-hour equivalence" table; all figures saved as PNG and SVG
  with the underlying data as Parquet.
- `HYPOTHESES.md`: pre-registered directional hypotheses for each axis,
  committed before any result exists.
- A `--smoke` mode that runs the entire pipeline end-to-end on ≤10 minutes of
  audio and 1 training step per cell, finishing in under 15 minutes on CPU.

## Non-goals

- No generative audio, TTS, or speech synthesis of any kind.
- No multi-GPU or distributed training; single-device only.
- No hyperparameter search; the recipe is fixed and its values are inputs, not
  outputs, of this project.
- No novel model architectures and no claims of state-of-the-art WER.
- No serving API, web UI, or dashboard; outputs are files.
- No Common Voice or other license-gated datasets in the required path (may be
  listed as a documented optional extension only).
- The write-up prose itself is out of scope; the pipeline produces the numbers
  and figures, not the essay.

## Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| R-001 | `prepare` downloads LibriSpeech splits, verifies published checksums, and builds hour-denominated training pools per the manifest with a fixed seed | Must |
| R-002 | `perturb` materializes each grid cell's dataset from a pool plus perturbation parameters, deterministically for a given seed, without mutating the source pool | Must |
| R-003 | `train` fine-tunes whisper-small on one cell with the single fixed recipe and writes checkpoints and a training log per cell | Must |
| R-004 | `eval` computes WER/CER on test-clean, test-other, and the stress set for a trained cell and appends one row per (cell, seed, test set) to `results/results.parquet` | Must |
| R-005 | `analyze` produces the dose-response tables, power-law fits with bootstrap CIs, the clean-hour equivalence table, and all figures from `results.parquet` alone | Must |
| R-006 | Every stage is resumable: re-running a command skips cells whose outputs exist and are complete, and finishes cells that were interrupted | Must |
| R-007 | The full experiment grid is defined in one versioned manifest file (`experiments.yaml`); no cell parameters live in code | Must |
| R-008 | QC metrics (SNR estimate, duration, silence ratio, length-ratio flag) are computed for every pool and every perturbed cell and stored as Parquet | Must |
| R-009 | `--smoke` runs all five subcommands end-to-end on the reduced corpus in ≤15 min on CPU and exercises every perturbation type | Must |
| R-010 | Every run records git SHA, manifest hash, seed, package versions, and device into the results row | Must |
| R-011 | Label-noise corruption preserves a word-level alignment log so injected errors are auditable per clip | Should |
| R-012 | `analyze` emits a per-hypothesis verdict table keyed to the IDs in `HYPOTHESES.md` (supported / refuted / inconclusive with CI bounds) | Should |
| R-013 | A cost/time ledger accumulates wall-clock and device-hours per cell | Could |

## User-visible behavior

| ID | Trigger | Expected result | On failure |
|---|---|---|---|
| B-001 | `audio-data-value prepare --manifest experiments.yaml` | Pools built under `data/pools/`, QC Parquet written, summary table printed (pool, hours, clips, speakers) | Non-zero exit naming the failed download/checksum and the file; partial pools removed or marked incomplete |
| B-002 | `audio-data-value train --cell <id>` on a cell whose dataset is missing | Refuses to start; names the missing cell dataset and the `perturb` command that creates it | Exit 2, no checkpoint directory created |
| B-003 | Interrupting `train` mid-cell, then re-running the same command | Training resumes from the last checkpoint or restarts that cell cleanly; previously completed cells are skipped with a log line each | — |
| B-004 | `audio-data-value analyze` with fewer completed cells than the manifest defines | Produces outputs for completed cells, prints an explicit list of missing cells, exits 0 with a warning | — |
| B-005 | Running any subcommand with `--smoke` | Same code path on the reduced corpus; prints `SMOKE OK` with per-stage timings on success | Non-zero exit naming the first failed stage |
| B-006 | A corrupt or undecodable audio file in a pool | Clip is quarantined to `data/quarantine/` with a reason row in the QC Parquet; the run continues; the run summary states the quarantine count | — |

## Domain rules and invariants

| ID | Invariant | Consequence if violated |
|---|---|---|
| I-001 | Test and dev sets are never perturbed, subsetted, or used in training; only the stress set is a derived (degraded) copy of test-clean, built read-only from it | All results invalid |
| I-002 | Every grid cell trains with byte-identical recipe hyperparameters; only data and seed differ between cells | Cross-cell comparisons invalid |
| I-003 | For a fixed (manifest, seed), `prepare` and `perturb` outputs are bit-reproducible on the same platform | Resumability and audit trail break |
| I-004 | `HYPOTHESES.md` is committed before the first `analyze` output exists, and `analyze` never edits it | Pre-registration claim is false |
| I-005 | A results row is written only after its evaluation completes; no partial rows | Curves computed from garbage |
| I-006 | Source pools are immutable after `prepare`; `perturb` writes only new cell directories | Silent cross-contamination of cells |

## Data and state

Authoritative state is the filesystem, laid out as: `data/raw/` (LibriSpeech as
downloaded), `data/pools/` (immutable training pools + QC Parquet),
`data/cells/<cell-id>/` (perturbed datasets), `runs/<cell-id>/<seed>/`
(checkpoints, training logs), `results/results.parquet` (append-only eval
rows), `results/analysis/` (tables, figures). `experiments.yaml` and
`HYPOTHESES.md` are versioned in git; everything under `data/`, `runs/`, and
`results/` is gitignored except `results/analysis/`. Completion of a cell is
determined by presence of a stage-specific `_COMPLETE` marker written last;
anything without the marker is treated as interrupted and rebuilt. Everything
on disk survives restart; nothing is held only in memory.

## Interfaces

- CLI: a single entry point `audio-data-value` with subcommands `prepare`,
  `perturb`, `train`, `eval`, `analyze`, each accepting `--manifest`
  (default `experiments.yaml`), `--cell` (where applicable), `--seed`,
  `--smoke`, and `--device` (`auto`/`cuda`/`mps`/`cpu`).
- `experiments.yaml`: declares pools (hours, seed), axes and their levels, the
  fixed training recipe, seeds per axis, and test sets. Its schema is owned by
  this project and validated on load with actionable error messages.
- `results/results.parquet` schema (one row per cell × seed × test set):
  cell_id, axis, level, hours, seed, test_set, wer, cer, n_clips, git_sha,
  manifest_hash, package_versions, device, wall_clock_s.
- External services: none at runtime. Downloads come only from the official
  LibriSpeech (OpenSLR) URLs declared in the manifest.

## Constraints

- Python 3.11+; PyTorch and Hugging Face `transformers`/`datasets` for model
  and data handling; `jiwer` for WER; `soundfile`/`torchaudio` for audio I/O;
  `pandas`+`pyarrow` for results; `matplotlib` for figures. No proprietary
  dependencies.
- Must run a full non-smoke cell on one NVIDIA GPU with 16 GB VRAM; must run
  `--smoke` on CPU-only (macOS included).
- Disk budget: ≤120 GB total for raw data, pools, cells, and checkpoints;
  intermediate checkpoints beyond the last per cell are pruned.
- No network access during `train`/`eval`/`analyze` after models and data are
  cached (offline-friendly for long runs).
- Repository is intended to be public: no credentials, no absolute local paths
  in committed files, license file included.

## Failure behavior

Invalid manifest: fail at load with the field path and expected type, before
any work. Download failure or checksum mismatch: fail that pool, leave no
partial pool marked complete, and continue with nothing (prepare is
all-or-nothing per pool). Undecodable clip: quarantine and continue (B-006).
Interrupted training: resume per B-003. Concurrent invocation on the same
cell: detect via a lock file and refuse the second invocation with a clear
message. Out-of-disk during any stage: fail loudly with the path; the
`_COMPLETE` marker protocol guarantees the partial output is rebuilt on rerun.
Analysis with missing cells is a visible warning, never silent interpolation.

## Verification

- `ruff check` and `ruff format --check` clean; `mypy` clean on the package.
- `pytest` suite covering: manifest validation, determinism of subsetting and
  each perturbation (same seed ⇒ identical bytes/transcripts), label-noise
  rates within tolerance of the target percentage, SNR mixing within ±1 dB of
  target on synthetic fixtures, WER computation against hand-checked fixtures,
  resumability (kill and re-run completes a cell), and results-schema checks.
- The implementation stage runs: `ruff check`, `ruff format --check`, `mypy`,
  `pytest -q`, and `audio-data-value prepare --smoke && audio-data-value
  perturb --smoke && audio-data-value train --smoke && audio-data-value eval
  --smoke && audio-data-value analyze --smoke` as its startup smoke.
- Only checkable by hand: figure legibility, and a spot audit of ~20
  label-noise clips against the alignment log (R-011).

## Definition of done

- All Must requirements implemented; the smoke pipeline prints `SMOKE OK` on a
  clean checkout on CPU.
- The full grid defined in the shipped `experiments.yaml` (quantity baseline ×
  4 levels, label noise × 3 levels × 3 seeds, acoustic × 3 perturbations,
  diversity × 2 levels) is executable without code edits; at least the smoke
  grid has actually been executed end-to-end by the pipeline.
- `analyze` outputs: one dose-response figure per axis, the clean-hour
  equivalence table, the hypothesis verdict table (R-012), all regenerable
  from `results.parquet` alone.
- `HYPOTHESES.md` and `experiments.yaml` committed; README-level usage
  documentation for every subcommand; test suite green; repo publishable
  (Constraints last bullet) as-is.

## Open questions

- Which additive-noise source for SNR mixing: a small vendored CC0 noise set,
  or generated noise (pink/babble) only? Vendored real noise is more realistic;
  generated keeps the repo self-contained. Default to generated unless decided
  otherwise.
- Exact fixed recipe values (LR, epochs, effective batch size) — proposed at
  plan stage from Whisper fine-tuning conventions, then frozen in the manifest.
- Whether `train` uses parameter-efficient fine-tuning (LoRA) to fit the 16 GB
  budget comfortably, or full fine-tuning of the small model. Decide at plan
  stage against the VRAM constraint; whichever is chosen applies identically
  to every cell (I-002).
- Hour counts for the diversity axis pools if train-clean-100's speaker
  distribution cannot support 50 h from 10 speakers — the plan stage should
  compute what LibriSpeech actually permits and adjust levels once, in the
  manifest.

---

# Usage

Everything below is added by the implementation; the brief above is unchanged.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

Python 3.11+ is required. `mp3_32k` needs `ffmpeg` (with LAME) on `PATH`; every
other path uses `soundfile`/`libsndfile`.

## Quick start: the smoke pipeline

`--smoke` runs all five subcommands on the vendored fixture corpus
(`fixtures/librispeech-mini/`, 20 LibriSpeech utterances) and a tiny fixture
model, entirely offline, in well under a minute on CPU:

```bash
audio-data-value prepare --smoke \
  && audio-data-value perturb --smoke \
  && audio-data-value train   --smoke \
  && audio-data-value eval    --smoke \
  && audio-data-value analyze --smoke
```

Each stage prints `SMOKE OK` with its wall clock on success. Outputs land under
`.smoke/`. The smoke grid is a *separate experiment* (`experiments.smoke.yaml`),
not an override of the v1 recipe.

## Shared flags

| Flag | Applies to | Meaning |
|---|---|---|
| `--manifest PATH` | all | Experiment manifest. Default `experiments.yaml`, or `experiments.smoke.yaml` with `--smoke`. |
| `--cell ID` | `perturb`, `train`, `eval` | Restrict to one cell id. |
| `--replicate N` | `perturb`, `train`, `eval` | Restrict to one replicate index. |
| `--smoke` | all | Run the reduced fixture grid on the same code path. |
| `--device {auto,cuda,mps,cpu}` | all | `auto` resolves CUDA > MPS > CPU. Naming an unavailable backend is a precondition failure, never a silent downgrade. |
| `--workers N` | `prepare`, `perturb` | Parallel clip workers. Output is byte-identical regardless of the count. |
| `--force` | all | Destroy and rebuild units that are complete or have drifted. Always names what it will destroy. |
| `--post-hoc` | `analyze` | Proceed despite a hypotheses-hash mismatch, stamping every artifact `POST-HOC`. |
| `--verbose` | all | Debug logging. |

Exit codes: **0** success (including the `analyze` missing-runs warning path),
**1** runtime failure (download, decode, OOM, out-of-disk, data integrity),
**2** precondition failure (invalid manifest, missing input, drift, lock held,
unavailable device, hypotheses mismatch).

## Subcommands

### `prepare` — datasets and pools

```bash
audio-data-value prepare --manifest experiments.yaml
```

Downloads each declared split, verifies the **published** OpenSLR MD5 (and the
locally computed SHA-256 when declared), indexes it, and builds:

- `data/pools/<pool-id>/` — immutable, hour-denominated training pools. All
  pools of one (split, speaker filter) family are nested prefixes of a single
  deterministic speaker-round-robin ordering, so a smaller pool is always an
  exact subset of a larger one.
- `data/testsets/<split>/` — test/dev splits, indexed with per-clip digests and
  never subsetted or perturbed.
- `data/stress/<stress-id>/` — the degraded stress set, built once, read-only.
- a `qc.parquet` beside every unit: per-clip SNR estimate, duration, silence
  ratio, speaking-rate flag.

Prints a summary table (pool, target hours, actual hours, clips, speakers,
quarantined). An undecodable clip is quarantined to `data/quarantine/` with a
reason row and the run continues; asking for more hours than a split supplies at
the requested speaker count is refused before anything is written.

### `perturb` — materialise one dataset per (cell, replicate)

```bash
audio-data-value perturb                      # every missing instance
audio-data-value perturb --cell <id> --replicate 0
```

Writes `data/cells/<cell-id>/r<replicate>/`. Instances whose perturbation does
not alter audio (quantity, label noise, diversity) store digest-bearing
*references* into the immutable pool plus their own transcripts; only acoustic
instances materialise audio. Label-noise cells also emit `alignment.jsonl`, a
word-level log that replays the corruption exactly.

Pool clips are verified against their recorded digest on read: a mismatch is a
data-integrity failure that names the clip and mutates nothing.

### `train` — fine-tune one run under the frozen recipe

```bash
audio-data-value train --cell <id> --replicate 0
```

Writes `runs/<cell-id>/r<replicate>/` with `checkpoint-last/`,
`train_log.jsonl`, and `ledger.json` (steps, wall clock, device hours). Every
run trains under byte-identical hyperparameters taken only from
`experiments.yaml:recipe`; there is **no runtime override of any recipe value,
including on OOM**. An OOM aborts that run and tells you that fitting requires
editing the manifest, which invalidates prior runs via drift.

Interrupting `train` and re-running the same command resumes from the last valid
checkpoint or cleanly restarts that run; already-complete runs are skipped with
one log line each.

### `eval` — score every test set

```bash
audio-data-value eval --cell <id> --replicate 0
```

Decodes greedily under the frozen evaluation protocol (normalisation and
decoding parameters live in the manifest and are hashed into every row) and
writes, as one atomic pair per `(cell, replicate, test_set)`:

- `results/clips/<key>.parquet` — per-clip S/D/I/H counts plus reference and
  hypothesis text. **This is the authoritative analysis input.**
- `results/rows/<key>.parquet` — the aggregate row: WER, CER, clip counts, seeds,
  recipe/protocol/experiment/hypotheses hashes, git SHA, package versions,
  device, wall clock.

Result files are write-once per key. The zero-shot baseline cell is declared in
the manifest with `train: false` and needs no checkpoint.

### `analyze` — tables, fits, figures, verdicts

```bash
audio-data-value analyze
audio-data-value analyze --post-hoc      # only after HYPOTHESES.md changed
```

Reads the write-once result files under a global lock and writes:

- `results/analysis/` — `dose_response.*`, `powerlaw_fits.*`,
  `clean_hour_equivalence.*`, `hypothesis_verdicts.{parquet,csv,md}`,
  `summary.md`, and one dose-response figure per axis per test set as both PNG
  and SVG, each with its backing Parquet.
- `results/published/` — a copy of every clip and row file consumed, plus
  `MANIFEST.sha256`, the manifest, `HYPOTHESES.md`, and `provenance.json`, so the
  committed figures are reproducible from committed data.
- `results/results.parquet` — a derived convenience view, written only here and
  never read as authoritative.

Power laws are fitted only for series with at least three distinct hour levels;
other axes get a pointwise contrast plus a clean-hour equivalence obtained by
inverting the clean curve, marked `out_of_support` when the WER falls outside the
fitted range. Fewer completed runs than the manifest defines is not an error:
the missing keys are listed explicitly, nothing is interpolated, and the exit
status is 0.

`analyze` refuses to run if the current `HYPOTHESES.md` no longer hashes to the
value recorded in the rows it is consuming — that is the pre-registration
binding. `--post-hoc` proceeds and stamps every artifact.

## Resumability

Every unit is guarded by a `_COMPLETE` marker written last, atomically, after its
outputs are durable. Re-running any command skips complete units and rebuilds
interrupted ones. A unit whose marker records a different configuration is
*drift*: it is refused with both hashes named, never silently rebuilt. `--force`
is the only override.

## Repository layout

```
audio_data_value/
  cli.py          argparse entry point and the single exception→exit-code mapping
  manifest.py     pydantic schema for experiments.yaml, hashing, cell/run enumeration
  domain/         pure functions: pools, label noise, acoustic, QC, text, stats
  adapters/       I/O: download, audio codecs, Parquet, model, figures
  pipeline/       the five stages
  runtime/        seeds, markers, locks, device, provenance, offline enforcement
experiments.yaml        the v1 grid (35 runs x 3 test sets = 105 result rows)
experiments.smoke.yaml  the fixture grid used by --smoke and the test suite
HYPOTHESES.md           pre-registered directional predictions, bound by blob hash
fixtures/               vendored fixture corpus and tiny model (CC BY 4.0, see NOTICE)
```

## Tests

```bash
pytest -q                    # everything
pytest -q -m "not slow"      # fast unit and property tests only
ruff check . && ruff format --check . && mypy
```

The suite never touches the network and never downloads a corpus: it reads the
vendored fixtures. Editing `HYPOTHESES.md` or `experiments.yaml` requires
re-syncing the declared blob hash:

```bash
python scripts/sync_hypotheses_hash.py
```
