# PROJECT_PLAN.md — `audio-data-value`

Scope source: `README.md`; identifiers (R-*, B-*, I-*) are those of
`REQUIREMENTS_INTERPRETATION.md` and are referenced, not restated. New
identifiers introduced by this plan are numbered above the ranges used there
(B-007+, I-007+) and are stated in full.

---

## 1. Requirement interpretation

Accepted as written: R-001–R-013, B-001–B-006, I-001–I-006, the constraint and
non-goal lists (REQUIREMENTS_INTERPRETATION §3, §9), and the definition of done
(§10).

The eight ambiguities in REQUIREMENTS_INTERPRETATION §7 and the eight
assumptions in §8 are resolved here. Each decision below is binding on all
later stages; a later stage that wants to change one must record a deviation.

| # | Ambiguity / assumption | Decision | Rationale |
|---|---|---|---|
| D-01 | Additive-noise source (§7.1) | **Generated noise only**, in the required path: pink (1/f) and white shaped noise synthesised from a seeded PRNG, plus `babble` synthesised by summing K=8 utterances drawn from a reserved *noise-donor* partition of train-clean-100 that is disjoint from every training pool (I-011). No vendored audio. | Keeps the repo self-contained and license-clean (README Constraints, publishability). Babble-from-donor recovers most of the realism a vendored CC0 set would buy, at zero repo weight. Donor disjointness is what makes it safe. |
| D-02 | Fixed recipe values (§7.2) | AdamW (β=0.9/0.999, wd=0.0), peak LR 1e-5, linear warmup over 10% of total steps then linear decay to 0, **2 epochs**, per-device batch 8 × grad-accum 2 (effective 16), max audio 30 s, `max_grad_norm` 1.0, label smoothing 0.0, bf16 autocast on CUDA / fp32 on MPS and CPU, gradient checkpointing on. Values live only in `experiments.yaml:recipe` (R-007). | Standard Whisper fine-tuning conventions; fits 16 GB VRAM (§D-03). Epoch-denominated rather than step-denominated so the quantity axis measures "more data" in its natural sense; see RSK-03 for the compute confound this creates and how analysis reports it. |
| D-03 | LoRA vs full fine-tune (§7.3) | **Full fine-tuning** of all 244 M parameters. Est. peak VRAM ≈ 3.9 GB states (bf16 weights + fp32 master + Adam m/v) + activations under gradient checkpointing at batch 8 ⇒ ≈ 9–11 GB, inside the 16 GB budget. | The experiment measures how *training data quality* propagates into a model. LoRA's reduced capacity damps exactly the effect under study (a low-rank adapter absorbs less label noise), which would bias every axis toward "quality doesn't matter". Full FT is both feasible and scientifically necessary. Applies identically to every cell (I-002). |
| D-04 | Diversity-axis hours (§7.4) | train-clean-100 is ≈ 100.6 h over 251 speakers, balanced at ≈ 25 min/speaker ⇒ 10 speakers yield ≈ 4.2 h. **Diversity axis is fixed at 4.0 h**, levels `{10 speakers, all speakers}`. 50 h from 10 speakers is arithmetically impossible and the level is removed from the manifest. `prepare` computes achievable hours per (speaker-count, split) at runtime and fails with an actionable message if the manifest over-asks (B-009). | The brief's 50 h × 10-speaker cell cannot exist. Holding hours fixed at 4.0 h and varying only speaker count keeps the axis a clean one-factor contrast; the `all speakers @ 4 h` cell is its own control, so the axis does not depend on the quantity curve for its primary comparison. See RSK-05 for the extrapolation caveat that remains for its clean-hour equivalence. |
| D-05 | Definition of done, full-grid execution (§7.5) | Done = the full grid is **executable without code edits** and the **smoke grid has actually been executed**. Executing the full grid is an explicit stretch goal (§15), not a completion gate. | The write-up is out of scope (Non-goals); the deliverable this plan is judged on is the pipeline. Real full-grid numbers depend on GPU availability outside this plan's control. |
| D-06 | R-012 verdict rule (§7.6) | Each hypothesis in `HYPOTHESES.md` declares a target effect (a fitted slope, or ΔWER between two named levels) and a predicted sign. Verdict = **supported** if the 95 % bootstrap CI of the effect excludes 0 *and* its sign matches the prediction; **refuted** if the CI excludes 0 with the opposite sign; **inconclusive** if the CI contains 0 or the required cells are missing. The verdict table also reports the point estimate, the CI, and a `negligible` flag when \|effect\| < 0.5 absolute WER points despite a CI excluding 0. | Directional pre-registration needs a mechanical rule fixed before results exist. The negligible flag separates statistical from practical significance without adding a fourth verdict. |
| D-07 | Exit codes (§7.7, §8.4) | Stable contract across all subcommands: **0** success (including B-004's warning path), **1** generic runtime failure (download, decode, OOM, out-of-disk), **2** precondition failure (invalid manifest, missing input dataset per B-002, manifest drift per B-008, lock held per B-010, unsupported request per B-009). Asserted by tests (I-016). | B-002 pins 2 to a precondition; generalising that reading gives scripts a usable contract at no cost. |
| D-08 | `--device auto` (§8.3) | CUDA > MPS > CPU. `--device` requesting an unavailable backend is a precondition failure (exit 2), never a silent downgrade. | §8.3, plus: a silent CPU downgrade on a 30 h grid is a failure disguised as success. |
| D-09 | Checksums (§8.1) | The manifest declares, per split, the URL and the expected SHA-256 of the tarball. Values are transcribed from OpenSLR's published `md5`/tarball listing into the manifest at authoring time and are versioned; nothing is fetched to decide what "correct" means. | A checksum fetched over the same channel as the artefact verifies nothing. |
| D-10 | "Same platform" (§8.5) | I-003 bit-reproducibility is guaranteed for `prepare` and `perturb` on the same (OS, CPU arch, Python minor, `soundfile`/`libsndfile`, `lame`/encoder version) tuple; those versions are recorded in each `_COMPLETE` marker. Training is explicitly *not* bit-reproducible across devices (bf16/CUDA kernels); it is seed-reproducible on identical hardware. | Honest scoping. Extending I-003 to training would be a claim we cannot keep. |
| D-11 | Stress set (§8.6) | Built once by `prepare` into `data/stress/test-clean-snr5/`, read-only from test-clean, cached, never rebuilt per cell, never trained on (I-001, I-010). | §8.6. |
| D-12 | Smoke corpus (implied by R-009, B-005) | A **vendored fixture corpus** of ≤ 20 LibriSpeech clips (≤ 10 min total, ≤ 12 MB) under `fixtures/librispeech-mini/`, redistributed under LibriSpeech's CC BY 4.0 with attribution in `fixtures/LICENSE` and `NOTICE`. `--smoke` and the whole pytest suite read this corpus; neither ever hits the network. | R-009's "≤ 15 min on CPU on a clean checkout" is unreachable if smoke must first download a 337 MB split, and CI must stay offline. Vendoring real speech (rather than synthesising it) also respects the "no speech synthesis of any kind" non-goal. |
| D-13 | Perturbed-cell materialisation | **Copy-on-perturb**: a cell whose perturbation does not alter audio bytes (label noise, quantity, diversity) stores a `manifest.jsonl` of references into the immutable pool plus its own transcripts; only acoustic cells materialise new audio. | Cuts cell storage from ≈ 60 GB to ≈ 10 GB inside the 120 GB budget, and makes I-006 easier to hold: a reference-only cell physically cannot mutate a pool. |
| D-14 | Non-quantity axis hours | Label-noise and acoustic cells are all built from the **25 h** pool; diversity from the 4 h pools (D-04). | One hour level per non-quantity axis keeps the grid at 28 cells while the clean quantity curve supplies the hours-axis needed for clean-hour equivalence. |

**Grid as planned** (28 cells; `experiments.yaml` is the authority, this is its
intended content):

| Axis | Levels | Hours | Seeds | Cells |
|---|---|---|---|---|
| quantity (clean) | 5, 10, 25, 50 h | per level | 0,1,2 | 12 |
| label_noise | 5 %, 10 %, 20 % | 25 h | 0,1,2 | 9 |
| acoustic | snr20, snr10, snr5, mp3_32k, ds8k | 25 h | 0 | 5 |
| diversity | spk10, spk_all | 4 h | 0 | 2 |

Controls: the `quantity/25h` cells are the clean control for label_noise and
acoustic; `diversity/spk_all` is the control for `diversity/spk10`.

---

## 2. Architecture

Four layers, dependencies pointing strictly downward. Nothing in `domain/`
imports `torch`, `datasets`, the filesystem, or the CLI.

```
cli/            argparse entry point, flag parsing, exit-code mapping
  ↓
pipeline/       stage orchestration: prepare, perturb, train, eval, analyze
  ↓        ↘
domain/        adapters/     pure functions        side-effecting I/O
               (no I/O)      (torch, HF, soundfile, pyarrow, fs, net)
  ↓             ↓
runtime/        seeds, provenance, device selection, logging, markers, locks
```

| Package | Contains | Never contains |
|---|---|---|
| `audio_data_value/domain/` | label-noise corruption, SNR/gain math, pool allocation, QC metric formulas, cell-id derivation, canonical manifest hashing, power-law fit, bootstrap, verdict rule | I/O, torch, randomness not passed in as a seed |
| `audio_data_value/adapters/` | download+checksum, flac/wav/mp3 decode-encode, parquet read/write, HF model/processor loading, Trainer wiring, figure rendering | policy decisions, grid semantics |
| `audio_data_value/pipeline/` | the five stages, resumption logic, quarantine policy, summary printing | numerical algorithms |
| `audio_data_value/runtime/` | `derive_seed`, `_COMPLETE` marker read/write, flock, device selection, provenance capture, structured logging | domain rules |
| `audio_data_value/manifest.py` | pydantic v2 models for `experiments.yaml`, validation, cell enumeration | defaults that belong in the YAML (R-007) |

Rationale: every hard-to-test thing (determinism of corruption, SNR accuracy,
CI computation, verdict rule) lives in `domain/` as a pure function over
explicit seeds, so the test suite in §11 is mostly fast unit and property tests
with no GPU and no audio files.

---

## 3. Authoritative state

The filesystem is the only authoritative state; no database, no in-memory
state that survives a stage. Layout per README "Data and state", extended:

| Path | Written by | Mutability | Git |
|---|---|---|---|
| `data/raw/<split>/` | prepare | write-once | ignored |
| `data/pools/<pool-id>/` (`manifest.jsonl`, `qc.parquet`, `_COMPLETE`) | prepare | **immutable** after marker (I-006) | ignored |
| `data/stress/test-clean-snr5/` | prepare | write-once, read-only (I-010) | ignored |
| `data/noise_donor/` | prepare | write-once; disjoint from all pools (I-011) | ignored |
| `data/cells/<cell-id>/` (`manifest.jsonl`, `transcripts.jsonl`, `qc.parquet`, `alignment.jsonl` (R-011), `audio/` only if acoustic, `_COMPLETE`) | perturb | write-once per cell | ignored |
| `data/quarantine/` | prepare, perturb | append-only | ignored |
| `runs/<cell-id>/<seed>/` (`checkpoint-last/`, `train_log.jsonl`, `ledger.json` (R-013), `_COMPLETE`, `.lock`) | train | last checkpoint only (pruned) | ignored |
| `results/rows/<cell>-<seed>-<testset>.parquet` | eval | write-once, atomic (I-013) | ignored |
| `results/results.parquet` | eval, analyze | derived: compaction of `results/rows/` | ignored |
| `results/analysis/` (tables, `*.png`, `*.svg`, `*.parquet`) | analyze | regenerated wholesale | **committed** |
| `experiments.yaml`, `HYPOTHESES.md`, `fixtures/` | human | versioned | committed |

Completion protocol: `_COMPLETE` is a JSON file written last, atomically, after
`fsync` of its unit's outputs. It carries `{schema_version, manifest_hash,
unit_params_hash, git_sha, package_versions, platform, output_count,
output_digest, finished_at}`. Absence ⇒ interrupted ⇒ rebuild. Presence with a
mismatched `unit_params_hash` ⇒ **drift**, which is a refusal (B-008), not a
silent rebuild — silently retraining 28 cells because a YAML comment changed is
worse than an error.

`results.parquet` is a *derived compaction*: `results/rows/*.parquet` is the
append-only ground truth (one file per cell × seed × test set, written via
tmp-file + `os.replace`), which is how I-005 is enforced without in-place
Parquet appends. `analyze` reads the compaction and never writes into `rows/`.

---

## 4. Domain model

| Entity | Key | Fields | Notes |
|---|---|---|---|
| `Split` | name | `name, url, sha256, hours, speakers` | raw LibriSpeech split |
| `Clip` | `clip_id` (LibriSpeech utterance id) | `speaker_id, chapter_id, path, duration_s, transcript` | atom of every dataset |
| `Pool` | `pool_id` | `hours_target, hours_actual, split, seed, speaker_filter, clip_ids[]` | immutable training pool |
| `Axis` | `axis` | `quantity \| label_noise \| acoustic \| diversity` | one factor under study |
| `Level` | `(axis, level)` | axis-specific params (`rate`, `snr_db`, `codec`, `sr_hz`, `n_speakers`) | a point on an axis |
| `Cell` | `cell_id = f"{axis}-{level}-{hours}h-{params_hash[:8]}"` | `axis, level, pool_id, params, seeds[]` | one grid point |
| `Recipe` | — | frozen hyperparameters (D-02) | byte-identical across cells (I-002) |
| `Run` | `(cell_id, seed)` | `checkpoint, train_log, wall_clock_s, device_hours` | one training execution |
| `ResultRow` | `(cell_id, seed, test_set)` | README schema + `n_ref_words, n_steps, hours_actual` | one eval outcome |
| `QCRecord` | `(scope, clip_id)` | `snr_db_est, duration_s, silence_ratio, chars_per_second, length_ratio_flag, quarantined, reason` | per pool and per cell (R-008) |
| `AlignmentRecord` | `(cell_id, clip_id)` | `word_index, original, corrupted, op ∈ {sub,del,ins,keep}` | R-011 audit log |
| `Hypothesis` | `hyp_id` | `axis, effect_spec, predicted_sign, prose` | parsed from `HYPOTHESES.md` (read-only, I-004) |
| `Verdict` | `hyp_id` | `estimate, ci_low, ci_high, verdict, negligible` | D-06 |

Seed derivation (single rule, used everywhere):
`derive_seed(*parts) = int.from_bytes(blake2b(b"\x00".join(canonical_bytes(parts)), digest_size=8))`,
called as `derive_seed(manifest_hash, cell_id, seed, clip_id)`. Consequence:
per-clip work is order-independent, so parallel or partial perturbation is
byte-identical to a serial run (I-007) and resumption cannot change output.

---

## 5. Components and responsibilities

| Component | Responsibility | Key inputs → outputs | Purity |
|---|---|---|---|
| `cli.main` | flag parsing, `--manifest/--cell/--seed/--smoke/--device/--workers/--force`, exception→exit-code mapping (D-07) | argv → exit code | impure |
| `manifest` | pydantic v2 schema, load-time validation with field paths (B-007), canonical serialisation, `manifest_hash`, cell enumeration | YAML → `Manifest`, `list[Cell]` | pure after read |
| `runtime.provenance` | git SHA (+dirty flag), package versions, platform, device | — → dict on every row and marker (R-010) | impure |
| `runtime.markers` | atomic write/read of `_COMPLETE`, drift detection | path, params hash → status ∈ {missing, complete, drift} | impure |
| `runtime.locks` | per-unit `flock` on `.lock`, refuse-on-contention (B-010) | path → context manager | impure |
| `runtime.device` | D-08 resolution, torch determinism flags, `PYTHONHASHSEED` | `--device` → `torch.device` | impure |
| `adapters.download` | fetch, resume-safe temp download, SHA-256 verify, extract | `Split` → `data/raw/` | impure |
| `adapters.audio` | decode flac/wav/mp3, encode mp3 32 kbps, resample 16k↔8k, write wav/flac | path ↔ ndarray | impure |
| `domain.qc` | SNR estimate (percentile energy-based), silence ratio (frame energy vs. −40 dBFS), duration, length-ratio flag | ndarray, transcript → `QCRecord` | pure |
| `domain.pools` | speaker-balanced, hour-targeted clip selection under a seed; achievable-hours computation (D-04) | `Split` index, target → `Pool` | pure |
| `domain.labelnoise` | word-level sub/del/ins at a target rate; emits `AlignmentRecord`s | transcript, rate, seed → transcript, alignment | pure |
| `domain.acoustic` | gain solving for a target SNR; noise generation (pink/white/babble mix); resample plan; codec plan | ndarray, params, seed → ndarray | pure (given donor audio passed in) |
| `domain.cells` | cell-id derivation, params hashing, cell↔pool binding | `Manifest` → `Cell` | pure |
| `domain.stats` | power-law fit (log-log OLS on `WER = a·H^b`), bootstrap over (seed, clip) with a derived seed, clean-hour equivalence inversion, D-06 verdict rule | `ResultRow[]` → tables | pure |
| `pipeline.prepare` | R-001, R-008, stress set, donor partition, quarantine, summary table (B-001) | manifest → pools | impure |
| `pipeline.perturb` | R-002, D-13 copy-on-perturb, per-cell QC, alignment log | cell → `data/cells/` | impure |
| `pipeline.train` | R-003, B-002 precondition, resume, checkpoint pruning, ledger | cell, seed → `runs/` | impure |
| `pipeline.eval` | R-004, jiwer WER/CER on 3 test sets, atomic row write, compaction | run → `results/rows/` | impure |
| `pipeline.analyze` | R-005, R-012, B-004 missing-cell warning, figures PNG+SVG + backing Parquet | `results.parquet` → `results/analysis/` | impure |

---

## 6. Data flow

```
experiments.yaml ──validate──► Manifest ──hash──► manifest_hash ─┐
                                   │                             │
OpenSLR tarballs ──sha256──► data/raw/<split>/                   │ (into every
                                   │                             │  marker & row)
              ┌────────────────────┼─────────────────┐           │
        prepare│                   │                 │           │
              ▼                    ▼                 ▼           │
      data/pools/<pool>/    data/stress/…     data/noise_donor/   │
      (+qc.parquet)         (read-only)       (disjoint)          │
              │                    │                 │           │
        perturb│  ◄────────────────┼─────────────────┘           │
              ▼                    │  (donor audio for babble)   │
      data/cells/<cell>/ (refs or new audio, transcripts, qc, alignment)
              │                    │                             │
         train│                    │                             │
              ▼                    │                             │
      runs/<cell>/<seed>/checkpoint-last                         │
              │                    │                             │
          eval│◄───────────────────┘  (test-clean, test-other, stress)
              ▼                                                  │
      results/rows/*.parquet ──compact──► results/results.parquet ◄┘
              │
       analyze│  + HYPOTHESES.md (read-only)
              ▼
      results/analysis/{dose_response_<axis>.{png,svg,parquet},
                        clean_hour_equivalence.{csv,parquet},
                        hypothesis_verdicts.{md,parquet}, summary.md}
```

Idempotence: each arrow is guarded by a `_COMPLETE` marker on its target, so
any prefix of the pipeline can be re-run at no cost and any interrupted unit is
rebuilt (R-006). No stage reads state produced by a *later* stage.

---

## 7. Observable behaviors

B-001 – B-006 are as specified in REQUIREMENTS_INTERPRETATION §4 and are not
restated. This plan adds:

| ID | Trigger | Expected observable result | Failure behavior | Verification |
|---|---|---|---|---|
| B-007 | Any subcommand with a malformed `experiments.yaml` | Refuses before any work; message names the YAML field path, the received value, and the expected type/range | exit 2, nothing written | `test_manifest_validation.py` (auto); MC-01 (manual) |
| B-008 | Re-running a stage whose `_COMPLETE` marker records a different `manifest_hash`/`unit_params_hash` than the current manifest | Refuses that unit; names the unit, both hashes, the changed field(s), and instructs `--force` to rebuild | exit 2, existing outputs untouched | `test_drift.py` |
| B-009 | Manifest requests more hours than a split can supply for the requested speaker count (e.g. 50 h from 10 speakers) | Refuses at `prepare` planning time; prints achievable maximum (hours, speakers) for that split | exit 2, no pool written | `test_pools_capacity.py` |
| B-010 | Second concurrent invocation on the same cell/run | Refuses immediately, names the holding PID, host, and lock path | exit 2, first invocation unaffected | `test_locks.py` |
| B-011 | `audio-data-value perturb --manifest …` (all cells) | Builds every missing cell dataset, skips complete ones with one log line each, prints a table (cell, kind, clips, hours, quarantined, MB on disk) | per-cell failure quarantines or aborts that cell only; exit 1 if any cell aborted, after attempting all others | `test_perturb_integration.py`; MC-04 |
| B-012 | `audio-data-value eval --cell <id> --seed <s>` with no trained checkpoint | Refuses; names the missing run and the `train` command that creates it | exit 2, no row written | `test_eval_guard.py` |
| B-013 | `--device cuda` on a machine without CUDA | Refuses; names available devices | exit 2 | `test_device.py` |
| B-014 | Any stage, on completion | Prints a one-line provenance footer: git SHA (+`-dirty`), manifest hash, device, wall clock; identical content lands in markers/rows (R-010) | — | `test_provenance.py`; MC-02 |
| B-015 | `analyze` when `HYPOTHESES.md` is absent or unparseable | Emits all other outputs; prints a warning; omits `hypothesis_verdicts.*`; exit 0 | — | `test_analyze_no_hypotheses.py` |
| B-016 | `train` completing a cell | Prunes all checkpoints but the last; prints checkpoint path and bytes retained | pruning failure is a warning, not a run failure | `test_checkpoint_pruning.py` |

---

## 8. Domain invariants

| ID | Invariant | Scope | Enforcement point | Automated test | Violation impact |
|---|---|---|---|---|---|
| I-001 | test-clean, test-other and dev-clean are never perturbed, subsetted, or trained on; the stress set is a derived read-only copy of test-clean | whole pipeline | `pipeline.prepare` builds test/dev/stress outside the pool tree; `domain.pools` rejects any non-train split as a pool source; `pipeline.train` asserts its dataset root is under `data/cells/` | `test_no_test_leakage.py` (asserts pool ∩ test-set clip ids = ∅ for all cells; asserts pool source split ∈ train splits) | All results invalid |
| I-002 | Every cell trains with byte-identical recipe hyperparameters; only data and seed differ | train | `pipeline.train` hashes the resolved recipe and writes `recipe_hash` into marker and row; refuses if it differs from any prior completed run of this manifest | `test_recipe_identical.py` (enumerate all cells, assert one distinct `recipe_hash`) | Cross-cell comparisons invalid |
| I-003 | For fixed (manifest, seed) on one platform (D-10), `prepare` and `perturb` outputs are bit-reproducible | prepare, perturb | all randomness via `derive_seed`; sorted, canonical JSONL emission; fixed encoder settings | `test_determinism.py` (run twice into two trees, compare SHA-256 of every output file) | Resumability and audit trail break |
| I-004 | `HYPOTHESES.md` is committed before the first `analyze` output exists and `analyze` never edits it | analyze | `analyze` opens it `"r"` only; asserts its git-tracked commit is an ancestor of HEAD and predates any file in `results/analysis/` | `test_hypotheses_readonly.py` (mode + mtime + no-write assertion) | Pre-registration claim is false |
| I-005 | A results row exists only for a completed evaluation; no partial rows | eval | row written to `*.tmp` then `os.replace` into `results/rows/`, after WER/CER for the whole test set is computed | `test_eval_atomicity.py` (kill mid-eval; assert no row, then rerun completes) | Curves computed from garbage |
| I-006 | Pools are immutable after `prepare`; `perturb` writes only new cell directories | perturb | pool dirs `chmod a-w` after marker; `perturb` opens pool files read-only; D-13 reference-only cells cannot write audio | `test_pool_immutable.py` (digest pool tree before/after a full perturb) | Silent cross-contamination of cells |
| I-007 | Perturbation output is independent of processing order, worker count, and resumption point | perturb | per-clip `derive_seed(manifest_hash, cell_id, seed, clip_id)`; no shared RNG state | `test_order_independence.py` (workers=1 vs 4, shuffled input order, partial-then-resume ⇒ identical digests) | Determinism claim (I-003) is unverifiable in practice |
| I-008 | A `_COMPLETE` marker is written last, atomically, and only after its unit's outputs are durable | all stages | `runtime.markers.finalize()` fsyncs outputs and the directory before `os.replace` of the marker | `test_marker_protocol.py` (crash injection at each write point ⇒ never a marker without complete outputs) | Interrupted work is silently treated as done |
| I-009 | A unit with a marker whose `manifest_hash`/`unit_params_hash` differs from the current manifest is never used or silently rebuilt | all stages | drift check at unit start (B-008) | `test_drift.py` | Results mix incompatible configurations |
| I-010 | The stress set is built exactly once from test-clean and is never regenerated, mutated, or used for training | prepare, eval | built under `data/stress/`, `chmod a-w`, marker-guarded; `eval` opens read-only | `test_stress_set.py` | Stress-set WER not comparable across cells |
| I-011 | Noise-donor clips are disjoint from every pool, every cell, and every test/dev split | prepare, perturb | donor partition selected first from train-clean-100 and excluded from the pool candidate index | `test_donor_disjoint.py` | Babble noise leaks training/eval audio; SNR results contaminated |
| I-012 | Achieved SNR of an acoustic cell is within ±1 dB of the manifest target | perturb | `domain.acoustic` solves the noise gain analytically from measured active-speech power; per-clip achieved SNR recorded in `qc.parquet` | `test_snr_accuracy.py` (synthetic fixtures, property test over targets) | The acoustic axis measures an unknown dose |
| I-013 | `results/rows/` is append-only and write-once per (cell, seed, test_set); re-eval refuses unless `--force` | eval | existence check + `os.replace` into a name that encodes the key | `test_results_append_only.py` | Duplicate/overwritten rows silently change every curve |
| I-014 | `train`, `eval`, `analyze` perform no network I/O | those stages | `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` set by the runtime for these stages; model presence checked as a precondition | `test_offline.py` (socket-blocking fixture around a smoke train/eval/analyze) | Long runs fail mid-flight; offline constraint violated |
| I-015 | Realised label-noise rate is within ±1 percentage point of the target, and `alignment.jsonl` reconstructs the corrupted transcript from the original exactly | perturb | `domain.labelnoise` counts operations against word count; alignment emitted in the same pass | `test_labelnoise_rate.py`, `test_alignment_replay.py` | The label-noise axis measures an unknown dose; R-011 audit is worthless |
| I-016 | Exit codes follow D-07 for every subcommand and every documented failure path | cli | single exception→code mapping in `cli.main`; no bare `sys.exit` elsewhere | `test_exit_codes.py` (parametrised over B-001…B-016 failure paths) | Automation cannot distinguish "bad input" from "crashed" |
| I-017 | The committed tree contains no credentials and no absolute local paths | repo | pre-commit + test scanning tracked files | `test_publishable.py` | Repo cannot be published (README Constraints) |
| I-018 | `analyze` output is a pure function of `results.parquet` + `HYPOTHESES.md` + manifest | analyze | analyze reads no other state; figures regenerated wholesale into a temp dir then swapped | `test_analyze_pure.py` (regenerate twice; compare backing Parquet exactly, images by data digest) | Published figures are not reproducible from published data (R-005) |

I-001–I-006 are EXISTING (from README). I-007–I-018 are NEW. None RELAXED or
REMOVED; the one requirement *reduction* in this plan is D-04's removal of an
arithmetically impossible manifest level, which is a scope correction requiring
human approval at the Stage-1 gate.

---

## 9. Failure handling

| Condition | Detected at | Behaviour | Exit | Cleanup |
|---|---|---|---|---|
| Invalid manifest | load, before any work | field path + expected type (B-007) | 2 | none needed |
| Download failure / checksum mismatch | prepare | fail that split; other splits proceed; pool depending on it is not marked complete | 1 | partial tarball + partial extraction deleted |
| Undecodable clip | prepare, perturb | quarantine to `data/quarantine/`, QC row with `reason`, run continues, count in summary (B-006) | 0 | — |
| Quarantine rate > manifest `max_quarantine_frac` (default 0.01) for a unit | prepare, perturb | abort that unit as a data-integrity failure rather than silently shrinking a pool | 1 | unit's outputs removed, no marker |
| Missing cell dataset at `train` | train precondition | B-002 message | 2 | no `runs/` dir created |
| Missing checkpoint at `eval` | eval precondition | B-012 message | 2 | no row |
| Interrupted training | next `train` | resume from `checkpoint-last` if the marker is absent but a checkpoint is valid; else restart that cell cleanly (B-003) | 0 | stale optimiser state discarded on invalid checkpoint |
| Marker drift | any stage | B-008 refusal | 2 | outputs untouched |
| Concurrent invocation | any stage | B-010 refusal | 2 | — |
| CUDA OOM | train | one automatic retry with gradient checkpointing forced on and per-device batch halved *only if* grad-accum is doubled to preserve the effective batch (I-002 preserved); if it fails again, abort the cell naming the OOM | 1 | partial checkpoint dir removed |
| Out of disk | any stage | fail loudly naming the path and bytes required; marker protocol guarantees rebuild | 1 | partial unit removed |
| Missing cells at `analyze` | analyze | explicit list of missing cells, warning, no interpolation (B-004) | 0 | — |
| Missing/unparseable `HYPOTHESES.md` | analyze | B-015 | 0 | — |
| Requested device unavailable | cli | B-013 | 2 | — |
| Under-determined fit (<3 hour levels for a power law) | analyze | emit the table, omit the fit, warn, mark dependent hypotheses `inconclusive` | 0 | — |

Global rule: any unhandled exception is logged with its unit id and mapped to
exit 1; no stage ever writes a `_COMPLETE` marker on an exception path.

---

## 10. Concurrency model

Single process per unit of work; parallelism only where determinism is
provable.

| Level | Model | Determinism basis |
|---|---|---|
| Across processes | advisory `flock` on `.lock` per pool/cell/run; second invocation refused (B-010) | mutual exclusion |
| `prepare`, `perturb` | `ProcessPoolExecutor(max_workers=--workers, default=min(8, cpu_count))` over clips | per-clip `derive_seed` (I-007); results collected and written in sorted `clip_id` order |
| `train` | single device, single process (Non-goal: no multi-GPU); `DataLoader(num_workers=2, worker_init_fn=derive_seed(...), generator=seeded)` | seeded sampler + worker seeding; `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `cublas_workspace_config` set |
| `eval` | single process, batched greedy decoding, batch order fixed by sorted `clip_id` | no sampling (`num_beams=1`, `do_sample=False`, temperature 0) |
| `analyze` | single process; bootstrap resampling vectorised under `derive_seed(manifest_hash, "bootstrap", hyp_id)` | seeded RNG, fixed resample count |
| Across cells | the user may run cells on separate machines/shells; per-cell locks and per-key row files make this safe | write-once row keys (I-013) |

No shared mutable state, no threads in domain code, no global RNG use anywhere
(`random`/`np.random` module-level functions are banned by a lint rule; only
explicitly constructed `Generator`s are allowed).

---

## 11. Automated-test strategy

Runner: `pytest -q`, target < 90 s on CPU for the whole suite excluding the
smoke chain. All tests read `fixtures/librispeech-mini/` (D-12); none touch the
network (a session-wide socket-blocking fixture enforces this).

| Tier | Tests | Covers |
|---|---|---|
| Unit (pure `domain/`) | manifest validation matrix (bad type/range/unknown-field/missing-field ⇒ exact field path); cell-id and params-hash stability against a golden list; QC formulas on synthetic signals; label-noise op counting; SNR gain solving; power-law fit against an analytically known curve; bootstrap CI coverage on synthetic data; D-06 verdict rule truth table; clean-hour equivalence inversion incl. the out-of-support case | R-005, R-007, R-008, R-012, D-06, I-012, I-015 |
| Property (`hypothesis`) | label-noise realised rate within ±1 pp over rates ∈[0,0.5] × word counts ∈[1,200]; SNR within ±1 dB over targets ∈[0,30] dB × signal levels; alignment log replays to the corrupted transcript for any input; pool allocation never exceeds achievable hours and never repeats a clip; `derive_seed` order-independence | I-007, I-012, I-015, D-04 |
| Integration (CPU, fixtures) | `prepare→perturb→train(1 step)→eval→analyze` chain; resumability (SIGKILL at each stage, re-run, assert completion and identical digests); drift refusal; lock contention; quarantine of an injected corrupt clip; missing-cell `analyze` warning path; offline enforcement | R-006, R-009, B-001…B-016, I-005, I-008, I-009, I-013, I-014 |
| Contract | exit-code matrix over every documented failure path; `results.parquet` schema (column names, dtypes, non-null, key uniqueness); `results/analysis/` file inventory | I-016, R-004, R-010 |
| Repo hygiene | no credentials / absolute paths in tracked files; license + NOTICE present; `experiments.yaml` validates against the shipped schema; `HYPOTHESES.md` parses and every `hyp_id` maps to an axis in the manifest | I-017, I-004, R-007 |
| Static | `ruff check`, `ruff format --check`, `mypy --strict` on `audio_data_value/` | README Verification |
| Smoke chain | `prepare --smoke && perturb --smoke && train --smoke && eval --smoke && analyze --smoke` ⇒ `SMOKE OK`, budget ≤ 15 min CPU (asserted with a 900 s timeout) | R-009, B-005 |

Not automatable and therefore explicitly manual (§12): figure legibility, the
label-noise listening/reading audit, real GPU behaviour, real download and
checksum against OpenSLR, full-grid disk budget.

---

## 12. Manual-test strategy

| ID | Check | Method | Pass criterion |
|---|---|---|---|
| MC-01 | Manifest error messages are actionable | corrupt three fields (wrong type, out-of-range rate, unknown key) and read the output | each names the YAML path and what was expected, with no traceback |
| MC-02 | Provenance is real | `git rev-parse HEAD` vs. the row/marker/footer values, incl. the `-dirty` flag on a dirty tree | exact match |
| MC-03 | Real download and checksum | run `prepare` (non-smoke) for `dev-clean`; then corrupt a byte of the tarball and re-run | first succeeds; second fails naming the file and both hashes; no pool marked complete |
| MC-04 | Perturbation audibility | listen to 5 clips per acoustic level; view spectrograms for `ds8k` and `mp3_32k` | degradation is audible/visible and matches the declared level |
| MC-05 | Label-noise audit (R-011) | spot-audit 20 clips: `alignment.jsonl` vs. original and corrupted transcripts | every op reproduces; realised rate matches the target |
| MC-06 | Full-cell GPU run | run one 25 h cell end-to-end on a 16 GB GPU; watch `nvidia-smi` peak | completes; peak VRAM < 16 GB; no OOM retry triggered |
| MC-07 | Kill-and-resume under load | SIGKILL `train` mid-cell on the GPU run, re-run the same command | resumes or cleanly restarts that cell; other cells skipped with one line each (B-003) |
| MC-08 | Figure legibility | inspect every PNG and SVG in `results/analysis/` | axes labelled with units, CIs visible, legend readable, no clipped text, readable at 800 px wide and in greyscale |
| MC-09 | Disk budget | `du -sh data runs results` after the full grid (or extrapolate from the 25 h cells) | ≤ 120 GB projected |
| MC-10 | Publishability | fresh `git clone` into a new path; run the smoke chain; grep for absolute paths, tokens | `SMOKE OK`; no secrets; no host-specific paths; LICENSE and NOTICE present |
| MC-11 | Analysis reproduces from data alone | delete `results/analysis/`, re-run `analyze` from `results.parquet` only | byte-identical backing Parquet; figures visually identical (I-018) |
| MC-12 | Pre-registration integrity | `git log --follow HYPOTHESES.md` vs. first commit touching `results/analysis/` | hypotheses commit strictly precedes (I-004) |

---

## 13. Requirement traceability

| Requirement | Behavior | Invariant | Component | Automated test | Manual check |
|---|---|---|---|---|---|
| R-001 | B-001, B-009 | I-001, I-003, I-006, I-010, I-011 | `pipeline.prepare`, `domain.pools`, `adapters.download` | `test_pools_capacity`, `test_determinism`, `test_pool_immutable`, `test_donor_disjoint` | MC-03 |
| R-002 | B-011 | I-003, I-006, I-007, I-012, I-015 | `pipeline.perturb`, `domain.labelnoise`, `domain.acoustic` | `test_order_independence`, `test_snr_accuracy`, `test_labelnoise_rate`, `test_perturb_integration` | MC-04, MC-05 |
| R-003 | B-002, B-003, B-016 | I-002, I-014 | `pipeline.train`, `runtime.device` | `test_recipe_identical`, `test_train_guard`, `test_checkpoint_pruning`, `test_offline` | MC-06, MC-07 |
| R-004 | B-012 | I-001, I-005, I-010, I-013 | `pipeline.eval`, `adapters.audio`, `jiwer` | `test_eval_guard`, `test_eval_atomicity`, `test_results_append_only`, `test_results_schema`, `test_wer_fixtures` | — |
| R-005 | B-004, B-015 | I-018 | `pipeline.analyze`, `domain.stats` | `test_powerlaw_fit`, `test_bootstrap_ci`, `test_equivalence`, `test_analyze_pure` | MC-08, MC-11 |
| R-006 | B-003, B-008, B-011 | I-008, I-009 | `runtime.markers`, all pipelines | `test_marker_protocol`, `test_drift`, `test_resume_all_stages` | MC-07 |
| R-007 | B-007 | I-002, I-009 | `manifest` | `test_manifest_validation`, `test_shipped_manifest_valid`, `test_no_params_in_code` | MC-01 |
| R-008 | B-001, B-006, B-011 | I-012 | `domain.qc`, `pipeline.prepare`, `pipeline.perturb` | `test_qc_metrics`, `test_quarantine`, `test_qc_schema` | — |
| R-009 | B-005 | I-014 | all pipelines, `--smoke` path | `test_smoke_chain` (≤ 900 s) | MC-10 |
| R-010 | B-014 | — | `runtime.provenance` | `test_provenance`, `test_results_schema` | MC-02 |
| R-011 | B-011 | I-015 | `domain.labelnoise` | `test_alignment_replay` | MC-05 |
| R-012 | B-015 | I-004 | `domain.stats`, `pipeline.analyze` | `test_verdict_rule`, `test_hypotheses_readonly` | MC-12 |
| R-013 | B-014 | — | `pipeline.train`, `runtime.provenance` | `test_ledger_schema` | MC-06 |
| Constraints: offline | — | I-014 | `runtime` | `test_offline` | MC-10 |
| Constraints: publishable | — | I-017 | repo | `test_publishable` | MC-10 |
| Constraints: 16 GB VRAM | — | I-002 | `pipeline.train` (D-02, D-03) | — (not simulable on CI) | MC-06 |
| Constraints: ≤ 120 GB disk | B-016 | — | `pipeline.train` pruning, D-13 | `test_checkpoint_pruning` | MC-09 |
| Constraints: no test leakage | — | I-001 | `domain.pools`, `pipeline.prepare` | `test_no_test_leakage` | — |

---

## 14. Implementation order

Each step ends with a green `pytest` and, from step 4 onward, a green smoke
chain. The first four steps are one vertical slice.

1. **Skeleton + manifest.** Package layout, `pyproject.toml` (ruff, mypy strict,
   pytest), `cli.main` with the five subcommands wired to stubs, pydantic
   manifest models, `manifest_hash`, cell enumeration, exit-code mapping.
   Shipped `experiments.yaml` and `HYPOTHESES.md` committed here — before any
   result can exist (I-004). Tests: manifest validation, exit codes, cell ids.
2. **Runtime primitives.** `derive_seed`, `_COMPLETE` markers with atomic
   finalize + drift detection, `flock`, device selection, provenance,
   structured logging. Tests: marker protocol under crash injection, drift,
   locks, order-independence of `derive_seed`. *These are the load-bearing
   invariants (I-007, I-008, I-009); they come before any expensive stage.*
3. **`prepare` on fixtures.** Vendored fixture corpus (D-12), pool allocation,
   achievable-hours computation, QC metrics, quarantine, donor partition,
   stress-set construction, pool immutability. Download+checksum adapter
   written here but exercised only by MC-03. Tests: determinism, capacity,
   QC, quarantine, donor disjointness, no-test-leakage.
4. **Smallest end-to-end slice.** `perturb` for label noise only → `train` for
   1 step → `eval` on the fixture test set → `analyze` producing one table.
   `--smoke` prints `SMOKE OK`. *This is the first point at which the whole
   architecture is proven.*
5. **Remaining perturbations.** Acoustic (noise generation, SNR solving, mp3,
   8 kHz) and diversity; per-cell QC; alignment log (R-011); copy-on-perturb
   (D-13). Tests: SNR accuracy, alignment replay, immutability under a full
   perturb.
6. **Real training path.** Whisper-small full fine-tune (D-02/D-03), gradient
   checkpointing, resume from `checkpoint-last`, pruning, OOM handling, ledger
   (R-013), offline enforcement.
7. **Real eval path.** Three test sets, batched greedy decode, jiwer WER/CER,
   atomic write-once rows, compaction, full results schema (R-010).
8. **Full analysis.** Power-law fits, bootstrap CIs, dose-response tables and
   figures (PNG+SVG+Parquet), clean-hour equivalence, verdict table (R-012),
   missing-cell warning (B-004).
9. **Hardening and docs.** Per-subcommand README usage, `AUTOMATED_TEST_REPORT`
   run, publishability scan, LICENSE/NOTICE, full smoke timing check.

---

## 15. Time-based priorities

Cut order if time runs out — first entry is cut first:

1. R-013 cost/time ledger (Could).
2. `babble` noise type (D-01) — fall back to pink noise only; the manifest
   level list shrinks by nothing since `snr*` levels can use pink.
3. `mp3_32k` and `ds8k` acoustic levels (keep the three SNR levels, which carry
   the axis's dose-response).
4. SVG output (keep PNG + backing Parquet).
5. R-012 verdict table (Should) — the tables and CIs it reads from still ship.
6. R-011 alignment log (Should).
7. The diversity axis (2 cells) — smallest scientific loss per unit of work.

Never cut: R-001–R-010, I-001–I-018, the smoke chain, the exit-code contract,
the vendored fixture corpus. Executing the **full non-smoke grid** is a stretch
goal above all of these (D-05) and is the first thing to abandon if hardware is
unavailable.

Rough budget: steps 1–4 ≈ 40 % of effort (they buy every invariant), steps 5–8
≈ 45 %, step 9 ≈ 15 %. Full-grid compute, if run, is estimated at 20–40
GPU-hours (evaluation, at 84 test-set passes over ~16 h of audio, dominates
training) and ≈ 45 GB of disk under D-13.

---

## 16. Explicit non-goals

As REQUIREMENTS_INTERPRETATION §9, unchanged. Additionally, this plan does not
build: a fixed-step training arm alongside the fixed-epoch one (RSK-03), any
model other than `openai/whisper-small`, any test-set subsampling (forbidden by
I-001), a results database or server, cross-platform bit-reproducibility of
training (D-10), or automated interpretation/prose of the results.

---

## 17. Risks and unresolved questions

| ID | Risk | Impact | Mitigation / disposition |
|---|---|---|---|
| RSK-01 | Whisper-small fine-tuned on 5 h of LibriSpeech may *worsen* WER versus the zero-shot baseline (catastrophic forgetting), making every curve a study of degradation rather than of data value | Undermines the headline framing | Record and report the zero-shot baseline as an explicit row (`cell_id="zeroshot"`, 0 h) so every curve is anchored; the dose-response and equivalence maths are unaffected because they compare cells to each other. **Unresolved:** whether to add an encoder-frozen arm if forgetting dominates — deferred, would violate I-002 if mixed into the same grid. |
| RSK-02 | LibriSpeech is read speech with near-clean audio; label-noise and acoustic effects may be small relative to seed variance at 1–3 seeds | Wide CIs ⇒ many `inconclusive` verdicts | 3 seeds on the two axes most likely to be noisy (quantity, label_noise) per README; bootstrap over clips as well as seeds; D-06 reports the effect size so a null is informative rather than merely absent |
| RSK-03 | Fixed epochs (D-02) confounds "more data" with "more optimiser steps" on the quantity axis | Power-law exponent is a data+compute effect, not a pure data effect | `n_steps` is recorded per row and stated as a caveat in `results/analysis/summary.md`; a fixed-step arm is an explicit non-goal (§16). Flagged for the adversarial-review stage as the most attackable scientific choice in this plan. |
| RSK-04 | Clean-hour equivalence requires inverting the clean power law; degraded WERs outside the fitted WER range require extrapolation | Equivalence numbers may be unbounded or meaningless | `domain.stats` reports equivalence only within the fitted hour support [5, 50] h and emits `out_of_support` with the bound instead of a number otherwise |
| RSK-05 | The diversity axis sits at 4 h (D-04), below the clean curve's 5 h support | Its clean-hour equivalence needs downward extrapolation | Primary diversity claim is the direct `spk10 @4 h` vs. `spk_all @4 h` contrast, which needs no curve; equivalence is reported as secondary and marked `out_of_support` per RSK-04 |
| RSK-06 | Determinism of `torch` training is not achievable on all backends even with deterministic algorithms enabled | I-003 could be over-claimed | I-003 is scoped to `prepare`/`perturb` only (D-10); training determinism is stated as seed-reproducibility on identical hardware and is not asserted by any test |
| RSK-07 | mp3 encoding depends on an external encoder (LAME via `torchaudio`/`ffmpeg`) whose version changes output bytes | I-003 breaks across environments | Encoder name+version recorded in the marker and QC rows; determinism tests compare within one environment; `mp3_32k` is cut item #3 if the dependency proves unportable |
| RSK-08 | Vendoring fixture audio (D-12) requires correct CC BY 4.0 attribution | Publishability (I-017) | `fixtures/LICENSE` + `NOTICE` naming LibriSpeech, its CC BY 4.0 licence, and the source utterance ids; checked by `test_publishable` and MC-10 |
| RSK-09 | Disk: 28 cells × ~1 GB checkpoints plus raw data | Exceeds budget if pruning fails | D-13 copy-on-perturb, prune-to-last (B-016), and a manifest `keep_checkpoints: last\|none` flag; MC-09 measures it |
| RSK-10 | `prepare`'s non-smoke path (real download, ~7.3 GB) is exercised only manually (MC-03) | A regression there is invisible to CI | Adapter kept thin and behind an interface; a fake-HTTP integration test covers resume, checksum mismatch, and partial-file cleanup against a local fixture server |
| RSK-11 | **Unresolved:** whether the 25 h choice for non-quantity axes (D-14) is the right operating point — too small and effects are seed-dominated, too large and the grid does not finish | Grid cost vs. sensitivity | Decision is a manifest value, not code (R-007); revisitable after the first three quantity cells produce a seed-variance estimate. Flagged for human approval. |
| RSK-12 | **Unresolved:** whether `HYPOTHESES.md` content (the directional predictions themselves) is authored in this plan's step 1 by the implementer or supplied by the user | Pre-registration credibility (I-004) | Proposed: implementer drafts, user reviews and commits before step 4. **Requires a decision at the Stage-1 approval gate.** |
