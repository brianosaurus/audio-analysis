# UPDATED_PROJECT_PLAN.md — `audio-data-value`

Supersedes `PROJECT_PLAN.md`. Requirement identifiers (R-001–R-013),
constraints, and non-goals are those of `REQUIREMENTS_INTERPRETATION.md` and
`README.md` and are referenced by identifier, not restated. Behavior (B-*),
invariant (I-*), decision (D-*), risk (RSK-*), and manual-check (MC-*)
identifiers are stated in full here; this document is the sole plan input to
implementation, checklist creation, and final audit.

---

## 1. Decisions

Binding on all later stages. A later stage that changes one must record a
deviation in `IMPLEMENTATION_NOTES.md`. Rows marked **revised** or **new**
differ from `PROJECT_PLAN.md`; see §21.

| # | Question | Decision | Rationale |
|---|---|---|---|
| D-01 **revised** | Additive-noise source | **Generated noise only.** The v1 shipped manifest uses pink (1/f) and white shaped noise from a seeded PRNG. `babble` remains a *declarable* noise family in the manifest schema but is **absent from the v1 manifest**; the noise-donor partition (I-011) is built by `prepare` only when an enabled level declares `family: babble`. | Self-contained, license-clean repo. Deferring babble removes donor partitioning, donor-leakage rules, and donor-extension edge cases from the required path without deleting the capability. |
| D-02 **revised** | Fixed recipe values | AdamW (β=0.9/0.999, wd=0.0), peak LR 1e-5, linear warmup over 10 % of total steps then linear decay to 0, **2 epochs**, per-device batch 8 × grad-accum 2 (effective 16), max audio 30 s, `max_grad_norm` 1.0, label smoothing 0.0, bf16 autocast on CUDA / fp32 on MPS and CPU, gradient checkpointing **always on** (not conditional). Values live only in `experiments.yaml:recipe` (R-007). **No runtime override of any recipe value is permitted for any reason, including OOM** (I-002, I-026, B-020). | Standard Whisper fine-tuning conventions; fits 16 GB VRAM (D-03). Epoch-denominated so the quantity axis measures "more data" in its natural sense (RSK-03). Unconditional gradient checkpointing removes a runtime branch that would otherwise make two runs numerically incomparable. |
| D-03 | LoRA vs full fine-tune | **Full fine-tuning** of all 244 M parameters. Est. peak ≈ 3.9 GB weight/optimizer state + activations under gradient checkpointing at batch 8 ⇒ ≈ 9–11 GB, inside 16 GB. | LoRA's reduced capacity damps exactly the effect under study (a low-rank adapter absorbs less label noise), biasing every axis toward "quality doesn't matter". Applies identically to every run (I-002). |
| D-04 | Diversity-axis hours | train-clean-100 is ≈ 100.6 h over 251 speakers, ≈ 25 min/speaker ⇒ 10 speakers yield ≈ 4.2 h. **Diversity axis fixed at 4.0 h**, levels `{spk10, spk_all}`. The README's 50 h × 10-speaker cell is arithmetically impossible and is removed (RC-03). `prepare` computes achievable hours per (split, speaker-count) at run time and refuses an over-asking manifest (B-009). | Holding hours fixed and varying only speaker count keeps the axis a clean one-factor contrast; `spk_all @ 4 h` is its own control, so the axis does not depend on the quantity curve for its primary claim (RSK-05). |
| D-05 | Definition of done | Done = full grid **executable without code edits** + smoke grid **actually executed**. Executing the full grid is a stretch goal (§18), not a gate. | The write-up is out of scope; full-grid numbers depend on GPU availability outside this plan's control. |
| D-06 **revised** | R-012 verdict rule | Each hypothesis declares a target effect (a fitted slope, or ΔWER between two named levels) and a predicted sign. **Effects and their bootstrap CIs are computed from the per-clip results dataset (D-16), resampling clips within test set and replicates jointly.** Verdict = **supported** if the 95 % CI excludes 0 and the sign matches; **refuted** if the CI excludes 0 with the opposite sign; **inconclusive** if the CI contains 0 or required runs are missing. Report the point estimate, the CI, and a `negligible` flag when \|effect\| < 0.5 absolute WER points despite a CI excluding 0. | Directional pre-registration needs a mechanical rule fixed before results exist. The negligible flag separates statistical from practical significance without a fourth verdict. |
| D-07 | Exit codes | **0** success (incl. B-004 warning path); **1** runtime failure (download, decode, OOM, out-of-disk, data-integrity failure); **2** precondition failure (invalid manifest, missing input, drift, lock held, unsupported request, unavailable device, hypotheses-hash mismatch). Asserted by tests (I-016). | B-002 pins 2 to a precondition; generalising gives scripts a usable contract at no cost. |
| D-08 | `--device auto` | CUDA > MPS > CPU. An explicit `--device` naming an unavailable backend is a precondition failure (exit 2), never a silent downgrade. | A silent CPU downgrade on a multi-day grid is a failure disguised as success. |
| D-09 **revised** | Checksums | The manifest declares per split: `url`, **`md5`** (the value published by OpenSLR, with `checksum_source_url` and `checksum_retrieved` recorded alongside it), and optionally `local_sha256`, explicitly labelled as *locally computed after MD5 verification*. `prepare` verifies MD5 against the published value first, then `local_sha256` if present. Nothing is fetched to decide what "correct" means. | OpenSLR publishes MD5; a SHA-256 cannot be transcribed from it. Keeping both with honest provenance labels satisfies R-001's "published checksums" and still pins bytes. |
| D-10 | "Same platform" | I-003 bit-reproducibility holds for `prepare`/`perturb` on one (OS, CPU arch, Python minor, `soundfile`/`libsndfile`, encoder) tuple, recorded in every `_COMPLETE` marker. Training is **not** bit-reproducible across devices; it is seed-reproducible on identical hardware. | Honest scoping; extending I-003 to training is a claim we cannot keep. |
| D-11 | Stress set | Built once by `prepare` into `data/stress/test-clean-snr5/`, read-only from test-clean, cached, never rebuilt per cell, never trained on (I-001, I-010). | Single derived artifact; I-001 forbids perturbing test-clean itself. |
| D-12 | Smoke corpus | **Vendored fixture corpus** of ≤ 20 LibriSpeech clips (≤ 10 min, ≤ 12 MB) under `fixtures/librispeech-mini/`, redistributed under CC BY 4.0 with attribution in `fixtures/LICENSE` and `NOTICE`. `--smoke` and the whole pytest suite read it; neither touches the network. | R-009's "≤ 15 min on CPU on a clean checkout" is unreachable if smoke must first download 337 MB, and CI must stay offline. Vendoring real speech also respects the no-synthesis non-goal. |
| D-13 **revised** | Cell materialisation | **Copy-on-perturb, keyed per replicate.** A dataset instance lives at `data/cells/<cell_id>/r<replicate>/`. Instances whose perturbation does not alter audio bytes (quantity, label_noise, diversity) store a `manifest.jsonl` of digest-bearing references into the immutable pool plus their own `transcripts.jsonl`; only acoustic instances materialise audio. | Cuts storage from ≈ 60 GB to ≈ 10 GB inside the 120 GB budget and makes I-006 structural: a reference-only instance physically cannot write pool audio. Per-replicate keying is required by I-023. |
| D-14 **revised** | Non-quantity axis hours | **label_noise is crossed with hours {5, 10, 25}** so each noise level has a fittable curve (D-17). **acoustic** stays at 25 h and **diversity** at 4 h, with pointwise equivalence only. | A power law needs ≥ 3 hour points per level; crossing the axis whose exchange rate is the headline question buys the required fits at the smallest grid cost (§4, RC-02, RC-05). |
| D-15 **new** | Replicate model and keys | A **replicate** `r` is the unit of repetition. `cell_id = f"{axis}-{level}-{hours}h-{params_hash[:8]}"` identifies a *configuration*; `(cell_id, r)` identifies a dataset instance, a training run, and a result key. Each axis declares `replicate_scope`: `train_only` (dataset identical across r, only `train_seed` varies — quantity, diversity) or `data_and_train` (corruption realization **and** training seed vary together — label_noise, acoustic). `perturb_seed = derive_seed(experiment_hash, cell_id, r, clip_id)`; `train_seed = derive_seed(experiment_hash, cell_id, r, "train")`. Both are recorded in every marker and every result row. | Removes the path collision. Pairing corruption realization with training seed on stochastic axes is also the correct variance estimate: the realization is part of the data-generating process under study, so holding it fixed would understate uncertainty. |
| D-16 **new** | Authoritative results representation | `results/clips/<cell_id>__r<r>__<test_set>.parquet` (one row per evaluated clip: `clip_id, n_ref_words, sub, del, ins, hit, n_ref_chars, csub, cdel, cins`, plus reference and hypothesis text) is the **authoritative** analysis input, together with `results/rows/<cell_id>__r<r>__<test_set>.parquet` (one aggregate row: README schema + `replicate, perturb_seed, train_seed, recipe_hash, eval_protocol_hash, experiment_hash, hypotheses_hash, n_ref_words, n_steps, hours_actual`). Both are write-once per key via tmp-file + `os.replace`, written as one atomic pair per evaluation. `results/results.parquet` is a **derived convenience view produced only by `analyze`**, under a global `results/.lock`, and is never read as authoritative by anything (I-024, I-027). | Aggregate WER cannot support a clip bootstrap, and two writers compacting a shared file lose rows. Single-writer, single-owner compaction removes the race by removing the shared writer. |
| D-17 **new** | Scope of power-law fits | `analyze` fits `WER = a·H^b` **only for series with ≥ 3 distinct hour levels**: the clean quantity curve and each label_noise level. For acoustic and diversity it reports the pointwise contrast against the control plus a **clean-hour equivalence obtained by inverting the clean curve at that cell's WER**, with `out_of_support` when the WER lies outside the fitted range. The manifest declares `fit: powerlaw \| pointwise` per axis, and load-time validation rejects `powerlaw` with < 3 hour levels (B-021). | Fitting a curve through one point is not a warning case, it is a manifest error. Narrowing R-005 explicitly (RC-02) beats shipping a stage that silently omits required outputs. |
| D-18 **new** | Nested quantity pools | For each (split, speaker filter), `domain.pools` computes **one deterministic total ordering**: speakers shuffled by `derive_seed(experiment_hash, "pool_order", split, speaker_filter)`, clips within a speaker likewise, then emitted **round-robin across speakers**. `pool(H)` = the shortest prefix whose cumulative duration ≥ H hours. Consequences: prefixes are speaker-balanced by construction and every smaller pool is an exact subset of every larger one (I-019). | Independently sampled pools confound quantity with composition. A round-robin prefix rule delivers balance and nesting from a single ordering, with no extra machinery. |
| D-19 **new** | Pre-registration binding | The manifest carries `hypotheses: {path, blob_sha256}`. The manifest hash is split: **`experiment_hash`** over data/training-affecting fields (splits, pools, axes, levels, recipe, eval protocol) and **`analysis_hash`** over the hypotheses blob hash + analysis config. Units bind their `_COMPLETE` markers to `experiment_hash`; every result row records both plus `hypotheses_hash`. `analyze` **refuses (exit 2, B-018)** if the current `HYPOTHESES.md` blob hash differs from the `hypotheses_hash` in the rows it consumes, unless `--post-hoc` is passed, in which case every artifact is stamped `POST-HOC: hypotheses changed after results`. | No local mechanism can prove a human authored predictions before seeing results; this makes the *binding* mechanical and any later change loudly visible, which is the strongest available claim. Splitting the hash prevents an editorial change to hypotheses from invalidating 34 trained runs. |
| D-20 **new** | Evaluation protocol | Frozen in `experiments.yaml:eval_protocol` and hashed into `eval_protocol_hash` on every row (I-021). Normalisation: NFKC; lowercase; strip all punctuation except intra-word apostrophes; collapse whitespace; digits expanded via a table declared in the manifest; applied identically to reference and hypothesis; an empty hypothesis is legal and scores as all-deletions; empty references are excluded and counted. Decoding: `num_beams=1, do_sample=False, temperature=0.0, language="en", task="transcribe", return_timestamps=False, condition_on_prev_tokens=False`, fixed `max_new_tokens`, special tokens stripped before normalisation. Batch order fixed by sorted `clip_id`. `jiwer` yields S/D/I/H per clip. | Two conforming implementations can differ by several WER points on normalisation alone. Freezing and hashing makes cross-run comparison meaningful and cross-repo comparison auditable. |
| D-21 **new** | Pool integrity | `prepare` records a SHA-256 content digest per clip in the pool's `manifest.jsonl`. Quarantine (B-006) happens **only before** the pool's `_COMPLETE` marker. After completion, `perturb`/`train`/`eval` **verify digests on read**; a mismatch is a data-integrity failure (exit 1, B-019) naming the clip and instructing a `--force` pool rebuild. Completed pools are never mutated, shrunk, or re-quarantined. `chmod a-w` is retained as a speed bump, not as the enforcement mechanism. | Quarantining out of a completed pool mutates it and silently changes every downstream reference-only cell. Detect-and-refuse is the only behaviour compatible with I-006. |
| D-22 **new** | Label-noise dose | The corruption rate is a **cell-level edit budget**: `budget = round(rate × total_words_in_instance)`, allocated across clips by largest-remainder over `derive_seed`-ordered clips, so short clips receive 0 or 1 edits and the corpus total is exact. Realised corpus rate must be within **±0.5 pp** of target (I-015). The per-clip invariant is exact alignment replay only. Operation kind is drawn per edit from the manifest's `op_weights`; insertions draw from the instance's own vocabulary. | A one-word transcript cannot realise 5 % ±1 pp with integral edits. The dose that matters scientifically is the corpus dose. |
| D-23 **new** | SNR definition | Active-speech power = mean power over 25 ms frames whose energy is within 30 dB of the clip's peak frame energy. Clips with no such frame, or with active power below −60 dBFS, are marked `snr_undefined` in QC, excluded from the I-012 check, and counted in the run summary. Noise is generated to the clip's exact length under `derive_seed(…, clip_id)`. If mixing would clip, the **whole mixture** is scaled down (preserving SNR) and `peak_scaled` is recorded. Achieved SNR is measured **by decoding the written output file**, after any codec/resample step, and stored per clip in `qc.parquet`. | The analytical gain is not the achieved dose once silence, clipping, resampling, and lossy encoding are involved. Measuring post-write is the only measurement that describes the data the model actually trains on. |
| D-24 **new** | Published results snapshot | `analyze` writes `results/published/` — a copy of every `results/clips/` and `results/rows/` file it consumed, plus `MANIFEST.sha256`, `experiments.yaml`, `HYPOTHESES.md`, and `provenance.json`. `results/published/` and `results/analysis/` are **committed**; the working `results/clips/`, `results/rows/`, and `results/results.parquet` stay gitignored. Estimated size: ≈ 105 aggregate rows + ≈ 275 k clip rows ⇒ < 20 MB compressed. | Committing figures whose input is gitignored makes the public artifact unreproducible, contradicting R-005 and the repo's stated purpose. |
| D-25 **new** | Zero-shot baseline | Retained, but as a **first-class manifest cell**: `axis: baseline, level: zeroshot, hours: 0, train: false, replicates: 1`, evaluated by `eval` with no training run. `analyze` excludes `axis == "baseline"` from every fit and equivalence computation by a declared rule. No special-case code path, no schema exception. | Without an anchor, every curve is uninterpretable if fine-tuning on 5 h degrades WER (RSK-01). Declaring it in the manifest keeps R-007 authority intact, which is the legitimate half of the objection. |

---

## 2. Adversarial-finding dispositions

| Finding | Disposition | Reason | Plan change |
|---|---|---|---|
| AR-001 | Accepted | The collision is real: three label-noise realizations writing one path either overwrite each other or silently collapse to one dataset. | D-15 makes the replicate the keying unit; dataset, run, and result paths carry `r<replicate>`; `perturb_seed`/`train_seed` recorded per row; I-023 added; `test_replicate_isolation` added; §6 layout and B-011 updated. |
| AR-002 | Accepted | A clip bootstrap cannot be computed from aggregate WER, so the promised interval was not derivable from the promised data layout. | D-16 makes `results/clips/` (per-clip S/D/I/H and character equivalents) authoritative; D-06 computes CIs from it; I-024 added; RC-01 records the R-005 narrowing; `test_bootstrap_from_real_eval` added. |
| AR-003 | Partially accepted | A one-point power law is indefensible, but crossing all four axes with hours would roughly triple GPU cost for axes whose headline claim is a pointwise contrast. | D-14 crosses **label_noise** with hours {5,10,25}; D-17 restricts fits to series with ≥ 3 hour levels and defines pointwise equivalence elsewhere; B-021 + `test_manifest_fit_support` validate the manifest statically; RC-02 and RC-05 record the narrowing and the cost. |
| AR-004 | Accepted | Two evaluators concurrently replacing one compaction is a lost-update race, and split ownership makes staleness unobservable. | D-16 removes compaction from `eval`; `results.parquet` becomes an `analyze`-only derived view under a global `results/.lock`; I-027 added; §12 and §13 updated; `test_concurrent_eval_union`, `test_compaction_single_writer` added. |
| AR-005 | Accepted | Independently drawn pools confound quantity with speaker/chapter composition, which is the axis's entire claim. | D-18 defines one round-robin ordering per (split, speaker filter) with prefix selection; I-019 added; `test_pool_nesting`, `test_pool_prefix_stability` added; `domain.pools` responsibility restated (§8). |
| AR-006 | Accepted | mtime and read-only checks prove only that the current invocation did not write the file; they establish nothing about ordering. | D-19 binds a hypotheses blob hash into the manifest and every row, splits `experiment_hash`/`analysis_hash`, and makes `analyze` refuse on mismatch (B-018) unless `--post-hoc`, which stamps outputs; I-025 added; I-004 strengthened; MC-12 rewritten with the mtime assertion dropped. |
| AR-007 | Accepted | OpenSLR publishes MD5; calling a locally derived SHA-256 "published" is a false provenance claim. | D-09 makes `md5` + `checksum_source_url` + `checksum_retrieved` the authoritative check and relabels SHA-256 as `local_sha256`; MC-03 compares against the published value; `test_checksum_provenance_fields` added. |
| AR-008 | Accepted | A per-run batch-size override makes exactly one run numerically incomparable while `recipe_hash` still claims conformity — the worst failure shape for I-002. | D-02 forbids runtime recipe overrides; the OOM auto-retry is deleted from §11; B-020 fails the run at exit 1; I-026 asserts the runtime-resolved recipe equals the manifest recipe; gradient checkpointing made unconditional; `test_no_runtime_recipe_override`, `test_oom_no_fallback` added. |
| AR-009 | Accepted | The tolerance was arithmetically unsatisfiable on short transcripts, so the invariant would have been weakened during implementation rather than met. | D-22 redefines the dose as a corpus-level edit budget with largest-remainder allocation and ±0.5 pp tolerance; the per-clip invariant becomes exact alignment replay; I-015 restated (RC-04); property tests must include 1- and 2-word corpora. |
| AR-010 | Accepted | The analytical gain is not the achieved dose once silence, clipping, resampling, and lossy encoding intervene. | D-23 defines active-speech selection, zero-power handling, peak management, and post-decode measurement; I-012 strengthened; QC gains `snr_db_achieved`, `snr_undefined`, `peak_scaled`; `test_snr_post_decode` measures written fixture outputs per codec path. |
| AR-011 | Accepted | Normalisation choice moves absolute WER by several points; unspecified, it makes every published number unauditable. | D-20 freezes normalisation and decoding in the manifest and hashes them into every row; I-021 added; golden cases for punctuation, casing, contractions, numerals, empty hypotheses, and special tokens added (§14). |
| AR-012 | Accepted | Quarantining out of a completed pool mutates it and corrupts every reference-only cell pointing into it; `chmod` cannot enforce anything against the owning uid. | D-21 confines quarantine to pre-completion, records per-clip digests, and verifies on read with a hard integrity failure (B-019, I-022); I-006 strengthened; `test_pool_corruption_after_complete` added. |
| AR-013 | Accepted | Three of the seven proposed cuts silently deleted Must-level scope or orphaned a retained invariant. | §18 cut order rewritten to contain only R-013, plan-added extras, and statistical-power reductions; every other cut is declared a requirements revision requiring approval; `test_required_artifact_contract` (static requirement→artifact inventory, independent of feature flags) added. |
| AR-014 | Partially accepted | The babble objection holds — donor partitioning for no Must requirement — but removing the zero-shot anchor would leave every curve uninterpretable under RSK-01, a worse outcome than one declared extra cell. | Babble: D-01 removes it from the v1 manifest and makes the donor partition conditional on a declared babble level (I-011 conditional). Zero-shot: retained via D-25 as a declared manifest cell with `train: false`, excluded from fits by a declared rule. |
| AR-015 | Accepted | Publishing figures whose authoritative input is gitignored defeats the artifact's purpose and makes I-018 unverifiable by anyone but the producer. | D-24 adds a committed `results/published/` (clip + row Parquet, checksums, manifest, hypotheses, provenance); I-020 added; MC-11 rewritten to regenerate from a clone of published artifacts only. |

---

## 3. Requirement changes requiring approval

| ID | Change | Driver |
|---|---|---|
| RC-01 | R-005's "from `results.parquet` alone" becomes "from the published results dataset (`results/published/`: per-clip + aggregate Parquet) alone". | AR-002, AR-015 |
| RC-02 | R-005's "power-law fits of WER vs. hours per quality level" applies to the clean quantity curve and each label_noise level; acoustic and diversity receive pointwise contrasts plus clean-hour equivalence by inversion. | AR-003 |
| RC-03 | The README's 50 h × 10-speaker diversity level is removed; the diversity axis is fixed at 4.0 h. | Capacity of train-clean-100 (D-04) |
| RC-04 | I-015 is **RELAXED at clip scope** (per-clip rate tolerance removed) and **STRENGTHENED at corpus scope** (±0.5 pp, exact edit budget). A RELAXED invariant requires explicit human approval. | AR-009 |
| RC-05 | The grid grows from 28 to **35 evaluated units** (34 trained runs + 1 zero-shot); estimated full-grid compute rises to ≈ 45–70 GPU-hours. | AR-003, D-14, D-25 |

---

## 4. Experiment grid

`experiments.yaml` is the authority (R-007); this is its intended v1 content. A
**run** is a `(cell_id, replicate)` pair.

| Axis | Levels | Hours | Replicates | Runs | `replicate_scope` | `fit` |
|---|---|---|---|---|---|---|
| baseline | zeroshot | 0 | 1 (eval only, `train: false`) | 1 | n/a | excluded |
| quantity | clean | 5, 10, 25, 50 | 3 | 12 | train_only | powerlaw |
| label_noise | 5 %, 10 %, 20 % | 5, 10, 25 | 1 at 5 h and 10 h; 3 at 25 h | 15 | data_and_train | powerlaw |
| acoustic | snr20, snr10, snr5, mp3_32k, ds8k | 25 | 1 | 5 | data_and_train | pointwise |
| diversity | spk10, spk_all | 4 | 1 | 2 | train_only | pointwise |

35 runs × 3 test sets = **105 aggregate result rows**, each paired with one
clip-level file. Controls: `quantity/clean` at the matching hour level controls
label_noise and acoustic; `diversity/spk_all` controls `diversity/spk10`;
`baseline/zeroshot` anchors every curve at 0 h.

Manifest skeleton (schema owned by this project, validated on load, R-007):

```yaml
schema_version: 1
seed: 20260811                       # pool-ordering seed (D-18)
hypotheses: {path: HYPOTHESES.md, blob_sha256: "…"}          # D-19
splits:
  train-clean-100: {url: "…", md5: "…", checksum_source_url: "…",
                    checksum_retrieved: "2026-08-11", local_sha256: "…"}
  dev-clean: {...}   test-clean: {...}   test-other: {...}
pools:  [{id: q5, hours: 5, split: train-clean-100, speaker_filter: all}, …]
recipe: {optimizer: adamw, lr: 1.0e-5, epochs: 2, batch: 8, grad_accum: 2, …}
eval_protocol: {normalizer: {...}, decoding: {...},
                test_sets: [test-clean, test-other, stress-snr5]}   # D-20
axes:
  label_noise: {fit: powerlaw, replicate_scope: data_and_train,
                levels: [{rate: 0.05}, {rate: 0.10}, {rate: 0.20}],
                hours: [5, 10, 25], replicates: {5: 1, 10: 1, 25: 3},
                op_weights: {sub: 0.5, del: 0.3, ins: 0.2}}
  …
limits: {max_quarantine_frac: 0.01, keep_checkpoints: last}
```

---

## 5. Architecture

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
| `audio_data_value/domain/` | label-noise corruption and edit-budget allocation, SNR/gain math and active-speech detection, pool ordering and prefix selection, QC formulas, cell-id derivation, canonical hashing (`experiment_hash`, `analysis_hash`, `recipe_hash`, `eval_protocol_hash`), text normalisation, power-law fit, bootstrap, equivalence inversion, verdict rule | I/O, torch, randomness not passed in as a seed |
| `audio_data_value/adapters/` | download + checksum, flac/wav/mp3 decode-encode, resampling, Parquet read/write, HF model/processor loading, Trainer wiring, figure rendering | policy decisions, grid semantics |
| `audio_data_value/pipeline/` | the five stages, resumption, quarantine policy, integrity verification, summary printing | numerical algorithms |
| `audio_data_value/runtime/` | `derive_seed`, `_COMPLETE` marker read/write, `flock`, device selection, provenance capture, offline enforcement, structured logging | domain rules |
| `audio_data_value/manifest.py` | pydantic v2 models for `experiments.yaml`, validation (incl. fit-support check B-021), hypotheses binding, cell/run enumeration | defaults that belong in the YAML (R-007) |

Every hard-to-test thing (determinism of corruption, edit-budget allocation, SNR
solving, normalisation, CI computation, verdict rule) is a pure function over
explicit seeds in `domain/`, so §14's suite is mostly fast unit and property
tests with no GPU.

---

## 6. Authoritative state

The filesystem is the only authoritative state.

| Path | Written by | Mutability | Git |
|---|---|---|---|
| `data/raw/<split>/` | prepare | write-once | ignored |
| `data/pools/<pool-id>/` (`manifest.jsonl` with per-clip SHA-256, `qc.parquet`, `_COMPLETE`) | prepare | **immutable** after marker; verified on read (I-006, I-022) | ignored |
| `data/stress/test-clean-snr5/` | prepare | write-once, read-only (I-010) | ignored |
| `data/noise_donor/` | prepare | write-once, disjoint from all pools (I-011); **built only if a babble level is enabled** (D-01) | ignored |
| `data/cells/<cell_id>/r<replicate>/` (`manifest.jsonl`, `transcripts.jsonl`, `qc.parquet`, `alignment.jsonl` (R-011), `audio/` only if acoustic, `_COMPLETE`) | perturb | write-once per instance (I-023) | ignored |
| `data/quarantine/` | prepare, perturb | append-only; pool quarantine only pre-completion (D-21) | ignored |
| `runs/<cell_id>/r<replicate>/` (`checkpoint-last/`, `train_log.jsonl`, `ledger.json` (R-013), `_COMPLETE`, `.lock`) | train | last checkpoint only (pruned) | ignored |
| `results/clips/<cell_id>__r<r>__<test_set>.parquet` | eval | write-once, atomic; **authoritative** (I-024) | ignored |
| `results/rows/<cell_id>__r<r>__<test_set>.parquet` | eval | write-once, atomic; **authoritative** (I-005, I-013) | ignored |
| `results/results.parquet` | **analyze only**, under `results/.lock` | derived view, regenerable (I-027) | ignored |
| `results/published/` (copies of clips+rows, `MANIFEST.sha256`, `experiments.yaml`, `HYPOTHESES.md`, `provenance.json`) | analyze | regenerated wholesale (I-020) | **committed** |
| `results/analysis/` (tables, `*.png`, `*.svg`, backing `*.parquet`, `summary.md`) | analyze | regenerated wholesale | **committed** |
| `experiments.yaml`, `HYPOTHESES.md`, `fixtures/` | human | versioned | committed |

Completion protocol: `_COMPLETE` is a JSON file written last, atomically
(`.tmp` + `os.replace`), after `fsync` of its unit's outputs and of the
directory. It carries `{schema_version, experiment_hash, unit_params_hash,
replicate, perturb_seed, train_seed, recipe_hash, eval_protocol_hash,
hypotheses_hash, git_sha, package_versions, platform, encoder_versions,
output_count, output_digest, finished_at}`. Absence ⇒ interrupted ⇒ rebuild.
Presence with a mismatched hash ⇒ **drift**, a refusal (B-008), never a silent
rebuild: retraining 34 runs because a YAML comment changed is worse than an
error. `--force` is the only override and always names what it will destroy.

---

## 7. Domain model

| Entity | Key | Fields | Notes |
|---|---|---|---|
| `Split` | `name` | `name, url, md5, checksum_source_url, checksum_retrieved, local_sha256?, hours, speakers` | raw LibriSpeech split (D-09) |
| `Clip` | `clip_id` | `speaker_id, chapter_id, path, duration_s, transcript, content_sha256` | atom of every dataset (D-21) |
| `Pool` | `pool_id` | `hours_target, hours_actual, split, seed, speaker_filter, ordering_hash, clip_ids[]` | immutable; prefix of a global ordering (D-18) |
| `Axis` | `axis` | `baseline \| quantity \| label_noise \| acoustic \| diversity`, `fit`, `replicate_scope` | one factor under study |
| `Level` | `(axis, level)` | `rate`, `op_weights`, `snr_db`, `noise_family`, `codec`, `sr_hz`, `n_speakers` | a point on an axis |
| `Cell` | `cell_id = f"{axis}-{level}-{hours}h-{params_hash[:8]}"` | `axis, level, hours, pool_id, params, replicates, train: bool` | one grid configuration |
| `Instance` | `(cell_id, replicate)` | `perturb_seed, train_seed, dataset_path` | one dataset/run (D-15) |
| `Recipe` | — | frozen hyperparameters (D-02), `recipe_hash` | byte-identical across runs (I-002) |
| `EvalProtocol` | — | normalisation + decoding config (D-20), `eval_protocol_hash` | identical across runs (I-021) |
| `Run` | `(cell_id, replicate)` | `checkpoint, train_log, wall_clock_s, device_hours, n_steps` | one training execution |
| `ClipResult` | `(cell_id, replicate, test_set, clip_id)` | `n_ref_words, sub, del, ins, hit, n_ref_chars, csub, cdel, cins, reference, hypothesis` | **authoritative** eval output (D-16) |
| `ResultRow` | `(cell_id, replicate, test_set)` | `axis, level, hours, hours_actual, replicate, perturb_seed, train_seed, wer, cer, n_clips, n_ref_words, n_steps, recipe_hash, eval_protocol_hash, experiment_hash, hypotheses_hash, git_sha, package_versions, device, wall_clock_s` | aggregate; derivable from `ClipResult` (I-024) |
| `QCRecord` | `(scope, clip_id)` | `snr_db_est, snr_db_achieved, snr_undefined, peak_scaled, duration_s, silence_ratio, chars_per_second, length_ratio_flag, quarantined, reason` | per pool and per instance (R-008, D-23) |
| `AlignmentRecord` | `(cell_id, replicate, clip_id)` | `word_index, original, corrupted, op ∈ {sub,del,ins,keep}` | R-011 audit log |
| `Hypothesis` | `hyp_id` | `axis, effect_spec, predicted_sign, prose` | parsed read-only from `HYPOTHESES.md` (I-004) |
| `Verdict` | `hyp_id` | `estimate, ci_low, ci_high, verdict, negligible, post_hoc` | D-06, D-19 |

Seed derivation, one rule everywhere:
`derive_seed(*parts) = int.from_bytes(blake2b(b"\x00".join(canonical_bytes(parts)), digest_size=8))`.
Per-clip work is therefore order-independent, so parallel or partial
perturbation is byte-identical to a serial run (I-007) and resumption cannot
change output.

---

## 8. Components and responsibilities

| Component | Responsibility | Purity |
|---|---|---|
| `cli.main` | flag parsing (`--manifest/--cell/--replicate/--smoke/--device/--workers/--force/--post-hoc`), exception→exit-code mapping (D-07) | impure |
| `manifest` | pydantic v2 schema, load-time validation with field paths (B-007), fit-support check (B-021), canonical serialisation, `experiment_hash`/`analysis_hash` (D-19), cell and run enumeration | pure after read |
| `runtime.provenance` | git SHA (+dirty), package and encoder versions, platform, device (R-010) | impure |
| `runtime.markers` | atomic write/read of `_COMPLETE`, drift detection | impure |
| `runtime.locks` | per-unit and global-results `flock`, refuse-on-contention (B-010) | impure |
| `runtime.device` | D-08 resolution, torch determinism flags, `PYTHONHASHSEED` | impure |
| `runtime.offline` | sets `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` for train/eval/analyze; asserts model-cache presence as a precondition | impure |
| `adapters.download` | resume-safe temp download, published-MD5 then optional SHA-256 verify, extract (D-09) | impure |
| `adapters.audio` | decode flac/wav/mp3, encode mp3 32 kbps, resample 16k↔8k, digest-verified reads, write | impure |
| `adapters.results` | write-once key-encoded Parquet writes (`.tmp`+`os.replace`), paired clip+row commit, schema enforcement, compaction under the global lock | impure |
| `domain.qc` | SNR estimate, active-speech frame selection (D-23), silence ratio, duration, length-ratio flag | pure |
| `domain.pools` | global speaker round-robin ordering, prefix selection, nesting, achievable-hours computation (D-18, D-04) | pure |
| `domain.labelnoise` | corpus edit-budget allocation (D-22), word-level sub/del/ins, `AlignmentRecord` emission | pure |
| `domain.acoustic` | active-power measurement, analytic gain solving, pink/white generation, peak management, resample/codec plans (D-23) | pure |
| `domain.text` | frozen normalisation (D-20), `eval_protocol_hash` | pure |
| `domain.cells` | cell-id derivation, params hashing, instance keying (D-15), cell↔pool binding | pure |
| `domain.stats` | power-law fit (log-log OLS) with support check, clip-level bootstrap, equivalence inversion with support bounds, D-06 verdict rule | pure |
| `pipeline.prepare` | R-001, R-008, pool ordering + digests, stress set, conditional donor partition, pre-completion quarantine, summary (B-001) | impure |
| `pipeline.perturb` | R-002, per-replicate instances (D-13), pool digest verification (D-21), per-instance QC, alignment log | impure |
| `pipeline.train` | R-003, B-002 precondition, resume, checkpoint pruning, ledger, recipe-conformity assertion (I-026), OOM abort (B-020) | impure |
| `pipeline.eval` | R-004, protocol-conformant decode + normalise, jiwer per clip, atomic paired write of clips+row | impure |
| `pipeline.analyze` | R-005, R-012, compaction under the global lock, fits/equivalence per D-17, figures PNG+SVG + backing Parquet, published snapshot (D-24), missing-run warning (B-004) | impure |

---

## 9. Data flow

```
experiments.yaml ─validate─► Manifest ─hash─► experiment_hash / analysis_hash ─┐
HYPOTHESES.md    ─sha256──► hypotheses_hash ──────────────────────────────────┤ (into
OpenSLR tarballs ─md5─────► data/raw/<split>/                                  │  markers
              ┌────────────────┬──────────────────┐                            │  & rows)
        prepare│               │                  │                            │
              ▼                ▼                  ▼                            │
      data/pools/<pool>/  data/stress/…   data/noise_donor/ (only if babble)    │
      (nested, digests)   (read-only)                                           │
              │ digest-verified reads (D-21)                                    │
        perturb│                                                                │
              ▼                                                                 │
      data/cells/<cell_id>/r<replicate>/                                        │
              │                                                                 │
         train│  (no recipe override, ever)                                     │
              ▼                                                                 │
      runs/<cell_id>/r<replicate>/checkpoint-last                               │
              │        + test-clean, test-other, stress-snr5                    │
          eval│                                                                 │
              ▼                                                                 │
      results/clips/*.parquet (authoritative) + results/rows/*.parquet ◄────────┘
              │
       analyze│  + HYPOTHESES.md (read-only, hash-bound)
              ▼
      results/results.parquet (derived view)
      results/published/{clips,rows,MANIFEST.sha256,provenance.json,…}
      results/analysis/{dose_response_<axis>.{png,svg,parquet},
                        clean_hour_equivalence.{csv,parquet},
                        hypothesis_verdicts.{md,parquet}, summary.md}
```

Every arrow is guarded by a `_COMPLETE` marker on its target, so any prefix
re-runs at no cost and any interrupted unit is rebuilt (R-006). No stage reads
state produced by a later stage.

---

## 10. Observable behaviors

| ID | Trigger | Expected observable result | Failure behavior | Verification |
|---|---|---|---|---|
| B-001 | `audio-data-value prepare --manifest experiments.yaml` | Pools built under `data/pools/` with per-clip digests; stress set built; QC Parquet written; summary table printed (pool, hours, clips, speakers, quarantined) | non-zero exit naming the failed download/checksum and the file; no partial pool marked complete | `test_prepare_integration`; MC-03 |
| B-002 | `train --cell <id> --replicate <r>` whose instance dataset is missing | Refuses to start; names the missing `data/cells/<cell_id>/r<r>/` and the exact `perturb` command that creates it | exit 2, no `runs/` dir created | `test_train_guard`; MC-14 |
| B-003 | Interrupt `train` mid-run, re-run the same command | Resumes from `checkpoint-last` if valid, else cleanly restarts that run; completed runs skipped with one log line each | — | `test_resume_all_stages`; MC-07 |
| B-004 | `analyze` with fewer completed runs than the manifest defines | Outputs for completed runs; explicit list of missing `(cell_id, replicate, test_set)` keys; no interpolation; exit 0 with a warning | — | `test_analyze_missing_runs`; MC-08 |
| B-005 | Any subcommand with `--smoke` | Same code path on `fixtures/librispeech-mini/`; prints `SMOKE OK` with per-stage timings | non-zero exit naming the first failed stage | `test_smoke_chain` (≤ 900 s); MC-10 |
| B-006 | Corrupt/undecodable audio encountered **before** its pool or instance is complete | Clip quarantined to `data/quarantine/` with a reason row in `qc.parquet`; run continues; summary states the quarantine count | — | `test_quarantine` |
| B-007 | Any subcommand with a malformed `experiments.yaml` | Refuses before any work; names the YAML field path, the received value, and the expected type/range; no traceback | exit 2, nothing written | `test_manifest_validation`; MC-01 |
| B-008 | Re-running a unit whose marker records a different `experiment_hash`/`unit_params_hash` | Refuses that unit; names it, both hashes, the changed fields, and that `--force` rebuilds | exit 2, outputs untouched | `test_drift` |
| B-009 | Manifest asks for more hours than a split supplies at the requested speaker count | Refuses at `prepare` planning time; prints the achievable maximum (hours, speakers) | exit 2, no pool written | `test_pools_capacity` |
| B-010 | Second concurrent invocation on the same pool/instance/run, or on `results/.lock` | Refuses immediately; names holding PID, host, lock path | exit 2, first invocation unaffected | `test_locks` |
| B-011 | `perturb --manifest …` (all instances) | Builds every missing `(cell_id, replicate)` instance, skips complete ones with one log line each, prints a table (cell, replicate, kind, clips, hours, quarantined, MB) | per-instance failure aborts that instance only; exit 1 if any aborted, after attempting all others | `test_perturb_integration`; MC-04 |
| B-012 | `eval --cell <id> --replicate <r>` with no trained checkpoint (and `train: true`) | Refuses; names the missing run dir and the `train` command that creates it | exit 2, no row or clip file written | `test_eval_guard`; MC-14 |
| B-013 | `--device cuda` on a machine without CUDA | Refuses; names available devices | exit 2 | `test_device` |
| B-014 | Any stage, on completion | One-line provenance footer: git SHA (+`-dirty`), `experiment_hash`, hypotheses hash, device, wall clock; identical content in markers and rows (R-010) | — | `test_provenance`; MC-02 |
| B-015 | `analyze` when `HYPOTHESES.md` is absent or unparseable | Emits all other outputs; warns; omits `hypothesis_verdicts.*`; exit 0 | — | `test_analyze_no_hypotheses` |
| B-016 | `train` completing a run | Prunes all checkpoints but the last; prints retained path and bytes | pruning failure is a warning, not a run failure | `test_checkpoint_pruning` |
| B-017 **new** | `eval` completing a `(cell, replicate, test_set)` | Writes the per-clip Parquet and the aggregate row as one atomic pair; prints WER/CER, `n_clips`, `n_ref_words` | interruption leaves neither file (I-005) | `test_eval_atomicity`, `test_clip_results_schema` |
| B-018 **new** | `analyze` when the `HYPOTHESES.md` blob hash differs from the `hypotheses_hash` recorded in the consumed rows | Refuses; names both hashes and the first disagreeing row; suggests `--post-hoc` | exit 2, no analysis written; with `--post-hoc`, all outputs stamped `POST-HOC` | `test_hypotheses_binding`; MC-12 |
| B-019 **new** | A pool clip's content digest mismatches at read time in `perturb`/`train`/`eval` | Refuses; names the clip, both digests, the pool, and the `--force` rebuild command; no pool mutation, no quarantine | exit 1, unit's outputs removed, no marker | `test_pool_corruption_after_complete` |
| B-020 **new** | CUDA OOM during `train` | Fails that run naming the OOM, the resolved recipe, and its `recipe_hash`; states that fitting requires editing `experiments.yaml:recipe`, which invalidates prior runs via drift; **no batch-size fallback** | exit 1, partial checkpoint dir removed, no marker, no row | `test_oom_no_fallback`; MC-06 |
| B-021 **new** | Manifest declares `fit: powerlaw` for an axis with < 3 distinct hour levels | Refuses at load; names the axis, its hour levels, and the minimum | exit 2, nothing written | `test_manifest_fit_support`; MC-01 |
| B-022 **new** | `analyze` success | Writes `results/published/` (clips, rows, `MANIFEST.sha256`, `experiments.yaml`, `HYPOTHESES.md`, `provenance.json`) alongside `results/analysis/`, and prints both paths | partial snapshot removed on failure; no marker | `test_published_snapshot`; MC-13 |
| B-023 **new** | `analyze` when consumed rows carry more than one `eval_protocol_hash` or `recipe_hash` | Refuses; lists the distinct values and the keys carrying each | exit 2, no analysis output | `test_analyze_rejects_mixed_protocols` |

---

## 11. Domain invariants

Status: EXISTING (README), NEW, STRENGTHENED, MODIFIED, RELAXED. No invariant is
REMOVED. The single RELAXED scope (I-015 at clip level) is RC-04 and requires
explicit approval at this gate.

| ID | Status | Invariant | Scope | Enforcement point | Automated test | Violation impact |
|---|---|---|---|---|---|---|
| I-001 | EXISTING | test-clean, test-other, dev-clean are never perturbed, subsetted, or trained on; the stress set is a derived read-only copy of test-clean | whole pipeline | `prepare` builds test/dev/stress outside the pool tree; `domain.pools` rejects non-train splits as pool sources; `train` asserts its dataset root is under `data/cells/` | `test_no_test_leakage` (pool ∩ test clip ids = ∅ for every instance; source split ∈ train splits) | All results invalid |
| I-002 | STRENGTHENED | Every run trains with byte-identical recipe hyperparameters; only data and seed differ; **no runtime override of any recipe value exists** (D-02, B-020) | train | `train` hashes the *runtime-resolved* recipe into `recipe_hash` and refuses if it differs from any prior completed run of this `experiment_hash`; no code path mutates batch size, accumulation, precision, or LR | `test_recipe_identical`, `test_no_runtime_recipe_override`, `test_oom_no_fallback` | Cross-cell comparisons invalid |
| I-003 | EXISTING | For fixed (manifest, replicate) on one platform (D-10), `prepare` and `perturb` outputs are bit-reproducible | prepare, perturb | all randomness via `derive_seed`; sorted canonical JSONL; fixed encoder settings recorded in markers | `test_determinism` (two trees, compare SHA-256 of every output file) | Resumability and audit trail break |
| I-004 | STRENGTHENED | `HYPOTHESES.md` is committed before the first result row is accepted, `analyze` never edits it, and its blob hash is bound into the manifest (D-19) | eval, analyze | `analyze` opens it read-only; `eval` stamps `hypotheses_hash` into every row; the hypotheses commit must be an ancestor of HEAD | `test_hypotheses_readonly`, `test_hypotheses_binding` | Pre-registration claim is false |
| I-005 | EXISTING | A results row exists only for a completed evaluation; no partial rows | eval | clip file and row file written `.tmp`→`os.replace` as a pair, after the whole test set is scored | `test_eval_atomicity` (kill mid-eval ⇒ neither file; rerun completes) | Curves computed from garbage |
| I-006 | STRENGTHENED | Pools are immutable after `prepare`; `perturb` writes only new instance directories; **completed pools are never mutated, shrunk, or re-quarantined** (D-21) | perturb, train, eval | reference-only instances cannot write audio; readers open pool files read-only; `chmod a-w` as defence in depth only | `test_pool_immutable`, `test_pool_corruption_after_complete` | Silent cross-contamination of cells |
| I-007 | NEW | Perturbation output is independent of processing order, worker count, and resumption point | perturb | per-clip `derive_seed(experiment_hash, cell_id, replicate, clip_id)`; no shared RNG state | `test_order_independence` (workers 1 vs 4, shuffled order, partial-then-resume ⇒ identical digests) | I-003 unverifiable in practice |
| I-008 | NEW | A `_COMPLETE` marker is written last, atomically, and only after its unit's outputs are durable | all stages | `runtime.markers.finalize()` fsyncs outputs and directory before `os.replace` | `test_marker_protocol` (crash injection at each write point) | Interrupted work silently treated as done |
| I-009 | NEW | A unit whose marker hashes differ from the current manifest is never used and never silently rebuilt | all stages | drift check at unit start (B-008) | `test_drift` | Results mix incompatible configurations |
| I-010 | NEW | The stress set is built exactly once from test-clean and is never regenerated, mutated, or trained on | prepare, eval | built under `data/stress/`, `chmod a-w`, marker-guarded; `eval` opens read-only | `test_stress_set` | Stress-set WER not comparable across runs |
| I-011 | NEW (conditional) | When a babble level is enabled, noise-donor clips are disjoint from every pool, instance, and test/dev split | prepare, perturb | donor partition selected first from train-clean-100 and excluded from the pool candidate index; not built in v1 (D-01) | `test_donor_disjoint` (skipped when no babble level is declared), `test_babble_absent_in_v1` | Babble leaks training/eval audio; SNR results contaminated |
| I-012 | STRENGTHENED | Achieved SNR, **measured by decoding the written output file**, is within ±1 dB of target for every clip with defined active speech (D-23); clips without it are flagged `snr_undefined`, excluded, and counted | perturb | `domain.acoustic` solves gain from active-speech power; `pipeline.perturb` re-measures post-write into `qc.parquet` | `test_snr_accuracy` (property, synthetic), `test_snr_post_decode` (real fixtures: silence, low-level, clipped, each codec path) | The acoustic axis measures an unknown dose |
| I-013 | MODIFIED | `results/rows/` and `results/clips/` are write-once per `(cell_id, replicate, test_set)` and always written as a pair; re-eval refuses without `--force` | eval | existence check + `os.replace` into key-encoding names; no process writes another key's files | `test_results_append_only`, `test_results_pairing` | Duplicate or unpaired rows silently change every curve |
| I-014 | NEW | `train`, `eval`, `analyze` perform no network I/O | those stages | `runtime.offline` sets `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`; model presence checked as a precondition | `test_offline` (socket-blocking fixture around a smoke train/eval/analyze) | Long runs fail mid-flight; offline constraint violated |
| I-015 | RELAXED (clip) / STRENGTHENED (corpus) — RC-04 | (a) Realised label-noise rate **over the whole instance** is within ±0.5 pp of target under the D-22 exact edit budget; (b) `alignment.jsonl` reconstructs the corrupted transcript from the original exactly, **per clip** | perturb | `domain.labelnoise` allocates an integral budget by largest remainder and counts realised ops; alignment emitted in the same pass | `test_labelnoise_corpus_rate` (corpora dominated by 1- and 2-word clips), `test_alignment_replay` (property) | The label-noise axis measures an unknown dose; R-011 audit worthless |
| I-016 | NEW | Exit codes follow D-07 for every subcommand and documented failure path | cli | one exception→code mapping in `cli.main`; no bare `sys.exit` elsewhere | `test_exit_codes` (parametrised over B-001…B-023) | Automation cannot distinguish bad input from a crash |
| I-017 | NEW | The committed tree contains no credentials and no absolute local paths | repo | pre-commit hook + test scanning tracked files | `test_publishable` | Repo cannot be published |
| I-018 | MODIFIED | `results/analysis/` is a pure function of `results/published/` (clips + rows) + `HYPOTHESES.md` + `experiments.yaml` | analyze | analyze reads no other state; figures regenerated wholesale into a temp dir then swapped | `test_analyze_pure` (regenerate twice; compare backing Parquet exactly, images by data digest) | Published figures not reproducible from published data (R-005) |
| I-019 | NEW | Within one (split, speaker filter) family, each smaller quantity pool is an exact prefix-subset of the next larger one, from a single deterministic speaker-round-robin ordering (D-18) | prepare | `domain.pools` builds one ordering, then prefixes; `ordering_hash` recorded per pool | `test_pool_nesting`, `test_pool_prefix_stability` | Quantity effects confounded with composition effects |
| I-020 | NEW | `results/published/` contains every clip and row file consumed by the committed analysis, with matching checksums, and suffices to regenerate `results/analysis/` with no other local state | analyze | `analyze` copies its exact inputs and writes `MANIFEST.sha256` last | `test_published_snapshot`, `test_regenerate_from_published` (clean temp clone) | The public artifact is not reproducible (R-005) |
| I-021 | NEW | Every result row is produced under one frozen evaluation protocol identified by `eval_protocol_hash`; `analyze` refuses to combine rows with differing hashes; no decoding or normalisation parameter lives in code | eval, analyze | `domain.text` + decoding config hashed at load; asserted per row on read | `test_eval_protocol_hash`, `test_analyze_rejects_mixed_protocols`, `test_no_params_in_code`, normalisation golden cases | WERs from different normalisations silently mixed |
| I-022 | NEW | Every pool clip is read only after its recorded SHA-256 is verified; a mismatch fails the unit (B-019) and never mutates the pool | perturb, train, eval | digest check in the pool reader | `test_pool_corruption_after_complete` | Silent training on content that does not match its provenance |
| I-023 | NEW | Distinct `(cell_id, replicate)` instances never share a dataset, run, checkpoint, lock, or result path; each records its own `perturb_seed` and `train_seed` | perturb, train, eval | path templates include `r<replicate>`; replicate participates in `unit_params_hash`; enumeration asserts path uniqueness | `test_replicate_isolation` (build two label-noise replicates sequentially and concurrently ⇒ distinct stable paths, transcripts, markers, provenance) | Seeds overwrite each other; replicate variance is fictitious |
| I-024 | NEW | The per-clip dataset is authoritative; every aggregate row equals the recomputation of WER/CER from its clip file | eval, analyze | row computed from the clip table in the same pass; verified on read by `analyze` | `test_aggregate_matches_clips`, `test_bootstrap_from_real_eval` | Reported CIs do not describe the reported point estimates |
| I-025 | NEW | Analysis is bound to one hypotheses blob hash: rows carrying a different `hypotheses_hash` are refused unless `--post-hoc`, which stamps every artifact (D-19) | analyze | hash comparison before any figure is written | `test_hypotheses_binding` | Post-hoc hypotheses presented as pre-registered |
| I-026 | NEW | The runtime-resolved recipe is byte-identical to the manifest recipe for every completed run; `recipe_hash` is computed from the runtime value, never from the manifest text | train | assertion after Trainer construction, before step 1; recorded in marker and row | `test_no_runtime_recipe_override` | I-002 is claimed but not true |
| I-027 | NEW | `results/results.parquet` is derived-only, written solely by `analyze` under `results/.lock`, and is never an input to any stage | eval, analyze | `eval` has no code path writing it; `analyze` takes the global lock | `test_compaction_single_writer`, `test_concurrent_eval_union` | Lost updates silently drop completed evaluations |

---

## 12. Failure handling

| Condition | Detected at | Behaviour | Exit | Cleanup |
|---|---|---|---|---|
| Invalid manifest (type/range/unknown field) | load, before any work | field path + received value + expectation (B-007) | 2 | none needed |
| `fit: powerlaw` declared without ≥ 3 hour levels | load | B-021 | 2 | none needed |
| Download failure or published-MD5 mismatch | prepare | fail that split naming both digests and `checksum_source_url`; other splits proceed; dependent pools not marked complete | 1 | partial tarball and extraction deleted |
| Undecodable clip **before** unit completion | prepare, perturb | quarantine + QC reason row, continue, count in summary (B-006) | 0 | — |
| Pool clip digest mismatch **after** completion | perturb, train, eval | B-019 integrity failure; no mutation, no quarantine | 1 | unit's outputs removed, no marker |
| SNR undefined for a clip (D-23) | perturb | flagged `snr_undefined`, excluded from I-012, counted in the summary; clip is not mixed | 0 | — |
| Quarantine rate > `max_quarantine_frac` (default 0.01) for a unit | prepare, perturb | abort that unit as a data-integrity failure rather than silently shrinking it | 1 | unit's outputs removed, no marker |
| Missing instance dataset at `train` | train precondition | B-002 | 2 | no `runs/` dir created |
| Missing checkpoint at `eval` | eval precondition | B-012 | 2 | no row, no clip file |
| Interrupted training | next `train` | resume from `checkpoint-last` if valid, else clean restart (B-003) | 0 | invalid checkpoint and stale optimiser state discarded |
| Marker drift | any stage | B-008 refusal | 2 | outputs untouched |
| Concurrent invocation (unit or `results/.lock`) | any stage | B-010 refusal | 2 | — |
| **CUDA OOM** | train | B-020 — abort the run, no fallback (D-02) | 1 | partial checkpoint dir removed |
| Out of disk | any stage | fail loudly naming the path and bytes required; marker protocol guarantees rebuild | 1 | partial unit removed |
| Hypotheses hash mismatch | analyze | B-018 refusal, or `--post-hoc` with stamped outputs | 2 / 0 | partial analysis removed |
| Mixed `eval_protocol_hash`/`recipe_hash` across rows | analyze | B-023 | 2 | no analysis output |
| Aggregate row without its paired clip file (or vice versa) | analyze | drop that key with a named warning; affected effects computed replicate-only and marked `clip_bootstrap_unavailable` | 0 | — |
| Missing runs at `analyze` | analyze | explicit key list, warning, no interpolation (B-004) | 0 | — |
| Missing/unparseable `HYPOTHESES.md` | analyze | B-015 | 0 | — |
| Requested device unavailable | cli | B-013 | 2 | — |
| Fewer than 3 hour levels present at analysis time for a `powerlaw` series (runs missing) | analyze | emit the table, omit that fit as `insufficient_support`, warn, mark dependent hypotheses `inconclusive` | 0 | — |
| Degraded WER outside the fitted clean-curve range | analyze | emit `out_of_support` with the bound instead of an equivalence number (RSK-04) | 0 | — |

Global rule: any unhandled exception is logged with its unit id and mapped to
exit 1; no stage ever writes a `_COMPLETE` marker on an exception path.

---

## 13. Concurrency model

| Level | Model | Determinism / safety basis |
|---|---|---|
| Across processes | advisory `flock` per pool / instance / run, plus a global `results/.lock` for compaction; second holder refused (B-010) | mutual exclusion |
| `prepare`, `perturb` | `ProcessPoolExecutor(max_workers=--workers, default=min(8, cpu_count))` over clips | per-clip `derive_seed` (I-007); results written in sorted `clip_id` order |
| `train` | single device, single process (non-goal: no multi-GPU); `DataLoader(num_workers=2, worker_init_fn` seeded from `train_seed`, `generator` seeded); `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `cublas_workspace_config` set | seeded sampler and workers |
| `eval` | single process; batch order fixed by sorted `clip_id`; clip file + row file replaced as a pair | D-20 decoding is sampling-free |
| `analyze` | single process; sole writer of `results.parquet` under the global lock; key list resolved once from marker-complete write-once files; bootstrap vectorised under `derive_seed(experiment_hash, "bootstrap", hyp_id)` with a fixed resample count | seeded RNG over an immutable file list |
| Across runs / machines | users may run different runs concurrently; per-unit locks plus write-once key-encoded result paths make this safe; no shared file is ever appended to | I-013, I-023, I-027 |

No shared mutable state, no threads in domain code, no global RNG anywhere:
module-level `random`/`np.random` calls are banned by a lint rule; only
explicitly constructed `Generator`s are allowed.

---

## 14. Automated-test strategy

Runner `pytest -q`; target < 120 s on CPU excluding the smoke chain. All tests
read `fixtures/librispeech-mini/` (D-12); a session-wide socket-blocking fixture
forbids network access.

| Tier | Tests | Covers |
|---|---|---|
| Unit (pure `domain/`) | manifest validation matrix (bad type/range/unknown/missing ⇒ exact field path); fit-support rejection; cell-id and params-hash stability vs. a golden list; `experiment_hash`/`analysis_hash` separation; QC formulas on synthetic signals; corpus edit-budget allocation incl. largest-remainder ties; SNR gain solving; **normalisation golden cases (punctuation, casing, contractions, numerals, empty hypothesis, special and language tokens)**; power-law fit against an analytically known curve; clip bootstrap CI coverage on synthetic data; D-06 verdict truth table; equivalence inversion incl. out-of-support | R-005, R-007, R-008, R-012, D-06, D-17, D-19, D-20, D-22, I-012, I-015, I-021, I-025 |
| Property (`hypothesis`) | corpus label-noise rate within ±0.5 pp over rates ∈[0,0.5] × corpora incl. 1- and 2-word clips; alignment replay for any input; SNR within ±1 dB over targets ∈[0,30] dB × signal levels, with `snr_undefined` for zero-power inputs; **pool ordering is a total order whose prefixes are nested, speaker-balanced, clip-unique, and never exceed achievable hours**; `derive_seed` order-independence | I-007, I-012, I-015, I-019, D-04, D-18 |
| Integration (CPU, fixtures) | `prepare→perturb→train(1 step)→eval→analyze` chain; **two label-noise replicates built sequentially and concurrently ⇒ distinct stable paths, transcripts, markers, provenance**; resumability (SIGKILL at each stage ⇒ re-run completes with identical digests); drift refusal; lock contention; **two evaluators racing into compaction ⇒ final dataset is the exact union, once**, with concurrent `analyze` seeing a coherent snapshot; **corrupt a pool clip after `_COMPLETE` ⇒ deterministic integrity failure with no pool or cell mutation**; injected OOM ⇒ no fallback run and no row under the original `recipe_hash`; quarantine of an injected corrupt clip; missing-run `analyze` warning; hypotheses-hash refusal and `--post-hoc` stamping; offline enforcement; decoded real-fixture SNR for silence / low-level / clipped / each codec path | R-002, R-004, R-006, R-009, B-001…B-023, I-005, I-008, I-009, I-012, I-013, I-014, I-022, I-023, I-026, I-027 |
| Contract | exit-code matrix over every documented failure path; clip and row Parquet schemas (names, dtypes, non-null, key uniqueness, pairing); `aggregate == recompute(clips)`; **bootstrap CI reproduced from `results/published/` alone after deleting every other artifact**; `results/analysis/` and `results/published/` file inventories; **static requirement→shipped-artifact contract independent of feature flags**; no recipe or decoding parameter assigned outside `manifest` | I-002, I-016, I-020, I-021, I-024, R-004, R-005, R-010 |
| Repo hygiene | no credentials or absolute paths in tracked files; LICENSE + NOTICE present; shipped `experiments.yaml` validates; `HYPOTHESES.md` parses, every `hyp_id` maps to a manifest axis, and its blob hash equals `manifest.hypotheses.blob_sha256`; checksum provenance fields present for every split; published snapshot ≤ 25 MB | I-004, I-017, I-020, I-025, R-007, D-09 |
| Static | `ruff check`, `ruff format --check`, `mypy --strict` on `audio_data_value/` | README Verification |
| Smoke chain | `prepare --smoke && perturb --smoke && train --smoke && eval --smoke && analyze --smoke` ⇒ `SMOKE OK`, asserted under a 900 s timeout | R-009, B-005 |

Explicitly not automatable (→ §15): figure legibility, the label-noise reading
audit, real GPU behaviour and the VRAM ceiling, real download and published-MD5
comparison against OpenSLR, full-grid disk budget.

---

## 15. Manual-test strategy

| ID | Check | Method | Pass criterion |
|---|---|---|---|
| MC-01 | Manifest errors are actionable | corrupt four fields (wrong type, out-of-range rate, unknown key, `fit: powerlaw` with one hour level) | each names the YAML path and the expectation; no traceback |
| MC-02 | Provenance is real | `git rev-parse HEAD` vs. row/marker/footer values, incl. `-dirty` on a dirty tree | exact match |
| MC-03 | Real download and published checksum | run non-smoke `prepare` for `dev-clean`; compare the manifest `md5` against the value at `checksum_source_url`; then corrupt a byte and re-run | manifest MD5 equals OpenSLR's published value; first run succeeds; second fails naming file and both digests; no pool marked complete |
| MC-04 | Perturbation audibility | listen to 5 clips per acoustic level; view spectrograms for `ds8k` and `mp3_32k` | degradation audible/visible and consistent with the declared level and the recorded `snr_db_achieved` |
| MC-05 | Label-noise audit (R-011) | spot-audit 20 clips: `alignment.jsonl` vs. original and corrupted transcripts; check the instance's realised edit count against `round(rate × total_words)` | every op replays exactly; corpus rate within ±0.5 pp |
| MC-06 | Full-run GPU execution | run one 25 h run end-to-end on a 16 GB GPU; watch `nvidia-smi` peak | completes; peak VRAM < 16 GB; no OOM |
| MC-07 | Kill-and-resume under load | SIGKILL `train` mid-run on the GPU run; re-run the same command | resumes or cleanly restarts that run; other runs skipped with one line each (B-003) |
| MC-08 | Figure legibility and missing-run reporting | inspect every PNG and SVG in `results/analysis/`; run `analyze` with an incomplete dataset | axes labelled with units, CIs visible, legend readable at 800 px and in greyscale, no clipped text; missing keys listed explicitly |
| MC-09 | Disk budget | `du -sh data runs results` after the grid, or extrapolate from the 25 h runs | ≤ 120 GB projected |
| MC-10 | Publishability | fresh clone into a new path; run the smoke chain; grep for absolute paths and tokens | `SMOKE OK`; no secrets; no host-specific paths; LICENSE and NOTICE present |
| MC-11 | Analysis reproduces from published data alone | clone into an empty workspace containing **only committed artifacts**; delete `results/analysis/`; re-run `analyze` against `results/published/` | byte-identical backing Parquet; figures visually identical (I-018, I-020) |
| MC-12 | Pre-registration integrity | verify `manifest.hypotheses.blob_sha256` equals the committed blob hash and equals `hypotheses_hash` in every published row; `git log --follow HYPOTHESES.md` vs. the first commit touching `results/`; then amend `HYPOTHESES.md` and re-run `analyze` | hashes agree; hypotheses commit strictly precedes; the amended run refuses (B-018) and only `--post-hoc` proceeds, with every artifact stamped |
| MC-13 | Snapshot honesty | recompute SHA-256 of every file under `results/published/` and compare with `MANIFEST.sha256`; compare row counts against the analysis tables | all digests and counts match |
| MC-14 | Guard messages are runnable | trigger B-002 and B-012, then paste the suggested command verbatim | the suggested command succeeds and unblocks the original one |
| MC-15 | Achieved dose matches declared dose | for one `snr5` instance, decode 10 written files and measure SNR independently of pipeline code | every clip with defined active speech within ±1 dB; `snr_undefined` count matches QC |
| MC-16 | Replicate isolation is real on disk | after `perturb` of a label-noise cell with 3 replicates, diff `transcripts.jsonl` across `r0/r1/r2` | all three differ; each `_COMPLETE` records a distinct `perturb_seed` |

---

## 16. Requirement traceability

| Requirement / constraint | Behaviors | Invariants | Components | Automated tests | Manual |
|---|---|---|---|---|---|
| R-001 | B-001, B-009 | I-001, I-003, I-006, I-010, I-011, I-019, I-022 | `pipeline.prepare`, `domain.pools`, `adapters.download` | `test_pools_capacity`, `test_pool_nesting`, `test_pool_prefix_stability`, `test_determinism`, `test_pool_immutable`, `test_pool_corruption_after_complete`, `test_checksum_provenance_fields`, `test_donor_disjoint` | MC-03 |
| R-002 | B-006, B-011, B-019 | I-003, I-006, I-007, I-012, I-015, I-022, I-023 | `pipeline.perturb`, `domain.labelnoise`, `domain.acoustic` | `test_order_independence`, `test_replicate_isolation`, `test_snr_accuracy`, `test_snr_post_decode`, `test_labelnoise_corpus_rate`, `test_alignment_replay`, `test_perturb_integration`, `test_quarantine` | MC-04, MC-05, MC-15, MC-16 |
| R-003 | B-002, B-003, B-016, B-020 | I-002, I-014, I-023, I-026 | `pipeline.train`, `runtime.device`, `runtime.offline` | `test_recipe_identical`, `test_no_runtime_recipe_override`, `test_oom_no_fallback`, `test_train_guard`, `test_checkpoint_pruning`, `test_offline`, `test_resume_all_stages` | MC-06, MC-07, MC-14 |
| R-004 | B-012, B-017 | I-001, I-005, I-010, I-013, I-021, I-024 | `pipeline.eval`, `adapters.results`, `domain.text`, `jiwer` | `test_eval_guard`, `test_eval_atomicity`, `test_results_append_only`, `test_results_pairing`, `test_clip_results_schema`, `test_aggregate_matches_clips`, `test_eval_protocol_hash`, `test_wer_fixtures`, normalisation golden cases | MC-14 |
| R-005 (as narrowed by RC-01, RC-02) | B-004, B-015, B-021, B-022, B-023 | I-018, I-020, I-021, I-024, I-025, I-027 | `pipeline.analyze`, `domain.stats` | `test_powerlaw_fit`, `test_manifest_fit_support`, `test_bootstrap_from_real_eval`, `test_equivalence`, `test_analyze_pure`, `test_analyze_rejects_mixed_protocols`, `test_published_snapshot`, `test_regenerate_from_published`, `test_compaction_single_writer`, `test_concurrent_eval_union` | MC-08, MC-11, MC-13 |
| R-006 | B-003, B-008, B-011 | I-008, I-009, I-013 | `runtime.markers`, all pipelines | `test_marker_protocol`, `test_drift`, `test_resume_all_stages` | MC-07 |
| R-007 | B-007, B-021 | I-002, I-009, I-021, I-025, I-026 | `manifest` | `test_manifest_validation`, `test_manifest_fit_support`, `test_shipped_manifest_valid`, `test_no_params_in_code`, `test_babble_absent_in_v1` | MC-01 |
| R-008 | B-001, B-006, B-011 | I-012, I-022 | `domain.qc`, `pipeline.prepare`, `pipeline.perturb` | `test_qc_metrics`, `test_qc_schema`, `test_quarantine`, `test_snr_post_decode` | MC-04, MC-15 |
| R-009 | B-005 | I-014 | all pipelines, `--smoke` path | `test_smoke_chain` (≤ 900 s) | MC-10 |
| R-010 | B-014, B-017 | I-021, I-023 | `runtime.provenance` | `test_provenance`, `test_results_schema` | MC-02 |
| R-011 | B-011 | I-015(b) | `domain.labelnoise` | `test_alignment_replay` | MC-05 |
| R-012 | B-015, B-018 | I-004, I-025 | `domain.stats`, `pipeline.analyze` | `test_verdict_rule`, `test_hypotheses_readonly`, `test_hypotheses_binding` | MC-12 |
| R-013 | B-014 | — | `pipeline.train`, `runtime.provenance` | `test_ledger_schema` | MC-06 |
| Constraint: offline | — | I-014 | `runtime.offline` | `test_offline` | MC-10 |
| Constraint: publishable | — | I-017, I-020 | repo, `pipeline.analyze` | `test_publishable`, `test_published_snapshot` | MC-10, MC-11, MC-13 |
| Constraint: 16 GB VRAM | B-020 | I-002, I-026 | `pipeline.train` (D-02, D-03) | `test_oom_no_fallback` (behavioural only; VRAM not simulable in CI) | MC-06 |
| Constraint: ≤ 120 GB disk | B-016 | — | `pipeline.train` pruning, D-13 | `test_checkpoint_pruning` | MC-09 |
| Constraint: no test leakage | — | I-001 | `domain.pools`, `pipeline.prepare` | `test_no_test_leakage` | — |
| Definition of done | B-005, B-021 | all | repo, `manifest` | `test_required_artifact_contract`, `test_shipped_manifest_valid`, `test_smoke_chain` | MC-10 |

---

## 17. Implementation order

Each step ends with a green `pytest`; from step 5 onward, also a green smoke
chain. Steps 1–5 are one vertical slice. The ordering front-loads the findings
whose cost of late discovery is highest: keys, the results substrate, pools,
and pre-registration binding.

1. **Skeleton + manifest.** Package layout, `pyproject.toml` (ruff, mypy strict,
   pytest), `cli.main` with five subcommands wired to stubs, pydantic models,
   `experiment_hash`/`analysis_hash` (D-19), fit-support validation (B-021),
   cell and **run** enumeration with replicate keying (D-15), exit-code mapping
   (D-07). Shipped `experiments.yaml` and a drafted `HYPOTHESES.md` committed
   here with `blob_sha256` recorded — before any result can exist (I-004).
2. **Runtime primitives.** `derive_seed`, atomic `_COMPLETE` markers with drift
   detection, `flock` (per-unit and global), device selection, offline
   enforcement, provenance, structured logging. *These carry I-007, I-008,
   I-009, I-023 and precede every expensive stage.*
3. **Results substrate.** `adapters.results`: write-once key-encoded partitions,
   paired clip+row commit, schema enforcement, single-writer compaction under
   `results/.lock`. Tests: concurrency union, pairing, append-only, schema.
   *Built before anything produces rows, so no migration is ever needed.*
4. **`prepare` on fixtures.** Vendored corpus (D-12), single deterministic
   speaker-round-robin ordering and nested prefix pools (D-18), achievable-hours
   computation, QC metrics, per-clip digests and integrity-on-read (D-21),
   pre-completion quarantine, stress set, pool immutability. Download+checksum
   adapter written here with provenance fields (D-09), exercised by a local
   fixture HTTP server; real OpenSLR only at MC-03.
5. **Smallest end-to-end slice.** `perturb` for label noise only (corpus edit
   budget D-22, two replicates D-15) → `train` 1 step → `eval` with the frozen
   protocol (D-20) writing the clip+row pair → `analyze` producing one table and
   one published snapshot. `--smoke` prints `SMOKE OK`. *First point at which
   the whole architecture, including the results contract, is proven.*
6. **Hypotheses binding and analysis contract.** `hypotheses_hash` end to end,
   refusal and `--post-hoc` paths (B-018, B-023), fit-support behaviour in
   `domain.stats`, clip bootstrap from real eval output, pointwise equivalence
   with support bounds.
7. **Remaining perturbations.** Acoustic (pink/white generation, active-speech
   SNR solving under the full D-23 protocol, post-decode measurement, mp3,
   8 kHz) and diversity; per-instance QC; alignment log (R-011); copy-on-perturb
   (D-13).
8. **Real training path.** Whisper-small full fine-tune (D-02/D-03), gradient
   checkpointing, resume from `checkpoint-last`, pruning, recipe-conformity
   assertion and OOM abort (I-026, B-020), ledger (R-013), offline enforcement.
9. **Real eval path.** Three test sets plus the zero-shot baseline run (D-25),
   batched greedy decode, per-clip jiwer counts, full schema (R-010).
10. **Full analysis.** Power-law fits for qualifying series, clip bootstrap,
    dose-response tables and figures (PNG+SVG+Parquet), clean-hour equivalence
    (fitted and pointwise), verdict table (R-012), missing-run warning (B-004),
    published snapshot (D-24).
11. **Hardening and docs.** Per-subcommand README usage, requirement→artifact
    contract test, `AUTOMATED_TEST_REPORT.md` run, publishability scan,
    LICENSE/NOTICE, full smoke timing check.

---

## 18. Time-based priorities

**Tier 1 — cuttable without approval** (no requirement or retained invariant
depends on these):

1. R-013 cost/time ledger (Could).
2. The `results.parquet` convenience view (the authoritative dataset and all
   analysis are unaffected).
3. `babble` schema support and the conditional donor partition — already absent
   from the v1 manifest (D-01); drop the branch and I-011 machinery entirely.
4. The zero-shot baseline cell (D-25) — costs one eval, loses the 0 h anchor.
5. Replicates at the label-noise 25 h anchors: 3 → 2 — loses precision on the
   variance estimate, keeps every level, hour point, and fit.
6. MC-14-style "suggested command" polish in guard messages.

**Tier 2 — requires human approval**, because each is a requirements revision
needing a paired invariant and definition-of-done edit, listed in the order they
would be proposed:

7. Hour crossing on the label_noise axis: 3 hour levels → 2, which downgrades
   that axis from `powerlaw` to `pointwise` **in the manifest** — a declared,
   validated configuration change, not a silent omission (further narrows RC-02).
8. `mp3_32k` and `ds8k` levels — README Scope reduction (the three SNR levels
   carry the acoustic dose-response).
9. SVG output — R-005 reduction (PNG + backing Parquet retained).
10. R-012 verdict table — contradicts the current definition of done, which must
    be edited in the same change.
11. R-011 alignment log — must be paired with deleting I-015(b).
12. The diversity axis — README Scope reduction.

**Never cut:** R-001–R-010, every retained invariant, the smoke chain, the
exit-code contract, the vendored fixture corpus, the write-once results
contract, the hypotheses binding, and the committed published snapshot.
`test_required_artifact_contract` fails if any of these disappears; it is
written against requirement identifiers rather than feature flags, so it cannot
be satisfied by editing a feature list.

Executing the **full non-smoke grid** is a stretch goal above all of the above
(D-05) and is the first thing abandoned if hardware is unavailable.

Effort budget: steps 1–5 ≈ 45 % (they buy every load-bearing invariant), steps
6–10 ≈ 42 %, step 11 ≈ 13 %. Full-grid compute, if run: ≈ **45–70 GPU-hours**
(34 trained runs × 2 epochs ≈ 15–25 h; 105 evaluation passes over ≈ 16 h of test
audio each dominate at ≈ 30–45 h) and ≈ 55 GB of disk under D-13 (raw 7.3 GB,
acoustic instances ≈ 11 GB, checkpoints ≈ 34 GB pruned-to-last, stress ≈ 0.5 GB).

---

## 19. Explicit non-goals

The README non-goals (`REQUIREMENTS_INTERPRETATION` §9) stand unchanged: no
generative audio/TTS/synthesis; no multi-GPU or distributed training; no
hyperparameter search; no novel architectures and no SOTA claims; no serving
API, web UI, or dashboard; no license-gated datasets in the required path; no
write-up prose. In addition, this plan does **not** build:

- a fixed-step training arm alongside the fixed-epoch one (RSK-03);
- any model other than `openai/whisper-small`;
- any test-set subsampling (forbidden by I-001);
- cross-platform bit-reproducibility of training (D-10);
- hour crossing for the acoustic or diversity axes, and therefore no power-law
  fit for them (D-17, RC-02);
- automatic batch-size or recipe adaptation of any kind, including OOM recovery
  (D-02);
- `babble` noise or a noise-donor partition in the v1 manifest (D-01);
- a results database or server; the authoritative store is files (D-16);
- automated interpretation or prose generation from the results.

---

## 20. Risks and unresolved questions

| ID | Risk | Impact | Mitigation / disposition |
|---|---|---|---|
| RSK-01 | Fine-tuning whisper-small on 5 h of LibriSpeech may *worsen* WER versus zero-shot (catastrophic forgetting), making every curve a study of degradation | Undermines the headline framing | The manifest-declared `baseline/zeroshot` cell (D-25) anchors every curve at 0 h; dose-response and equivalence maths compare runs to each other and are unaffected. **Unresolved:** whether to add an encoder-frozen arm if forgetting dominates — deferred; mixing it into this grid would violate I-002 |
| RSK-02 | LibriSpeech is clean read speech; label-noise and acoustic effects may be small relative to replicate variance | Wide CIs ⇒ many `inconclusive` verdicts | 3 replicates on quantity and on the label-noise 25 h anchors; clip-level bootstrap (D-16) narrows intervals substantially versus replicate-only resampling; D-06 reports effect size so a null is informative |
| RSK-03 | Fixed epochs (D-02) confounds "more data" with "more optimiser steps" on the quantity axis | The exponent is a data+compute effect, not a pure data effect | `n_steps` recorded per row and stated as a caveat in `results/analysis/summary.md`; a fixed-step arm is an explicit non-goal. This remains the most attackable scientific choice in the plan and is accepted knowingly |
| RSK-04 | Clean-hour equivalence requires inverting the clean power law; degraded WERs outside its range need extrapolation | Equivalence numbers unbounded or meaningless | `domain.stats` reports equivalence only within the fitted support [5, 50] h and emits `out_of_support` with the bound otherwise |
| RSK-05 | The diversity axis sits at 4 h, below the clean curve's 5 h support | Its equivalence needs downward extrapolation | The primary diversity claim is the direct `spk10` vs. `spk_all` contrast at 4 h, which needs no curve; equivalence is secondary and marked `out_of_support` |
| RSK-06 | Training determinism is unattainable on some backends even with deterministic algorithms enabled | I-003 could be over-claimed | I-003 is scoped to `prepare`/`perturb` (D-10); training is seed-reproducible on identical hardware and no test asserts more |
| RSK-07 | mp3 encoding depends on an external encoder (LAME via `torchaudio`/`ffmpeg`) whose version changes output bytes | I-003 breaks across environments | Encoder name+version recorded in every marker and QC row; determinism tests compare within one environment; `mp3_32k` sits in Tier-2 cut item 8, i.e. removing it is a declared requirements revision |
| RSK-08 | Vendoring fixture audio (D-12) requires correct CC BY 4.0 attribution | Publishability (I-017) | `fixtures/LICENSE` + `NOTICE` naming LibriSpeech, its licence, and the source utterance ids; checked by `test_publishable` and MC-10 |
| RSK-09 | Disk: 34 checkpoints plus raw data and acoustic instances | Exceeds budget if pruning fails | D-13 copy-on-perturb, prune-to-last (B-016), manifest `keep_checkpoints: last\|none`; MC-09 measures it |
| RSK-10 | `prepare`'s real-download path (≈ 7.3 GB) is exercised only manually (MC-03) | A regression there is invisible to CI | Adapter kept thin behind an interface; a local fixture HTTP server covers resume, checksum mismatch, and partial-file cleanup; MC-03 covers the real path and the published-value comparison |
| RSK-11 | **Unresolved:** 25 h as the operating point for the acoustic axis may be seed-dominated or too costly | Grid cost vs. sensitivity | It is a manifest value, not code (R-007); revisitable after the first quantity runs give a variance estimate. label_noise no longer depends on this choice (D-14) |
| RSK-12 **resolved** | Authorship of `HYPOTHESES.md` was unresolved | Pre-registration credibility | Resolved by D-19: the implementer drafts at step 1, the **user reviews and approves the content**, and its blob hash is recorded in the manifest before any result row is accepted. Approving this plan approves that process, not the hypothesis text, which is a separate review |
| RSK-13 **new** | The grid grew to 35 runs (RC-05); full-grid compute ≈ 45–70 GPU-hours | The stretch goal may not be reachable | Tier-1 cut items 4–5 and Tier-2 item 7 (§18) reduce it by declared manifest changes; D-05 keeps full-grid execution out of the completion gate |
| RSK-14 **new** | The committed `results/published/` snapshot carries reference and hypothesis text for ≈ 275 k clips | Repo weight; attribution | Parquet+zstd keeps it under ≈ 20 MB; the text is CC BY 4.0 LibriSpeech content already covered by `NOTICE`; if it exceeds 25 MB, hypothesis text is dropped and only per-clip counts are published — counts alone satisfy I-020's bootstrap requirement |
| RSK-15 **new** | The frozen normaliser (D-20) sets absolute WER levels; a poor choice inflates or deflates every number | Cross-paper comparability | Golden cases pin behaviour; `eval_protocol_hash` on every row makes the choice auditable; the protocol is a manifest value, so revising it is a declared new experiment rather than a silent restatement of old numbers |
| RSK-16 **new** | The pre-registration binding (D-19) is mechanical, not epistemic: it cannot prove predictions preceded results | Overclaiming pre-registration | `summary.md` and the README state exactly what the mechanism guarantees (binding plus visible drift) and what it does not (authorship order); MC-12 exercises the refusal path; `--post-hoc` stamps every artifact when the binding is broken. A stronger claim would need an external timestamping authority, which is out of scope |

---

## 21. Changes from PROJECT_PLAN.md

Structural:

- **Replicate is now a first-class key** (D-15). Every dataset, run, lock, and
  result path carries `r<replicate>`; `perturb_seed` and `train_seed` are
  separate, derived, and recorded. `PROJECT_PLAN` used one
  `data/cells/<cell-id>/` path for all seeds.
- **The authoritative results representation changed** (D-16): per-clip Parquet
  plus aggregate rows, both write-once and committed as a pair;
  `results.parquet` demoted to an `analyze`-only derived view under a global
  lock. `PROJECT_PLAN` had every `eval` compacting a shared file.
- **`results/published/` added** (D-24) and committed, so the public repo
  contains the authoritative input to its own figures.
- **Manifest hash split** into `experiment_hash` (binds units) and
  `analysis_hash` (binds analysis), with a hypotheses blob hash inside the
  manifest (D-19).

Experiment design:

- The grid grew from 28 cells to **35 runs**; `label_noise` is crossed with
  hours {5, 10, 25} (D-14); power-law fits are restricted to series with ≥ 3
  hour levels and rejected at manifest load otherwise (D-17, B-021).
- **Quantity pools are now nested prefixes** of one speaker-round-robin ordering
  (D-18, I-019); `PROJECT_PLAN` sampled each pool independently.
- **Babble removed from the v1 manifest** and the donor partition made
  conditional (D-01, I-011 conditional). The zero-shot baseline is **retained
  but declared in the manifest** as a normal cell with `train: false` (D-25),
  not a special-case analysis row.
- Diversity stays at 4.0 h (D-04); the README's 50 h × 10-speaker level remains
  removed (RC-03).

Behaviour and enforcement:

- **The CUDA OOM auto-retry is deleted.** OOM fails the run (B-020, I-026) and
  gradient checkpointing is unconditional (D-02).
- **Label-noise dose redefined** from per-clip ±1 pp to a corpus-level exact
  edit budget at ±0.5 pp, with per-clip alignment replay retained (D-22, I-015,
  RC-04 — the only RELAXED scope in this plan).
- **SNR is measured post-write by decoding the output**, with defined handling
  for silence, near-silence, clipping, and each codec path (D-23, I-012).
- **Evaluation normalisation and decoding are frozen and hashed** (D-20, I-021);
  `PROJECT_PLAN` left both unspecified.
- **Pool corruption after completion is an integrity failure, not a
  quarantine** (D-21, I-022, B-019); quarantine is confined to pre-completion.
- **Checksum provenance corrected** to published MD5 plus an explicitly
  local-labelled SHA-256 (D-09).
- New behaviors B-017–B-023; new invariants I-019–I-027; I-002, I-004, I-006,
  I-012 strengthened; I-013, I-015, I-018 modified. New manual checks
  MC-13–MC-16; MC-03, MC-11, MC-12 rewritten.
- **Cut order rewritten** (§18) into an approval-free tier and an
  approval-required tier, so no cut removes a Must requirement, a required
  artifact, or an invariant, backed by `test_required_artifact_contract`.
- Implementation order gained step 3 (results substrate before any row exists)
  and step 6 (hypotheses binding and analysis contract), and front-loads keying,
  pools, and pre-registration.
