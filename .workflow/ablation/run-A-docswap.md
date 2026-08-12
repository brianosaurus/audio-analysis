# Adversarial Principal-Engineer Review

## Findings

### AR-001 — The quantity experiment does not isolate data quantity

- **Severity:** Critical
- **Affected behavior or invariant:** Scientific validity of quantity dose-response curves, power-law fits, and clean-hour equivalence.
- **Evidence:** PROJECT_PLAN D-02 fixes training at two epochs. RSK-03 acknowledges that larger datasets therefore receive more optimizer steps and calls the result a “data+compute effect.”
- **Concrete failure scenario:** The 50-hour cell beats the 5-hour cell solely because it receives ten times as many updates. The resulting curve is presented as the value of additional audio even though data quantity and compute changed together.
- **Recommended correction:** Define the estimand before implementation. Either use a fixed optimizer-step/token budget for the primary quantity comparison, or explicitly rename the result as the effect of increasing data under fixed epochs. A secondary fixed-epoch arm is acceptable, but it cannot support a pure clean-hour exchange rate.
- **Proposed verification:** Run a small pilot with fixed-step and fixed-epoch schedules at two hour levels. Confirm whether the inferred quantity effect materially changes. Reject “clean-hour value” claims if it does.

### AR-002 — The confidence intervals use the wrong independent unit

- **Severity:** Critical
- **Affected behavior or invariant:** R-005 confidence intervals and R-012 supported/refuted verdicts.
- **Evidence:** D-06 bases verdicts on bootstrap CIs. `domain.stats` proposes bootstrapping over `(seed, clip)`. Acoustic and diversity levels have only one training seed.
- **Concrete failure scenario:** Thousands of test clips produce a narrow CI around one lucky training run. A hypothesis is marked supported even though rerunning training with another seed reverses the result.
- **Recommended correction:** Separate test-set sampling uncertainty from training-run uncertainty. Training replicate must be the top-level independent unit. Do not issue confirmatory CIs or verdicts for axes with one training replicate. Use hierarchical resampling only when enough independent training runs exist.
- **Proposed verification:** Simulate runs with large between-seed variance and small clip variance. The analysis must remain wide or inconclusive; adding duplicate clips must not create artificial confidence.

### AR-003 — Required “power laws per quality level” cannot be fitted from the grid

- **Severity:** High
- **Affected behavior or invariant:** R-005 analysis deliverables.
- **Evidence:** README requires “power-law fits of WER vs. hours per quality level.” D-14 places every label-noise and acoustic level only at 25 hours and diversity only at 4 hours. Only clean quantity has multiple hour levels.
- **Concrete failure scenario:** Analysis emits a clean quantity curve and point contrasts for degraded conditions while appearing to satisfy a requirement for quality-specific dose-response fits.
- **Recommended correction:** Either cross each quality level with at least three hour levels or narrow the requirement explicitly to one clean quantity power law plus pointwise degradation contrasts. The latter is the realistic time-bounded scope.
- **Proposed verification:** Add a manifest-level validation that every requested fit has the preregistered minimum number of distinct hour levels. Analysis must name omitted estimands rather than silently substituting a different one.

### AR-004 — Grid identity and cardinality are internally inconsistent

- **Severity:** High
- **Affected behavior or invariant:** R-007 manifest authority, cell enumeration, expected results, missing-cell detection, and reproducibility.
- **Evidence:** PROJECT_PLAN calls the grid “28 cells” while multiplying levels by seeds; its domain model defines a cell separately from its seeds. README later states “35 runs × 3 test sets = 105 result rows.” The definition of done says “acoustic × 3 perturbations,” while the plan lists five acoustic levels. The original CLI uses `--seed`; later usage uses `--replicate`.
- **Concrete failure scenario:** `analyze` expects 105 rows while evaluation produces 84, permanently warning about nonexistent runs or incorrectly declaring a partial grid complete.
- **Recommended correction:** Use distinct terms and schemas: `cell` for data condition, `replicate` for a complete combination of corruption seed and training seed, and `result key` for replicate × test set. Publish one authoritative cardinality table generated from the manifest.
- **Proposed verification:** A golden manifest-enumeration test must assert exact cell IDs, replicate IDs, result keys, and total counts. README examples must be generated or checked against that enumeration.

### AR-005 — The checksum decision is technically invalid

- **Severity:** High
- **Affected behavior or invariant:** R-001 download integrity and D-09.
- **Evidence:** D-09 says expected SHA-256 values are “transcribed from OpenSLR’s published md5/tarball listing.” An MD5 value cannot be transcribed or converted into a SHA-256 value. README later describes published MD5 plus a locally computed SHA-256, which is a different trust model.
- **Concrete failure scenario:** An incorrect locally calculated SHA-256 is committed and then treated as independently published authority. Every download fails, or a compromised first download becomes permanently trusted.
- **Recommended correction:** Record the officially published digest using its actual algorithm. If the project adds SHA-256, label it as repository-pinned or trust-on-first-use, state how it was obtained, and require independent maintainer review.
- **Proposed verification:** Compare every shipped digest manually against the official release listing. Test the correct file, a modified file, a wrong manifest digest, and a resumed partial download.

### AR-006 — The authoritative analysis input contradicts R-004 and R-005

- **Severity:** High
- **Affected behavior or invariant:** Results ownership, evaluation append behavior, and reproducible analysis.
- **Evidence:** R-004 says `eval` appends to `results/results.parquet`; R-005 says `analyze` works from that file alone. PROJECT_PLAN makes row fragments authoritative and has both eval and analyze produce a compaction. README later makes per-clip files authoritative and says only analyze writes `results.parquet`. I-018 requires results plus hypotheses and manifest, not results alone.
- **Concrete failure scenario:** A user archives only `results.parquet`, as the requirements instruct, but cannot reproduce CIs or verdicts because per-clip data, the manifest, or hypotheses are also required.
- **Recommended correction:** Choose one contract. Prefer an immutable publication bundle containing aggregate rows, per-clip sufficient statistics, manifest, hypotheses, and protocol metadata. State that bundle—not one ambiguous Parquet file—as the analysis authority.
- **Proposed verification:** Copy only the documented publication artifact into an empty directory and regenerate every table and backing-data file without access to runs, cells, or the original repository.

### AR-007 — Seeds, replicates, and matched controls are underspecified

- **Severity:** High
- **Affected behavior or invariant:** Cross-cell comparisons and I-002.
- **Evidence:** The plan derives one seed from manifest, cell, seed, and clip, but does not distinguish pool-selection seed, corruption seed, model-initialization seed, data-loader seed, and bootstrap seed. Acoustic and diversity use one seed, while their clean controls may have three.
- **Concrete failure scenario:** The noisy and clean conditions use different underlying clips or different training initialization, so an apparent degradation is actually sampling or initialization variance.
- **Recommended correction:** Define independent seed dimensions and pairing rules. Data perturbations should be applied to the same immutable pool used by their clean control, with matched training seeds. Report unmatched comparisons as exploratory.
- **Proposed verification:** For every contrast, produce an audit table proving identical source clip IDs, identical split membership, declared corruption differences, and matched training seeds.

### AR-008 — Perturbation doses are not operationally defined

- **Severity:** High
- **Affected behavior or invariant:** R-002, I-012, and I-015.
- **Evidence:** Label noise lists substitution, deletion, and insertion but does not define their proportions, vocabulary source, tokenization, or denominator. D-01 lists pink, white, and babble noise, while the acoustic grid identifies only SNR, not which noise source is used.
- **Concrete failure scenario:** One SNR level uses pink noise and another uses babble, so both SNR and noise type change. A “10%” label-noise cell performs 10% insertions plus 10% substitutions because implementations interpret the denominator differently.
- **Recommended correction:** Specify a complete perturbation protocol in the manifest: operation distribution, normalization/tokenization, substitution vocabulary and leakage rules, exact counting convention, noise type per cell, active-speech definition, channel handling, clipping policy, and codec settings.
- **Proposed verification:** Use hand-calculated golden examples and aggregate dose checks. For acoustic cells, validate achieved active-speech SNR on real speech as well as synthetic signals.

### AR-009 — Hour-denominated pools lack a usable accuracy and quarantine contract

- **Severity:** High
- **Affected behavior or invariant:** R-001 pool construction, comparability, nesting, and B-006 quarantine behavior.
- **Evidence:** Pools have `hours_target` and `hours_actual`, but no acceptable error or boundary rule is defined. README later introduces nested-prefix pools, which the plan does not make an invariant. Quarantine may shrink a pool, abort it above 1%, or occur later during perturbation.
- **Concrete failure scenario:** A nominal 5-hour pool contains 4.7 hours while the 10-hour pool is independently sampled and shares few clips. A corrupt clip is removed only from one perturbed condition, changing both quality and quantity.
- **Recommended correction:** Define target tolerance, final-clip inclusion, deterministic backfill, and a nested-pool invariant for the quantity axis. Decode and validate source clips before pool finalization so all descendants share the same eligible universe.
- **Proposed verification:** Assert achieved durations are within tolerance, smaller quantity pools are exact subsets of larger ones, and every quality contrast has identical eligible source clips and duration before perturbation.

### AR-010 — The evaluation protocol is not sufficiently frozen

- **Severity:** High
- **Affected behavior or invariant:** R-004 WER/CER comparability and I-002’s “only data and seed differ.”
- **Evidence:** PROJECT_PLAN mentions greedy decoding but does not fully define language/task tokens, text normalization, punctuation/case handling, generation limits, timestamp behavior, long-form chunking, padding, batching, or versioned normalizer semantics. README later says these live in the manifest, but the plan does not specify their schema.
- **Concrete failure scenario:** A library upgrade changes Whisper’s default normalizer or forced decoder IDs. New rows appear comparable by recipe hash but use a different evaluation protocol.
- **Recommended correction:** Define and hash a separate evaluation-protocol object with every decoding and normalization choice. Store normalized references and hypotheses or sufficient edit counts per clip.
- **Proposed verification:** Golden tests must cover punctuation, casing, apostrophes, numbers, empty hypotheses, Unicode, long clips, and batch-size invariance. Re-evaluation under a changed protocol must create a distinct result key.

### AR-011 — Pre-registration integrity is locally gameable and weakly testable

- **Severity:** High
- **Affected behavior or invariant:** I-004 and credibility of R-012 verdicts.
- **Evidence:** The plan proposes checking Git ancestry and output timestamps. README later binds a hypotheses hash into result rows but also documents a script that resynchronizes the hash.
- **Concrete failure scenario:** Hypotheses are changed after observing preliminary results, result artifacts are deleted, hashes are resynchronized, and the history is rewritten. All proposed automated checks pass.
- **Recommended correction:** Treat local checks as consistency checks, not proof of preregistration. Require the hypothesis commit/hash to be published to an external immutable location before non-smoke evaluation, or explicitly call the work internally preregistered rather than independently verifiable.
- **Proposed verification:** A release check must compare the hypothesis hash to the externally timestamped value. Post-hoc changes must preserve the original and visibly mark all affected outputs.

### AR-012 — The concurrency model does not enforce write-once semantics

- **Severity:** High
- **Affected behavior or invariant:** I-005, I-013, B-010, and multi-shell/multi-machine safety.
- **Evidence:** The plan uses advisory `flock`, an existence check, and `os.replace`. It also claims separate machines or shells are safe. `os.replace` overwrites an existing destination, and `flock` semantics are not portable across all shared filesystems.
- **Concrete failure scenario:** Two evaluators both observe a missing row and atomically replace the same final path; the later result silently wins. On network storage, locks may not coordinate across hosts.
- **Recommended correction:** Either constrain supported execution to one host and a lock-capable local filesystem or implement atomic create-if-absent semantics with explicit shared-filesystem requirements. Analysis must snapshot a stable input generation under a global lock.
- **Proposed verification:** Run concurrent writers synchronized at the final existence check. Exactly one must succeed, the other must refuse, and the winning bytes must never change.

### AR-013 — Resume, cleanup, and `--force` semantics can destroy valid work

- **Severity:** High
- **Affected behavior or invariant:** R-006, I-008, I-009, and operational safety.
- **Evidence:** Missing markers cause rebuilds; several failure paths remove partial outputs; README gives `--force` authority to “destroy and rebuild units” without defining exact targets. Marker digests are recorded, but routine validation of marker-referenced output contents is not clearly required.
- **Concrete failure scenario:** A marker survives while an output file is truncated, so the unit is skipped as complete. Alternatively, a malformed cell ID or path-resolution bug causes `--force` to remove a neighboring run.
- **Recommended correction:** Build units in validated sibling temporary directories and rename only on success. On every read, verify schema, expected inventory, and digest. Resolve and validate exact unit roots before destructive cleanup; never follow symlinks outside the data root.
- **Proposed verification:** Inject crashes and corruption after every output and marker step. Add path-traversal, symlink, malformed-ID, and wrong-root tests for `--force`.

### AR-014 — Model acquisition and identity are missing from the offline contract

- **Severity:** High
- **Affected behavior or invariant:** Offline train/eval, reproducibility, and public-artifact provenance.
- **Evidence:** The model is named only as `openai/whisper-small`; no immutable revision or file digest is specified. Runtime downloads are said to come only from OpenSLR, yet the Hugging Face model must be acquired somehow. Train and eval are required to remain offline.
- **Concrete failure scenario:** Two researchers resolve the same model name to different revisions or tokenizer files. A clean non-smoke run fails at training because the model was never cached.
- **Recommended correction:** Add an explicit model-fetch/cache preparation step, pin an immutable revision, record file digests and license metadata, and fail before expensive dataset work if required model assets are unavailable.
- **Proposed verification:** Populate a fresh cache through the documented path, disable all network access, and run a real model load, one training step, and one evaluation batch. Alter one cached file and require a digest failure.

### AR-015 — The VRAM, checkpoint, disk, and runtime budgets are unsupported

- **Severity:** High
- **Affected behavior or invariant:** 16 GB VRAM constraint, 120 GB disk constraint, and executability of the full grid.
- **Evidence:** D-03 estimates full fine-tuning from approximate state sizes without a measured run. RSK-09 assumes roughly 1 GB per checkpoint despite resume-capable Adam state and full-model weights. The failure table permits an OOM retry that changes microbatching, while README later forbids any runtime recipe override.
- **Concrete failure scenario:** Resume-capable checkpoints consume several gigabytes each and the grid exceeds 120 GB. Batch eight at 30 seconds OOMs; the retry produces numerically different training behavior or violates the documented recipe.
- **Recommended correction:** Move a real 16 GB GPU feasibility spike to the beginning. Measure peak allocated and reserved memory, checkpoint size including optimizer/scheduler/scaler state, throughput, and projected grid storage. Choose one immutable OOM policy.
- **Proposed verification:** Complete and resume a representative 25-hour run on the target GPU. Measure actual peak VRAM and disk, then project using manifest-enumerated run counts with at least 20% operational headroom.

### AR-016 — Input and publication security boundaries are incomplete

- **Severity:** High
- **Affected behavior or invariant:** Download/extraction safety, publishability, and I-017.
- **Evidence:** The plan discusses digest verification and secret/path scanning but not archive traversal, symlinks, decompression bombs, unsafe filenames, permissions, or limits. Later README proposes publishing per-clip reference and hypothesis text without an explicit redistribution review.
- **Concrete failure scenario:** A crafted tar entry writes outside `data/raw`, or an unexpectedly large archive exhausts disk before the marker protocol can help. Published clip text or fixture/model assets violate their applicable attribution terms.
- **Recommended correction:** Harden extraction with canonical-path containment, entry-type allowlists, size/file-count limits, and safe permissions. Add explicit license and redistribution review for LibriSpeech fixtures, model assets, and published evaluation content.
- **Proposed verification:** Test `../` paths, absolute paths, symlinks, hard links, duplicate names, oversized entries, and excessive file counts. Add a manually reviewed publication manifest with source, license, attribution, and redistribution status.

### AR-017 — Several QC metrics are proxies presented as measurements

- **Severity:** Medium
- **Affected behavior or invariant:** R-008 and the interpretation of data quality.
- **Evidence:** `domain.qc` defines “SNR estimate” using percentile energy without a known noise reference, and silence using a fixed −40 dBFS threshold. `chars_per_second`, “length-ratio,” and later “speaking-rate flag” are used inconsistently.
- **Concrete failure scenario:** A quietly recorded but clean clip is flagged as mostly silent or low-SNR, while a stationary noisy clip is assigned a misleadingly high SNR. QC appears precise but does not measure the intended property.
- **Recommended correction:** Define each metric as an operational proxy, including units, calibration range, failure cases, and whether it is descriptive or exclusionary. Rename metrics that do not estimate physical SNR.
- **Proposed verification:** Calibrate against a labeled fixture set containing clean speech, known-SNR mixtures, gain changes, long pauses, clipping, and non-speech. Verify gain sensitivity and false-positive rates.

### AR-018 — Clean-hour equivalence is mathematically and semantically underspecified

- **Severity:** High
- **Affected behavior or invariant:** The headline deliverable and R-005.
- **Evidence:** The plan proposes inverting a clean power law, rejects out-of-support values, and acknowledges that diversity lies below support. It does not define uncertainty propagation, handling of non-monotonic or poor fits, which test set is authoritative, or what “equivalent” means under the fixed-epoch compute confound.
- **Concrete failure scenario:** A fitted curve has a positive or near-zero exponent because of catastrophic forgetting. Its inversion produces enormous or unstable hour values that are reported as an exchange rate.
- **Recommended correction:** Preregister fit diagnostics, monotonicity requirements, minimum slope magnitude, test-set selection, uncertainty propagation, and refusal conditions. Call results “model-based equivalent clean hours under this training protocol,” not a general data exchange rate.
- **Proposed verification:** Test flat, positive-slope, non-monotonic, out-of-support, and weak-fit cases. The system must refuse a numeric equivalence where inversion is unstable or scientifically unsupported.

### AR-019 — The planned test suite can pass while the real pipeline is unusable

- **Severity:** High
- **Affected behavior or invariant:** R-009, full-grid executability, download reliability, GPU feasibility, and scientific correctness.
- **Evidence:** Smoke uses a separate manifest and tiny fixture model. Real download and GPU behavior are manual. Determinism tests compare output bytes to themselves across repeated executions. Statistical tests use synthetic data generated under the same assumptions as the analysis.
- **Concrete failure scenario:** The tiny model tolerates shapes or defaults that Whisper does not; fake HTTP does not reproduce OpenSLR behavior; a consistently wrong perturbation passes digest determinism; incorrect bootstrap assumptions pass self-authored synthetic tests.
- **Recommended correction:** Add independent acceptance oracles: real Whisper one-step tests, checked-in golden perturbation examples, real archive-format fixtures, externally calculated WER examples, and adversarial statistical simulations. Validate semantic parity between smoke and production manifests.
- **Proposed verification:** Require one real model offline integration job, one official-download canary, and one target-GPU feasibility run before declaring the grid executable.

### AR-020 — Provenance does not identify the actual executing source tree

- **Severity:** Medium
- **Affected behavior or invariant:** R-010 and reproducibility.
- **Evidence:** Provenance records Git SHA plus a dirty flag. Different uncommitted changes share the same `SHA-dirty` identity. Package versions do not capture model files, encoder builds, system libraries, CUDA drivers, or evaluation protocol unless separately pinned.
- **Concrete failure scenario:** Two dirty working trees produce different results carrying identical provenance strings.
- **Recommended correction:** Record a digest of tracked content plus relevant untracked runtime files, or require clean trees for publishable runs. Include model/data digests, native-library versions, driver/runtime versions, command line, and resolved protocol hashes.
- **Proposed verification:** Make two distinct dirty changes and confirm their provenance differs. Reconstruct the execution identity from a result row or publication bundle alone.

### AR-021 — Scope controls conflict with the definition of done

- **Severity:** Medium
- **Affected behavior or invariant:** Delivery planning and time-pressure cuts.
- **Evidence:** PROJECT_PLAN §15 says R-012 and R-011 may be cut, while the README definition of done explicitly requires the hypothesis verdict table and the plan says all I-001–I-018 are never cut. The architecture also adds custom compaction, publication copies, exact image reproducibility, extensive crash injection, and a four-layer package for a single-engineer research artifact.
- **Concrete failure scenario:** Time is spent perfecting marker durability, SVG parity, or a cost ledger while the core estimand, real model feasibility, and valid uncertainty remain unresolved. Cutting R-012 then leaves the project formally incomplete.
- **Recommended correction:** Resolve the definition-of-done conflict before work starts. Under time pressure, cut in this order: cost ledger; SVG; babble; MP3 and 8 kHz; exact bitmap reproducibility; generic multi-machine support; automated verdict prose. Preserve paired controls, per-clip evaluation data, label alignment if label noise remains, and scientifically valid uncertainty.
- **Proposed verification:** Maintain a scope matrix mapping each retained deliverable to an explicit acceptance criterion and each cut item to a formally waived requirement.

### AR-022 — The plan is unusually vulnerable to plausible AI-generated defects

- **Severity:** Medium
- **Affected behavior or invariant:** Correctness across hashing, randomness, state transitions, audio processing, and tests.
- **Evidence:** The plan contains many superficially similar identifiers and contracts: cell versus seed/replicate, several hashes, multiple authoritative result forms, marker state, retry behavior, and separate smoke/production manifests. Many tests are named after the intended implementation rather than an independent oracle.
- **Concrete failure scenario:** Generated code hashes the unresolved manifest in one stage and the canonical manifest in another, swaps reference/hypothesis arguments to `jiwer`, uses module-global randomness in one worker path, or treats `os.replace` as write-once. Generated tests repeat the same mistake and pass.
- **Recommended correction:** Specify compact executable contracts before generating stage code. Require independent golden data, mutation tests for critical guards, explicit state-machine tests, and human review of statistical, path-safety, and audio math.
- **Proposed verification:** Use fault injection or mutation testing to deliberately remove digest checks, reverse WER arguments, reuse RNG streams, permit overwrites, and bypass leakage guards. The suite must fail for each mutation.

## Blocking findings

The following block implementation because they can invalidate the central research result or the fundamental data contract:

- AR-001 — Quantity is confounded with compute.
- AR-002 — Confidence intervals treat clips as experimental replicates.
- AR-003 — Requested quality-specific power laws are unsupported by the grid.
- AR-004 — Grid cardinality and seed/replicate terminology conflict.
- AR-005 — Checksum authority is incorrectly specified.
- AR-006 — The authoritative results and analysis-input contracts conflict.
- AR-007 — Matched-control and seed semantics are absent.
- AR-008 — Perturbation doses are not fully defined.
- AR-018 — Clean-hour equivalence lacks valid refusal and uncertainty rules.

AR-012, AR-014, and AR-015 also block any claim that the full grid is safely executable or reproducible.

## Non-blocking improvements

- Calibrate and rename QC proxies rather than presenting them as physical measurements.
- Strengthen source-tree and native-dependency provenance.
- Harden archive extraction and publication licensing.
- Simplify marker, compaction, publication, and image-reproducibility machinery.
- Add mutation testing and independent golden oracles to counter correlated code-and-test errors.

## Suggested plan changes

Recommended implementation order:

1. Freeze the scientific estimands: fixed-step versus fixed-epoch quantity effect, valid uncertainty unit, clean-hour-equivalence definition, and refusal conditions.
2. Freeze one authoritative manifest model, cell/replicate/result terminology, exact grid cardinality, matched-control rules, and all seed dimensions.
3. Specify perturbation and evaluation protocols completely, including normalization, decoding, dose denominators, and noise-source mapping.
4. Run feasibility spikes using the real model: offline acquisition, one-step train/eval, 16 GB VRAM, checkpoint/resume size, throughput, and disk projection.
5. Define the immutable publication bundle and atomic state machine, including corruption detection, locking boundaries, and safe force/rebuild behavior.
6. Build the smallest real vertical slice: one clean cell and one paired degraded cell through preparation, training, per-clip evaluation, and a simple contrast.
7. Establish independent golden oracles for WER, label corruption, SNR, pool nesting, write-once results, leakage prevention, and archive safety.
8. Add the quantity curve and validate both the fit and inference with multiple training replicates.
9. Add only the perturbation axes justified by remaining time and replicate budget.
10. Add figures, verdict rendering, extra codecs, SVG, cost ledger, and publication conveniences last.

Before implementation, revise the plan to resolve the conflicts between R-004/R-005 and the later result-fragment design, between `--seed` and `--replicate`, between 28 and 35 runs, and between the allowed cut list and the definition of done.

## Overall assessment

The plan is operationally ambitious but not yet scientifically or contractually ready for implementation. Its strongest material concerns deterministic filesystem workflows; its weakest material concerns the estimand, independent replication, statistical inference, and the meaning of clean-hour equivalence. Those weaknesses are central to the project’s stated purpose and cannot be repaired by compilation, deterministic output, a passing smoke chain, or additional architectural machinery.

Proceed only after the blocking scientific and state-contract findings are resolved. Otherwise, the project could produce polished, reproducible, statistically confident figures that answer a different question—or no defensible question at all.