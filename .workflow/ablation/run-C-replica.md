# Adversarial Principal Engineer Review

## Findings

### ADV-001 — Critical — The planned grid cannot produce the required clean-hour exchange rates

- **Affected behavior or invariant:** R-005; the central claim that the framework quantifies how many degraded hours equal one clean hour.
- **Evidence:** README requires “power-law fits of WER vs. hours per quality level” and a clean-hour-equivalence table. PROJECT_PLAN D-14 fixes label-noise and acoustic conditions at 25 h, while only clean quantity has 5/10/25/50 h.
- **Concrete failure scenario:** A 25 h, 20%-label-noise run produces 14% WER. Inverting the clean-data curve may label it “equivalent to 9 clean hours,” but nothing establishes how 10, 25, or 50 hours of 20%-noisy data scale. The result is a clean-equivalent score for one point, not an exchange rate between noisy and clean hours.
- **Recommended correction:** Either add at least three hour levels for every quality condition intended to have a power-law fit, or narrow the stated research question and R-005 to pointwise clean-equivalent performance at a fixed 25 h.
- **Proposed verification:** Before implementation, generate the planned analysis table from a schema-only synthetic grid. Reject the manifest if any requested per-quality fit has fewer than three distinct hour levels.

### ADV-002 — Critical — The analysis inputs are internally contradictory and insufficient for clip-level confidence intervals

- **Affected behavior or invariant:** R-004, R-005, I-005, I-018; authoritative result ownership and bootstrap correctness.
- **Evidence:** README R-004 says evaluation appends aggregate rows to `results/results.parquet`; R-005 says analysis operates from that file alone. PROJECT_PLAN proposes append-only `results/rows/`, an aggregate compaction, and “bootstrap over (seed, clip),” but its `ResultRow` contains only aggregate WER/CER. The later README interface instead declares per-clip files authoritative and says `results.parquet` is never authoritative.
- **Concrete failure scenario:** Aggregate WER rows contain no per-clip error counts, so clip resampling cannot be reconstructed. An implementation may bootstrap aggregate rows, silently treating three seeds as the full sample, while still producing plausible confidence intervals and passing schema tests.
- **Recommended correction:** Establish one data contract. Prefer immutable per-clip evaluation records containing reference length and S/D/I/H counts, plus a derived aggregate view. Amend the “from `results.parquet` alone” requirement if the authoritative artifact becomes a published result bundle.
- **Proposed verification:** Delete all runs and analysis outputs, retain only the explicitly documented authoritative publication inputs, and reproduce every estimate and CI exactly. Include a test that recomputes corpus WER directly from per-clip counts.

### ADV-003 — Critical — Fixed epochs confound data quantity with training compute

- **Affected behavior or invariant:** The causal interpretation of the quantity curve and all clean-hour equivalences.
- **Evidence:** D-02 uses two epochs for every cell. RSK-03 acknowledges that larger pools therefore receive more optimizer steps and calls the resulting exponent a “data+compute effect.”
- **Concrete failure scenario:** The 50 h condition outperforms 5 h because it receives ten times as many updates, not because those additional hours are intrinsically valuable. The resulting “value of an hour” cannot distinguish data value from compute allocation.
- **Recommended correction:** Pre-register the estimand. Either use a fixed-step primary comparison, add fixed-step and fixed-epoch arms, or explicitly rename the result as the value of data under a fixed-epoch training policy. Merely recording `n_steps` does not remove the confound.
- **Proposed verification:** Run a small pilot with crossed hour count and step budget. Confirm whether the inferred ordering and equivalence materially change when steps are controlled.

### ADV-004 — Critical — The proposed confidence intervals do not represent experiment-level uncertainty

- **Affected behavior or invariant:** Statistical defensibility, hypothesis verdicts, and CI interpretation.
- **Evidence:** Acoustic and diversity cells have one seed. D-06 issues supported/refuted verdicts when bootstrap CIs exclude zero. The plan proposes bootstrapping both clips and seeds without defining the hierarchical resampling procedure.
- **Concrete failure scenario:** Thousands of test clips yield a very narrow clip-bootstrap CI around one fortuitous training run. An acoustic hypothesis is declared “supported” even though another training seed could reverse the effect.
- **Recommended correction:** Separate test-sample uncertainty from training-run uncertainty. Do not issue population-level verdicts for axes with one independent training replicate. Increase independent run counts or label those results descriptive/exploratory.
- **Proposed verification:** Use a hierarchical simulation with known between-run variance. Demonstrate nominal CI coverage and confirm that one-run conditions cannot receive confirmatory verdicts.

### ADV-005 — High — “Seed” and “replicate” do not have a stable experimental meaning

- **Affected behavior or invariant:** Comparability, paired analysis, provenance, and variance estimation.
- **Evidence:** The brief uses seeds; PROJECT_PLAN keys runs by `(cell_id, seed)` and derives perturbation randomness from that seed. The README interface later switches to `--replicate`, with each replicate apparently controlling both dataset corruption and training.
- **Concrete failure scenario:** A label-noise replicate changes both corrupted words and optimizer randomness, while its clean control changes only optimizer randomness. The analysis treats results as paired seeds although the randomization units differ.
- **Recommended correction:** Define distinct `data_seed`, `training_seed`, `subset_seed`, `noise_seed`, and `bootstrap_seed`. Specify which are held common across cells and which constitute independent replicates.
- **Proposed verification:** Emit a randomization matrix for the entire manifest and assert intended pairing: the same base clips and training seeds across compared levels, with only the treatment-specific random source changing.

### ADV-006 — High — Label-noise behavior is not scientifically specified

- **Affected behavior or invariant:** R-002, R-011, I-015; the meaning of 5%, 10%, and 20% label noise.
- **Evidence:** The requirements name substitution, deletion, and insertion but do not define their mixture, tokenization, substitution vocabulary, casing, punctuation, insertion positions, or rate denominator. I-015 only checks an aggregate operation count.
- **Concrete failure scenario:** Substitutions sample uniformly from rare vocabulary, producing nonsensical transcripts far more damaging than realistic annotation errors. Another valid-looking implementation samples nearby common words. Both achieve exactly 10% operations but measure different interventions.
- **Recommended correction:** Pre-register token normalization, operation probabilities, sampling vocabulary and frequency distribution, treatment of empty/one-word transcripts, insertion accounting, and whether the rate is exact globally or stochastic per clip.
- **Proposed verification:** Golden transcript fixtures must specify exact corrupted output and alignment under fixed seeds. Add distributional tests for operation mix and replacement-token frequencies, not only total rate.

### ADV-007 — High — Acoustic treatment identity is ambiguous

- **Affected behavior or invariant:** R-002, I-012, stress-set comparability, and dose-response interpretation.
- **Evidence:** D-01 defines pink, white, and eight-speaker babble noise, but the grid has only `snr20`, `snr10`, and `snr5`; it never states which noise is used, whether noise types are mixed, or whether they are separate treatments. Stress-set noise is likewise described only as 5 dB.
- **Concrete failure scenario:** Different workers or future edits select different noise types for the same `snr10` level. Target SNR remains correct, so I-012 passes, while the acoustic content—and WER—changes materially.
- **Recommended correction:** Make noise type, donor-selection rule, active-speech estimator, clipping policy, channel policy, and gain normalization explicit manifest dimensions. Give the stress set an independently frozen treatment identity.
- **Proposed verification:** Require per-clip treatment provenance and waveform digests. Test known edge cases including silence, clipping, short donors, resampling, and repeated donor segments.

### ADV-008 — High — The SNR verification can be self-consistent and still wrong

- **Affected behavior or invariant:** I-012 and QC validity.
- **Evidence:** The same planned active-speech power calculation appears to set the mixing gain and record achieved SNR. Tests use synthetic fixtures and the same target tolerance.
- **Concrete failure scenario:** Both generation and QC use an incorrect power mask or dB convention. They agree within ±1 dB and every test passes, while an independent standard estimator reports a substantially different SNR.
- **Recommended correction:** Separate the treatment generator from the verification estimator. Define whether the target is global, active-speech, segmental, or perceptual SNR and document silent-clip behavior.
- **Proposed verification:** Compare against independently calculated fixtures and at least one external reference implementation; include manually computed numeric cases.

### ADV-009 — High — Pool construction does not preserve a clean quantity experiment

- **Affected behavior or invariant:** Quantity-axis comparability and source-pool immutability.
- **Evidence:** PROJECT_PLAN describes “speaker-balanced, hour-targeted clip selection” but does not require the 5/10/25/50 h pools to be nested. The later README interface requires nested prefixes, creating a specification mismatch. Reserving noise donors first also changes the candidate population.
- **Concrete failure scenario:** The 5 h and 10 h pools contain different speakers and chapters. Their WER difference reflects corpus composition rather than five additional hours.
- **Recommended correction:** Make nested prefix pools a formal invariant for the quantity axis, with a frozen candidate universe and deterministic ordering. Define hour overshoot tolerance and whether entire utterances or chapters are atomic.
- **Proposed verification:** Assert set inclusion for every adjacent quantity level, identical metadata for shared clips, bounded duration overshoot, and stable selection when unrelated manifest fields change.

### ADV-010 — High — The diversity axis confounds speaker count with speaker identity

- **Affected behavior or invariant:** The claim that speaker diversity, rather than chosen speakers, changes WER.
- **Evidence:** D-04 compares one 10-speaker pool with one “all speakers” 4 h pool, each at one seed.
- **Concrete failure scenario:** The selected ten speakers happen to be unusually clean, male, or easy to recognize. Their pool outperforms the broad pool, leading to a false conclusion that diversity hurts.
- **Recommended correction:** Use multiple independently sampled speaker subsets, stratify relevant attributes where available, and define “all speakers” as a realizable maximum within 4 h. Treat speaker-subset sampling as the experimental replicate.
- **Proposed verification:** Report the distribution across multiple 10-speaker cohorts and confirm each comparison holds hours, chapter allocation, and clip-duration distribution constant.

### ADV-011 — High — Evaluation normalization and decoding are not frozen in the plan

- **Affected behavior or invariant:** WER/CER comparability and reproducibility.
- **Evidence:** The plan says “jiwer WER/CER” and greedy decoding but does not define text normalization, punctuation/case handling, Whisper language/task settings, timestamp suppression, forced decoder IDs, special-token removal, or empty-reference behavior. The later README says these live in the manifest, but PROJECT_PLAN does not define them.
- **Concrete failure scenario:** One path applies Whisper’s English normalizer and another only lowercases text. Both call `jiwer`, pass hand-checked trivial fixtures, and produce materially different headline WER.
- **Recommended correction:** Add a versioned evaluation-protocol object to the manifest and its hash to every result. Freeze normalization before hypotheses and results.
- **Proposed verification:** Use adversarial gold cases covering punctuation, apostrophes, numbers, abbreviations, Unicode, empty hypotheses, and empty references. Cross-check corpus-level WER by summing S/D/I/H.

### ADV-012 — High — Evaluation-set policy risks test-set overuse

- **Affected behavior or invariant:** I-001 and validity of final claims.
- **Evidence:** Every experimental cell is evaluated on test-clean, test-other, and a test-clean-derived stress set. `dev-clean` is downloaded but its purpose is unspecified.
- **Concrete failure scenario:** Researchers inspect test results while revising the manifest, recipe, hypotheses, or pipeline. The test sets become de facto development sets even though no test clips enter training.
- **Recommended correction:** Use dev sets for pipeline decisions and reserve test sets for one frozen final execution. Document that no design or hypothesis changes may be informed by test outputs.
- **Proposed verification:** Provenance should identify protocol-freeze and final-evaluation events. A test-result publication bundle should bind manifest, code, model revision, and hypothesis hashes.

### ADV-013 — High — Concurrent result compaction can lose or omit completed evaluations

- **Affected behavior or invariant:** I-005, I-013, I-018, and “across cells is safe.”
- **Evidence:** Per-key files are write-once, but PROJECT_PLAN lets `eval` compact them into a shared `results/results.parquet`; analysis reads that shared file. Only per-unit locks are specified, while multiple cells may run in separate shells or machines.
- **Concrete failure scenario:** Two evaluations finish together. Each reads a different snapshot of row files and atomically replaces `results.parquet`; the last writer omits the other result.
- **Recommended correction:** Make immutable per-key files authoritative. Perform compaction only under a global results lock, preferably solely in `analyze`, using a snapshot manifest. Define behavior for local filesystems versus NFS.
- **Proposed verification:** Stress-test dozens of concurrent writers and repeated compactions. Every completed key must appear exactly once, and analysis must record the exact input-file digest set.

### ADV-014 — High — Marker presence does not prove that outputs remain valid

- **Affected behavior or invariant:** R-006, I-006, I-008, and immutable state.
- **Evidence:** Completion is determined by `_COMPLETE`; pools are protected mainly through `chmod`; markers contain an `output_digest`, but the plan does not require digest verification before every reuse. Copy-on-perturb cells retain references to those pools.
- **Concrete failure scenario:** A pool audio file is modified after completion. Perturb and train skip preparation because the marker exists and consume the altered bytes under the old provenance.
- **Recommended correction:** Define whether digests are verified on every read, at stage boundaries, or through a content-addressed index. Treat a mismatch as corruption, not ordinary drift. Do not rely on permission bits as immutability.
- **Proposed verification:** Modify, truncate, replace, and symlink a marked output, then run every downstream stage. Each must fail before producing new authoritative state.

### ADV-015 — High — Quarantine can destroy comparability or silently change test denominators

- **Affected behavior or invariant:** B-006, fixed-hour treatments, and evaluation comparability.
- **Evidence:** Undecodable clips are quarantined and processing continues in both prepare and perturb. A unit is aborted only when quarantine exceeds 1%.
- **Concrete failure scenario:** A codec failure affects only an MP3 cell, removing difficult or long clips. That cell trains on fewer hours than its clean control. If an evaluation clip is quarantined, models may be scored over different denominators.
- **Recommended correction:** Quarantine source data before pool assignment. Treatment-specific failures should abort the cell unless the same clip is deterministically excluded from every paired condition and actual hours remain within a pre-registered tolerance. Evaluation-set decode failures should fail evaluation.
- **Proposed verification:** Inject failures correlated with duration and speaker. Confirm either all paired cells retain identical clip identities or the run is rejected.

### ADV-016 — High — OOM recovery contradicts the frozen-recipe invariant

- **Affected behavior or invariant:** I-002 and cross-cell comparability.
- **Evidence:** PROJECT_PLAN allows an automatic batch-size/accumulation change on OOM, while D-02 says recipe values are fixed. The later README explicitly says there is no runtime recipe override on OOM.
- **Concrete failure scenario:** Only the 50 h run encounters an OOM and retries with a different microbatch size. Effective batch remains 16, but numerical behavior, batch-normalization-independent accumulation order, memory pressure, and throughput change.
- **Recommended correction:** Remove adaptive recipe mutation. Establish feasibility with a representative 30-second, worst-case batch before the experiment is frozen; otherwise revise the manifest and invalidate all affected runs.
- **Proposed verification:** A preflight test must exercise peak-length examples on the target 16 GB GPU. An induced OOM must leave no completed marker and must not change any recipe field.

### ADV-017 — High — Full-fine-tuning feasibility is asserted before being demonstrated

- **Affected behavior or invariant:** The 16 GB constraint and implementation schedule.
- **Evidence:** D-03 relies on a rough 9–11 GB estimate. Actual validation appears only as late manual check MC-06, after most of the pipeline is scheduled.
- **Concrete failure scenario:** Whisper-small with 30-second inputs, batch eight, optimizer state, gradient checkpointing, and the selected library versions exceeds 16 GB. Major architecture or recipe changes are then required after manifests and hypotheses are frozen.
- **Recommended correction:** Move a minimal real-model GPU feasibility spike ahead of architectural hardening. Record peak allocated and reserved memory for worst-case lengths.
- **Proposed verification:** Complete forward, backward, optimizer step, checkpoint save, checkpoint load, and resumed step on a 16 GB GPU using the exact intended versions and recipe.

### ADV-018 — High — Pre-registration enforcement is not credible

- **Affected behavior or invariant:** I-004 and R-012 verdict credibility.
- **Evidence:** PROJECT_PLAN proposes checking git ancestry and file timestamps. It also permits analysis without `HYPOTHESES.md`, exiting successfully. RSK-12 leaves hypothesis authorship unresolved. The later README introduces a hypothesis hash and `--post-hoc`, but that mechanism is absent from the plan’s core invariants.
- **Concrete failure scenario:** Hypotheses are amended in a later commit before analysis; ancestry still holds. File timestamps can be rewritten. Analysis then presents the new hypotheses as pre-registered.
- **Recommended correction:** Bind the exact hypothesis blob hash into the frozen experiment manifest and every run/result. Require an explicit post-hoc mode after any mismatch. Resolve authorship and approval before experimental outputs can be generated.
- **Proposed verification:** Test content edits, history rewriting, copied files with old timestamps, missing files, and mismatched hashes. Confirm normal analysis refuses all mismatches and post-hoc artifacts are unmistakably labeled.

### ADV-019 — High — Several planned cuts violate Must requirements or the stated definition of done

- **Affected behavior or invariant:** Scope control and acceptance criteria.
- **Evidence:** The cut list proposes removing MP3 and 8 kHz perturbations and SVG output, although the README scope requires those perturbations and PNG plus SVG. It also proposes cutting R-012, while the definition of done explicitly requires the verdict table.
- **Concrete failure scenario:** The project follows its cut list, passes all remaining tests, and is declared complete despite missing required acoustic conditions and deliverables.
- **Recommended correction:** Divide scope into immutable acceptance requirements and negotiable extensions. Any cut to a Must or definition-of-done item requires an explicit requirements revision, not a plan-level time-pressure decision.
- **Proposed verification:** Generate an acceptance inventory directly from requirements and fail completion review when a required grid level or artifact is absent.

### ADV-020 — Medium — The smoke implementation order contradicts the smoke requirement

- **Affected behavior or invariant:** R-009 and B-005.
- **Evidence:** Step 4 declares a green full smoke chain using label noise only; remaining perturbations are not added until step 5. R-009 requires smoke to exercise every perturbation type.
- **Concrete failure scenario:** CI is green after step 4 and is treated as end-to-end validation even though additive noise, MP3, resampling, and diversity paths have never executed.
- **Recommended correction:** Call step 4 a vertical-slice test, not the required smoke test. The `SMOKE OK` contract should become available only after every required perturbation is exercised.
- **Proposed verification:** Smoke output must list every manifest perturbation kind and fail if any registered handler is absent or receives zero clips.

### ADV-021 — High — Supply-chain and archive-extraction risks are omitted

- **Affected behavior or invariant:** Secure preparation, offline reproducibility, and repository safety.
- **Evidence:** The plan downloads and extracts OpenSLR archives and loads a Hugging Face model, but specifies no safe extraction rules, model revision pin, artifact hash, serialization restrictions, timeout/size limits, or subprocess safety for ffmpeg.
- **Concrete failure scenario:** A compromised or malformed tarball writes outside `data/raw` through `../` or symlink entries. A mutable model tag later resolves to different weights. An ffmpeg invocation constructed through a shell interprets a crafted path.
- **Recommended correction:** Validate archive members and extraction size; reject links and path escapes; pin model/processor revisions and hashes; prefer safe weight formats; invoke codecs without a shell; enforce download timeouts and maximum sizes.
- **Proposed verification:** Use malicious tar fixtures, symlink/path-traversal cases, oversized entries, poisoned filenames, mutable-revision simulations, and network denial after cache preparation.

### ADV-022 — Medium — Manifest hashing causes avoidable invalidation while failing to define semantic compatibility

- **Affected behavior or invariant:** I-009, resumability, and provenance.
- **Evidence:** Per-clip seeds incorporate the whole `manifest_hash`; drift checks also compare that hash. D-08 claims changed fields can be named, while no semantic diff or field-dependency model is defined.
- **Concrete failure scenario:** Adding an unrelated figure style or test-set display label changes every perturbation seed and invalidates all training data. Conversely, a behavior-changing code edit may preserve the manifest hash and leave old outputs apparently reusable.
- **Recommended correction:** Hash normalized, stage-specific semantic inputs and code/protocol versions separately. Do not seed data generation from unrelated manifest fields.
- **Proposed verification:** Maintain a compatibility matrix showing which field changes invalidate which stages. Property-test irrelevant changes for stable outputs and relevant changes for mandatory drift.

### ADV-023 — Medium — “Exactly hours” and maximum-speaker behavior are untestable as written

- **Affected behavior or invariant:** Pool construction, diversity control, and reported `hours_actual`.
- **Evidence:** Requirements call pools 5/10/25/50 h, while clips are indivisible. No overshoot/undershoot policy is defined. “All speakers” at 4 h also lacks a minimum contribution per speaker.
- **Concrete failure scenario:** One implementation stops below the target; another includes the crossing clip and overshoots. Both report a “25 h” pool. An “all speakers” pool contains one very short clip from many speakers, giving a nominal speaker count with little useful diversity exposure.
- **Recommended correction:** Specify duration tolerance, crossing-clip policy, rounding, minimum clips/duration per speaker, and what value analysis uses.
- **Proposed verification:** Use adversarial duration distributions and speaker inventories. Assert deterministic allocation, bounded deviation, and minimum speaker contribution.

### ADV-024 — Medium — Tests can pass while validating the implementation against itself

- **Affected behavior or invariant:** Verification credibility.
- **Evidence:** SNR tests mirror the planned gain formula; deterministic tests compare two runs of the same implementation; manifest goldens validate enumeration rather than scientific intent; WER tests emphasize hand-checked fixtures; most real paths are manual.
- **Concrete failure scenario:** A shared normalization error exists in both production and fixture-generation code. Deterministic wrong outputs match exactly, synthetic statistics pass, smoke completes, and the scientific results remain invalid.
- **Recommended correction:** Use independent oracles, externally prepared golden data, metamorphic tests, mutation testing, and negative controls. Tests must target semantic outcomes, not just stable files.
- **Proposed verification:** Deliberately inject plausible defects—swapped SNR sign, wrong WER denominator, shuffled speaker labels, reused test data, lost result row—and confirm distinct tests fail for the intended reason.

### ADV-025 — Medium — The architecture is overengineered ahead of the scientific protocol

- **Affected behavior or invariant:** Delivery risk and unnecessary scope.
- **Evidence:** The plan front-loads four layers, generalized markers, crash injection, fsync protocols, process pools, drift diffs, provenance footers, stable exit-code matrices, and broad manual checks before validating the core estimand or GPU recipe.
- **Concrete failure scenario:** Significant effort is spent making an invalid experiment perfectly resumable and deterministic. Time pressure then forces scientifically required conditions to be cut.
- **Recommended correction:** Reduce early scope to a frozen protocol, one secure preparation path, one perturbation, one real training run, per-clip evaluation, and independent analysis validation. Add generalized orchestration only after the experiment is demonstrably meaningful.
- **Proposed verification:** Each planned component must map to a blocking requirement or a measured operational risk. Defer components without such a mapping.

### ADV-026 — Medium — AI-generated code is likely to produce plausible but scientifically wrong behavior

- **Affected behavior or invariant:** Domain correctness across audio, statistics, checkpointing, and provenance.
- **Evidence:** The plan contains many compact verbal algorithms—pink noise, active-speech SNR, alignment replay, hierarchical bootstrap, power-law inversion, deterministic training, atomic durability—whose correctness depends on details not specified.
- **Concrete failure scenario:** Generated code uses amplitude ratios where power ratios are required, bootstraps individual words as independent observations, resumes the model but not scheduler/RNG state, or hashes noncanonical package-version dictionaries. Code compiles and smoke tests pass.
- **Recommended correction:** Provide mathematical specifications and worked examples for every scientific primitive. Require focused human review for statistics, audio DSP, checkpoint restoration, and state transitions. Prohibit duplicated “reference” logic generated from the same prompt.
- **Proposed verification:** Add independent numeric goldens, checkpoint equivalence tests comparing uninterrupted and resumed trajectories, statistical coverage simulations, and review checklists tied to each domain invariant.

## Blocking findings

The project should not proceed to broad implementation until these are resolved:

- **ADV-001:** The grid does not support the required per-quality scaling curves or genuine hour exchange rates.
- **ADV-002:** The authoritative analysis data contract is contradictory and cannot support clip bootstrapping as specified.
- **ADV-003:** The primary quantity result is confounded with compute.
- **ADV-004:** Confirmatory confidence intervals and verdicts are invalid for one-run axes.
- **ADV-005:** Experimental seed and replicate semantics are unstable.
- **ADV-007:** Acoustic treatment identity is undefined.
- **ADV-009:** Quantity-pool nesting and selection comparability are not invariant.
- **ADV-011:** Evaluation normalization and decoding are not frozen.
- **ADV-013:** Shared compaction is unsafe under the documented concurrency model.
- **ADV-016:** OOM recovery contradicts the fixed-recipe invariant.
- **ADV-018:** Pre-registration enforcement is inadequate.
- **ADV-019:** The cut policy contradicts mandatory scope.

## Non-blocking improvements

- Specify exact-hour allocation and speaker-contribution rules.
- Replace self-referential tests with independent scientific oracles.
- Harden downloads, extraction, model acquisition, and codec invocation.
- Use stage-specific semantic hashes rather than the whole manifest as every seed.
- Defer generalized process parallelism, elaborate exit-code coverage, and exhaustive crash injection until the scientific vertical slice is valid.
- Add explicit negative controls, including zero label noise, no-op acoustic processing, and zero-shot evaluation.

## Suggested plan changes

1. Freeze the research estimand, causal comparison, normalization, decoding, seed structure, and hypothesis rules.
2. Decide whether the project measures fixed-compute data value, fixed-epoch policy value, or both.
3. Redesign the grid so every claimed quality-specific scaling curve has sufficient hour levels and independent replicates.
4. Define immutable per-clip evaluation records as the authoritative publication input; make all aggregate files derived.
5. Validate the statistical procedure through coverage simulations before producing verdicts.
6. Perform an exact-recipe Whisper-small feasibility spike on a 16 GB GPU.
7. Implement secure dataset acquisition and deterministic nested pool construction.
8. Validate one perturbation with independent numeric and semantic goldens.
9. Complete one real end-to-end cell, including uninterrupted-versus-resumed equivalence.
10. Add remaining required perturbations and only then establish the contractual smoke chain.
11. Add concurrency, compaction, recovery, provenance, and operational hardening.
12. Run frozen dev experiments, approve the protocol, and reserve test evaluation for the final execution.

Under time pressure, cut or defer generalized multiprocessing, babble noise if it is not a required treatment, the cost ledger, automatic hypothesis prose/verdict rendering, elaborate drift explanations, and optional zero-shot anchoring. Do not cut required perturbations, authoritative per-clip results, statistical validity, test isolation, or protocol freezing without revising the requirements.

## Overall assessment

The plan is operationally detailed but scientifically under-specified at its most important boundaries. It could produce a deterministic, resumable, well-tested pipeline whose headline clean-hour equivalences and confidence intervals do not answer the stated research question.

The dominant risk is not implementation failure; it is polished invalid inference. The data contract, experimental design, statistical unit of replication, evaluation protocol, and fixed-compute versus fixed-epoch estimand must be corrected before architecture and orchestration work can be considered safe to begin.