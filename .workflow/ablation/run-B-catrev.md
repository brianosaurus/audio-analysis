# Adversarial principal-engineer review

## Recommended implementation order

1. **Freeze the scientific estimand and experiment design.** Define exactly what “clean-hour equivalence” means, whether compute is held fixed, which uncertainty sources are estimated, and which comparisons are confirmatory.
2. **Resolve the requirements contradictions.** Establish one authoritative definition of result state, run identity, seed semantics, grid size, analysis inputs, OOM behavior, and CLI flags.
3. **Specify immutable identities.** Pin corpus archives, extracted clip digests, model and processor revisions, decoding protocol, normalization rules, manifest schema version, and environment fingerprint.
4. **Build independent evaluation oracles.** Hand-calculate WER/CER, corruption operations, SNR, pool membership, and statistical outputs before creating the training path.
5. **Validate one real non-smoke path early.** Run a minimal Whisper-small full-fine-tuning job on a 16 GB GPU, including resume, offline loading, evaluation, and disk measurement. Do this before implementing the full perturbation grid.
6. **Implement preparation and state transitions.** Make pool construction, quarantine policy, atomic publication, locking, drift handling, and recovery semantics explicit.
7. **Implement one scientifically valid vertical slice.** Use matched clean and degraded conditions at multiple hour levels and independently controlled data, perturbation, and training seeds.
8. **Validate statistical coverage with simulation.** Confirm the proposed estimator and bootstrap recover known effects under hierarchical speaker/clip/run dependence.
9. **Add remaining perturbations individually.** Admit each only after real-audio semantic tests pass.
10. **Implement analysis and presentation last.** Figures, verdicts, SVGs, ledgers, and extensive provenance machinery should follow—not precede—a defensible experiment.

---

## Findings

### ADV-001 — The planned grid cannot answer the project’s central question

- **Severity:** Critical
- **Affected behavior or invariant:** R-005; the promised exchange rate between data quality and quantity; clean-hour equivalence; “power-law fits of WER vs. hours per quality level.”
- **Evidence:** README Scope requires power-law fits versus hours “per quality level.” D-14 instead fixes label-noise and acoustic conditions at 25 hours and diversity at 4 hours. Only clean data varies across 5/10/25/50 hours.
- **Concrete failure scenario:** A 25-hour, 20%-label-noise run has the same WER as the clean 10-hour point. The analysis reports “25 noisy hours equal 10 clean hours,” but there is no evidence that the relationship holds at 5, 10, or 50 noisy hours. A quality-by-quantity interaction could reverse or flatten the result.
- **Recommended correction:** Either add at least three hour levels for every quality level used in an equivalence claim, or narrow the project claim to “clean-hour equivalent of one observed condition.” Pre-register the interpolation domain and forbid exchange-rate language outside it.
- **Proposed verification:** Simulate data with quality-by-hours interactions and demonstrate that the selected design identifies the intended equivalence without extrapolation. Require every reported curve to have the minimum number of independently observed hour levels.

### ADV-002 — Fixed epochs confound data quantity with compute

- **Severity:** Critical
- **Affected behavior or invariant:** I-002; quantity-axis interpretation; the title claim “What is an hour of audio data worth?”
- **Evidence:** D-02 uses two epochs for every cell. RSK-03 acknowledges that larger pools therefore receive more optimizer steps, but only proposes recording `n_steps`.
- **Concrete failure scenario:** The 50-hour cell outperforms the 5-hour cell because it receives roughly ten times as many updates, not because the additional data is intrinsically valuable. The resulting power-law exponent is presented as a data-value curve.
- **Recommended correction:** Add a fixed-update or fixed-audio-exposure design. Preferably report both fixed-epoch and fixed-step arms; otherwise explicitly redefine the estimand as “value of data under fixed epochs,” not data value alone.
- **Proposed verification:** Run matched fixed-step and fixed-epoch pilot cells at two hour levels. If the effect changes materially, prohibit an unqualified quantity or clean-hour-equivalence claim.

### ADV-003 — The confidence intervals are vulnerable to pseudoreplication

- **Severity:** High
- **Affected behavior or invariant:** Bootstrap CIs, D-06 verdicts, statistical defensibility.
- **Evidence:** The README calls for bootstrap CIs over seeds and test clips. The plan specifies a bootstrap over `(seed, clip)`, while acoustic and diversity conditions have only one training seed. Test clips share a trained model and are not independent training replicates.
- **Concrete failure scenario:** Thousands of test clips yield a narrow CI around an acoustic result produced by one unusually favorable training run. The verdict becomes “supported” even though rerunning training with another seed would reverse the effect.
- **Recommended correction:** Treat training runs as the top-level experimental unit. Use independently varied data-selection, perturbation, and training seeds; use a hierarchical or cluster bootstrap by run, speaker, and clip. Conditions with one run must not receive population-level training-variance claims.
- **Proposed verification:** Coverage-test the complete analysis on simulated hierarchical data with known between-run and between-speaker variance. Confirm nominal 95% intervals achieve approximately 95% coverage.

### ADV-004 — Result ownership and analysis inputs contradict the Must requirements

- **Severity:** High
- **Affected behavior or invariant:** R-004, R-005, I-005, I-018, authoritative filesystem state.
- **Evidence:** R-004 says `eval` appends to `results/results.parquet`; R-005 says analysis uses that file alone. The plan makes `results/rows/*.parquet` authoritative and `results.parquet` a derived compaction. The README Usage section instead calls per-clip files authoritative and says analysis also depends on the manifest and `HYPOTHESES.md`.
- **Concrete failure scenario:** A consumer preserves `results.parquet` as the documented reproducibility artifact but loses clip files. Bootstrap intervals cannot be reconstructed. Alternatively, compaction is stale while newer row files exist, so analysis silently omits completed evaluations.
- **Recommended correction:** Select one contract. A good option is an immutable published analysis bundle containing per-clip counts, aggregate rows, manifest, hypotheses, and provenance, with a content-addressed bundle manifest. Amend the “from `results.parquet` alone” requirement if per-clip resampling is required.
- **Proposed verification:** Delete every non-authoritative artifact and regenerate the full analysis. Then mutate or omit one authoritative component and require a deterministic integrity failure.

### ADV-005 — Run identity and seed ownership are inconsistent and insufficient

- **Severity:** High
- **Affected behavior or invariant:** Determinism, comparability, resume keys, result uniqueness.
- **Evidence:** The brief exposes `--seed` and keys runs by `(cell, seed)`. The README Usage section exposes `--replicate` and paths under `r<replicate>`. The plan uses one derived seed involving the manifest, cell, seed, and clip without defining separate pool-selection, corruption, model-initialization, sampler, noise, and bootstrap seeds.
- **Concrete failure scenario:** Changing a perturbation level also changes the derived training seed, so the observed difference combines data degradation with a different optimizer trajectory. A `seed=0` result and `replicate=0` result may collide or be treated as distinct depending on the stage.
- **Recommended correction:** Define a canonical run key and explicit independent seed domains: `pool_seed`, `speaker_sample_seed`, `perturb_seed`, `train_seed`, `decode_seed`, and `analysis_seed`. Define which domains are paired across comparisons.
- **Proposed verification:** Enumerate the complete grid and assert key uniqueness. For every intended paired comparison, verify all nuisance seed domains are identical and only the intended factor changes.

### ADV-006 — The diversity experiment confounds speaker count with speaker identity and sampling policy

- **Severity:** High
- **Affected behavior or invariant:** Speaker-diversity causal claim; D-04; I-002.
- **Evidence:** D-04 compares ten speakers with “all speakers” at four hours using one seed. The pool allocator is described as speaker-balanced, but chapter, book, utterance length, gender, accent, and recording characteristics are not controlled.
- **Concrete failure scenario:** The selected ten speakers are unusually easy or hard. A measured WER difference is attributed to diversity when it is actually caused by those identities or by allocating many clips per speaker versus very few clips per speaker.
- **Recommended correction:** Use multiple independently sampled ten-speaker sets and matched high-diversity sets. Stratify or block on known speaker metadata and chapter; report the distribution of clips and duration per speaker.
- **Proposed verification:** Repeat the contrast over enough independently selected speaker sets to estimate between-set variance. Fail the design if the speaker-set effect is comparable to the claimed diversity effect.

### ADV-007 — Text corruption semantics are underspecified

- **Severity:** High
- **Affected behavior or invariant:** I-015; label-noise dose; auditability under R-011.
- **Evidence:** Requirements name substitution, deletion, and insertion at percentages of words. They do not define operation proportions, vocabulary source, tokenization, case, punctuation, empty transcripts, repeated words, insertion positions, or whether the target rate counts operations or realized edit distance.
- **Concrete failure scenario:** A substitution randomly selects the original word, or deletion and insertion cancel under WER alignment. The operation log reports 20% corruption while normalized edit distance is only 11%. Short clips cannot meet ±1 percentage point due to integer rounding.
- **Recommended correction:** Define corruption over a canonical normalized word sequence, fixed operation probabilities, replacement vocabulary and exclusion rules, rounding policy, and both attempted-operation rate and realized edit-distance rate. Set tolerances at corpus level rather than for every short transcript.
- **Proposed verification:** Use adversarial transcripts: zero words, one word, repeated words, punctuation-only text, non-ASCII text, and vocabulary size one. Independently recompute edit distance from original and corrupted transcripts.

### ADV-008 — The evaluation protocol is not sufficiently frozen

- **Severity:** High
- **Affected behavior or invariant:** R-004, cross-cell comparability, WER/CER validity.
- **Evidence:** The brief says WER/CER are computed with `jiwer`; the plan mentions greedy decoding but does not fully specify Whisper language/task prompts, forced decoder IDs, timestamps, suppression tokens, maximum generation length, reference normalization, hypothesis normalization, apostrophes, numerals, casing, punctuation, or empty-reference handling.
- **Concrete failure scenario:** One environment uses a processor default that changes after a dependency upgrade. WER improves because punctuation is stripped differently, while model behavior is unchanged.
- **Recommended correction:** Version a complete evaluation protocol in the manifest, including model processor revision and exact normalization specification. Store per-clip reference, raw hypothesis, normalized forms, and S/D/I/H counts.
- **Proposed verification:** Build a hand-calculated golden corpus covering punctuation, contractions, numbers, blank hypotheses, blank references, repeated words, and Unicode. Compare against an independent implementation rather than only the project’s own normalization functions.

### ADV-009 — Model and dataset identity are not captured strongly enough

- **Severity:** High
- **Affected behavior or invariant:** R-010, offline reproducibility, manifest drift, I-002.
- **Evidence:** Provenance records git SHA, package versions, device, and manifest hash. The model is named `openai/whisper-small`, but no immutable Hugging Face revision, processor artifact hash, cached-file digest, tokenizer digest, or extracted-corpus digest is required in every result.
- **Concrete failure scenario:** The same model name resolves to a different repository revision or a stale local cache. Rows share the same manifest hash but represent different initial weights or tokenizer configuration.
- **Recommended correction:** Pin and record immutable revisions and SHA-256 digests for weights, config, tokenizer, processor, raw archives, extracted clip index, and evaluation protocol.
- **Proposed verification:** Populate the cache with a different model revision under the same logical name and require a precondition failure before training or evaluation.

### ADV-010 — Pre-registration integrity is weak and partly untestable

- **Severity:** High
- **Affected behavior or invariant:** I-004; credibility of R-012 verdicts.
- **Evidence:** The plan proposes checking Git ancestry and file timestamps. Results are generally gitignored, and the README documents a script that can resynchronize the hypotheses hash after editing.
- **Concrete failure scenario:** Hypotheses are edited after results are inspected, the hash is resynchronized, and analysis outputs are regenerated. Git ancestry relative to uncommitted or ignored result files does not prove temporal precedence.
- **Recommended correction:** Bind runs to a reviewed hypotheses commit before training starts, record that commit in every run marker, and make changes create a new experiment ID. For a strong public pre-registration claim, publish the commit or timestamped archive externally before results.
- **Proposed verification:** Attempt to edit hypotheses after any run starts. Normal analysis must refuse; only an explicitly new or `POST-HOC` experiment identity may proceed.

### ADV-011 — Concurrency safety is local-filesystem-only but the plan permits cross-machine execution

- **Severity:** High
- **Affected behavior or invariant:** I-005, I-008, I-013; state ownership and concurrent analysis.
- **Evidence:** The plan uses advisory `flock`, existence checks, and `os.replace`, while also stating that users may run cells from separate machines or shells. Lock and rename semantics vary on NFS, SMB, and cloud-synced directories.
- **Concrete failure scenario:** Two hosts both observe a missing result key, each writes a different evaluation, and the last rename wins. Analysis compacts rows while another evaluator publishes files, producing an inconsistent snapshot.
- **Recommended correction:** Scope concurrency guarantees explicitly to a supported local filesystem, or introduce atomic create-if-absent claims and a generation-based immutable snapshot for analysis. Never rely on check-then-replace for write-once semantics.
- **Proposed verification:** Exercise simultaneous writers and analysis under the supported filesystem, including process death between claim, data write, and marker publication. If network filesystems are supported, test on an actual one.

### ADV-012 — Resume behavior can silently change the training experiment

- **Severity:** High
- **Affected behavior or invariant:** B-003, I-002, deterministic comparison.
- **Evidence:** B-003 allows either resuming or restarting. Failure handling says an invalid checkpoint may discard stale optimizer state and restart. No invariant distinguishes a resumed run from a clean run or requires equality of scheduler, sampler, scaler, and RNG state.
- **Concrete failure scenario:** A run resumes weights but resets the LR scheduler or data-loader position. It completes and receives `_COMPLETE`, yet its optimization history differs from both an uninterrupted run and a clean restart.
- **Recommended correction:** Resume only from a checkpoint containing model, optimizer, scheduler, gradient-scaler, sampler position, epoch/step counters, and all RNG states. Otherwise delete the entire partial run and restart with an explicit provenance event.
- **Proposed verification:** Interrupt at multiple points, resume, and compare step-by-step sample order, LR, loss, and final checkpoint against an uninterrupted same-device run within a predeclared numerical tolerance.

### ADV-013 — Quarantine behavior conflicts with pool immutability and hour guarantees

- **Severity:** High
- **Affected behavior or invariant:** B-006, I-006, pool target hours, matched comparisons.
- **Evidence:** Pools become immutable after `prepare`, yet B-006 describes quarantining a corrupt file found “in a pool.” The plan does not define whether quarantine moves, copies, references, or excludes the clip, nor how lost duration is replenished.
- **Concrete failure scenario:** Perturbation discovers an undecodable pool clip. Moving it violates immutability; leaving it referenced breaks downstream runs; dropping it makes cells have different hours and clip membership.
- **Recommended correction:** Never move a file out of a completed pool. Record a quarantine decision in a new immutable validity layer, invalidate the pool marker, and deterministically rebuild all dependent pools/cells using reserved replacement clips.
- **Proposed verification:** Corrupt a completed pool clip and assert that no completed dependent artifact is reused, source bytes are not silently mutated, and rebuilt matched conditions retain identical clip membership and target duration.

### ADV-014 — Acoustic-dose assumptions are incomplete

- **Severity:** High
- **Affected behavior or invariant:** I-012, stress-set comparability, acoustic dose-response.
- **Evidence:** SNR is based on “active-speech power,” but voice-activity detection, clipping policy, noise looping/cropping, channel handling, silence-only clips, peak normalization, and stress-set noise type and seed are not fully specified. MP3 and 8 kHz are categorical distortions but are grouped with SNR levels as one axis.
- **Concrete failure scenario:** Gain solving achieves 5 dB mathematically, but samples clip and codec behavior adds further distortion. Silence-heavy clips receive extreme gain. A dose-response curve connects non-comparable MP3, downsampling, and additive-noise categories.
- **Recommended correction:** Define active-speech detection, headroom, clipping rejection, achieved-SNR measurement, noise selection, and stress-set identity. Treat codec and bandwidth conditions as separate categorical contrasts, not points on an SNR dose curve.
- **Proposed verification:** Test real speech with long silence, near-zero energy, clipped input, very short input, and multiple sample widths. Independently measure achieved SNR after final encoding/decoding.

### ADV-015 — The planned tests can pass while behavior is scientifically wrong

- **Severity:** High
- **Affected behavior or invariant:** Definition of done and all claimed scientific guarantees.
- **Evidence:** The smoke path uses a tiny fixture model and one training step. SNR tests use synthetic fixtures. Determinism tests compare the program with itself. WER fixtures may share the same normalization assumptions. A kill-and-rerun test checks completion, not equivalence to uninterrupted execution.
- **Concrete failure scenario:** Every listed test passes, but Whisper-small exceeds VRAM, real MP3 encoding changes rates, resume resets the scheduler, the bootstrap undercovers, and clean-hour equivalence remains unidentified.
- **Recommended correction:** Add independent semantic oracles, differential tests, one real-model GPU gate, real-audio perturbation tests, resume-equivalence tests, and simulation-based statistical coverage tests.
- **Proposed verification:** Maintain a test matrix mapping each requirement to both a mechanism test and an externally observable semantic test. Do not accept tests that merely reproduce the same internal calculation.

### ADV-016 — Missing-cell analysis can produce biased “successful” reports

- **Severity:** High
- **Affected behavior or invariant:** B-004, D-06 verdicts, operational correctness.
- **Evidence:** Analysis with missing cells exits 0 and produces outputs. Missing hypotheses become inconclusive, but there is no rule preventing asymmetric missingness from being graphed or summarized.
- **Concrete failure scenario:** Hard-to-train degraded cells fail with OOM while clean cells complete. Analysis exits successfully and presents an apparently favorable clean curve without emphasizing that adverse conditions are systematically absent.
- **Recommended correction:** Define minimum completeness per output. Allow descriptive partial tables, but suppress confirmatory fits, equivalence values, and verdicts when required matched cells are missing. Emit a machine-readable incomplete status.
- **Proposed verification:** Remove the worst-performing condition and confirm that the analysis cannot emit a supported/refuted verdict or equivalence for the affected comparison.

### ADV-017 — Download-checksum requirements are contradictory

- **Severity:** High
- **Affected behavior or invariant:** R-001, supply-chain integrity.
- **Evidence:** D-09 says expected SHA-256 values are transcribed from OpenSLR’s published MD5/tarball listing. The README Usage section instead distinguishes published MD5 from locally computed SHA-256. An MD5 value cannot establish an independently published SHA-256.
- **Concrete failure scenario:** A locally calculated SHA-256 of a compromised archive is committed as expected and later described as a published checksum, creating false provenance confidence.
- **Recommended correction:** Record checksum algorithm and source explicitly. Verify the publisher’s checksum as published; optionally add a project-pinned SHA-256 with clear provenance. Pin URLs and reject redirects to unapproved hosts.
- **Proposed verification:** Check expected values against an archived authoritative checksum listing and test wrong algorithm, wrong digest, redirect, truncation, and resumed-download corruption cases.

### ADV-018 — Archive, path, and artifact handling lack a threat model

- **Severity:** High
- **Affected behavior or invariant:** Public-repository safety, filesystem integrity, offline guarantees.
- **Evidence:** The plan permits manifest-provided URLs and identifiers, archive extraction, model/cache loading, `--force`, Parquet reads, and generated paths. It specifies no validation against path traversal, symlink escape, tar extraction attacks, decompression bombs, malicious Parquet metadata, or unsafe model serialization.
- **Concrete failure scenario:** A crafted cell ID writes outside `data/cells`; a tar member such as `../../file` escapes the raw-data directory; `--force` deletes an unintended path; an unsafe model artifact executes code during loading.
- **Recommended correction:** Define trust boundaries. Restrict IDs to a safe grammar, resolve and verify all output paths under explicit roots, use safe archive extraction with size/member limits, reject symlinks, prefer safe tensor formats, and make destructive targets content-addressed and validated.
- **Proposed verification:** Add adversarial manifests and archives covering `..`, absolute paths, symlinks, duplicate members, oversized expansion, hostile URLs, and unsafe model formats.

### ADV-019 — Resource estimates are assertions rather than acceptance criteria

- **Severity:** High
- **Affected behavior or invariant:** 16 GB VRAM constraint, 120 GB disk constraint, offline operation.
- **Evidence:** D-03 estimates 9–11 GB VRAM without accounting rigorously for optimizer implementation, temporary tensors, sequence lengths, allocator fragmentation, evaluation generation, or library versions. Full-grid disk is only projected, and real GPU behavior is deferred to MC-06.
- **Concrete failure scenario:** Batch eight OOMs on a common 16 GB device. The plan’s failure table permits a batch-size/accumulation retry, while the README Usage section says there is no runtime recipe override. Either behavior violates one document.
- **Recommended correction:** Make the real-device feasibility spike an early gate. Resolve the OOM contradiction: either pre-register an invariant fallback policy as part of the recipe or fail without changing the run.
- **Proposed verification:** Run the longest supported clips through forward, backward, checkpoint save/resume, and evaluation on a specified 16 GB GPU with peak allocated and reserved memory recorded.

### ADV-020 — The plan overstates determinism while under-specifying scientific replication

- **Severity:** Medium
- **Affected behavior or invariant:** I-003, I-007, reproducibility claims.
- **Evidence:** Considerable machinery is devoted to byte-identical Parquet/audio output, directory `fsync`, canonical JSON, linting global RNG calls, and platform tuples. Meanwhile, dataset-selection uncertainty and most training-condition replication remain weak.
- **Concrete failure scenario:** Two perturbation directories are byte-identical, satisfying determinism tests, but the single selected pool is atypical and conclusions do not replicate with another valid sample.
- **Recommended correction:** Distinguish engineering replayability from inferential replication. Preserve deterministic replay, but prioritize independent pool and run replicates over byte-identical container bytes or image files.
- **Proposed verification:** Re-run the experiment with independent valid pool selections and compare conclusions, not merely file digests.

### ADV-021 — Scope and architecture contain unnecessary machinery for a single-researcher artifact

- **Severity:** Medium
- **Affected behavior or invariant:** Delivery risk and implementation order.
- **Evidence:** The plan adds four architectural layers, extensive marker metadata, global and per-unit locks, cross-machine execution, compaction, published-data copying, sixteen behaviors, eighteen invariants, verdict automation, and multiple output formats.
- **Concrete failure scenario:** Time is spent implementing crash-injection durability and elaborate provenance while the experiment design, evaluation protocol, and real GPU feasibility remain unresolved.
- **Recommended correction:** Start with local single-host execution, immutable per-run files, one analysis snapshot, and a minimal state machine. Add cross-machine concurrency, elaborate compaction, and automated verdict prose only if a demonstrated workflow requires them.
- **Proposed verification:** Require each non-core component to identify a Must requirement and a failure it uniquely prevents. Defer components without such justification.

### ADV-022 — The cut order protects weak invariants and cuts scientific auditability

- **Severity:** Medium
- **Affected behavior or invariant:** Time-pressure scope control.
- **Evidence:** Section 15 proposes cutting the alignment log and diversity axis late while declaring all I-001–I-018, extensive marker/locking behavior, and the fixture corpus uncuttable. It does not propose cutting invalid equivalence calculations or automated verdicts early enough.
- **Concrete failure scenario:** The project ships polished figures and durability machinery but cannot audit whether label corruption was applied correctly or defend the central equivalence claim.
- **Recommended correction:** Under pressure, cut in this order: automated verdicts, SVG, cost ledger, cross-machine concurrency, babble, MP3, downsampling, diversity unless redesigned, and clean-hour equivalence unless the grid is expanded. Retain alignment logs because they validate the treatment.
- **Proposed verification:** For each retained claim, demonstrate that the minimum data, audit artifact, and independent test needed to support it remain in scope.

### ADV-023 — LibriSpeech does not support broad claims about “audio data value”

- **Severity:** Medium
- **Affected behavior or invariant:** Domain interpretation and public write-up claims.
- **Evidence:** All required data comes from clean, read English audiobooks and one Whisper model. RSK-02 notes the narrow domain, but the project framing refers generally to audio quality and data vendors.
- **Concrete failure scenario:** A clean-hour equivalence derived from audiobook speech is presented as applicable to conversational, accented, multilingual, far-field, telephony, or vendor-collected speech.
- **Recommended correction:** Scope every conclusion to Whisper-small fine-tuning on LibriSpeech English read speech under the frozen recipe. Treat external validity as explicitly untested.
- **Proposed verification:** Add an automated claim checklist to generated summaries that states corpus, language, model, perturbation mechanism, compute regime, and unsupported generalizations.

### ADV-024 — The document set does not define a single grid or command contract

- **Severity:** High
- **Affected behavior or invariant:** R-007, CLI stability, traceability, definition of done.
- **Evidence:** The plan describes 28 planned runs/cells; the README Usage layout says 35 runs and 105 result rows. The brief uses `--seed`; Usage uses `--replicate`; plan sections use both seed-oriented paths and cells with `seeds[]`. The brief lists `results.parquet` as append-only while the plan calls it derived.
- **Concrete failure scenario:** Enumeration tests pass against one interpretation while documentation, result counts, resume keys, and analysis completeness checks use another.
- **Recommended correction:** Create one normative manifest-derived enumeration specification. Define `cell`, `run`, `replicate`, `seed`, and `result row` separately, then generate documentation counts and expected keys from that specification.
- **Proposed verification:** A contract test must enumerate the shipped manifest and compare exact cells, runs, result keys, CLI selectors, and documented totals from one golden artifact.

---

## Blocking findings

The following should block implementation until resolved:

- **ADV-001:** The grid does not identify the central clean-hour-equivalence claim.
- **ADV-002:** Fixed epochs confound quantity with compute.
- **ADV-003:** The proposed uncertainty calculation permits pseudoreplication.
- **ADV-004:** Authoritative result state and analysis inputs contradict Must requirements.
- **ADV-005:** Run identity and seed ownership are inconsistent.
- **ADV-006:** The speaker-diversity contrast is causally confounded.
- **ADV-008:** The evaluation protocol is not frozen sufficiently for comparable WER/CER.
- **ADV-009:** Model, processor, and dataset identities are incomplete.
- **ADV-010:** The proposed pre-registration check cannot substantiate the claim.
- **ADV-011:** Concurrency guarantees do not match the cross-machine scope.
- **ADV-012:** Resume behavior can change optimization history silently.
- **ADV-017:** Checksum provenance is contradictory.
- **ADV-018:** Unsafe archive/path/artifact handling is unaddressed.
- **ADV-019:** Real-device feasibility and OOM behavior are unresolved.
- **ADV-024:** The documents disagree on the grid, keys, flags, and result ownership.

## Non-blocking improvements

- Separate codec, bandwidth, and additive-noise analyses.
- Prefer scientific replication over byte-identical presentation artifacts.
- Narrow external-validity claims to the actual corpus, model, and recipe.
- Reduce architecture and durability machinery to the single-host workflow initially required.
- Make missing-cell reports machine-readable and suppress invalid inferential outputs.
- Preserve label alignment logs even under time pressure.

## Suggested plan changes

1. Add a Stage 0 protocol gate covering estimands, compute control, replication, seed pairing, normalization, bootstrap hierarchy, and missing-data rules.
2. Replace the single-hour degraded conditions with a factorial or partial-factorial hours-by-quality design sufficient for the claims retained.
3. Separate pool, speaker-selection, perturbation, training, and analysis seeds.
4. Define one immutable experiment/run/result identity model and generate all expected counts from the manifest.
5. Replace the conflicting result stores with one content-addressed published analysis bundle.
6. Move independent metric oracles and one real Whisper-small GPU feasibility run ahead of the end-to-end smoke slice.
7. Restrict initial concurrency guarantees to one supported local filesystem.
8. Specify exact checkpoint-resume state and require equivalence to uninterrupted training.
9. Pin model, processor, corpus, normalization, and decoding artifacts by immutable revision and digest.
10. Redesign pre-registration around a fixed experiment identity and externally visible commit.
11. Add a security section covering safe paths, extraction, model serialization, redirects, symlinks, and destructive operations.
12. Cut automated verdicts, cross-machine support, SVG, ledger, babble, codec, and bandwidth features before cutting treatment auditability.

## Overall assessment

The plan is unusually detailed about software structure, durability, and deterministic file production, but it is not yet scientifically or contractually ready for implementation. Its central experiment does not support the advertised exchange-rate claim, its compute and replication choices undermine causal interpretation, and the documents disagree on authoritative state, run identity, grid size, analysis inputs, and failure behavior.

Compilation, a green smoke chain, and the proposed unit tests could all succeed while the resulting conclusions remain incorrect. The project should proceed only after the experiment design, statistical unit, evaluation protocol, artifact identity, and state contract are rewritten into a single coherent specification.