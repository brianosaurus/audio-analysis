## AR-001: Perturbation seed is missing from cell identity and storage

- Severity: Critical
- Affected requirement: R-002, R-004, R-010
- Affected behavior: PROJECT_PLAN §3–§6; label-noise cells with three seeds
- Affected invariant: I-003, I-007, I-013
- Failure scenario: `derive_seed()` varies label corruption by seed, but all variants write to `data/cells/<cell-id>/`. Seeds therefore overwrite one another or all training seeds silently share one corruption realization.
- Why current verification may miss it: Tests can run one seed at a time in isolated temporary trees.
- Recommended correction: Either key datasets by `(cell_id, perturbation_seed)` and include both perturbation and training seeds in result keys, or freeze one explicit perturbation seed per cell and define the three seeds as training-only.
- Proposed verification: Build two label-noise seeds concurrently and sequentially; assert distinct stable paths, transcripts, markers, and result provenance.

## AR-002: Aggregate result rows cannot support clip bootstrap

- Severity: Critical
- Affected requirement: R-005
- Affected behavior: PROJECT_PLAN §3–§5, §11
- Affected invariant: I-018
- Failure scenario: `results.parquet` stores aggregate WER/CER and counts, but analysis claims bootstrap confidence intervals over test clips. Aggregate rows do not contain the per-clip error counts needed to resample clips.
- Why current verification may miss it: `test_bootstrap_ci` can pass using synthetic per-clip inputs unavailable from real evaluation output.
- Recommended correction: Store per-clip substitutions, deletions, insertions, reference-word counts, and CER equivalents inside the authoritative results dataset, or revise R-005 to permit a separate authoritative per-clip dataset.
- Proposed verification: Delete every artifact except the declared analysis inputs and reproduce a known clip-bootstrap interval exactly.

## AR-003: The grid cannot produce the required per-quality power-law fits

- Severity: Critical
- Affected requirement: R-005
- Affected behavior: D-14; PROJECT_PLAN §1 grid, §9 under-determined-fit handling
- Affected invariant: None specified
- Failure scenario: Every label-noise and acoustic level exists at only 25 hours, and diversity exists only at 4 hours. A WER-versus-hours power law cannot be fitted for any of those quality levels.
- Why current verification may miss it: The unit fit test uses an analytical multi-hour curve, while production analysis merely warns and omits required fits.
- Recommended correction: Cross each quality level with enough hour levels for the specified fit, or explicitly narrow R-005 through an approved requirement change to one clean quantity curve plus pointwise equivalence.
- Proposed verification: Validate the shipped manifest statically: every level requiring a power law must have at least three distinct hour values.

## AR-004: Results compaction has split ownership and a lost-update race

- Severity: Critical
- Affected requirement: R-004, R-005
- Affected behavior: PROJECT_PLAN §3, §5, §10
- Affected invariant: I-005, I-013, I-018
- Failure scenario: Two evaluations write independent row files, read different snapshots, and concurrently replace `results/results.parquet`; the last compaction can omit the other completed row. `analyze` can also consume a stale compaction despite row files being authoritative.
- Why current verification may miss it: Per-key lock tests do not create contention on the shared compaction, and isolated atomicity tests only prove individual row writes.
- Recommended correction: Assign one authoritative results representation. Serialize compaction under a global results lock with snapshot validation, or make the Parquet dataset itself an atomic partitioned dataset and update R-004/R-005 accordingly.
- Proposed verification: Synchronize two evaluator processes immediately before compaction; require the final dataset to contain the exact union once, then run analysis concurrently and verify a coherent snapshot.

## AR-005: Quantity pools are not required to be nested

- Severity: High
- Affected requirement: R-001, R-005
- Affected behavior: PROJECT_PLAN §4–§5
- Affected invariant: Missing
- Failure scenario: Independently sampled 5/10/25/50-hour pools differ in speakers, chapters, and difficulty. Apparent quantity effects can therefore be composition effects.
- Why current verification may miss it: `test_pools_capacity` checks only capacity and duplicate clips within a pool.
- Recommended correction: Add an invariant that each smaller quantity pool is an exact subset of the next larger pool, generated from one deterministic ordering. Define whether speaker balancing preserves this nesting.
- Proposed verification: Assert clip-set inclusion across every adjacent hour level and stable prefix selection across reruns.

## AR-006: Pre-registration enforcement does not prove pre-registration

- Severity: High
- Affected requirement: I-004, R-012
- Affected behavior: PROJECT_PLAN §8 I-004, MC-12
- Affected invariant: I-004
- Failure scenario: Hypotheses are written after seeing uncommitted results, committed, and then analyzed. Their commit is an ancestor of `HEAD`, and mutable file mtimes can still make the automated check pass.
- Why current verification may miss it: Read-only and mtime tests establish only that the current invocation did not edit the file.
- Recommended correction: Record an approved hypothesis blob hash and commit in the manifest before any run rows are accepted. Require every result and analysis marker to reference it; treat later hypothesis changes as a new experiment.
- Proposed verification: Create results first, then commit hypotheses and attempt analysis; it must refuse. Amend hypotheses after the first row and require manifest drift.

## AR-007: The checksum decision confuses published MD5 with SHA-256

- Severity: High
- Affected requirement: R-001
- Affected behavior: D-09; MC-03
- Affected invariant: None specified
- Failure scenario: An OpenSLR MD5 value cannot be “transcribed” into a SHA-256 value. A locally derived SHA-256 may verify consistency but is not the published checksum required by R-001.
- Why current verification may miss it: Corrupting a tarball proves the implementation matches its manifest, not that the manifest matches an authoritative OpenSLR value.
- Recommended correction: Verify the exact checksum algorithm and value published by OpenSLR. If SHA-256 is additionally retained, document its independently established provenance rather than calling it published.
- Proposed verification: Pin an official checksum fixture with its source metadata and test the real downloaded archive against it.

## AR-008: OOM recovery silently changes the fixed recipe

- Severity: High
- Affected requirement: R-003, R-007
- Affected behavior: D-02; PROJECT_PLAN §9 CUDA OOM handling
- Affected invariant: I-002
- Failure scenario: An OOM halves the manifest-defined per-device batch size and doubles accumulation for only the affected run. Effective batch size may match, but the recipe and numerical training trajectory do not.
- Why current verification may miss it: `recipe_hash` can continue to reflect the manifest rather than the actual runtime override; smoke runs do not trigger CUDA OOM.
- Recommended correction: Fail the cell on OOM. Any batch-size change must revise the manifest and invalidate all comparable runs.
- Proposed verification: Inject an OOM and assert no fallback run or result is produced under the original recipe hash.

## AR-009: The label-noise rate invariant is arithmetically impossible

- Severity: Medium
- Affected requirement: R-002
- Affected behavior: PROJECT_PLAN §8 I-015, §11 property tests
- Affected invariant: I-015
- Failure scenario: A one-word transcript cannot realize 5%, 10%, or 20% corruption within ±1 percentage point using an integral number of edits.
- Why current verification may miss it: AI-generated property tests may avoid short inputs, weaken assertions, or calculate rate from the requested probability rather than realized operations.
- Recommended correction: Define rate and tolerance over the entire cell, with a deterministic allocation of an exact corpus-level edit budget. Keep only alignment replay as a per-clip invariant.
- Proposed verification: Include corpora dominated by one- and two-word clips and assert aggregate edit count against the declared rounding rule.

## AR-010: Achieved-SNR enforcement omits real-audio edge cases

- Severity: High
- Affected requirement: R-002, R-008
- Affected behavior: PROJECT_PLAN §5 `domain.acoustic`, §8 I-012
- Affected invariant: I-012
- Failure scenario: Silent speech regions, near-silent clips, clipping after mixing, short donor audio, or resampling changes make the requested SNR undefined or materially different from the analytical gain target.
- Why current verification may miss it: Synthetic fixtures with nonzero stationary signals validate the formula but not the completed encoded files.
- Recommended correction: Define active-speech selection, zero-power handling, peak management, donor extension, and whether SNR is measured before or after final encoding. Quarantine or fail clips where the invariant is unattainable.
- Proposed verification: Decode completed real fixture outputs and measure achieved SNR for silence, low-level speech, clipped peaks, short noise, and each codec path.

## AR-011: WER normalization and decoding policy are unspecified

- Severity: High
- Affected requirement: R-004, R-007
- Affected behavior: PROJECT_PLAN §5 `pipeline.eval`, §10 eval
- Affected invariant: Missing
- Failure scenario: Two implementations use different case, punctuation, number, apostrophe, language-token, or special-token handling and produce materially different WER while both call `jiwer`.
- Why current verification may miss it: Hand-checked simple fixtures rarely exercise normalization or Whisper generation configuration.
- Recommended correction: Freeze transcript normalization and all decoding parameters in the manifest or a versioned evaluation protocol, and record its hash in every result.
- Proposed verification: Golden cases for punctuation, casing, contractions, numerals, empty hypotheses, special tokens, and explicit Whisper language/task settings.

## AR-012: Pool immutability and quarantine behavior conflict

- Severity: High
- Affected requirement: B-006, R-006, R-008
- Affected behavior: PROJECT_PLAN §3, §8 I-006, §9
- Affected invariant: I-006
- Failure scenario: A corrupt clip discovered in a completed pool must be quarantined while the pool is declared immutable. Moving it mutates the pool; merely copying it leaves downstream reference-only cells pointing at corrupt content. `chmod` does not prevent the owning process from restoring write permission.
- Why current verification may miss it: Digest-before/after tests exercise normal perturbation, not post-completion corruption and quarantine.
- Recommended correction: Quarantine before pool completion. After completion, verify content digests on read and treat corruption as an integrity failure requiring pool rebuild; do not mutate or shrink completed pools.
- Proposed verification: Corrupt a clip after `_COMPLETE`, then run perturbation and require deterministic integrity failure with no pool or cell mutation.

## AR-013: The proposed cut order violates Must requirements and retained invariants

- Severity: High
- Affected requirement: R-005, R-011, R-012; definition of done
- Affected behavior: PROJECT_PLAN §15
- Affected invariant: I-015
- Failure scenario: Cutting SVG violates Must-level R-005; cutting R-012 conflicts with the stated definition of done; cutting R-011 while retaining I-015 leaves an invariant requiring the removed alignment log; cutting diversity removes required scope.
- Why current verification may miss it: File-inventory and traceability tests can be edited alongside the cuts and remain green.
- Recommended correction: Limit unapproved cuts to R-013 and plan-added features. Treat every other cut as an explicit requirements revision with corresponding invariant and definition-of-done changes.
- Proposed verification: Add a static requirement-to-shipped-artifact contract independent of optional feature flags.

## AR-014: Babble donors and the zero-shot baseline add unrequired state and semantics

- Severity: Medium
- Affected requirement: None; plan additions D-01 and RSK-01
- Affected behavior: PROJECT_PLAN §1, §3, §17
- Affected invariant: I-011 and manifest authority under R-007
- Failure scenario: Babble adds donor partitioning and leakage rules; the zero-shot pseudo-cell adds an untrained, zero-hour row outside the declared grid. Both expand failure modes without satisfying a Must requirement.
- Why current verification may miss it: Tests can encode these additions as expected behavior, obscuring the required pipeline’s incomplete paths.
- Recommended correction: Start with one deterministic generated-noise family and omit the zero-shot pseudo-cell. Add either only after the required grid and analysis contract are proven.
- Proposed verification: The initial shipped manifest and result schema contain only required cells and no special-case analysis rows.

## AR-015: The public artifact omits its authoritative analysis input

- Severity: Medium
- Affected requirement: R-005; README Summary and definition of done
- Affected behavior: PROJECT_PLAN §3 authoritative state
- Affected invariant: I-018
- Failure scenario: `results/analysis/` is committed while `results/results.parquet` and authoritative row files are ignored. A reader can inspect figures but cannot regenerate the declared analysis from the public repository.
- Why current verification may miss it: MC-11 runs in the producer’s workspace where ignored result data still exists.
- Recommended correction: Publish an immutable release snapshot of the authoritative results dataset, with hashes and provenance, alongside each committed analysis output.
- Proposed verification: Clone only published artifacts into an empty workspace and regenerate all analysis outputs without access to ignored local files.

# 1. Blocking findings

- AR-001
- AR-002
- AR-003
- AR-004
- AR-005
- AR-006
- AR-007
- AR-008

# 2. Non-blocking findings

- AR-009
- AR-010
- AR-011
- AR-012
- AR-013
- AR-014
- AR-015

# 3. Recommended simplifications

- AR-013
- AR-014

# 4. Recommended implementation order

- AR-001
- AR-004
- AR-002
- AR-003
- AR-005
- AR-006
- AR-007
- AR-008
- AR-011
- AR-012
- AR-010
- AR-009
- AR-013
- AR-015
- AR-014

# 5. Overall assessment

- AR-001
- AR-002
- AR-003
- AR-004
- AR-005
- AR-006
- AR-007
- AR-008