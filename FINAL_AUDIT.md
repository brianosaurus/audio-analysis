### AUD-001

- ID: AUD-001
- Severity: Critical
- Evidence: `VERIFICATION_REPORT.md:10` states “the repository has zero commits”; `AUTOMATED_TEST_REPORT.md:214` states `git_sha` is `"unknown"`; `README.md:189` requires `HYPOTHESES.md` and `experiments.yaml` to be committed.
- Affected requirement or invariant: R-010, I-004, definition of done, publishability.
- Required correction: Create the release commit, verify real SHA provenance throughout artifacts, establish hypothesis commit ordering, and rerun MC-02, MC-12, DI-04, RG-04, and related provenance checks.
- Blocks completion: Yes.

### AUD-002

- ID: AUD-002
- Severity: Critical
- Evidence: `audio_data_value/adapters/results.py:162-163` commits the clip and row with two independent writes. A process interruption between them leaves an orphan clip; `audio_data_value/adapters/results.py:142-146` then refuses a non-force retry because either file exists, while `audio_data_value/adapters/results.py:167-168` considers only the row when deciding completion. `tests/test_integration_train_eval.py:281-298` merely inspects already completed outputs and performs no interruption. This contradicts the claimed atomic pair and resumability.
- Affected requirement or invariant: R-004, R-006, B-017, I-005, I-013.
- Required correction: Implement a recoverable pair-commit protocol or marker/staging directory that cannot expose half a key; make reruns repair orphaned pairs; add interruption injection between both commits and during forced replacement.
- Blocks completion: Yes.

### AUD-003

- ID: AUD-003
- Severity: Critical
- Evidence: `UPDATED_PROJECT_PLAN.md:346` says aggregate equality is “verified on read by `analyze`.” However, `audio_data_value/pipeline/analyze.py:527-551` pairs files and reads them without recomputing or comparing aggregate WER/CER/counts. `tests/test_results_substrate.py:141-163` verifies only a deliberately matching pair, so it cannot detect a mismatched row/clip pair.
- Affected requirement or invariant: I-024, R-004, R-005.
- Required correction: Recompute aggregate WER, CER, clip counts, and reference totals from every clip file during analysis and reject mismatches. Add a test that mutates one side of a pair.
- Blocks completion: Yes.

### AUD-004

- ID: AUD-004
- Severity: High
- Evidence: `experiments.yaml:140` and `experiments.yaml:144` declare `temperature: 0.0` and `condition_on_prev_tokens: false`. `audio_data_value/pipeline/evaluate.py:119-127` does not pass either value to `model.generate`. `tests/test_integration_train_eval.py:352-358` only confirms that the manifest-derived protocol hash was copied into rows; it never verifies the parameters used for decoding.
- Affected requirement or invariant: I-021, D-20, R-004.
- Required correction: Apply every declared decoding parameter at runtime and add an executable test capturing the exact `generate` arguments. The recorded protocol hash must represent actual decoding behavior.
- Blocks completion: Yes.

### AUD-005

- ID: AUD-005
- Severity: Critical
- Evidence: `audio_data_value/pipeline/train.py:191-195` calculates `steps_per_epoch` using a ceiling, but `audio_data_value/pipeline/train.py:247-280` carries incomplete gradient accumulation across loader passes and steps only when the global microbatch count is divisible by `grad_accum`. When batches per epoch are not divisible by accumulation, the loop processes more than the declared number of epochs. `tests/test_integration_train_eval.py:89-99` verifies only stored recipe hashes, not observed examples, epochs, or optimizer-step boundaries.
- Affected requirement or invariant: R-003, I-002, I-026, fixed-recipe comparability.
- Required correction: Flush partial accumulation correctly at each epoch boundary or calculate/run the schedule consistently with the declared epoch semantics. Add non-divisible batch-count tests that assert processed microbatches, optimizer steps, and epochs.
- Blocks completion: Yes.

### AUD-006

- ID: AUD-006
- Severity: High
- Evidence: `UPDATED_PROJECT_PLAN.md:38` and `audio_data_value/pipeline/analyze.py:124-125` promise every post-hoc artifact is stamped. Yet `audio_data_value/pipeline/analyze.py:582-586` writes dose-response, fit, and equivalence tables without any post-hoc field or stamp. `tests/test_integration_analyze.py:357-366` checks only the summary, verdict Markdown/Parquet, and published provenance.
- Affected requirement or invariant: B-018, I-025, D-19.
- Required correction: Stamp every table and backing dataset, as well as all independently distributable artifacts, or explicitly narrow and document the contract. Extend the test to inventory and inspect every generated artifact.
- Blocks completion: Yes.

### AUD-007

- ID: AUD-007
- Severity: High
- Evidence: `tests/test_integration_train_eval.py:226-242` claims active socket-blocked coverage of train, eval, and analyze, but lines 238-241 state that train and eval are already complete and exercise only skip paths. `tests/test_smoke_chain.py:31-46` runs active stages without a socket blocker. Thus active training and evaluation paths have no executable no-network verification.
- Affected requirement or invariant: I-014, offline-execution constraint, R-003, R-004.
- Required correction: Run unfinished train and eval units with sockets independently blocked, including model/processor loading and transcription.
- Blocks completion: Yes.

### AUD-008

- ID: AUD-008
- Severity: Medium
- Evidence: `DEFECTS.md:24-29` records that `results/.lock` can report an unidentified or stale holder. `audio_data_value/runtime/locks.py:46-52` reads holder metadata after lock acquisition has already failed, while the actual holder writes that metadata separately at lines 53-65. `tests/test_runtime.py:129-133` waits until the holder has written metadata, excluding the reported race.
- Affected requirement or invariant: R-006, B-010, I-027.
- Required correction: Make holder identity publication reliable for the acquired lock and add contention tests covering the acquisition-to-metadata race and stale contents.
- Blocks completion: No.

### AUD-009

- ID: AUD-009
- Severity: Medium
- Evidence: `README.md:75-76` still defines `eval` as appending to `results/results.parquet` and `analyze` as reading that file alone, while `README.md:328-358` defines per-key clip/row files as authoritative and `results.parquet` as analyze-only. `REQUIREMENTS_INTERPRETATION.md:4-5` additionally says no implementation exists, despite the implemented tree and completed reports.
- Affected requirement or invariant: R-004, R-005, interface documentation, definition of done.
- Required correction: Reconcile the authoritative requirements and usage documentation, clearly marking superseded contracts and removing stale pre-implementation statements.
- Blocks completion: No.

NOT READY