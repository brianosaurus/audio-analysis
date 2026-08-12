# Manual Release Checklist

Release candidate: __________  Commit: __________  Tester: Brian  Date: 08/12/2026

Priorities: P0 = release-blocking validity/reproducibility; P1 = required behavior or constraint; P2 = audit/presentation quality. Run destructive checks only in an isolated clone/workspace. Automated results are context only; no status below is inferred from them.

## 1. Smoke checks

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| SM-01 | P0 | R-009 | B-005 | I-014 | Fresh clone of the release commit; Python 3.11+; `ffmpeg`; dependencies installed; network disabled; no `.smoke/` | Run `audio-data-value prepare --smoke --device cpu && audio-data-value perturb --smoke --device cpu && audio-data-value train --smoke --device cpu && audio-data-value eval --smoke --device cpu && audio-data-value analyze --smoke --device cpu`; time the chain. | Exit 0; each stage prints `SMOKE OK`; total ≤900 s; every perturbation kind is represented; 30 paired result keys plus analysis/published artifacts exist under `.smoke/`; no network attempt occurs. | Full console log; wall time; `find .smoke -type f \| sort`; result-key count; network-blocker log. |  | NOT RUN |

## 2. User-visible behaviors

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| UV-01 | P1 | R-001, R-008 | B-001, B-014 | I-006, I-010 | Completed non-smoke `prepare`; release commit exists. | Run `audio-data-value prepare --manifest experiments.yaml` again without `--force`; compare the printed summary/footer with `data/pools/*/{qc.parquet,_COMPLETE}` and `data/stress/stress-snr5/`. | Completed units are skipped; summary names target/actual hours, clips, speakers, quarantine count and undefined-SNR count; footer agrees with markers; no completed output changes. | Console log; before/after SHA-256 inventory; summary-to-Parquet/marker reconciliation. |  | NOT RUN |
| UV-02 | P1 | R-005, R-012 | B-022 | I-018, I-020 | Representative non-smoke analysis containing fitted and pointwise axes. | Open every PNG and SVG at 800 px and in greyscale; inspect `summary.md`, dose-response, fit, equivalence and verdict tables against backing Parquet. | Axes/units are labelled; CIs and legends are distinguishable; text is unclipped; PNG/SVG convey the same data; table values match plots; caveats and `out_of_support` states are visible. | Screenshots/contact sheet; reviewer notes; sampled plot-to-Parquet comparisons. |  | NOT RUN |
| UV-03 | P1 | R-005 | B-004 | I-024, I-027 | Isolated result workspace with one known row+clip key removed. | Run `audio-data-value analyze --manifest experiments.yaml`; record exit; compare the removed key with console and `summary.md`; inspect tables for interpolation. | Exit 0 with warning; exact missing key is listed; existing outputs are regenerated; no value is fabricated; dependent unsupported fits/verdicts are identified. | Console/exit log; missing-key record; relevant table excerpts. |  | NOT RUN |
| UV-04 | P1 | R-010 | B-014, B-017 | I-023 | Committed, clean release tree and a completed non-smoke eval. | Compare `git rev-parse HEAD`, manifest/hypotheses/recipe/protocol hashes, selected `_COMPLETE` files, one result row and stage footers; harmlessly dirty an isolated copy and run a smoke stage. | A real git SHA, hashes, seeds, versions, device and timing agree across applicable artifacts; dirty tree is suffixed `-dirty`; no value is `unknown`. | Commands/output; decoded markers/row; clean/dirty footer comparison. |  | NOT RUN |

## 3. Domain invariants

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| DI-01 | P0 | R-001, R-002 | B-001, B-011 | I-001, I-006, I-010, I-019, I-022 | Completed pools, stress set and at least one instance per axis. | Reconcile clip IDs/source paths across pool/instance and dev/test/stress manifests; verify q5⊂q10⊂q25⊂q50 as ordered prefixes; hash pools before and after perturbing every axis. | No dev/test/stress clip enters training; stress derives only from test-clean; quantity pools are exact prefixes; `perturb` changes no pool byte. | ID-set/prefix report; source-path sample; pool hash inventory. |  | NOT RUN |
| DI-02 | P0 | R-002, R-011 | B-011 | I-015 | Completed non-smoke label-noise instances at 5%, 10%, 20%, including three 25 h replicates. | Randomly select 20 clips stratified by rate/replicate; replay each alignment from original to corrupted transcript and reverse-audit it; independently count instance words and edits. | Every alignment reconstructs exactly; each instance has `round(rate × total_words)` edits; rate is within ±0.5 pp where attainable, otherwise within one integral edit; operation kinds match declared weights. | Selection seed/list; replay worksheet; per-instance totals. |  | NOT RUN |
| DI-03 | P0 | R-002, R-008 | B-011 | I-012 | Completed non-smoke `snr5` instance; independent SNR implementation. | Decode 10 files spanning normal, low-level and peak-scaled cases; independently apply D-23 framing and calculate achieved SNR; reconcile flags with `qc.parquet`. | Every defined clip is within ±1 dB of 5 dB; undefined clips are unmixed, flagged and counted; peak scaling preserves SNR; QC agrees within measurement precision. | Independent script/version; clip list; measurements; QC comparison. |  | NOT RUN |
| DI-04 | P0 | R-012 | B-018 | I-004, I-025 | Committed history with published rows/analysis; isolated clone. | Verify manifest blob hash = SHA-256 of committed `HYPOTHESES.md` = every published row hash; verify its commit predates results; edit it, run `analyze`, then `analyze --post-hoc`. | Hashes/order agree; normal analyze exits 2 and writes no analysis; post-hoc exits 0 and stamps every table, figure, summary and snapshot provenance. | Hash commands; `git log --follow`; both logs; artifact-wide stamp inventory. |  | NOT RUN |
| DI-05 | P1 | R-002, R-010 | B-011, B-017 | I-023 | `label_noise-ln20-25h-89bca2d5` r0/r1/r2 built through eval. | Compare instance, run, lock, checkpoint and result paths; diff `transcripts.jsonl`; decode marker/row seeds as unsigned integers. | Paths never collide; transcript realizations and seeds differ; each result key preserves its exact replicate seeds. | Path inventory; transcript diffs; marker/Parquet seed table. |  | NOT RUN |

## 4. Boundary conditions

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| BC-01 | P1 | R-001, R-007 | B-009 | I-019 | Isolated manifest/workspace copied from smoke configuration. | Set a pool’s requested hours above capacity for its speaker filter; run `prepare`; inspect target pool. | Exit 2 before materialization; message names manifest location, requested/achievable hours and speakers; no pool or `_COMPLETE` exists. | Manifest diff; console/exit log; target listing. |  | NOT RUN |
| BC-02 | P1 | R-005, R-007 | B-021 | I-021 | Isolated manifest/workspace. | Change a `fit: powerlaw` axis to two distinct hour levels; invoke any subcommand with that manifest. | Exit 2 at manifest load; message names axis, supplied hours and minimum three; workspace unchanged. | Manifest diff; console/exit log; workspace inventory. |  | NOT RUN |
| BC-03 | P1 | R-005 | B-004 | I-018 | Inputs whose degraded WER lies outside clean-curve support. | Run `analyze`; inspect `clean_hour_equivalence.{csv,parquet}` and figures for affected acoustic/diversity rows. | No extrapolated equivalence is emitted; row is `out_of_support` with bound; primary pointwise contrast remains available. | Relevant rows and figure annotation. |  | NOT RUN |

## 5. Invalid input

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| IV-01 | P1 | R-007 | B-007, B-021 | I-016 | Four isolated copies of `experiments.smoke.yaml`; empty workspace roots. | Separately introduce a wrong scalar type, out-of-range rate, unknown key and one-hour `powerlaw`; run `prepare --manifest <copy>` for each. | Each exits 2 before writes, without traceback, and identifies exact field path, received value and expectation. | Four diffs; four logs/exit codes; workspace inventories. |  | NOT RUN |

## 6. Failure paths

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| FP-01 | P1 | R-003, R-004 | B-002, B-012 | I-016 | Smoke workspace prepared but not perturbed; another perturbed but not trained. | Run targeted `train`; paste its suggested perturb command verbatim and retry. Separately run `eval` without checkpoint; paste its suggested train command and retry. | Guards exit 2, name exact missing paths and create no premature outputs; suggested commands run verbatim and unblock originals. | Commands, exits, messages, directory listings. |  | NOT RUN |
| FP-02 | P0 | R-002 | B-019 | I-006, I-022 | Isolated completed pool and dependent cell. | Make one pool clip writable, flip one byte, hash pool/quarantine/cell trees, run targeted `perturb`, then re-hash. | Exit 1 naming clip, expected/actual digests, pool and rebuild command; no re-quarantine or pool shrink; dependent unit lacks `_COMPLETE`. | Injected-file details; log/exit; before/after hashes. |  | NOT RUN |
| FP-03 | P1 | R-003 | B-013 | I-016 | Host without CUDA; isolated workspace. | Run targeted smoke `train --device cuda`; inspect outputs. | Exit 2; available devices named; no CPU/MPS fallback; no run output created. | Device inventory; console/exit log; target listing. |  | NOT RUN |
| FP-04 | P1 | R-006 | B-008 | I-008, I-009 | Completed isolated smoke unit. | Change one experiment-affecting field; rerun owning stage without `--force`; compare bytes; then use `--force` after recording the named target. | First run exits 2 naming unit, old/new hashes and `--force`; output untouched. Forced run rebuilds only the named unit with marker written last. | Manifest diff; logs; pre/refusal/post-force hashes and marker times. |  | NOT RUN |
| FP-05 | P1 | R-006 | B-010 | I-016, I-027 | Two shells; isolated workspace; deliberately long stage. | Start one invocation; while its unit lock is held, start the same invocation. Repeat with `analyze` while `results/.lock` is held. | Second invocation immediately exits 2 naming PID, host and lock path; first is unaffected; no duplicate/interleaved result appears. | Both logs; lock contents; final key inventory. |  | NOT RUN |

## 7. Full-stack integration

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| FS-01 | P0 | R-001–R-005, R-008, R-010, R-013 | B-001, B-011, B-016, B-017, B-022 | I-001, I-002, I-005, I-012–I-014, I-021, I-024, I-026–I-027 | Official data prepared and model cached; 16 GB NVIDIA GPU; ≥25 h pool; `ffmpeg`; clean commit. | Run `perturb`, `train` and `eval` for `acoustic-snr5-25h-9e9adc52` r0, then `analyze`, using `experiments.yaml` and CUDA; monitor GPU/network; reconcile outputs. | Full fine-tune completes under frozen recipe; peak VRAM <16 GB; no network during train/eval/analyze; only last checkpoint remains; three result pairs agree with aggregates/provenance; partial analysis lists other missing keys and publishes consumed inputs. | Logs/timings; `nvidia-smi` trace; network trace; checkpoint inventory; row/clip reconciliation; analysis/snapshot inventory. |  | NOT RUN |

## 8. Restart and recovery

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| RR-01 | P0 | R-003, R-006 | B-003 | I-008, I-009 | Real GPU run not complete; another completed run available for skip observation. | Start targeted `train`, send SIGKILL after training begins, inspect marker/checkpoint validity, then rerun the exact command. | Killed unit has no `_COMPLETE`; rerun resumes from valid checkpoint or explicitly restarts cleanly; reaches planned steps under same recipe/seeds; completed runs skip one line each. | Pre-kill/rerun logs; signal/time; marker/checkpoint/ledger state; seed/recipe comparison. |  | NOT RUN |
| RR-02 | P0 | R-004, R-006 | B-017 | I-005, I-008, I-013 | Completed checkpoint and no result for one test set. | Start eval and SIGKILL before pair commit; inspect both key paths; rerun exact eval; run once more. | Interrupted key is not consumable as complete; any orphan is named/excluded; rerun creates one matching pair; third run skips without byte changes. | Kill timing/log; staged file/hash inventories; final aggregate reconciliation. |  | NOT RUN |

## 9. Requirements not covered by automated tests

Specific environment/human gaps remain even though every requirement identifier has automated coverage.

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| NA-01 | P0 | R-001 | B-001 | I-003, I-006 | Network; ≥10 GB free; isolated clone; OpenSLR checksum page reachable. | Compare every manifest MD5 with `checksum_source_url`; run non-smoke `prepare` through `dev-clean`; corrupt one byte in an isolated archive copy and rerun against it. | Published values match; genuine archive verifies/extracts; corrupt archive exits 1 naming file, expected/actual MD5 and source URL; no dependent pool is complete; partial data is cleaned. | Dated checksum-page capture; MD5 output; success/failure logs; cleanup listing. |  | NOT RUN |
| NA-02 | P0 | R-003 | B-020 | I-002, I-026 | 16 GB CUDA GPU and real 25 h run. | During FS-01 record peak allocated/reserved VRAM and resolved recipe; if genuine OOM occurs, inspect cleanup/messages and do not alter recipe or retry under the same experiment hash. | Run fits below 16 GB; or OOM exits 1 naming OOM, resolved recipe/hash, removes partial run/marker/result and performs no fallback. | VRAM trace; recipe/hash; OOM log and inventory if applicable. |  | NOT RUN |
| NA-03 | P1 | R-006 | B-016 | — | Full grid, or defensible extrapolation from unique 25 h/50 h artifact classes. | Run `du -sk data runs results`; verify only last checkpoints remain; if extrapolating, itemize raw, reference-only, acoustic, checkpoint and result multipliers for all 35 runs. | Measured or conservative projected total ≤120 GB; no intermediate checkpoint; assumptions/margin explicit. | `du` output; checkpoint list; calculation sheet. |  | NOT RUN |

## 10. Regression checks

| Check ID | Priority | Related requirement | Related behavior | Related invariant | Prerequisites | Exact action | Expected result | Evidence to capture | Actual result | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| RG-01 | P1 | R-006 | B-003, B-011 | I-003, I-007, I-013 | Completed smoke workspace and SHA-256 inventory. | Rerun all smoke commands with `--workers 1`, then prepare/perturb with `--workers 4`; compare normalized output hashes and result bytes. | Complete units skip or reproduce deterministically; worker count changes no substantive bytes; no result key is rewritten or duplicated. | Before/after normalized hashes; skip logs; key counts. |  | NOT RUN |
| RG-02 | P0 | R-005 | B-022 | I-018, I-020 | Committed real `results/published/`; fresh clone without working results/analysis. | Restore only published row/clip inputs to documented regeneration locations; run `analyze`; compare backing Parquet/checksums and visually compare figures. | Analysis regenerates without other local state; backing Parquet is byte-identical; figure data/appearance is equivalent; snapshot checksums/counts reconcile. | Fresh-clone log; inventory; SHA-256 comparison; visual diff. |  | NOT RUN |
| RG-03 | P1 | R-002 | B-011 | I-003, I-012 | Fixed OS/arch/Python/libsndfile/ffmpeg tuple; isolated MP3 and ds8k instances. | Record encoder versions; force-rebuild each instance twice with identical manifest/replicate; compare normalized audio/QC/marker digests. | Rebuilds are byte-reproducible on the tuple; MP3 is 32 kbps; resample path is 16k→8k→16k; encoder versions recorded. | Version output; media probes; digest comparison. |  | NOT RUN |
| RG-04 | P1 | R-009 | B-005 | I-017, I-020 | Fresh clone of committed candidate. | Scan tracked files for credentials and host-absolute paths; verify LICENSE, NOTICE and fixture attribution; verify published artifacts are tracked; install from README and execute SM-01. | No secrets/host paths; licensing present; analysis/published outputs are trackable; documented install/smoke commands work unchanged. | Scan results; `git ls-files`; license excerpts; install/smoke log. |  | NOT RUN |

## Traceability matrix

| Requirement / constraint | Manual checks | Behaviors | Invariants |
|---|---|---|---|
| R-001 | UV-01, DI-01, BC-01, FS-01, NA-01 | B-001, B-009 | I-001, I-003, I-006, I-010, I-019, I-022 |
| R-002 | DI-01, DI-02, DI-03, DI-05, FP-02, FS-01, RG-03 | B-011, B-019 | I-003, I-006, I-007, I-012, I-015, I-022, I-023 |
| R-003 | FP-01, FP-03, FS-01, RR-01, NA-02 | B-002, B-003, B-013, B-016, B-020 | I-002, I-008, I-014, I-023, I-026 |
| R-004 | FP-01, FS-01, RR-02 | B-012, B-017 | I-005, I-010, I-013, I-021, I-024 |
| R-005 | UV-02, UV-03, BC-03, FS-01, RG-02 | B-004, B-022, B-023 | I-018, I-020, I-021, I-024, I-025, I-027 |
| R-006 | UV-01, FP-04, FP-05, RR-01, RR-02, RG-01 | B-003, B-008, B-010, B-011, B-017 | I-008, I-009, I-013, I-027 |
| R-007 | BC-01, BC-02, IV-01, FP-04 | B-007, B-008, B-009, B-021 | I-002, I-009, I-021, I-025, I-026 |
| R-008 | UV-01, DI-03, FS-01 | B-001, B-006, B-011 | I-012, I-022 |
| R-009 | SM-01, RG-04 | B-005 | I-014, I-017 |
| R-010 | UV-04, DI-05, FS-01 | B-014, B-017 | I-021, I-023 |
| R-011 | DI-02 | B-011 | I-015 |
| R-012 | UV-02, DI-04 | B-015, B-018 | I-004, I-025 |
| R-013 | FS-01 | B-014, B-016 | I-023 |
| Offline execution | SM-01, FS-01 | B-005 | I-014 |
| 16 GB VRAM | FS-01, NA-02 | B-020 | I-002, I-026 |
| ≤120 GB disk | NA-03 | B-016 | — |
| Publishability | DI-04, RG-02, RG-04 | B-022 | I-004, I-017, I-020, I-025 |
| Human-only presentation/audit | UV-02, DI-02, DI-03 | B-011, B-022 | I-012, I-015, I-018 |