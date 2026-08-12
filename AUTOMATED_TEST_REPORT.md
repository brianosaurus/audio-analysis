# AUTOMATED_TEST_REPORT.md

Owner: Claude. Stage 5 of `CLAUDE.md`. Every command below was executed in this
session; nothing is reported as passing that was not run.

- Repository: this working tree, branch `main`, no commits yet (`git rev-parse
  HEAD` fails — see "Unresolved warnings"). No absolute local path is recorded
  in this file, per I-017.
- Interpreter: CPython 3.12.9 in `.venv`. Platform: macOS (Darwin 25.5.0),
  arm64. Torch device used by the suite: `cpu`; the shipped smoke chain resolved
  `auto` → `mps`.
- Test command prefix: `.venv/bin/python -m pytest`.
- Totals: **215 tests collected, 213 passed, 2 skipped, 0 failed**, 123 s.

---

## 1. Summary

| # | Check | Command | Exit | Result |
|---|---|---|---|---|
| 1 | Formatting | `ruff format --check .` | 0 | **PASS** |
| 2 | Linting | `ruff check .` | 0 | **PASS** |
| 3 | Type checking | `mypy` (strict, `audio_data_value/`) | 0 | **PASS** |
| 4 | Full test suite | `pytest -q` | 0 | **PASS** (213 passed, 2 skipped) |
| 5 | Fast subset | `pytest -q -m "not slow"` | 0 | **PASS** (156 passed, 1 skipped) |
| 6 | Startup smoke chain | five `audio-data-value … --smoke` calls | 0 | **PASS** (`SMOKE OK` ×5, 33.7 s) |
| 7 | Compilation | n/a — pure Python; covered by #3 | — | **N/A** (see §5) |
| 8 | Frontend build | n/a — no frontend (README non-goal) | — | **N/A** (see §5) |
| 9 | Backend startup | n/a — no server; #6 is the startup check | — | **N/A** (see §5) |

---

## 2. Static checks

### 2.1 Formatting — PASS

```
$ .venv/bin/ruff format --check .
74 files already formatted
exit=0
```

### 2.2 Linting — PASS

```
$ .venv/bin/ruff check .
All checks passed!
exit=0
```

Rule set from `pyproject.toml`: `E, F, I, UP, B, SIM, N, RUF`, line length 100,
target `py311`, with `B008, SIM108, RUF001` ignored and `E501` relaxed under
`tests/`. No rule was disabled and no `noqa` was added to reach this state; the
50 findings present at the start of the session were fixed in the code (details
in `IMPLEMENTATION_NOTES.md` DEV-3).

### 2.3 Type checking — PASS

```
$ .venv/bin/mypy
Success: no issues found in 39 source files
exit=0
```

`mypy` runs `strict = True` over `audio_data_value/` (`files` in
`pyproject.toml`). The 34 errors present at the start of the session were fixed
by narrowing at the boundary (`domain/coerce.py`) and by pinning the Parquet
schemas, not by adding `ignore` directives; one pre-existing
`# type: ignore[index]` (`train.py`) and one pre-existing
`# type: ignore[arg-type]` (`text.py:config_from_manifest`) were **removed** as
part of that work — the second by narrowing the value instead of asserting it.
Six `# type: ignore` comments remain, all pre-existing: five at duck-typed
third-party boundaries (`train.py:115`, `evaluate.py:112/119/128`,
`corpus.py:125`) and one at `text.py:97`.

Not run against `tests/` — `pyproject.toml` scopes `mypy` to the package, which
is what the README's verification section asks for.

---

## 3. Test suite

### 3.1 Full run — PASS

```
$ .venv/bin/python -m pytest -q
........................................................................ [ 33%]
.................................................s...................... [ 66%]
......................................s................................  [100%]
213 passed, 2 skipped in 123.38s (0:02:03)
exit=0
```

The suite performs no network I/O and downloads no corpus: every test reads the
vendored fixtures (`fixtures/librispeech-mini/`, `fixtures/tiny-whisper/`) per
D-12, and `tests/conftest.py` provides a socket-blocking fixture used to assert
I-014.

Wall clock is 123 s of which the smoke chain is 83 s; the remaining tiers run in
~40 s, inside the plan's "< 120 s on CPU excluding the smoke chain" target (§14).

### 3.2 Fast subset — PASS

```
$ .venv/bin/python -m pytest -q -m "not slow"
156 passed, 1 skipped, 58 deselected in 3.64s
exit=0
```

### 3.3 Per-file results

All commands `.venv/bin/python -m pytest <file> -q`; all exit 0.

| File | Tier (§14) | Result |
|---|---|---|
| `tests/test_manifest.py` | Unit | 23 passed in 0.66 s |
| `tests/test_runtime.py` | Unit | 17 passed in 3.00 s |
| `tests/test_results_substrate.py` | Contract | 10 passed in 0.94 s |
| `tests/test_domain_pools.py` | Unit + property | 7 passed in 0.18 s |
| `tests/test_domain_labelnoise.py` | Unit + property | 9 passed in 0.25 s |
| `tests/test_domain_acoustic_qc.py` | Unit + property | 20 passed in 0.19 s |
| `tests/test_domain_text.py` | Unit (golden cases) | 16 passed in 0.11 s |
| `tests/test_domain_stats.py` | Unit | 17 passed in 0.12 s |
| `tests/test_contract.py` | Contract | 23 passed in 1.47 s |
| `tests/test_repo_hygiene.py` | Repo hygiene | 14 passed, 1 skipped in 0.77 s |
| `tests/test_integration_prepare.py` | Integration | 11 passed, 1 skipped in 9.89 s |
| `tests/test_integration_perturb.py` | Integration | 9 passed in 10.00 s |
| `tests/test_integration_train_eval.py` | Integration | 18 passed in 13.67 s |
| `tests/test_integration_analyze.py` | Integration | 15 passed in 28.39 s |
| `tests/test_smoke_chain.py` | Smoke chain | 4 passed in 83.28 s |

### 3.4 Property-based tests — PASS

Run as part of §3.1 via `hypothesis`: corpus label-noise rate over
rates ∈ [0, 0.5] × corpora including 1- and 2-word clips (I-015a), alignment
replay for any input (I-015b), SNR accuracy over targets ∈ [0, 30] dB with
`snr_undefined` for zero-power inputs (I-012), pool ordering totality/nesting/
speaker balance (I-019), and `derive_seed` order-independence (I-007).

### 3.5 Skipped tests (2) — both conditional by design, neither a masked failure

| Test | Reason |
|---|---|
| `test_integration_prepare.py::test_donor_disjoint` | I-011 is conditional on a declared `babble` level; D-01 keeps babble out of the v1 manifest. The skip is taken *after* asserting `data/noise_donor/` does not exist, and `test_babble_absent_in_v1` asserts the condition. |
| `test_repo_hygiene.py::test_published_snapshot_size` | No `results/published/` is committed yet, because the full non-smoke grid is a stretch goal (D-05). Activates automatically once a snapshot exists. |

### 3.6 Structural tests were mutation-checked

Three tests assert the absence of something and would be worthless if they could
not fail. Each was verified by injecting a violation, observing the failure, and
restoring the file:

| Test | Injected violation | Caught |
|---|---|---|
| `test_no_params_in_code` | `lr = 3.0e-4` in `pipeline/train.py` | yes |
| `test_domain_is_pure` | `import torch` in `domain/qc.py` | yes |
| `test_no_module_level_global_rng` | `_x = np.random.rand(3)` in `domain/qc.py` | yes, after the regex was fixed (see `IMPLEMENTATION_NOTES.md` D-F3) |

---

## 4. Startup smoke test — PASS

The exact chain the README documents and R-009/B-005 require, from a clean
workspace, on this machine, offline:

```
$ rm -rf .smoke && \
  audio-data-value prepare --smoke && audio-data-value perturb --smoke && \
  audio-data-value train --smoke && audio-data-value eval --smoke && \
  audio-data-value analyze --smoke
SMOKE OK  stage=prepare  seconds=0.30
SMOKE OK  stage=perturb  seconds=1.85
SMOKE OK  stage=train  seconds=8.42
SMOKE OK  stage=eval  seconds=11.31
SMOKE OK  stage=analyze  seconds=2.28
consumed 30 result rows over 30 keys
power-law fits: 3   hypothesis verdicts: 4
exit=0        total wall clock 33.7 s
```

R-009's budget is ≤ 15 min on CPU; the chain takes **33.7 s** (device resolved
`auto` → `mps`; the in-suite subprocess run of the same chain on `cpu` took
39.7 s — `prepare` 2.7 s, `perturb` 4.1 s, `train` 12.5 s, `eval` 15.9 s,
`analyze` 4.4 s). `test_smoke_chain` asserts the chain under a 900 s timeout and
additionally asserts that the artifacts the definition of done names were
produced; `test_smoke_chain_is_resumable` asserts a second full pass rewrites no
completed result key (I-013).

The smoke grid ran 10 runs (9 trained + 1 zero-shot) × 3 test sets = 30 result
rows, exercising every perturbation type (label noise, SNR mixing, 32 kbps MP3,
8 kHz round trip, speaker diversity) as R-009 requires.

**WERs in the smoke grid are 1.0 across the board and that is expected**: the
smoke model is a deliberately tiny randomly-initialised Whisper architecture
trained for one step on 48 s of audio. The smoke chain proves the pipeline, not
any scientific result.

---

## 5. Checks not applicable

| Plan/prompt check | Why not applicable |
|---|---|
| Compilation step | The project is pure Python with no build step and no compiled extension. `mypy --strict` (#3) plus import of every module during collection is the equivalent static gate; `pytest --collect-only` imports all 39 source modules. |
| Frontend build | There is no frontend. "No serving API, web UI, or dashboard; outputs are files" is an explicit README non-goal (§19). |
| Backend startup check | There is no server. The CLI is the entry point and §4 is its startup check; `test_entry_point_runs` additionally asserts `python -m audio_data_value.cli --version` exits 0. |
| Real download + published-MD5 comparison | Requires network and 7.3 GB (MC-03, RSK-10). The adapter is exercised against a local fixture path in CI; the real OpenSLR path is manual by plan design. |
| GPU / VRAM ceiling | MC-06. No CUDA device is present; `test_oom_no_fallback` covers B-020's behaviour but VRAM is not simulable (§16 says so explicitly). |

---

## 6. Unresolved warnings

1. **`git_sha` is the literal string `unknown`.** The repository has no commits,
   so `git rev-parse HEAD` fails and `runtime.provenance` degrades to `unknown`
   instead of crashing. Markers, result rows, and the printed footer agree on
   that value, so `test_provenance` passes — but R-010's intent (a real SHA) and
   **MC-02 are not satisfied until the tree is committed**, and MC-02 must be
   re-run afterwards.
2. **Library warnings during `train`/`eval`** (suppressed in `pytest` by
   `filterwarnings`, visible in the smoke chain): `transformers` reports
   `generation_config` defaults being modified for the fixture model, a missing
   attention mask because the tiny fixture's pad token equals its eos token, and
   custom logits processors taking precedence. All three originate in the
   fixture model's minimal config, not in pipeline code, and none appear for a
   real `whisper-small`. Not silenced in the package.
3. **`hypothesis` emitted no health-check warnings**, and no test was marked
   `xfail` or `skip` other than the two conditional skips in §3.5.
4. **`pyproject.toml` sets `filterwarnings = ["ignore::DeprecationWarning",
   "ignore::UserWarning"]`** (pre-existing). This is broad: a genuine
   deprecation in our own code would be hidden. Not changed in this session
   because narrowing it is a config change outside the approved plan, but it is
   worth a follow-up.

---

## 7. Requirement coverage

Every requirement has at least one executed automated check. "Manual only"
entries are the ones §14 lists as not automatable.

| Req | Automated coverage (all executed, all passing) | Still manual |
|---|---|---|
| R-001 | `test_prepare_integration`, `test_pools_capacity_refuses_an_over_asking_manifest`, `test_pool_nesting_on_disk`, `test_pool_prefix_stability`, `test_determinism`, `test_pool_immutable`, `test_pool_corruption_after_complete`, `test_checksum_provenance_fields`, `test_donor_disjoint` (skipped, conditional) | MC-03 real download + published-MD5 comparison |
| R-002 | `test_perturb_integration`, `test_order_independence`, `test_replicate_isolation`, `test_snr_post_decode`, `test_snr_undefined_clips_are_flagged_and_counted`, `test_labelnoise_instance_dose_and_alignment`, `test_quarantine`, `test_reference_only_instances_materialise_no_audio` | MC-04 audibility, MC-15 independent SNR measurement |
| R-003 | `test_train_guard`, `test_guard_message_is_runnable`, `test_recipe_identical`, `test_no_runtime_recipe_override`, `test_oom_no_fallback`, `test_resume_all_stages`, `test_checkpoint_pruning_and_ledger`, `test_offline` | MC-06 GPU run and VRAM ceiling, MC-07 kill/resume under load |
| R-004 | `test_eval_guard`, `test_eval_atomicity`, `test_results_append_only_refuses_a_rewrite`, `test_results_schema`, `test_clip_results_schema`, `test_aggregate_matches_clips`, `test_eval_protocol_hash`, `test_wer_fixtures`, normalisation golden cases, `test_zeroshot_needs_no_checkpoint` | — |
| R-005 | `test_analyze_writes_every_required_artifact`, `test_analyze_pure`, `test_regenerate_from_published`, `test_bootstrap_from_real_eval`, `test_published_snapshot`, `test_analyze_missing_runs`, `test_analyze_rejects_mixed_protocols`, `test_powerlaw_fit_recovers_an_analytically_known_curve`, `test_equivalence_reports_out_of_support_instead_of_extrapolating`, `test_manifest_fit_support` | MC-08 figure legibility, MC-11 regeneration from a clean clone, MC-13 snapshot honesty on real data |
| R-006 | `test_prepare_is_resumable_and_skips_complete_units`, `test_perturb_rebuilds_an_interrupted_instance`, `test_resume_all_stages`, `test_drift`, `test_marker_protocol_writes_last`, `test_interrupted_unit_is_rebuilt_not_trusted`, `test_smoke_chain_is_resumable` | MC-07 |
| R-007 | `test_manifest_validation_matrix`, `test_manifest_validation_reports_the_field_path`, `test_manifest_fit_support`, `test_shipped_manifest_valid` (both manifests), `test_no_params_in_code`, `test_babble_absent_in_v1`, `test_shipped_grid_matches_the_approved_plan` | MC-01 wording review |
| R-008 | `test_qc_metrics_on_a_known_signal`, `test_qc_schema_is_stable`, `test_prepare_integration` (pool QC), `test_perturb_integration` (instance QC), `test_quarantine`, `test_snr_post_decode` | MC-04, MC-15 |
| R-009 | `test_smoke_chain` (≤ 900 s asserted; 83 s actual), plus the §4 chain run by hand | MC-10 fresh-clone publishability |
| R-010 | `test_provenance`, `test_results_schema`, `test_marker_records_seeds_and_platform`, `test_row_schema_pins_seed_precision` | **MC-02 blocked** until the tree is committed (§6.1) |
| R-011 | `test_labelnoise_instance_dose_and_alignment`, `test_alignment_replay_property`, `test_alignment_replay_reconstructs_both_transcripts` | MC-05 20-clip reading audit |
| R-012 | `test_verdict_rule_truth_table`, `test_bootstrap_from_real_eval`, `test_hypotheses_binding`, `test_hypotheses_readonly`, `test_analyze_no_hypotheses`, `test_analyze_unparseable_hypotheses`, `test_hypotheses_binding_is_intact`, `test_hypotheses_parse_and_map_to_manifest_axes`, `test_root_hypotheses_covers_every_fittable_axis`, `test_negligible_flag_separates_statistical_from_practical_significance` | MC-12 commit-order inspection (needs commits) |
| R-013 | `test_ledger_schema`, `test_checkpoint_pruning_and_ledger` | MC-06 |
| Offline | `test_offline` (socket-blocked `train`/`eval`/`analyze`) | MC-10 |
| Publishable | `test_publishable_has_no_credentials`, `test_publishable_has_no_absolute_local_paths`, `test_licences_and_attribution_are_present`, `test_gitignore_protects_workspace_but_not_published`, `test_readme_documents_every_subcommand`, `test_required_artifact_contract` | MC-10 fresh clone |
| ≤ 120 GB disk | `test_checkpoint_pruning_and_ledger` | MC-09 measurement on the real grid |
| 16 GB VRAM | `test_oom_no_fallback` (behavioural only) | MC-06 |

### 7.1 Untested requirements

**None at the requirement level** — every R-001…R-013 row above has at least one
executed automated check. What remains untested is *specific to environments this
machine does not have*, and each is a manual check the plan already assigns:

- the real OpenSLR download and its published-MD5 comparison (MC-03) — CI runs
  against a local fixture path only;
- GPU execution, the 16 GB VRAM ceiling, and a real OOM (MC-06) — no CUDA device;
- the full non-smoke grid's disk footprint (MC-09) and any real scientific result
  — the grid was not executed (D-05 stretch goal);
- figure legibility (MC-08) and the label-noise reading audit (MC-05) — human
  judgement by design;
- MC-02 and MC-12, which need a committed history (§6.1).

### 7.2 Invariant coverage

I-001 … I-027 each have at least one executed test. Two carry qualifications
recorded in `IMPLEMENTATION_NOTES.md`: **I-003** is verified with the workspace
root factored out of manifest paths (DEV-2), and **I-015(a)** is verified as the
exact edit budget plus the ±0.5 pp bound where arithmetically attainable
(DEV-1). **I-011** is conditional and its test skips by design (§3.5).
