# VERIFICATION_REPORT.md

Owner: Claude. Stage 7 of `CLAUDE.md`. Executed against `MANUAL_CHECKLIST.md`
in this working tree (uncommitted — see the environment note below) on
2026-08-11/12.

Environment actually available in this session, checked before running
anything:

- `git rev-parse HEAD` → `fatal: ambiguous argument 'HEAD'` — **the repository
  has zero commits.** `git ls-files` returns 0 paths. Every check whose
  prerequisite is "committed", "tracked", or "fresh clone of the release
  commit" is consequently **BLOCKED**, not skipped — the underlying artifact
  (a real git SHA, a tracked file set) does not exist yet, independent of this
  checklist. This is the same gap `AUTOMATED_TEST_REPORT.md` §6.1 already
  recorded.
- `torch.cuda.is_available()` → `False`; `torch.backends.mps.is_available()`
  → `True`. This machine has no CUDA device, only Apple MPS/CPU. Every check
  requiring "16 GB NVIDIA GPU" / "CUDA" is **BLOCKED** — no substitute device
  satisfies the prerequisite.
- Network reachable (`curl` to openslr.org → `200`), but no non-smoke corpus
  is downloaded and none of `data/`, `runs/`, `results/` exist in the working
  tree. Downloading real LibriSpeech splits (hundreds of MB–GB) was not
  performed without separate confirmation, since it is a real, outward-facing,
  non-trivial resource commitment this checklist run was not explicitly asked
  to make; checks that need it are marked BLOCKED with that reason.
- No `results/published/` exists in the working tree, so any check requiring
  a committed published snapshot is BLOCKED.

Given the above, checks were executed wherever their actual prerequisite is
met using isolated, disposable manifests derived from `experiments.smoke.yaml`
(each pointed at its own `/tmp/mc/*` workspace, never the repo's own
`.smoke/`), run with `--device cpu` or the specific device a check calls for.
All temporary manifests and workspaces were removed after use; the repo
working tree is unmodified other than this report and `DEFECTS.md`.

Independent checks were run concurrently (SM-01, IV-01 a–d, BC-01, BC-02,
FP-03 in one batch); checks touching a shared workspace, lock, or a stage that
depends on another check's output were serialized (FP-01, FP-02, FP-04, FP-05,
RG-01, RG-03).

---

## 1. Smoke checks

| Check ID | Action performed | Expected | Actual | Evidence | Status |
|---|---|---|---|---|---|
| SM-01 | Fresh isolated workspace (`/tmp/mc/sm01`), no prior `.smoke`; ran `prepare→perturb→train→eval→analyze --device cpu` on a private copy of `experiments.smoke.yaml`. | Exit 0; every stage OK; ≤900 s; every perturbation kind present; 30 paired keys; no network. | Exit 0 all stages; chain completed; every axis (label_noise, acoustic×3, diversity×2, quantity×3, baseline) present; eval log: `consumed 30 result rows over 30 keys`; analysis/published dirs created. | `time` wrapper: `total 29.677` (well under 900 s); `find .smoke -type f \| wc -l` → 387; eval stdout `consumed 30 result rows over 30 keys`. | **PASS**, with one caveat: network isolation was *not* actively enforced (no firewall/socket block applied); offline behavior rests on the code's own `enforce_offline()` (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE) plus the fact that `--smoke` reads only vendored fixtures — not on an independent block observed in this run. Automated `test_offline` (socket-blocking fixture) already covers the stronger claim; this manual run corroborates behavior only. |

## 2. User-visible behaviors

| Check ID | Status | Reason |
|---|---|---|
| UV-01 | **BLOCKED** | Requires "completed non-smoke `prepare`" against `experiments.yaml` (real LibriSpeech pools up to 50 h). No non-smoke corpus is present and none was downloaded this session (see environment note). |
| UV-02 | **BLOCKED** | Requires "representative non-smoke analysis" with fitted/pointwise axes over real WER data. Only degenerate smoke WER=1.0 data exists; not representative. |
| UV-03 | **BLOCKED** | Requires an "isolated result workspace" built from `experiments.yaml` with one known non-smoke row+clip key removed. No non-smoke results exist to remove a key from. |
| UV-04 | **BLOCKED** | Requires comparing `git rev-parse HEAD` against markers/hashes and a clean-vs-dirty commit comparison. No commit exists (`git rev-parse HEAD` fails); the check's own premise ("a real git SHA") is unmet. |

## 3. Domain invariants

| Check ID | Status | Reason |
|---|---|---|
| DI-01 | **BLOCKED** | Requires "completed pools, stress set and at least one instance per axis" from the real (non-smoke) grid, cross-checked against dev/test/stress manifests. Not present; not built (no corpus). |
| DI-02 | **BLOCKED** | Requires "completed non-smoke label-noise instances at 5/10/20%, including three 25 h replicates." Only smoke-scale (0.002 h) label-noise instances exist. |
| DI-03 | **BLOCKED** | Requires a "completed non-smoke `snr5` instance" at realistic scale plus an independent SNR script run against it. Only the smoke `snr5` instance exists (4 clips, 0.002 h); not the intended scale/independent-tool comparison. |
| DI-04 | **BLOCKED** | Requires committed `HYPOTHESES.md` history ("verify its commit predates results" via `git log --follow`). No commits exist. |
| DI-05 | **BLOCKED** | Requires `label_noise-ln20-25h-89bca2d5` r0/r1/r2 built through eval — a real 25 h run. Not present; needs the real corpus and training compute this session did not build. |

## 4. Boundary conditions

| Check ID | Action performed | Expected | Actual | Evidence | Status |
|---|---|---|---|---|---|
| BC-01 | Isolated manifest: added a pool `big` (5.5 h, split `mini-train`, `speaker_filter: all`) that the fixture's 0.008 h of `mini-train` audio cannot supply; ran `prepare`. | Exit 2 before materialization; message names requested/achievable hours and speakers; no pool/_COMPLETE for the target pool. | Exit 2. Message: `pools[big]: asks for 5.5 h from split 'mini-train' at speaker_filter='all', but that selection supplies only 0.008 h across 6 speakers. Lower \`hours\`, widen \`speaker_filter\`, or choose a larger split (B-009).` `find .smoke/data/pools/big` → not found (never created); other pools declared in the same manifest did materialize before the check fired, which the checklist's wording does not forbid (it names only "target pool"). | Console error line above; `find` showing no `pools/big` directory. | **PASS** |
| BC-02 | Isolated manifest: set `axes.quantity.hours` to two entries (`[0.002, 0.004]`) under `fit: powerlaw`; ran `prepare`. | Exit 2 at manifest load; names axis, supplied hours, and the minimum of three; workspace unchanged. | Exit 2 at manifest-validation stage (before any I/O). Message: `axes.quantity.fit: 'powerlaw' requires at least 3 distinct hour levels, but axes.quantity.hours declares 2 ([0.002, 0.004]); declare fit: pointwise or add hour levels (D-17, B-021)`. No workspace directory was ever created. | Console error line; `find /tmp/mc/bc02/.smoke` → "No such file or directory". | **PASS** |
| BC-03 | Inspected `clean_hour_equivalence.{csv,parquet}` from the SM-01 analysis run (all axes give WER=1.0 against a flat, degenerate quantity curve). | No extrapolated equivalence for rows outside clean-curve support; row marked `out_of_support` with bound; pointwise contrast still available. | All 18 rows show `status=ok`, `equivalent_clean_hours=NaN`, `bound=NaN` — none is flagged `out_of_support`, because the smoke quantity axis's clean curve is itself completely flat (WER=1.0 at every hour level), which is a degenerate case the checklist's "inputs whose degraded WER lies outside clean-curve support" language does not describe (there is no defined support to fall outside of). | `clean_hour_equivalence.csv` dump (18 rows, all `status=ok`). | **BLOCKED** — the smoke fixture cannot exercise this behavior meaningfully; it needs a real, non-degenerate clean dose-response curve from non-smoke data. What was observed is not evidence either way for the intended behavior and is not reported as a pass. |

## 5. Invalid input

| Check ID | Variant | Expected | Actual | Status |
|---|---|---|---|---|
| IV-01a | `seed: "not-an-int"` | Exit 2, no traceback, field path + received value + expectation named, no writes. | Exit 2: `seed: Input should be a valid integer, unable to parse string as an integer (received 'not-an-int')`. No workspace created. | **PASS** |
| IV-01b | `axes.label_noise.levels.0.rate: 1.5` | Same. | Exit 2: `axes.label_noise.levels.0.rate: Input should be less than or equal to 1 (received 1.5)`. No workspace created. | **PASS** |
| IV-01c | `axes.quantity.bogus_key: true` | Same. | Exit 2: `axes.quantity.bogus_key: Extra inputs are not permitted (received True)`. No workspace created. | **PASS** |
| IV-01d | `axes.quantity.hours: [0.002]` under `fit: powerlaw` | Same. | Exit 2: `axes.quantity.fit: 'powerlaw' requires at least 3 distinct hour levels, but axes.quantity.hours declares 1 ([0.002]); declare fit: pointwise or add hour levels (D-17, B-021)`. No workspace created. | **PASS** |

IV-01 overall: **PASS** (4/4 variants).

## 6. Failure paths

| Check ID | Action performed | Expected | Actual | Evidence | Status |
|---|---|---|---|---|---|
| FP-01 | (a) Prepared-only workspace; ran targeted `train` on an unperturbed cell; pasted the suggested `perturb` command verbatim; retried `train`. (b) A separate prepared+perturbed (not trained) workspace; ran targeted `eval`; pasted the suggested `train` command verbatim; retried `eval`. | Guards exit 2 naming exact missing paths, no premature outputs; suggested commands unblock the originals verbatim. | (a) `error: cell dataset for (quantity-clean-0.002h-a1493a86, r0) is missing or incomplete at .../data/cells/.../r0. Create it with: audio-data-value perturb --manifest ... --cell ... --replicate 0` — exit 2, no `runs/.../checkpoint*` created (only an advisory `.lock` audit file, which the code deliberately never deletes — see `runtime/locks.py`). Verbatim perturb command → exit 0; retried train → exit 0. (b) `error: no completed training run for (quantity-clean-0.002h-a1493a86, r0) at .../runs/.../r0. Train it with: audio-data-value train --manifest ... --cell ... --replicate 0` — exit 2, no `results/` tree created. Verbatim train command → exit 0; retried eval → exit 0, 3 result rows written. | Full console transcripts under `/tmp/mc/fp01a/*.log`, `/tmp/mc/fp01b/*.log` (not persisted past this session). | **PASS** |
| FP-02 | Completed smoke pool `s2` + dependent perturbed cell `quantity-clean-0.002h-a1493a86`; flipped one byte in the raw audio file the pool manifest references (`174-50561-0004.flac`, confirmed via before/after SHA-256); re-ran targeted `perturb --force` on the dependent cell. | Exit 1 naming clip, expected/actual digest, pool, rebuild command; no re-quarantine or pool shrink; dependent unit lacks `_COMPLETE`. | Exit 1: `pool 's2': clip '174-50561-0004' at ... has digest 39805027... but the pool manifest records 6180a1e4.... Completed pools are immutable (I-006); this unit refuses to proceed and nothing was mutated. Rebuild with: audio-data-value prepare --force`. `pools/s2/manifest.jsonl` still 4 lines (no shrink); dependent cell's `r0/` directory no longer exists at all after the failed rebuild attempt (no stale `_COMPLETE`, no partial output). | Before/after `shasum -a 256` of the injected file; console error line; `wc -l pools/s2/manifest.jsonl` = 4; `ls .../quantity-clean-0.002h-a1493a86/r0/` → not found. | **PASS** |
| FP-03 | Ran targeted smoke `train --device cuda` on a host with no CUDA device. | Exit 2; available devices named; no CPU/MPS fallback; no run output created. | Exit 2: `--device cuda was requested but is not available on this machine; available devices: mps, cpu. Use --device auto to pick the best available backend (D-08, B-013).` No `.smoke` tree materialized at all (device check runs before any I/O). | Console error line; `find /tmp/mc/fp03 -mindepth 1` → only the log file itself. | **PASS** |
| FP-04 | Completed smoke unit (`quantity-clean-0.002h-a1493a86`); doubled `recipe.lr` (experiment-affecting) and re-ran `train` on that cell without `--force`; recorded checkpoint hashes before/after refusal; then re-ran with `--force`. | First run exits 2 naming unit, old/new hashes, `--force`; checkpoint bytes untouched. Forced run rebuilds only the named unit; marker written last. | Exit 2: `run 'quantity-clean-0.002h-a1493a86__r0' ... was completed under a different configuration (experiment_hash: marker='f1ce1241...' manifest='74c1583b...'). Re-run with --force to destroy and rebuild .../r0 and everything derived from it (B-008).` All 5 `checkpoint-last/*` file hashes identical before vs. after the refusal (only files outside `checkpoint-last/` — `train_log.jsonl`, `ledger.json`, `_COMPLETE`, `.lock` — were absent from my initial (too-narrow) pre-snapshot, which only covered `checkpoint-last/`; nothing inside `checkpoint-last/` changed). Forced run: exit 0; `_COMPLETE` and `checkpoint-last/_VALID` share the same mtime second (marker not observably written before the checkpoint at 1 s granularity — consistent with, though not fine-grained proof of, "written last"). | SHA-256 lists before/after refusal; forced-run console tail; `stat -f %m` listing. | **PASS** |
| FP-05 | (a) Two near-simultaneous `train` invocations on the same cell (unit lock, `runs/.../r0/.lock`). (b) Two near-simultaneous `analyze` invocations on the same workspace (`results/.lock`), tried at 0.05 s and 0.3 s stagger, 3 times. | Second invocation immediately exits 2 naming PID, host, and lock path in both cases; first is unaffected; no duplicate/interleaved result. | (a) **Matches**: loser exits 2 with `another invocation is already working on 'quantity-clean-0.002h-a1493a86__r0': pid 45623 on host ribeye.local (since ...) holds .../r0/.lock ...`; winner completes normally; exactly one `_COMPLETE` under `runs/`. (b) **Does not match**: loser exits 2 (contention is correctly detected) but the message is `another invocation is already working on 'results': an unidentified process holds .../results/.lock ...` — no PID/host, in one trial with stale content from an *unrelated, already-finished* prior run rather than the current holder's identity. Reproduced 3/3 attempts at two different stagger intervals (0.05 s, 0.2 s, 0.3 s). See DEFECTS.md DEF-1. | Console transcripts for both invocations in each of the 3 analyze trials; `.lock` file content captured mid-race. | **FAIL** — unit-lock half passes; results-lock half does not identify the holder as the checklist requires. Filed as DEF-1. |

## 7. Full-stack integration

| Check ID | Status | Reason |
|---|---|---|
| FS-01 | **BLOCKED** | Requires "16 GB NVIDIA GPU" and a real ≥25 h pool trained/evaluated under CUDA. This machine has no CUDA device (`torch.cuda.is_available()` = False) and no non-smoke corpus is prepared. Neither prerequisite can be met on this host. |

## 8. Restart and recovery

| Check ID | Status | Reason |
|---|---|---|
| RR-01 | **BLOCKED** | Requires "a real GPU run" to SIGKILL mid-training. No CUDA GPU on this host; only CPU/MPS. (The equivalent *mechanism* — resume from checkpoint, skip-on-complete — is already exercised by automated `test_resume_all_stages`/`test_smoke_chain_is_resumable`, cited in `AUTOMATED_TEST_REPORT.md`, but that is not this manual, real-GPU check.) |
| RR-02 | **BLOCKED** | Requires "completed checkpoint and no result for one test set" from a real (non-smoke) run to test eval-side kill/resume under load; effectively depends on the same real-corpus/GPU prerequisite as RR-01/FS-01. |

## 9. Requirements not covered by automated tests

| Check ID | Status | Reason |
|---|---|---|
| NA-01 | **BLOCKED** | Requires downloading real LibriSpeech splits and comparing MD5s against the OpenSLR checksum page (network reachable, but this session did not perform a multi-hundred-MB/GB download and dataset build without a separate go-ahead, since that is a real, non-trivial, outward-facing resource commitment beyond what this checklist run was asked to do). |
| NA-02 | **BLOCKED** | Requires a "16 GB CUDA GPU and real 25 h run" (same as FS-01). No CUDA device exists on this host. |
| NA-03 | **BLOCKED** | Requires either the full real grid or "defensible extrapolation from unique 25 h/50 h artifact classes" — neither exists; no non-smoke run has been built this session. |

## 10. Regression checks

| Check ID | Action performed | Expected | Actual | Evidence | Status |
|---|---|---|---|---|---|
| RG-01 | Two fresh isolated smoke workspaces run end-to-end, one entirely under `--workers 1`, one under `--workers 4`; then re-ran `prepare --workers 4` against the `--workers 1` workspace. | Complete units skip or reproduce deterministically; worker count changes no substantive bytes; no key rewritten/duplicated. | Pool/cell audio file lists and SHA-256 digests identical between the two workspaces (`diff` empty on both). `results/rows` Parquet identical between the two workspaces after dropping only `wall_clock_s`/`evaluated_at`/`device_hours` (`a2.equals(b2)` → `True`). Re-running `prepare --workers 4` on the `--workers 1` workspace: every unit logs `complete, skipping`, exit 0; only the advisory `pools/.lock` audit file's content differs (expected — it always records the latest opener's PID/time); all pool data files byte-identical before/after. | `diff` outputs (empty); pandas equality check (`True`); prepare-rerun console log; `.lock`-only diff. | **PASS** |
| RG-02 | N/A | **BLOCKED** | Requires a "committed real `results/published/`" and a fresh clone without local results/analysis. Neither exists — the repo has zero commits and no `results/published/` directory at all. |
| RG-03 | Force-rebuilt the smoke `acoustic-mp3_32k` and `acoustic-ds8k` cells twice each with an identical manifest/replicate; compared digests; inspected code for the bitrate/resample path; recorded tool versions. | Rebuilds byte-reproducible on the tuple; MP3 is 32 kbps; resample path is 16k→8k→16k; encoder versions recorded. | Digests identical across the two force-rebuilds (`diff` empty). `ffmpeg version 7.1.1`; `libsndfile 1.2.2`; Python `3.12.9` on `macOS-26.5.2-arm64`. `adapters/audio.py::transcode_mp3` passes the manifest's `bitrate_kbps` straight to `ffmpeg -codec:a libmp3lame -b:a {bitrate_kbps}k` (32 in `experiments.smoke.yaml`'s `mp3_32k` level) — confirmed by reading the source, since the on-disk cell audio is intentionally round-tripped back to lossless storage (by design, per the function's own docstring: "the loss it introduces is the perturbation under study"), so the final artifact itself does not carry an inspectable bitrate tag. Resample path not independently probed beyond confirming `ds8k` clips are stored at 16 kHz (i.e., round-tripped back up), consistent with 16k→8k→16k; the intermediate 8 kHz stage was not captured mid-pipeline. | Digest diffs; `ffprobe`/version output; source excerpt (`audio.py:102-124`). | **PASS**, with the resample-path claim only partially directly observed (final artifact confirms the round trip back to 16 kHz; the intermediate 8 kHz step is inferred from code, not independently probed mid-pipeline). |
| RG-04 | Scanned the full working tree (not just tracked files, since none are tracked) for credential patterns and absolute host paths; checked `LICENSE`/`NOTICE`/fixture attribution presence and content; checked whether `results/published/` is excluded from `.gitignore`; re-ran SM-01 (§1). | No secrets/host paths; licensing present; published artifacts trackable; documented install/smoke commands work unchanged. | No credential-pattern or `/Users/<name>/`-style host-path matches in any tracked-file-type content (only false-positive substring hits like `max_new_tokens`). `LICENSE`, `NOTICE` (mentions "LibriSpeech" and "CC BY 4.0"), and `fixtures/LICENSE` all present and non-empty (also independently covered by automated `test_licences_and_attribution_are_present`, which passed per `AUTOMATED_TEST_REPORT.md`). `.gitignore` explicitly un-ignores `results/analysis/` and `results/published/`, so a published snapshot *would* be trackable — but none exists yet to actually add and verify as tracked. SM-01 passed (§1). | grep output (no true positives); `cat NOTICE`/`LICENSE`; `.gitignore` contents; §1 SM-01 evidence. | **BLOCKED overall** (the checklist's own prerequisite is "fresh clone of committed candidate" and there is no commit) — sub-checks that don't require a commit were executed and found no problems, but "published artifacts are tracked" cannot be verified with nothing published or committed, so the check as a whole is not converted to PASS. |

---

## Summary

| Status | Count | Checks |
|---|---|---|
| PASS | 12 | SM-01, BC-01, BC-02, IV-01(a-d), FP-01, FP-02, FP-03, FP-04, RG-01, RG-03 |
| FAIL | 1 | FP-05 (results-lock half only; unit-lock half passed) |
| BLOCKED | 17 | UV-01, UV-02, UV-03, UV-04, DI-01, DI-02, DI-03, DI-04, DI-05, BC-03, FS-01, RR-01, RR-02, NA-01, NA-02, NA-03, RG-02, RG-04 |
| NOT RUN | 0 | — |

No check was converted from BLOCKED/FAIL to PASS. No unexecuted check is reported as PASS.

The dominant blocker across §2, §3, §7–9 and part of §10 is structural to this
session's environment, not to the code: **zero git commits**, **no CUDA GPU**,
and **no non-smoke corpus/results** are present. Every one of those checks
requires one of those three things by its own stated prerequisite. None of
this reflects on whether the underlying pipeline behavior is correct — where
the smoke fixture could exercise the same code path (FP-01, FP-02, FP-04,
RG-01, RG-03, most of §4–§6), it did, and passed.

One genuine, reproducible defect was found and is not blocked by environment:
**FP-05's `results/.lock` contention message fails to name the holder**,
sometimes reporting "an unidentified process" and in one trial reporting a
stale PID from an unrelated, already-finished run, instead of the current
holder's PID/host. See `DEFECTS.md` DEF-1.

---

## Addendum — human-executed re-verification (2026-08-12)

Everything above was executed by Claude, the same agent that wrote the
implementation. That is the weakest link in this report: an implementer
checking its own work is the arrangement the workflow's role separation exists
to prevent. `MANUAL_CHECKLIST.md` reserves a `Tester` field for exactly this
reason, and for the run above it is unsigned.

The laptop-feasible subset was therefore packaged as `scripts/human-verify.sh`
and **executed by the human approval authority**, who confirmed the result
directly. The agent did not run this instance.

| Field | Value |
|---|---|
| Operator | `brian` (human approval authority) |
| Host | `ribeye.local` |
| Run | `20260812-090548` |
| Evidence | `/tmp/human-verify-20260812-090548/evidence.log` (+ per-check logs, digest lists, workspaces) |
| git HEAD | `5704e6b381dea0842fe80d3095e6e933c6aff485`, clean tree |
| Toolchain | `audio-data-value 0.1.0`, Python 3.12.9, ffmpeg 7.1.1 |

| Check | Priority | Result | Observed |
|---|---|---|---|
| SM-01 | P0 | **PASS** | exit 0; 5 × `SMOKE OK`; 27 s (limit 900 s); `consumed 30 result rows over 30 keys`; 387 files; all four axes present |
| RG-01 | P1 | **PASS** | 98 data files byte-identical between `--workers 1` and `--workers 4`; 30 result rows equal after dropping `wall_clock_s`, `evaluated_at`, `device_hours` |
| RG-03 | P1 | **PASS** | `acoustic-mp3_32k` and `acoustic-ds8k`, 7 files each, identical across two force-rebuilds |

Scope and limits of this addendum:

- **Three checks, not twelve.** Only 1 of the 12 P0 checks (SM-01) is feasible
  on this hardware; the other eleven require a CUDA GPU or the real corpus.
  RG-01 and RG-03 are P1. The remaining nine agent-executed passes in the table
  above are unchanged and remain agent-attested.
- **The script was written by the implementing agent**, so it inherits that
  agent's idea of what the checks mean. Independent execution is a strict
  improvement over independent-in-name-only, but it is not the same as a human
  reading `MANUAL_CHECKLIST.md` and deciding for themselves what to run.
- **One harness defect was found and fixed** during development, on an earlier
  agent-run instance: the digest comparison flagged RG-01 as FAIL because cell
  `manifest.jsonl` records each clip's absolute `audio_path`, which necessarily
  differs between two workspaces at different directories. Audio, transcripts
  and QC parquet were byte-identical throughout. The comparison now normalises
  the workspace prefix out of text manifests before hashing. Noted because it
  is a live example of a check failing for a reason that has nothing to do with
  the property under test.
- **`MANUAL_CHECKLIST.md` was not edited.** It is Codex-owned. Its `Tester`
  field remains for the human to sign directly.
- **The zero-commits blocker has partly lifted.** `git rev-parse HEAD` now
  resolves (`5704e6b`, clean tree), where it failed during the original run.
  Checks blocked *solely* on "no commit exists" may now be runnable; those also
  requiring a non-smoke corpus, real results, or a published snapshot (UV-04,
  DI-04, RG-02) remain blocked on those grounds. No status above was changed on
  this basis — none of them was re-run.
