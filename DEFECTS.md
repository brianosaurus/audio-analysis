# DEFECTS.md

Filed from `VERIFICATION_REPORT.md`. One defect found; everything else marked
FAIL/BLOCKED in that report is either this defect or an environment gap (no
commits, no CUDA GPU, no non-smoke corpus), not a second code defect.

## DEF-1: `results/.lock` contention message does not reliably name the holder

- **Check**: FP-05 (results-lock half), Priority P1.
- **Requirement / behavior / invariant**: R-006 / B-010 / I-016, I-027.
- **Symptom**: When a second `analyze` invocation loses the race for
  `results/.lock` while a first invocation holds it, the printed refusal is
  supposed to name the holder: `"pid <pid> on host <host> (since <ts>) holds
  <path>"` (this is exactly what happens for *unit*-level locks, e.g.
  `runs/<cell>/<r>/.lock` in the same test — see below). For the `results`
  lock specifically, the message instead reads:

  ```
  error: another invocation is already working on 'results': an unidentified
  process holds /.../results/.lock. Wait for it to finish, or run a different
  cell/replicate (B-010).
  ```

  In one of three trials, the `.lock` file's on-disk content at the moment of
  contention was not the current holder's identity at all, but a stale
  `{"pid": ..., "host": ..., "since": ...}` JSON blob left over from a prior,
  already-finished, unrelated `analyze` run in the same workspace — i.e. the
  message can misattribute the lock to the wrong process, not just fail to
  identify one.
- **Root cause (from reading `audio_data_value/runtime/locks.py::unit_lock`
  and `_describe`)**: `_describe()` does an independent `path.read_text()` of
  the lock file to report the holder, decoupled from the holder's own write of
  its identity into that file. For the `results` unit, the identity write
  evidently does not happen atomically with, or promptly after, flock
  acquisition for the full duration `analyze` holds the lock — so a second
  invocation's `_describe()` call can observe either no valid JSON yet
  (→ "an unidentified process") or a leftover blob from whichever process last
  completed a write to that path, rather than the actual current holder. The
  equivalent per-unit lock (`runs/<cell>/<r>/.lock`) did not reproduce this in
  the same session — its identity write appears to happen once, immediately,
  for the whole critical section, so contention there correctly names PID and
  host every time it was tried.
- **Reproduction**: In an isolated smoke workspace with a completed grid, fire
  two `audio-data-value analyze --manifest <manifest> --device cpu`
  invocations 0.05–0.3 s apart (backgrounded, `wait`ed). The second exits 2 in
  all 3 trials (contention detection itself works), but the message names no
  PID/host in all 3, and in one trial names a stale PID from an unrelated
  finished run.
- **Impact**: P1, not P0 — the safety property (no interleaved/duplicate
  writes, second invocation blocked) holds; only the diagnostic identity in
  the error message is wrong or missing, which affects operator debugging
  (I-027's intent — "names the holder" — is not met for this lock) but not
  data integrity.
- **Suggested fix direction**: Either write the holder's identity into the
  lock file synchronously with acquiring the flock and before doing any other
  work inside `unit_lock`'s `yield` (as the per-unit lock path effectively
  already achieves), or have `_describe()` fall back to reporting "this file's
  mtime/inode" rather than silently trusting possibly-stale content, so a
  stale blob is never presented as the current holder.
- **Status**: Not fixed as part of this verification pass — per `CLAUDE.md`,
  source changes require an approved plan; this report only verifies and
  records.
