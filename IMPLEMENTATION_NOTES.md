# IMPLEMENTATION_NOTES.md

Owner: Claude. Records material deviations from `UPDATED_PROJECT_PLAN.md` and
decisions taken during implementation that a later stage needs to know about.

Scope of this session: the implementation stage resumed against an existing
partial tree (all five pipeline stages present, ~6.1k LOC, 119 unit/property
tests passing; static checks unclean; the integration, contract, repo-hygiene,
and smoke-chain test tiers of §14 absent). This session made the static checks
clean, built the missing test tiers, and fixed the three defects those tiers
found. No plan decision (D-01…D-25) was changed.

Documents read: `README.md`, `REQUIREMENTS_INTERPRETATION.md`,
`UPDATED_PROJECT_PLAN.md`. `PROJECT_PLAN.md` and `ADVERSARIAL_REVIEW.md` were
**not** read; the updated plan was sufficient throughout.

---

## 1. Defects found and fixed

These were found by the newly written tests, not by inspection. Each is a
behaviour the plan requires and the code did not deliver.

### D-F1 — B-006 did not cover an undecodable clip during split indexing

`pipeline/corpus.py:scan_librispeech` called `soundfile.info()` on every
utterance to get its duration and let `LibsndfileError` escape. A corrupt clip
anywhere in a split therefore **crashed `prepare`** instead of being quarantined,
contradicting B-006 ("clip is quarantined … the run continues") and §12
("undecodable clip *before* unit completion → quarantine + QC reason row,
continue, count in summary").

Fix: an unreadable header now yields `duration_s = 0.0` rather than an
exception. The clip stays in the split index and therefore stays *visible*: the
unit that selects it fails to decode it in `_materialise_clips`, which
quarantines it with a reason row and counts it in the summary. Zero duration
keeps it out of any hours budget, so it cannot inflate a pool's realised hours.

Deliberately *not* done: skipping such a clip at index time. That would drop it
silently — no quarantine entry, no QC row, a summary count of 0 — which is the
failure mode B-006 exists to prevent.

Covered by `tests/test_integration_prepare.py::test_quarantine`.

### D-F2 — result-row seeds lost precision when rows were combined

`adapters/results.py` built both Parquet tables by letting pyarrow infer the
schema from a one-row DataFrame. `derive_seed` returns a full unsigned 64-bit
value, so inference produced `int64` for the seeds that happen to fall below
2^63 and `uint64` for the rest. Concatenating files with those two schemas
(`read_rows` → `pd.concat`) promotes the column to `float64`, which rounds a
19-digit seed: `8113336100406683667` was read back as `8.113336100406684e18`.

Consequence: `results/results.parquet` and any consumer of the combined frame
carried seeds that are not the seeds used, weakening R-010 ("every run records
… seed … into the results row") and making the I-023 audit trail ambiguous —
two distinct replicate seeds can round to the same double.

Fix: explicit `ROW_SCHEMA` and `CLIP_SCHEMA` in `adapters/results.py`, with
`perturb_seed`/`train_seed` pinned to `pa.uint64()`, asserted at import to match
`ROW_COLUMNS`/`CLIP_COLUMNS`. The schema is now a contract rather than an
inference, which also makes the §14 contract-tier dtype assertions possible.

Covered by `test_contract.py::test_row_schema_pins_seed_precision`,
`test_integration_train_eval.py::test_provenance`, and
`test_integration_analyze.py::test_compaction_single_writer_view_matches_rows`.

### D-F3 — the RNG contract test was anchored so tightly it could not fail

Not a product defect but a test defect worth recording, because a vacuous
invariant test is worse than none. `test_no_module_level_global_rng` matched
`^\s*np\.random\.…`, so it caught a bare statement but not the ordinary case
`x = np.random.rand(3)`. Verified by mutation: the original regex passed with an
injected violation. Rewritten to search anywhere in the line, excluding
`torch.random.*` by lookbehind and allowing only `seed`/`default_rng`.

The other two structural contract tests (`test_no_params_in_code`,
`test_domain_is_pure`) were mutation-checked the same way and both correctly
failed on an injected violation before being kept.

---

## 2. Deviations from the plan

### DEV-1 — I-015(a) is asserted at the granularity D-22 defines

Plan text: "Realised label-noise rate **over the whole instance** is within
±0.5 pp of target under the D-22 exact edit budget."

D-22 makes the edit count `round(rate × total_words)` exactly. With an integral
budget the smallest achievable step in the realised rate is `1/total_words`, so
±0.5 pp is arithmetically reachable only from about 200 words upward. The smoke
fixture instance has 17 words; at `rate = 0.20` the exact budget is 3 edits and
the realised rate is necessarily 17.65 %, 2.35 pp from target.

The integration test therefore asserts both halves:

1. `edits == round(rate × total_words)` — the exact budget, which holds at
   **every** corpus size and is the mechanism I-015(a) rests on; and
2. `|realised − target| ≤ max(0.005, 1/total_words)` — the ±0.5 pp bound
   wherever it is attainable.

This is not a new relaxation: it is the convention the pre-existing domain suite
already uses (`test_corpus_rate_property` uses the same bound;
`test_labelnoise_corpus_rate_on_short_clips` pins strict ±0.5 pp on a 200-clip
corpus where it *is* attainable). RC-04 already records I-015 as RELAXED at clip
scope and STRENGTHENED at corpus scope; this note documents that the corpus-scope
bound is met at real grid sizes and is bounded by arithmetic below ~200 words.
No production tolerance was widened.

### DEV-2 — I-003 bit-reproducibility is scoped to a fixed workspace root

Pool, test-set, and instance manifests record **absolute** `audio_path` values.
Two workspaces built from the same manifest at *different* roots are therefore
byte-identical only once the root prefix is factored out, which is what
`test_determinism` and `test_order_independence` do (they normalise the
workspace root to a placeholder before digesting `*.json`/`*.jsonl`).

D-10 scopes I-003 to one (OS, CPU arch, Python minor, libsndfile, encoder)
tuple; this adds "and one workspace root" to that scope. The alternative —
storing pool-relative paths — was not taken: it is a change to the on-disk
format of every unit at a point where the format is already exercised by the
whole suite, and it buys only workspace relocatability, which no requirement
asks for. `data/` is gitignored, so I-017 (no absolute paths in *committed*
files) is unaffected and is separately asserted over tracked files.

Marker files and `.lock` files are excluded from determinism comparisons: they
record wall-clock time, provenance, and the holding PID by design.

### DEV-3 — two exception classes renamed for lint conformity

`RuntimeFailure` → `RuntimeFailureError` and `OutOfMemoryFailure` →
`OutOfMemoryFailureError` (also `ResultsExist` → `ResultsExistError`), so every
member of the hierarchy carries the `*Error` suffix ruff's `N818` requires. The
alternative was a per-file lint carve-out; renaming keeps the enabled rule set
intact and needs no explanation in the config. Purely a rename — the taxonomy
and the exit codes it maps to are unchanged.

### DEV-4 — a `domain/coerce.py` module was added

Not in the §5 component table. Parquet rows, `pandas` group keys, and JSON
ledgers arrive typed as `object` or as wide unions, and `mypy --strict` rejects
`int(x)` on them. Rather than scatter `cast(...)` (which asserts without
checking) the coercions live in one pure `domain/` module that narrows or raises,
so a schema surprise fails at the boundary instead of becoming a `nan` in a
published table. Pure, no I/O, no randomness — consistent with the `domain/`
purity rule, which `test_domain_is_pure` enforces.

### DEV-5 — README usage documentation is appended, not interleaved

The definition of done requires "README-level usage documentation for every
subcommand". `README.md` is the human-authored project brief. The usage
documentation is appended below a horizontal rule with an explicit note that the
brief above it is unchanged, so the human-owned artifact is not edited in place.
Asserted by `test_repo_hygiene.py::test_readme_documents_every_subcommand`.

### DEV-6 — the shared test grid evaluates the stress set

`tests/conftest.py:reduce_grid` originally set `eval_protocol.test_sets` to a
single test split, which meant `prepare` never built the stress set (it is built
only when it appears in `test_sets`) and I-010 was unverifiable from the shared
fixture. It now evaluates `[mini-test-a, mini-stress-snr5]`, adding real coverage
of the D-11/I-010 path and of per-test-set result keying, at a few seconds.

### DEV-7 — a guard against tests mutating committed fixtures

While writing the B-015/B-018 tests, two of them edited `fixtures/HYPOTHESES.smoke.md`
in place. Because the smoke manifest pins that file by blob hash (D-19), this
broke the pre-registration binding for every later test *and* altered the
repository. The file was restored from an intact `results/published/` copy and
verified against the hash the manifest declares
(`a7f94c1127affa438ce4d696c7cc948797f79da157f025467149d71737ff2779`); both
shipped hypotheses files now match their declared hashes.

A session-scoped autouse fixture (`fixtures_are_immutable`) now digests
`fixtures/` before and after the session and fails if anything changed, so this
class of mistake cannot recur silently. Tests that need to mutate a hypotheses
file copy it into `tmp_path` first.

---

## 3. Observations for later stages

- **`git_sha` is `unknown`.** The repository has no commits yet, so
  `git rev-parse HEAD` fails and provenance degrades to the string `unknown`
  rather than crashing. Markers and result rows agree on that value, so
  `test_provenance` passes, but **MC-02 cannot be satisfied until the tree is
  committed** and must be re-run after the first commit.
- **`results/published/` and `results/analysis/` are not committed** because the
  full non-smoke grid has not been executed (a stretch goal under D-05).
  `test_published_snapshot_size` skips for that reason and will activate as soon
  as a snapshot exists; MC-11 and MC-13 remain unexecutable until then.
- **The vendored fixture `.flac` files are mode 444 on disk.** Git records only
  the executable bit, so a fresh clone gets 644; tests that copy a fixture chmod
  the copy before writing. No code depends on the mode.
- **`test_donor_disjoint` skips by design** — I-011 is conditional on a declared
  babble level and D-01 keeps babble out of the v1 manifest.
  `test_babble_absent_in_v1` asserts that condition holds.
- **The full non-smoke grid was not executed.** Per D-05 the gate is
  executability plus an actually-executed smoke grid; both are satisfied. The
  35-run grid loads, enumerates, and validates (`test_shipped_grid_matches_the_approved_plan`)
  but no GPU run was performed, so MC-06, MC-07 (on GPU), MC-09, and the real
  download path (MC-03, RSK-10) remain manual and unexecuted.
- **`analyze` is a pure function of its inputs in the sense I-018 states**: the
  backing Parquet is byte-identical across regenerations because the bootstrap is
  seeded from `experiment_hash`. Figures are compared by their backing data, not
  by image bytes (matplotlib embeds no timestamp here, but asserting image bytes
  would couple the suite to a matplotlib patch version).

## 4. Plan items deliberately not implemented

None. Every Must requirement (R-001–R-010) and both Should requirements (R-011,
R-012) are implemented, as is the Could requirement R-013. No Tier-1 or Tier-2
cut from §18 was taken.
