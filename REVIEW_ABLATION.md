# REVIEW_ABLATION.md

Owner: Claude. Not part of the approved 8-stage workflow — this is an
after-the-fact measurement of the Stage-3 reviewer itself, prompted by the
"validate the judge before you trust it" argument in
<https://research.withdavid.ai/blog/lalm-as-judge-vs-hitl>.

`ADVERSARIAL_REVIEW.md` is Codex-owned and its SHA-256 anchors the Stage-4
gate. It was not read-modified or overwritten. All ablation output is in
`.workflow/ablation/`.

## 1. Question

The workflow treats one Codex review pass as the independent check on the plan.
Its **precision** is known from Stage 4 (13 of 15 findings accepted, 2 partially,
0 rejected). Its **recall** has never been measured. If a second pass over the
same text finds material issues the first pass missed, then "the plan was
adversarially reviewed" is a weaker claim than the workflow implies.

## 2. Method

Three additional Stage-3 reviews were run against **the same approved plan text**
— the `PROJECT_PLAN.md` SHA-256 was re-checked against
`.workflow/approvals/PROJECT_PLAN.sha256` before launching, and matched
(`757ec1aa…d6241`).

| Run | Variation | Purpose |
|---|---|---|
| C `run-C-replica` | Stage-3 prompt verbatim | isolates run-to-run sampling variance |
| A `run-A-docswap` | documents presented plan-first instead of README-first | input-order effect |
| B `run-B-catrev` | the 12 review categories listed in reverse | prompt-order effect |

Same model, same `codex exec --ephemeral --sandbox read-only` invocation as
`scripts/codex-review-plan.sh`. Runner: `.workflow/ablation/run-ablation.sh`.

## 3. Raw result

| Run | Findings | Wall clock |
|---|---|---|
| Approved `ADVERSARIAL_REVIEW.md` | **15** (4 Critical, 8 High, 3 Medium; 8 blocking) | — |
| C — verbatim replica | **26** | 211 s |
| B — categories reversed | **24** | 288 s |
| A — documents swapped | **22** | 296 s |

**The ordering variables cannot be evaluated.** The verbatim replica, which
changed nothing at all, produced 26 findings against the original's 15. Run-to-run
variance is larger than any effect the A/B variations could show at one run per
condition, so this ablation measures *stability*, not *ordering sensitivity*.
Attributing any difference to document or category order would be unsupported.

## 4. Theme stability

Findings were matched across runs by subject, not by ID (every run renumbers).
The matching is my judgment and is the weakest link in this analysis; the raw
reviews are in `.workflow/ablation/` for anyone who wants to redo it.

### 4.1 Stable — raised by the approved review and reproduced

Fourteen of the approved review's fifteen findings recur in at least two of the
three re-runs, including all four Criticals: clip-level CIs vs. aggregate rows
(AR-002/AR-015), power-law fits not producible from the grid (AR-003),
pre-registration not provable (AR-006), seed and replicate identity (AR-001),
results-compaction races (AR-004), unfrozen evaluation normalization (AR-011),
quarantine vs. pool immutability (AR-012), cut order violating Musts (AR-013),
label-noise semantics (AR-009), acoustic dose definition (AR-010), pool nesting
(AR-005), checksum confusion (AR-007), OOM vs. frozen recipe (AR-008), and
scope/overengineering (AR-014).

**This is the positive result.** The findings the project acted on are not
artifacts of one sampling run. The load-bearing corrections — per-clip counts,
the hash-bound pre-registration, no runtime recipe override — survive replication.

### 4.2 Missed — raised by all three re-runs, absent from the approved review

| Theme | A | B | C | In approved review |
|---|---|---|---|---|
| Fixed epochs confound data quantity with training compute | ✓ | ✓ | ✓ | **absent** ("epoch" appears 0 times) |
| Resource budgets (VRAM, disk, runtime) are assertions, not acceptance criteria | ✓ | ✓ | ✓ | absent |
| Archive extraction / supply-chain threat model | ✓ | ✓ | ✓ | absent |
| Model acquisition and identity in the offline contract | ✓ | ✓ | ✓ | absent |
| Tests can pass while the behavior is scientifically wrong | ✓ | ✓ | ✓ | absent |

The last row is notable on its own: "tests that could pass despite incorrect
behavior" is **category 8 of the 12 the Stage-3 prompt explicitly asks for**. The
approved review returned no finding under it. All three re-runs did.

### 4.3 Raised by some re-runs only

Two of three: diversity axis confounds speaker count with speaker identity;
pseudoreplication in the CI design. One of three: test-set overuse across 105
evaluation passes; LibriSpeech external validity; biased reporting from a partial
grid; QC proxies presented as measurements; provenance not identifying the
executing source tree; `_COMPLETE` presence not proving output validity.

## 5. The finding that matters most

All three re-runs rate the fixed-epoch confound **Critical**, and all three
dispute the plan's own mitigation. From `run-C-replica.md`:

> The 50 h condition outperforms 5 h because it receives ten times as many
> updates, not because those additional hours are intrinsically valuable. The
> resulting "value of an hour" cannot distinguish data value from compute
> allocation. […] Merely recording `n_steps` does not remove the confound.

This is not a hallucination. `PROJECT_PLAN.md` §RSK-03 states the confound
itself, accepts it, mitigates it by recording `n_steps` plus a caveat in
`summary.md`, and says it is **"flagged for the adversarial-review stage as the
most attackable scientific choice in this plan."**

So the plan nominated its most attackable choice for attack, and the review
that ran did not attack it. Three of three re-runs did, at Critical severity.
The exposure is direct: this is the quantity axis, and the quantity curve is
what every clean-hour equivalence is computed against.

## 6. What this does and does not show

**Does:** one Stage-3 pass is not a complete review of this plan. Its precision
is good and its major findings replicate, but its recall is materially below 1 —
at least five themes at 3/3 replication, one of them Critical and central to the
headline result.

**Does not:**
- More findings is not automatically better. The re-runs may contain false
  positives; nothing here adjudicated them. Only the fixed-epoch confound was
  checked against the plan text.
- This is still one model reviewing another. A human-reviewer baseline does not
  exist, so "recall against a human" remains unmeasured — the blog post's actual
  standard is still unmet.
- n=1 per condition. Nothing here supports a claim about ordering bias.
- Theme matching (§4) is a judgment call, not a mechanical diff.

## 7. Recommended dispositions

1. **Fixed-epoch confound.** The cheapest honest fix costs no compute: state the
   estimand precisely wherever the result is reported — this measures the value
   of an hour *under a fixed-epoch training policy*, which is a data+compute
   effect. A fixed-step arm remains an explicit non-goal; renaming the quantity
   is not.
2. **Run Stage 3 as N passes, not one.** Three passes cost ~5 minutes wall clock
   in parallel and roughly doubled the finding set here. The union, with
   dispositions, is a stronger artifact than any single pass.
3. **Do not restate the 15-finding number as a completeness claim.** "15 findings,
   8 blocking" is true and is evidence the review worked. It is not evidence the
   plan was fully reviewed, and this ablation is the counterexample.
