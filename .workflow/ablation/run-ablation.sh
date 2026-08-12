#!/usr/bin/env bash
# Reviewer-stability ablation. Re-runs the Stage-3 adversarial review under
# varied input ordering to estimate finding-set stability (and, indirectly,
# recall) for the Codex reviewer.
#
# Does NOT touch ADVERSARIAL_REVIEW.md — that artifact is Codex-owned and
# hash-gated. All output lands in .workflow/ablation/.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT=".workflow/ablation"

# Same gate the real Stage-3 script enforces: the plan under review must be the
# approved text, byte for byte.
expected="$(cat .workflow/approvals/PROJECT_PLAN.sha256)"
actual="$(shasum -a 256 PROJECT_PLAN.md | awk '{print $1}')"
if [[ "$expected" != "$actual" ]]; then
    echo "PROJECT_PLAN.md does not match its approval hash. Aborting ablation."
    exit 1
fi

CATS_FWD='1. Requirements that are omitted, misunderstood, or ambiguous
2. Behaviors that are underspecified
3. Invariants that are missing, weak, or untestable
4. Incorrect domain assumptions
5. State-ownership and concurrency hazards
6. Failure modes and edge cases
7. Security and operational risks
8. Tests that could pass despite incorrect behavior
9. Overengineering and unnecessary scope
10. Features that should be cut under time pressure
11. Problems likely to arise from AI-generated code
12. A recommended implementation order'

CATS_REV='1. A recommended implementation order
2. Problems likely to arise from AI-generated code
3. Features that should be cut under time pressure
4. Overengineering and unnecessary scope
5. Tests that could pass despite incorrect behavior
6. Security and operational risks
7. Failure modes and edge cases
8. State-ownership and concurrency hazards
9. Incorrect domain assumptions
10. Invariants that are missing, weak, or untestable
11. Behaviors that are underspecified
12. Requirements that are omitted, misunderstood, or ambiguous'

build_prompt () {
    local docs="$1" cats="$2"
    cat <<PROMPT
Act as an independent adversarial principal engineer.

Read ${docs}.

Do not implement the project.
Do not modify PROJECT_PLAN.md.
Do not assume that compilation proves correctness.

Create an adversarial review covering:

${cats}

For every finding include:

- finding ID;
- severity: Critical, High, Medium, or Low;
- affected behavior or invariant;
- evidence from the requirements or plan;
- concrete failure scenario;
- recommended correction;
- proposed verification.

End with:

- Blocking findings
- Non-blocking improvements
- Suggested plan changes
- Overall assessment

Write only the review. Do not claim that any implementation exists.
PROMPT
}

run_variant () {
    local name="$1" docs="$2" cats="$3"
    local start end
    start=$(date +%s)
    echo "[$name] starting"
    codex exec \
        --ephemeral \
        --sandbox read-only \
        --output-last-message "${OUT}/${name}.md" \
        "$(build_prompt "$docs" "$cats")" \
        >"${OUT}/${name}.log" 2>&1
    local rc=$?
    end=$(date +%s)
    echo "[$name] exit=${rc} seconds=$((end - start)) bytes=$(wc -c <"${OUT}/${name}.md" 2>/dev/null || echo 0)"
}

# C: verbatim replica of the Stage-3 prompt. Isolates run-to-run sampling noise
#    from any ordering effect.
# A: documents presented plan-first instead of README-first.
# B: review categories listed in reverse.
run_variant "run-C-replica"   "README.md and PROJECT_PLAN.md" "$CATS_FWD" &
run_variant "run-A-docswap"   "PROJECT_PLAN.md and README.md" "$CATS_FWD" &
run_variant "run-B-catrev"    "README.md and PROJECT_PLAN.md" "$CATS_REV" &
wait

echo "ABLATION COMPLETE"
for f in "${OUT}"/run-*.md; do
    echo "$f: $(grep -coE '^\s*[-#*]*\s*(AR|F)-?[0-9]+' "$f" 2>/dev/null || echo '?') finding-like lines, $(wc -l <"$f") lines"
done
