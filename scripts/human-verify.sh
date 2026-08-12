#!/usr/bin/env bash
# Human-executed verification of the laptop-feasible critical checks.
#
# Purpose: the checks in VERIFICATION_REPORT.md were executed by the same agent
# that wrote the implementation. This script lets the human approval authority
# execute and observe them directly, so the resulting attestation is independent
# of the implementer.
#
#   ./scripts/human-verify.sh
#
# Covers, from MANUAL_CHECKLIST.md:
#   SM-01  P0  end-to-end smoke chain (fresh workspace, CPU, <=900 s, 30 keys)
#   RG-01  P1  byte-identical output under --workers 1 vs --workers 4
#   RG-03  P1  force-rebuild reproducibility of the acoustic cells
#
# Everything runs in an isolated /tmp workspace. The repository working tree is
# read only (fixtures and manifest are copied or symlinked, never written to).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLI="$ROOT/.venv/bin/audio-data-value"
PY="$ROOT/.venv/bin/python"
STAMP="$(date +%Y%m%d-%H%M%S)"
BASE="/tmp/human-verify-$STAMP"
LOG="$BASE/evidence.log"

pass_count=0
fail_count=0

say () { echo "$@" | tee -a "$LOG"; }
verdict () { # verdict <id> <PASS|FAIL> <detail>
    if [[ "$2" == "PASS" ]]; then pass_count=$((pass_count + 1)); else fail_count=$((fail_count + 1)); fi
    say ""
    say "==== $1: $2 ===="
    say "     $3"
    say ""
}

mkdir -p "$BASE"
say "Human verification run $STAMP"
say "Operator: ${USER:-unknown}   Host: $(hostname)   Workspace: $BASE"
say ""

# -- preconditions ---------------------------------------------------------
for tool in "$CLI" "$PY"; do
    if [[ ! -x "$tool" ]]; then
        say "MISSING: $tool — run 'pip install -e .' into $ROOT/.venv first."
        exit 1
    fi
done
command -v ffmpeg >/dev/null || { say "MISSING: ffmpeg on PATH."; exit 1; }
say "CLI:    $("$CLI" --version 2>&1)"
say "Python: $("$PY" -V 2>&1)"
say "ffmpeg: $(ffmpeg -version 2>&1 | head -1)"
say "git HEAD: $(cd "$ROOT" && git rev-parse HEAD 2>&1 | head -1)"
say ""

# A workspace is a directory holding a copy of the smoke manifest plus a
# symlink to the vendored fixtures, so relative paths resolve identically to a
# run from the repository root without writing into the repository.
new_workspace () {
    local dir="$BASE/$1"
    mkdir -p "$dir"
    cp "$ROOT/experiments.smoke.yaml" "$dir/"
    ln -sfn "$ROOT/fixtures" "$dir/fixtures"
    echo "$dir"
}

# Each stage writes its own output to a log, so without these progress lines the
# script prints nothing for ~30 s per chain and looks hung.
chain () { # chain <workspace> <workers> <label> <logfile>
    local dir="$1" workers="$2" label="$3" out="$4" stage rc t0 t1
    for stage in prepare perturb train eval analyze; do
        printf '  [%s] %-8s ' "$label" "$stage"
        t0=$(date +%s)
        (cd "$dir" && "$CLI" "$stage" --manifest experiments.smoke.yaml --smoke \
            --device cpu --workers "$workers") >>"$out" 2>&1
        rc=$?
        t1=$(date +%s)
        if [[ $rc -ne 0 ]]; then
            printf 'FAILED (exit %d, %ds) — see %s\n' "$rc" "$((t1 - t0))" "$out"
            echo "STAGE $stage EXIT $rc" >>"$out"
            return $rc
        fi
        printf 'ok (%ds)\n' "$((t1 - t0))"
    done
    return 0
}

# Digest every data file in a workspace, excluding advisory locks and the
# volatile marker/log files that legitimately differ between runs.
#
# Text manifests record each clip's absolute `audio_path`, so two workspaces at
# different directories differ there by construction. That is a property of
# where the workspace lives, not of the worker count under test, so the
# workspace prefix is normalised out before hashing text files. Audio and
# Parquet are hashed raw.
digests () { # digests <workspace>
    local abs
    abs="$(cd "$1" && pwd -P)"
    (cd "$1/.smoke" 2>/dev/null && find data -type f \
        ! -name '.lock' ! -name '*.log' ! -name '_COMPLETE' \
        -print0 | sort -z | while IFS= read -r -d '' f; do
            case "$f" in
                *.jsonl|*.json|*.txt|*.md|*.yaml)
                    printf '%s  %s\n' \
                        "$(sed "s|$abs|<WORKSPACE>|g" "$f" | shasum -a 256 | awk '{print $1}')" "$f" ;;
                *)
                    printf '%s  %s\n' \
                        "$(shasum -a 256 "$f" | awk '{print $1}')" "$f" ;;
            esac
        done)
}

# ==========================================================================
# SM-01 (P0) — end-to-end smoke chain on a fresh workspace
# ==========================================================================
say "---- SM-01: end-to-end smoke chain (P0) ----"
W_SM=$(new_workspace sm01)
SM_LOG="$BASE/sm01.log"
t0=$(date +%s)
chain "$W_SM" 1 "sm01" "$SM_LOG"; sm_rc=$?
t1=$(date +%s)
sm_secs=$((t1 - t0))
sm_ok=$(grep -c "SMOKE OK" "$SM_LOG")
sm_keys=$(grep -oE 'consumed [0-9]+ result rows over [0-9]+ keys' "$SM_LOG" | tail -1)
sm_files=$(find "$W_SM/.smoke" -type f 2>/dev/null | wc -l | tr -d ' ')
sm_axes=$(ls "$W_SM/.smoke/data/cells" 2>/dev/null | sed 's/-.*//' | sort -u | tr '\n' ' ')
say "exit=$sm_rc  seconds=$sm_secs  'SMOKE OK' lines=$sm_ok  files=$sm_files"
say "eval line: ${sm_keys:-<not found>}"
say "axes present: ${sm_axes:-<none>}"
if [[ $sm_rc -eq 0 && $sm_ok -ge 5 && $sm_secs -le 900 && -n "$sm_keys" ]]; then
    verdict SM-01 PASS "exit 0, $sm_ok stages OK, ${sm_secs}s <= 900s, $sm_keys"
else
    verdict SM-01 FAIL "exit=$sm_rc, SMOKE OK=$sm_ok (need >=5), ${sm_secs}s, keys='${sm_keys:-none}'. See $SM_LOG"
fi

# ==========================================================================
# RG-01 (P1) — worker-count determinism
# ==========================================================================
say "---- RG-01: --workers 1 vs --workers 4 (P1) ----"
W1=$(new_workspace rg01-w1)
W4=$(new_workspace rg01-w4)
chain "$W1" 1 "workers=1" "$BASE/rg01-w1.log"; rc1=$?
chain "$W4" 4 "workers=4" "$BASE/rg01-w4.log"; rc4=$?
digests "$W1" >"$BASE/rg01-w1.digests"
digests "$W4" >"$BASE/rg01-w4.digests"
if diff -u "$BASE/rg01-w1.digests" "$BASE/rg01-w4.digests" >"$BASE/rg01.digest.diff" 2>&1; then
    dig_same=yes
else
    dig_same=no
fi
n_dig=$(wc -l <"$BASE/rg01-w1.digests" | tr -d ' ')

# Result rows must match after dropping the three columns that are timing- or
# device-dependent by design.
"$PY" - "$W1/.smoke/results/rows" "$W4/.smoke/results/rows" >"$BASE/rg01.rows.txt" 2>&1 <<'PYEOF'
import sys, pathlib
import pandas as pd

VOLATILE = ["wall_clock_s", "evaluated_at", "device_hours"]

def load(d):
    files = sorted(pathlib.Path(d).glob("*.parquet"))
    if not files:
        raise SystemExit(f"NO ROWS under {d}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop(columns=[c for c in VOLATILE if c in df.columns])
    key = [c for c in ("cell_id", "replicate", "test_set") if c in df.columns]
    return df.sort_values(key or list(df.columns)).reset_index(drop=True), len(files)

a, na = load(sys.argv[1])
b, nb = load(sys.argv[2])
print(f"row files: {na} vs {nb}; shape {a.shape} vs {b.shape}")
print(f"columns compared: {len(a.columns)} (volatile dropped: {VOLATILE})")
print("EQUAL" if a.equals(b) else "DIFFERENT")
if not a.equals(b):
    for c in a.columns:
        if not a[c].equals(b[c]):
            print("  differs:", c)
PYEOF
rows_eq=$(grep -cE '^EQUAL$' "$BASE/rg01.rows.txt")
say "chain exits: workers1=$rc1 workers4=$rc4"
say "data files digested: $n_dig   identical: $dig_same"
say "$(cat "$BASE/rg01.rows.txt")"
if [[ $rc1 -eq 0 && $rc4 -eq 0 && "$dig_same" == "yes" && $n_dig -gt 0 && $rows_eq -eq 1 ]]; then
    verdict RG-01 PASS "$n_dig data files byte-identical across worker counts; result rows equal after dropping volatile columns"
else
    verdict RG-01 FAIL "exits $rc1/$rc4, digests identical=$dig_same ($n_dig files), rows EQUAL=$rows_eq. See $BASE/rg01.digest.diff and $BASE/rg01.rows.txt"
fi

# ==========================================================================
# RG-03 (P1) — force-rebuild reproducibility of the acoustic cells
# ==========================================================================
say "---- RG-03: force-rebuild reproducibility, acoustic cells (P1) ----"
rg03_detail=""
rg03_ok=yes
for cell_glob in "acoustic-mp3_32k" "acoustic-ds8k"; do
    cell=$(ls "$W_SM/.smoke/data/cells" 2>/dev/null | grep "^${cell_glob}" | head -1)
    if [[ -z "$cell" ]]; then
        rg03_ok=no; rg03_detail+="cell $cell_glob not found; "
        continue
    fi
    for pass in 1 2; do
        (cd "$W_SM" && "$CLI" perturb --manifest experiments.smoke.yaml --smoke \
            --device cpu --cell "$cell" --force) >>"$BASE/rg03.log" 2>&1
        prc=$?
        (cd "$W_SM/.smoke" && find "data/cells/$cell" -type f ! -name '.lock' ! -name '_COMPLETE' \
            -print0 | sort -z | xargs -0 shasum -a 256) >"$BASE/rg03-$cell-p$pass.digests"
        [[ $prc -ne 0 ]] && { rg03_ok=no; rg03_detail+="$cell rebuild $pass exit $prc; "; }
    done
    if diff -u "$BASE/rg03-$cell-p1.digests" "$BASE/rg03-$cell-p2.digests" >"$BASE/rg03-$cell.diff" 2>&1; then
        n=$(wc -l <"$BASE/rg03-$cell-p1.digests" | tr -d ' ')
        say "  $cell: $n files identical across two force-rebuilds"
        rg03_detail+="$cell identical ($n files); "
    else
        rg03_ok=no
        say "  $cell: DIFFERS across force-rebuilds (see $BASE/rg03-$cell.diff)"
        rg03_detail+="$cell DIFFERS; "
    fi
done
if [[ "$rg03_ok" == "yes" ]]; then
    verdict RG-03 PASS "$rg03_detail"
else
    verdict RG-03 FAIL "$rg03_detail"
fi

# ==========================================================================
say "=========================================="
say "RESULT: $pass_count passed, $fail_count failed"
say "Evidence: $LOG (workspaces and per-check logs alongside it)"
say ""
say "If these results are what you observed, record yourself as Tester in"
say "MANUAL_CHECKLIST.md and VERIFICATION_REPORT.md. Executing this script"
say "yourself is what makes that attestation independent of the implementer."
[[ $fail_count -eq 0 ]]
