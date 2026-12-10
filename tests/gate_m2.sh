#!/usr/bin/env bash
# Gate M2: packed mat-vec on the Vulkan backend.
# The M1 cases (10 formats x 3 shapes, and one lm5 shape with a padded last word) on Vulkan0:
# (1) every mat-vec within 1e-4 relative of the CPU op, (2) no case falls back to the CPU (the test
# asks supports_op for every op and runs the graph on the Vulkan backend alone),
# (3) rtr2, m = 24576, n = 2304, T = 1: at least 30 G weights/s for a single op.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin/test-lamq-ops"
DEV="${LAMQ_VK_DEVICE:-Vulkan0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
GOLD="$PORT/out/m2_golden"
quiet() { grep -v "^ggml_vulkan\|^load_backend\|^register_"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }

rm -rf "$GOLD"
"$PY" "$PORT/tools/lamq_ref.py" golden "$GOLD" || { echo "GATE M2: FAIL (reference)"; exit 1; }

echo "== (1) (2) $DEV against the CPU op =="
out="$("$BIN" "$GOLD" "$DEV" 2>&1)"; rc=$?
rm -rf "$GOLD"
echo "$out" | quiet
check $rc "test-lamq-ops exits 0"
n="$(echo "$out" | grep -c "| $DEV vs CPU [0-9.e+-]* | OK$")"
[ "$n" -eq 31 ]
check $? "31 cases within 1e-4 of the CPU op (got $n)"
! echo "$out" | grep -q "not supported"
check $? "no case falls back to the CPU"

echo "== (3) throughput =="
out="$("$BIN" --bench "$DEV" 2>&1)"; rc=$?
echo "$out" | quiet
check $rc "bench exits 0"
gws="$(echo "$out" | sed -n 's/^bench rtr2 m=24576 n=2304 T=1 | 1 op: [0-9.]* ms, \([0-9.]*\) G weights\/s.*/\1/p')"
awk -v g="${gws:-0}" 'BEGIN { exit !(g >= 30) }'
check $? "rtr2 m=24576 n=2304 T=1: ${gws:-?} G weights/s, at least 30"

[ $fail -eq 0 ] && echo "GATE M2: PASS" || echo "GATE M2: FAIL"
exit $fail
