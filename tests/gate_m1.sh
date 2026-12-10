#!/usr/bin/env bash
# Gate M1: packed mat-vec and dequant on the CPU against the reference decoders.
# 10 formats x 3 shapes, and one lm5 shape with a padded last word; per case: (1) dequant exact,
# (2) mat-vec T = 1 and T = 5 within 1e-5, (3) id variant (8 ids with -1 among them, for T = 1 and T = 3)
# within 1e-5 and the -1 rows exactly zero.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
GOLD="$PORT/out/m1_golden"

rm -rf "$GOLD"
"$PY" "$PORT/tools/lamq_ref.py" golden "$GOLD" || { echo "GATE M1: FAIL (reference)"; exit 1; }

out="$("$PORT/llama.cpp/build/bin/test-lamq-ops" "$GOLD" CPU 2>&1)"; rc=$?
echo "$out" | grep -v "^ggml_vulkan\|^load_backend\|^register_"
n="$(echo "$out" | grep -c " | OK$")"
[ "$n" -eq 31 ] || { echo "expected 31 passing cases, got $n"; rc=1; }
rm -rf "$GOLD"

[ $rc -eq 0 ] && echo "GATE M1: PASS" || echo "GATE M1: FAIL"
exit $rc
