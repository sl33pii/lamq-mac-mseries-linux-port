#!/usr/bin/env bash
# Gate M3: rotations, adapters, row scale, and the graphs built for a packed weight.
# (1) GGML_OP_LAMQ_ROT against fwht_pow2_np and the signs for n in {256, 512, 1024, 2048, 4096, 8192}:
#     CPU within 1e-5, Vulkan within 1e-4 relative. Two block-16 cases (nvfp4r) run under the same limits.
# (2) Paley widths n in {384, 1152, 2304, 3072} on the CPU against formats._rht_in / _rht_out within 1e-5,
#     and ROT_out(ROT_in(x)) with unit signs returns x within 1e-5.
# (3) A whole linear y = ROT_out(MUL_MAT(ROT_in(x))) * row_scale + B(A x), built by llama_lamq_build_mm,
#     against x @ effective_weight(Q, s_in, s_out).T * row_scale + adapter for one rtr3 and one lm6
#     matrix of shape (512, 2048): within 1e-4 on Vulkan, every op of the graph on the Vulkan backend.
# Beside the gate: a MoE side of two slabs through llama_lamq_build_mm_id, a mat-vec with f32 scales on
# views at non-zero offsets, and byte codes off a 32-bit word (the Vulkan backend has to refuse them).
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin/test-lamq-rot"
DEV="${LAMQ_VK_DEVICE:-Vulkan0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
GOLD="$PORT/out/m3_golden"
quiet() { grep -v "^ggml_vulkan\|^load_backend\|^register_"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
# le <value> <limit>
le() { awk -v v="${1:-nan}" -v l="$2" 'BEGIN { exit !(v == v + 0 && v + 0 <= l + 0) }'; }
# the largest of the numbers matched by a sed expression over the lines given
worst() { sed -n "$1" | awk 'BEGIN { m = -1 } { if ($1 + 0 > m) m = $1 + 0 } END { if (m < 0) print "nan"; else printf "%.2e\n", m }'; }

rm -rf "$GOLD"
"$PY" "$PORT/tools/lamq_ref.py" golden-m3 "$GOLD" || { echo "GATE M3: FAIL (reference)"; exit 1; }

out="$("$BIN" "$GOLD" "$DEV" 2>&1)"; rc=$?
rm -rf "$GOLD"
echo "$out" | quiet
check $rc "test-lamq-rot exits 0"
! echo "$out" | grep -q "not supported"
check $? "no op of a graph falls back to the CPU (Paley rotations apart)"

echo "== (1) power-of-two rotations =="
pow2="$(echo "$out" | grep "^rot rot_[0-9]*_b")"
for n in 256 512 1024 2048 4096 8192; do
    l="$(echo "$pow2" | grep "^rot rot_${n}_b${n} ")"
    echo "$l" | grep -q "| OK$"
    check $? "n = $n: case OK"
    c="$(echo "$l" | sed 's/.*CPU vs ref: \([^|]*\)|.*/\1/' | grep -o '[0-9.]*e[+-][0-9]*' | worst 'p')"
    v="$(echo "$l" | sed -n "s/.*| $DEV vs ref \([0-9.e+-]*\),.*/\1/p")"
    le "$c" 1e-5; check $? "n = $n: CPU $c, at most 1e-5"
    le "$v" 1e-4; check $? "n = $n: $DEV $v, at most 1e-4"
done
n="$(echo "$pow2" | grep "_b16 " | grep -c "| $DEV vs ref [0-9.e+-]*, vs CPU [0-9.e+-]* | id -1 nonzero 0 | OK$")"
[ "$n" -eq 2 ]; check $? "block-16 rotations on $DEV (got $n of 2)"

echo "== (2) Paley rotations, CPU =="
for n in 384 1152 2304 3072; do
    l="$(echo "$out" | grep "^rot rot_${n}_paley ")"
    echo "$l" | grep -q "| OK$"
    check $? "n = $n: case OK"
    c="$(echo "$l" | sed 's/.*CPU vs ref: \([^|]*\)|.*/\1/' | grep -o '[0-9.]*e[+-][0-9]*' | worst 'p')"
    le "$c" 1e-5; check $? "n = $n: CPU $c (in, out, ids, out(in(x))), at most 1e-5"
done

echo "== (3) whole linear =="
for f in rtr3 lm6; do
    l="$(echo "$out" | grep "^lin lin_${f}_512x2048 ")"
    echo "$l" | grep -q "| OK$"
    check $? "$f: case OK"
    v="$(echo "$l" | sed -n "s/.*| $DEV vs ref: full \([0-9.e+-]*\),.*/\1/p")"
    le "$v" 1e-4; check $? "$f (512, 2048): $DEV $v against the effective weight, at most 1e-4"
done

echo "== beside the gate =="
echo "$out" | grep "^exp " | grep -q "| $DEV vs ref.*| OK$"
check $? "MoE side of two slabs on $DEV"
echo "$out" | grep "^lin lin_lm6" | grep -q "byte codes off a word: refused"
check $? "$DEV refuses byte codes off a 32-bit word"

[ $fail -eq 0 ] && echo "GATE M3: PASS" || echo "GATE M3: FAIL"
exit $fail
