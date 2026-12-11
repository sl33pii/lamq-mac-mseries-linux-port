#!/usr/bin/env bash
# Gate M4: the synthetic Inkling pack end to end, from the pack's own files through an index GGUF.
# Tokens [5, 19, 42, 128, 301, 7, 255, 12, 400, 88, 3, 77] (LAMQ's own test sequence), all 12 positions:
# (1) LAMQ path on the CPU against the dense twin on the CPU: mean KL < 1e-3 nats, top-1 at least 11/12.
#     The twin is the same pack with every packed matrix decoded by LAMQ's reference code to an ordinary
#     F32 tensor, run through the stock graph.
# (2) LAMQ path on Vulkan against the LAMQ path on the CPU: mean KL < 1e-3, top-1 at least 11/12.
# (3) On Vulkan, 6 tokens in one batch and 6 decoded one by one against all 12 in one batch:
#     max |difference| / max |logit| < 1e-3.
# (4) The same three checks on the fixture in the v3 layout (convert_row_groups): once as LAMQ converts it
#     ("rg": every expert still in one format) and once with mixed formats inside an expert and float16
#     column scales as input signs ("rg-mixed").
# Beside the gate: for (1) and (2) also max |difference| / max |logit| < 1e-3; no op of the LAMQ graph leaves the
# GPU (graph splits); the three layouts give different logits where they should.
# LAMQ_GATE_KEEP=1 keeps the fixtures, GGUFs and logits in out/m4_gate.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin/llama-lamq-logits"
OUT="$PORT/out/m4_gate"
TOKENS="5,19,42,128,301,7,255,12,400,88,3,77"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
run() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
# lt <value> <limit>
lt() { awk -v v="${1:-nan}" -v l="$2" 'BEGIN { exit !(v == v + 0 && v + 0 < l + 0) }'; }
field() { echo "$1" | sed -n "s/.*$2 \([^ ]*\).*/\1/p"; }

rm -rf "$OUT"; mkdir -p "$OUT"

# logits <model.gguf> <out.npy> <log> <args...>
logits() {
    local model="$1" out="$2" log="$3"; shift 3
    run "$BIN" -m "$model" --tokens "$TOKENS" -o "$out" -t 4 "$@" > "$log" 2>&1
}

# compare <reference.npy> <test.npy> <what> <kl limit or -> <top-1 floor or -> <max_rel limit or ->
compare() {
    local line kl top rel
    line="$("$PY" "$PORT/tools/lamq_kl.py" "$1" "$2" 2>&1)"
    echo "  $3: $line"
    kl="$(field "$line" kl_mean)"; top="$(field "$line" top1)"; rel="$(field "$line" max_rel)"
    [ "$(field "$line" finite)" = 1 ]; check $? "$3: all logits finite"
    if [ "$4" != - ]; then lt "$kl" "$4"; check $? "$3: mean KL $kl < $4"; fi
    if [ "$5" != - ]; then [ "${top%%/*}" -ge "$5" ] 2>/dev/null; check $? "$3: top-1 $top, at least $5/12"; fi
    if [ "$6" != - ]; then lt "$rel" "$6"; check $? "$3: max relative difference $rel < $6"; fi
}

splits() { sed -n 's/.*splits = \([0-9]*\) \/ \([0-9]*\),.*/\1 \2/p' "$1" | tail -1; }

for layout in v1 rg rg-mixed; do
    echo "== layout $layout =="
    pack="$OUT/pack_$layout"
    "$PY" "$PORT/tools/lamq_ref.py" inkling-fixture "$pack" "$layout" | tail -1
    check ${PIPESTATUS[0]} "$layout: fixture built and accepted by LAMQ's validate_packed_dir"

    (cd "$PORT/llama.cpp" && "$PY" -m conversion.lamq "$pack" --outfile "$OUT/$layout.index.gguf" --outtype f32) > "$OUT/$layout.index.log" 2>&1
    check $? "$layout: index GGUF written ($(stat -c %s "$OUT/$layout.index.gguf" 2>/dev/null) bytes; pack $(du -sb "$pack" | cut -f1) bytes)"
    grep "LAMQ: .* packed weights" "$OUT/$layout.index.log" | sed 's/^[A-Z]*:[^:]*:/  /'
    "$PY" "$PORT/tools/dense_twin.py" "$pack" "$OUT/$layout.twin.gguf" > "$OUT/$layout.twin.log" 2>&1
    check $? "$layout: dense twin written ($(stat -c %s "$OUT/$layout.twin.gguf" 2>/dev/null) bytes)"

    logits "$OUT/$layout.twin.gguf"  "$OUT/$layout.twin_cpu.npy"    "$OUT/$layout.twin_cpu.log"    --no-gpu;                 check $? "$layout: dense twin, CPU"
    logits "$OUT/$layout.index.gguf" "$OUT/$layout.lamq_cpu.npy"    "$OUT/$layout.lamq_cpu.log"    --no-gpu;                 check $? "$layout: LAMQ, CPU"
    logits "$OUT/$layout.index.gguf" "$OUT/$layout.lamq_vk.npy"     "$OUT/$layout.lamq_vk.log"     -ngl 99;                  check $? "$layout: LAMQ, Vulkan, one batch"
    logits "$OUT/$layout.index.gguf" "$OUT/$layout.lamq_vk_dec.npy" "$OUT/$layout.lamq_vk_dec.log" -ngl 99 --decode-from 6;  check $? "$layout: LAMQ, Vulkan, 6 + 6 decoded"
    logits "$OUT/$layout.twin.gguf"  "$OUT/$layout.twin_vk.npy"     "$OUT/$layout.twin_vk.log"     -ngl 99;                  check $? "$layout: dense twin, Vulkan, one batch"
    logits "$OUT/$layout.twin.gguf"  "$OUT/$layout.twin_vk_dec.npy" "$OUT/$layout.twin_vk_dec.log" -ngl 99 --decode-from 6;  check $? "$layout: dense twin, Vulkan, 6 + 6 decoded"

    # the max relative difference is not in the plan's gate: it is the sharper figure on this fixture, whose
    # logits are nearly flat (one flipped code bit moves it to 2e-3 and the KL only to 8e-8)
    compare "$OUT/$layout.twin_cpu.npy" "$OUT/$layout.lamq_cpu.npy"    "$layout (1) LAMQ CPU vs dense twin CPU" 1e-3 11 1e-3
    compare "$OUT/$layout.lamq_cpu.npy" "$OUT/$layout.lamq_vk.npy"     "$layout (2) LAMQ Vulkan vs LAMQ CPU" 1e-3 11 1e-3
    compare "$OUT/$layout.lamq_vk.npy"  "$OUT/$layout.lamq_vk_dec.npy" "$layout (3) LAMQ Vulkan decode vs one batch" - - 1e-3

    echo "  for scale, the stock graph on the same fixture (not part of the gate):"
    echo "    dense twin Vulkan vs CPU:            $("$PY" "$PORT/tools/lamq_kl.py" "$OUT/$layout.twin_cpu.npy" "$OUT/$layout.twin_vk.npy")"
    echo "    dense twin Vulkan decode vs batch:   $("$PY" "$PORT/tools/lamq_kl.py" "$OUT/$layout.twin_vk.npy" "$OUT/$layout.twin_vk_dec.npy")"
    echo "    LAMQ Vulkan vs dense twin Vulkan:    $("$PY" "$PORT/tools/lamq_kl.py" "$OUT/$layout.twin_vk.npy" "$OUT/$layout.lamq_vk.npy")"

    # the scheduler splits a graph wherever an op goes to another backend
    read -r s_pp s_tg <<< "$(splits "$OUT/$layout.lamq_vk.log")"
    read -r t_pp t_tg <<< "$(splits "$OUT/$layout.twin_vk.log")"
    [ -n "${s_pp:-}" ] && [ -n "${t_pp:-}" ] && [ "$s_pp" -le "$t_pp" ] && [ "$s_tg" -le "$t_tg" ]
    check $? "$layout: LAMQ graph on Vulkan has no more splits than the stock graph (${s_pp:-?} / ${s_tg:-?} against ${t_pp:-?} / ${t_tg:-?}): no packed op on the CPU"
    grep -q "Vulkan0 LAMQ buffer size" "$OUT/$layout.lamq_vk.log"
    check $? "$layout: packed tensors in a Vulkan0 buffer ($(sed -n 's/.*Vulkan0 LAMQ buffer size = *//p' "$OUT/$layout.lamq_vk.log"))"
done

echo "== beside the gate =="
# the layouts hold different weights only where they should
line="$("$PY" "$PORT/tools/lamq_kl.py" "$OUT/v1.lamq_cpu.npy" "$OUT/rg.lamq_cpu.npy")"
echo "  rg vs v1 (same weights, regrouped): $line"
lt "$(field "$line" max_rel)" 1e-5; check $? "rg gives the logits of v1"
line="$("$PY" "$PORT/tools/lamq_kl.py" "$OUT/v1.lamq_cpu.npy" "$OUT/rg-mixed.lamq_cpu.npy")"
echo "  rg-mixed vs v1 (row groups moved, column scales): $line"
! lt "$(field "$line" max_rel)" 1e-2; check $? "rg-mixed gives other logits than v1 (the comparison is live)"
n="$(grep -c "gu_.*_slots_g\|dn_.*_slots_g" <(strings "$OUT/rg-mixed.index.gguf") || true)"
[ "$n" -gt 0 ]; check $? "rg-mixed index has per-row-group slot maps"

if [ "${LAMQ_GATE_KEEP:-0}" != 1 ]; then
    rm -rf "$OUT"
fi
[ $fail -eq 0 ] && echo "GATE M4: PASS" || echo "GATE M4: FAIL"
exit $fail
