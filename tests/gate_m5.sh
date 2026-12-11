#!/usr/bin/env bash
# Gate M5: the synthetic Qwen4 whole pack end to end, from the pack's own files through an index GGUF.
# Tokens (37 i + 11) mod 227 for i in 0..44, all 45 positions, indexer budget 16. The fixture is LAMQ's own
# (tests/test_qwen4_runtime.py), built here; "rowscale" is the same pack with a stage4 row scale on two linears,
# which the fixture lacks. The plan's checks, for both:
# (1) PLE row ids: the port's hash equals compute_qwen4_ngram_ids_np on 10,000 random n-grams, with the fixture's
#     constants, with 45-bit multipliers and vocabulary-sized ids, and with 62-bit multipliers (only those reach
#     the sign bit): 0 mismatches.
# (2) 256 random PLE rows equal PLETableReader.lookup_rows within 1e-5.
# (3) LAMQ path on the CPU against LAMQ's PyTorch runtime on the CPU (BF16): mean KL < 1e-3, top-1 >= 0.90 (41/45).
# (4) LAMQ path on Vulkan against the LAMQ path on the CPU: mean KL < 1e-3, top-1 >= 41/45.
# (5) On Vulkan, 23 tokens in one batch and 22 decoded one by one against all 45 in one batch:
#     max |difference| / max |logit| < 1e-3.
# Added after the M4 review (PROGRESS.md, "Review M4"):
# (3a) LAMQ path on the CPU against the dense twin on the CPU (the pack decoded by LAMQ's own classes to F32
#      tensors, run through the stock qwen4exp graph): max relative difference < 1e-4. The BF16 reference of (3)
#      cannot see one wrong value; this can.
# (4a) max relative difference < 1e-3 for (4), over the positions where the stock graph has no tie to break.
#      The indexer's top-k (ggml_top_k) picks among pools that score exactly 0 when fewer than k score above 0,
#      and the CPU and Vulkan pick differently there (tools/lamq_ties.py finds these positions in a CPU dump;
#      the stock twin differs between the backends in the same way). At the tied positions the LAMQ path on Vulkan
#      is held against the dense twin on Vulkan instead, which breaks the tie the same way: < 1e-3.
# (6)  Sweep: every packed weight of the loaded model on a random activation, Vulkan against the CPU: < 1e-4,
#      and no packed op off the GPU (test-lamq-sweep).
# (7)  Negative controls: copies of the pack with one value changed (read through the unchanged index with
#      LLAMA_LAMQ_PACK_DIR) must fail. A head sign, a code bit and an adapter value must fail (4a) and (6); an expert
#      sign bit and a row's scale in a middle layer must fail (6) (the logits move less than the limit of (4a):
#      that is what the sweep is for).
# Beside the gate: no more graph splits than the stock graph, packed tensors in a Vulkan buffer, the stock twin's
# own figures for scale.
# LAMQ_GATE_KEEP=1 keeps the fixtures, GGUFs and logits in out/m5_gate.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
OUT="$PORT/out/m5_gate"
TOKENS="$("$PY" -c 'print(",".join(str((37 * i + 11) % 227) for i in range(45)))')"
TOP1=41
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
    run "$BIN/llama-lamq-logits" -m "$model" --tokens "$TOKENS" -o "$out" -t 4 "$@" > "$log" 2>&1
}

# compare <reference.npy> <test.npy> <what> <kl limit or -> <top-1 floor or -> <max_rel limit or -> [--skip|--only <positions>]
compare() {
    local line kl top rel
    line="$("$PY" "$PORT/tools/lamq_kl.py" "$1" "$2" "${@:7}" 2>&1)"
    echo "  $3: $line"
    kl="$(field "$line" kl_mean)"; top="$(field "$line" top1)"; rel="$(field "$line" max_rel)"
    [ "$(field "$line" finite)" = 1 ]; check $? "$3: all logits finite"
    if [ "$4" != - ]; then lt "$kl" "$4"; check $? "$3: mean KL $kl < $4"; fi
    if [ "$5" != - ]; then [ "${top%%/*}" -ge "$5" ] 2>/dev/null; check $? "$3: top-1 $top, at least $5/45"; fi
    if [ "$6" != - ]; then lt "$rel" "$6"; check $? "$3: max relative difference $rel < $6"; fi
}
kl_line() { "$PY" "$PORT/tools/lamq_kl.py" "$@" 2>&1; }

# "splits = 3 / 3" (prompt and generation graphs) or one figure for both
splits() { sed -n -e 's/.*splits = \([0-9]*\) \/ \([0-9]*\),.*/\1 \2/p' -e 's/.*splits = \([0-9]*\),.*/\1 \1/p' "$1" | tail -1; }

# sweep <index.gguf> <out prefix> <log> <args...>
sweep() {
    local model="$1" out="$2" log="$3"; shift 3
    run "$BIN/test-lamq-sweep" -m "$model" -o "$out" "$@" > "$log" 2>&1
}

for v in base rowscale; do
    echo "== fixture $v =="
    d="$OUT/$v"
    pack="$d/qwen4_whole"
    "$PY" "$PORT/tools/lamq_ref.py" qwen4-fixture "$d" $([ $v = rowscale ] && echo rowscale) > "$d.fixture.log" 2>&1
    check $? "$v: fixture and reference logits ($(tail -1 "$d.fixture.log" | cut -c1-120))"

    (cd "$PORT/llama.cpp" && "$PY" -m conversion.lamq "$pack" --outfile "$d.index.gguf" --outtype f32 --indexer-top-k 16) > "$d.index.log" 2>&1
    check $? "$v: index GGUF written ($(stat -c %s "$d.index.gguf" 2>/dev/null) bytes; pack $(du -sb "$pack" | cut -f1) bytes)"
    grep "LAMQ: .* packed weights" "$d.index.log" | sed 's/^[A-Z]*:[^:]*:/  /'
    "$PY" "$PORT/tools/dense_twin.py" "$pack" "$d.twin.gguf" --indexer-top-k 16 > "$d.twin.log" 2>&1
    check $? "$v: dense twin written ($(stat -c %s "$d.twin.gguf" 2>/dev/null) bytes)"
    n_rs="$(strings "$d.index.gguf" | grep -c 'stage4_row_scale\.' || true)"
    if [ $v = rowscale ]; then
        [ "$n_rs" -eq 2 ]; check $? "$v: the index has the 2 row scales ($n_rs)"
        line="$(kl_line "$OUT/base/whole_logits.npy" "$d/whole_logits.npy")"
        ! lt "$(field "$line" max_rel)" 1e-2; check $? "$v: the row scales change the reference logits (max_rel $(field "$line" max_rel))"
    fi

    logits "$d.twin.gguf"  "$d.twin_cpu.npy"    "$d.twin_cpu.log"    --no-gpu;                             check $? "$v: dense twin, CPU"
    logits "$d.index.gguf" "$d.lamq_cpu.npy"    "$d.lamq_cpu.log"    --no-gpu --dump "$d.lamq_cpu.dump";   check $? "$v: LAMQ, CPU"
    logits "$d.index.gguf" "$d.lamq_vk.npy"     "$d.lamq_vk.log"     -ngl 99;                              check $? "$v: LAMQ, Vulkan, one batch"
    logits "$d.index.gguf" "$d.lamq_vk_dec.npy" "$d.lamq_vk_dec.log" -ngl 99 --decode-from 23;             check $? "$v: LAMQ, Vulkan, 23 + 22 decoded"
    logits "$d.twin.gguf"  "$d.twin_vk.npy"     "$d.twin_vk.log"     -ngl 99;                              check $? "$v: dense twin, Vulkan, one batch"
    logits "$d.twin.gguf"  "$d.twin_vk_dec.npy" "$d.twin_vk_dec.log" -ngl 99 --decode-from 23;             check $? "$v: dense twin, Vulkan, 23 + 22 decoded"

    ties="$("$PY" "$PORT/tools/lamq_ties.py" "$d.lamq_cpu.dump")"
    check $? "$v: positions where the indexer's top-k has a tie to break: ${ties:-none}"
    rm -f "$d.lamq_cpu.dump.bin" "$d.lamq_cpu.dump.idx"
    n_ties="$(echo "$ties" | tr ',' '\n' | grep -c . || true)"
    [ "$n_ties" -le 9 ]; check $? "$v: at least 36 of the 45 positions have no tie ($n_ties tied)"

    compare "$d/whole_logits.npy" "$d.lamq_cpu.npy"    "$v (3) LAMQ CPU vs LAMQ PyTorch runtime (BF16)" 1e-3 $TOP1 -
    compare "$d.twin_cpu.npy"     "$d.lamq_cpu.npy"    "$v (3a) LAMQ CPU vs dense twin CPU" 1e-3 $TOP1 1e-4
    compare "$d.lamq_cpu.npy"     "$d.lamq_vk.npy"     "$v (4) LAMQ Vulkan vs LAMQ CPU" 1e-3 $TOP1 -
    if [ -n "$ties" ]; then
        compare "$d.lamq_cpu.npy" "$d.lamq_vk.npy"     "$v (4a) LAMQ Vulkan vs LAMQ CPU, positions without a tie" - - 1e-3 --skip "$ties"
        compare "$d.twin_vk.npy"  "$d.lamq_vk.npy"     "$v (4a) LAMQ Vulkan vs dense twin Vulkan, tied positions" - - 1e-3 --only "$ties"
    else
        compare "$d.lamq_cpu.npy" "$d.lamq_vk.npy"     "$v (4a) LAMQ Vulkan vs LAMQ CPU, all positions (no tie)" - - 1e-3
    fi
    compare "$d.lamq_vk.npy"      "$d.lamq_vk_dec.npy" "$v (5) LAMQ Vulkan decode vs one batch" - - 1e-3

    echo "  for scale (not part of the gate):"
    echo "    dense twin CPU vs LAMQ PyTorch runtime:  $(kl_line "$d/whole_logits.npy" "$d.twin_cpu.npy")"
    echo "    LAMQ Vulkan vs LAMQ CPU, all positions:  $(kl_line "$d.lamq_cpu.npy" "$d.lamq_vk.npy")"
    echo "    dense twin Vulkan vs CPU, all positions: $(kl_line "$d.twin_cpu.npy" "$d.twin_vk.npy")"
    [ -n "$ties" ] && echo "    dense twin Vulkan vs CPU, without ties:  $(kl_line "$d.twin_cpu.npy" "$d.twin_vk.npy" --skip "$ties")"
    echo "    dense twin Vulkan decode vs batch:       $(kl_line "$d.twin_vk.npy" "$d.twin_vk_dec.npy")"
    echo "    LAMQ Vulkan vs dense twin Vulkan:        $(kl_line "$d.twin_vk.npy" "$d.lamq_vk.npy")"

    sweep "$d.index.gguf" "$d.sweep_cpu" "$d.sweep_cpu.log" --no-gpu
    check $? "$v (6) sweep on the CPU ($(grep -a '^sweep: [0-9]' "$d.sweep_cpu.log" | cut -c8-))"
    sweep "$d.index.gguf" "$d.sweep_vk" "$d.sweep_vk.log" -ngl 99 --ref "$d.sweep_cpu"
    check $? "$v (6) sweep, Vulkan vs CPU at 1e-4 ($(grep -a '^sweep: worst' "$d.sweep_vk.log" | cut -c8-); $(grep -a '^sweep: packed ops' "$d.sweep_vk.log" | cut -c8-))"
    grep -aq "^backend: Vulkan" "$d.sweep_vk.log"; check $? "$v (6) the sweep ran on Vulkan"

    # the scheduler splits a graph wherever an op goes to another backend
    read -r s_pp s_tg <<< "$(splits "$d.lamq_vk.log")"
    read -r t_pp t_tg <<< "$(splits "$d.twin_vk.log")"
    [ -n "${s_pp:-}" ] && [ -n "${t_pp:-}" ] && [ "$s_pp" -le "$t_pp" ] && [ "$s_tg" -le "$t_tg" ]
    check $? "$v: LAMQ graph on Vulkan has no more splits than the stock graph (${s_pp:-?} / ${s_tg:-?} against ${t_pp:-?} / ${t_tg:-?}): no packed op on the CPU"
    grep -q "Vulkan0 LAMQ buffer size" "$d.lamq_vk.log"
    check $? "$v: packed tensors in a Vulkan0 buffer ($(sed -n 's/.*Vulkan0 LAMQ buffer size = *//p' "$d.lamq_vk.log"))"
    [ $v = base ] && base_ties="$ties"
done

echo "== PLE table (fixture base) =="
"$PY" "$PORT/tools/lamq_ref.py" ple-golden "$OUT/base/qwen4_whole" "$OUT/ple" > "$OUT/ple.golden.log" 2>&1
check $? "PLE golden files ($(tail -1 "$OUT/ple.golden.log"))"
run "$BIN/test-lamq-ple" "$OUT/ple" "$OUT/base.index.gguf" > "$OUT/ple.log" 2>&1; rc=$?
grep -a "^PASS\|^FAIL" "$OUT/ple.log" | sed 's/^/  /'
check $rc "(1) (2) test-lamq-ple"
[ "$(grep -ac "^PASS hash .*: 0 mismatches" "$OUT/ple.log")" -eq 3 ]; check $? "(1) PLE row ids: 0 mismatches in the 3 sets of 10,000"
grep -aq "^PASS hash wrap.*would differ on [1-9]" "$OUT/ple.log"; check $? "(1) the 62-bit set reaches the sign bit (unsigned arithmetic gives other rows)"
grep -aq "^PASS rows: 256 rows" "$OUT/ple.log"; check $? "(2) 256 PLE rows within 1e-5"

echo "== negative controls (fixture base): one changed value must fail =="
d="$OUT/base"
# control <name> <file>:<tensor>:<index>:<change> <logits: must|info>
control() {
    local name="$1" spec="$2" mode="$3" line rel
    "$PY" "$PORT/tools/lamq_ref.py" qwen4-perturb "$d/qwen4_whole" "$OUT/pert" "$spec" > "$OUT/pert.log" 2>&1
    check $? "control $name: $(tail -1 "$OUT/pert.log")"
    LLAMA_LAMQ_PACK_DIR="$OUT/pert" logits "$d.index.gguf" "$OUT/pert_vk.npy" "$OUT/pert_vk.log" -ngl 99
    check $? "control $name: the changed pack loads and runs on Vulkan"
    line="$(kl_line "$d.lamq_cpu.npy" "$OUT/pert_vk.npy" ${base_ties:+--skip "$base_ties"})"
    rel="$(field "$line" max_rel)"
    if [ "$mode" = must ]; then
        [ -n "$rel" ] && ! lt "$rel" 1e-3; check $? "control $name: fails (4a), max relative difference $rel >= 1e-3"
    else
        echo "  control $name: (4a) would give $rel (limit 1e-3; not required to fail)"
    fi
    LLAMA_LAMQ_PACK_DIR="$OUT/pert" sweep "$d.index.gguf" "$OUT/pert_sweep" "$OUT/pert_sweep.log" -ngl 99 --ref "$d.sweep_cpu"
    [ $? -eq 1 ] && grep -aq "^FAIL .* against the reference run" "$OUT/pert_sweep.log"
    check $? "control $name: fails the sweep ($(grep -a "^FAIL" "$OUT/pert_sweep.log" | head -1 | cut -c6-70))"
}
control "head sign"        "head_packed.safetensors:b2.s_in:5:neg" must
control "code bit"         "layer_00_packed.safetensors:lin.linear_attn.out_proj.codes:9:bit4" must
control "adapter value"    "steering.safetensors:lora.0.linear_attn.out_proj.B:10:mul8" must
control "expert sign bit"  "layer_02_packed.safetensors:exp.dn.lm6.s_in_bits:0:bit3" info
control "row's scale"      "layer_01_packed.safetensors:lin.mlp.shared_expert.down_proj.scales:7:mul1.5" info

if [ "${LAMQ_GATE_KEEP:-0}" != 1 ]; then
    rm -rf "$OUT"
fi
[ $fail -eq 0 ] && echo "GATE M5: PASS" || echo "GATE M5: FAIL"
exit $fail
