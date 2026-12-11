#!/usr/bin/env bash
# Gate M6: the expert store and split packs, on LAMQ's synthetic Qwen4 packs (qwen4_split against qwen4_whole,
# the prompt of M5: tokens (37 i + 11) mod 227 for i in 0..44, indexer budget 16).
# Two fixtures: "base" (LAMQ's own: 8 experts in 8 formats, 4 hot and 4 cold, so every cold expert has a slab to
# itself, among them nvfp4r and formats without a resident expert) and "fewfmt" (the experts in rtr2 and rtr3 only,
# as in the released packs, so that 3 cold experts share a slab and a cache of 2 slots has to evict).
# The plan's checks, all on Vulkan:
# (1) split logits against whole logits: max |difference| <= 1e-4 max |logit| (all 45 positions: same backend, so
#     the indexer's ties break the same way).
# (2) the same with the cache at 2 slots per slab (LLAMA_LAMQ_CACHE_SLOTS=2): 1e-4 against the whole pack run with
#     the same ubatch (the store limits the ubatch to the tokens whose experts fit: 1), and evictions > 0 in every
#     layer. Needs the fewfmt fixture; on base no slab has more than one cold expert (run for the record).
# (3) the store's statistics add up: hot hits + cache hits + misses = calls, in every run.
# (4) --lamq-router-mode sweetspot (the fixture's second mode) against LAMQ's PyTorch runtime (BF16, CPU) in that
#     mode: mean KL < 1e-3; the logits differ from the default mode's; an unknown mode is a load error.
# (4a) the KL of (4) cannot tell the modes apart (the default mode is at 6e-06 too), so also: the split pack in mode
#     sweetspot against a copy of the WHOLE pack that has those routers as its mlp.gate.weight, both on Vulkan:
#     1e-4, and the default mode fails that.
# (5) LLAMA_LAMQ_DIRECT_IO=1 passes (1).
# Added (PROGRESS.md, "Review M5" and "Next step"):
# (6) the CPU path of the store (a custom op in place of the copy callback): split against whole on the CPU, 1e-4,
#     also with 2 slots; split on the CPU against LAMQ's PyTorch runtime on the split pack: KL < 1e-3, top-1 >= 41.
#     And both paths in one model: -ngl 2 (two layers' slabs on Vulkan, the others in host memory), 2 cache
#     slots, against the whole pack with -ngl 2: 1e-4.
# (7) Vulkan against the CPU for the split pack: KL < 1e-3, top-1 >= 41, max relative < 1e-3 without the positions
#     where the indexer's top-k has a tie to break (tools/lamq_ties.py).
# (8) Sweep through the store: every expert of every layer, hot and cold, through the lookup, the slot maps and the
#     copy callback (test-lamq-sweep). Reference: the sweep of the WHOLE pack on the CPU. Split on the CPU, split
#     on Vulkan, and split on Vulkan with 2 cache slots (evictions > 0 on fewfmt): < 1e-4, no packed op off the GPU.
# (9) Negative controls: one changed bit in a copy of a cold file (a code, a sign) or of a hot slab must fail the
#     sweep; the cold ones must also fail (1). The sweep fails by itself when -ngl is given and no GPU comes up.
# LAMQ_GATE_KEEP=1 keeps the fixtures, GGUFs and logits in out/m6_gate.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
OUT="$PORT/out/m6_gate"
TOKENS="$("$PY" -c 'print(",".join(str((37 * i + 11) % 227) for i in range(45)))')"
TOP1=41
MODE2=sweetspot
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
run() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
lt() { awk -v v="${1:-nan}" -v l="$2" 'BEGIN { exit !(v == v + 0 && v + 0 < l + 0) }'; }
field() { echo "$1" | sed -n "s/.*$2 \([^ ]*\).*/\1/p"; }

rm -rf "$OUT"; mkdir -p "$OUT"

# logits <model.gguf> <out.npy> <log> <args...>; environment variables pass through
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
# the store's line of a log, and one of its counters
store() { grep -a "lamq store: lookups" "$1" | tail -1 | sed 's/.*lamq store: //'; }
cnt() { store "$1" | sed -n "s/.*$2 = \([0-9]*\).*/\1/p"; }
# adds_up <log> <what>: (3)
adds_up() {
    local c h k m
    c="$(cnt "$1" calls)"; h="$(cnt "$1" "hot hits")"; k="$(cnt "$1" "cache hits")"; m="$(cnt "$1" misses)"
    [ -n "$c" ] && [ "$c" -gt 0 ] && [ $((h + k + m)) -eq "$c" ]
    check $? "$2 (3) store: hot hits ${h:-?} + cache hits ${k:-?} + misses ${m:-?} = calls ${c:-?}"
}
# sweep <index.gguf> <out prefix> <log> <args...>
sweep() {
    local model="$1" out="$2" log="$3"; shift 3
    run "$BIN/test-lamq-sweep" -m "$model" -o "$out" "$@" > "$log" 2>&1
}
sweep_line() { echo "$(grep -a '^sweep: worst' "$1" | cut -c8-); $(grep -a '^sweep: packed ops' "$1" | cut -c8-)"; }

for v in base fewfmt; do
    echo "== fixture $v =="
    d="$OUT/$v"
    "$PY" "$PORT/tools/lamq_ref.py" qwen4-fixture "$d" $([ $v = fewfmt ] && echo fewfmt) > "$d.fixture.log" 2>&1
    check $? "$v: fixture and reference logits ($(tail -1 "$d.fixture.log" | cut -c1-120))"
    grep "^split pack" "$d.fixture.log" | sed 's/^/  reference runtime, /'
    for k in whole split; do
        (cd "$PORT/llama.cpp" && "$PY" -m conversion.lamq "$d/qwen4_$k" --outfile "$d.$k.gguf" --outtype f32 --indexer-top-k 16) > "$d.$k.index.log" 2>&1
        check $? "$v: $k index GGUF written ($(stat -c %s "$d.$k.gguf" 2>/dev/null) bytes)"
    done
    W="$d.whole.gguf"; S="$d.split.gguf"

    logits "$W" "$d.whole_vk.npy"  "$d.whole_vk.log"  -ngl 99;                                  check $? "$v: whole, Vulkan, one batch"
    logits "$W" "$d.whole_vk1.npy" "$d.whole_vk1.log" -ngl 99 -ub 1;                            check $? "$v: whole, Vulkan, ubatch 1"
    logits "$S" "$d.split_vk.npy"  "$d.split_vk.log"  -ngl 99;                                  check $? "$v: split, Vulkan, one batch"
    LLAMA_LAMQ_CACHE_SLOTS=2 logits "$S" "$d.split_vk2.npy" "$d.split_vk2.log" -ngl 99;         check $? "$v: split, Vulkan, 2 cache slots"
    LLAMA_LAMQ_DIRECT_IO=1 logits "$S" "$d.split_vkd.npy" "$d.split_vkd.log" -ngl 99;           check $? "$v: split, Vulkan, direct I/O"
    logits "$S" "$d.split_vkm.npy" "$d.split_vkm.log" -ngl 99 --lamq-router-mode $MODE2;        check $? "$v: split, Vulkan, router mode $MODE2"
    logits "$W" "$d.whole_cpu.npy" "$d.whole_cpu.log" --no-gpu;                                 check $? "$v: whole, CPU"
    logits "$W" "$d.whole_cpu1.npy" "$d.whole_cpu1.log" --no-gpu -ub 1;                         check $? "$v: whole, CPU, ubatch 1"
    logits "$S" "$d.split_cpu.npy" "$d.split_cpu.log" --no-gpu --dump "$d.split_cpu.dump";      check $? "$v: split, CPU"
    LLAMA_LAMQ_CACHE_SLOTS=2 logits "$S" "$d.split_cpu2.npy" "$d.split_cpu2.log" --no-gpu;      check $? "$v: split, CPU, 2 cache slots"

    grep -q "Vulkan0 LAMQ buffer size" "$d.split_vk.log"
    check $? "$v: the split pack's packed tensors are in a Vulkan0 buffer ($(sed -n 's/.*Vulkan0 LAMQ buffer size = *//p' "$d.split_vk.log"))"
    echo "  $(grep -a 'expert store:' "$d.split_vk.log" | sed 's/.*load_tensors: //')"
    echo "  2 slots: $(grep -a 'expert store:' "$d.split_vk2.log" | sed 's/.*load_tensors: //')"

    compare "$d.whole_vk.npy" "$d.split_vk.npy" "$v (1) split vs whole, Vulkan" - - 1e-4
    echo "  store: $(store "$d.split_vk.log")"
    adds_up "$d.split_vk.log" "$v (1)"
    [ "$(cnt "$d.split_vk.log" misses)" -gt 0 ] && [ "$(cnt "$d.split_vk.log" "hot hits")" -gt 0 ]
    check $? "$v (1) the run read cold experts and used hot ones"

    # (2): which ubatch did the store allow?
    ub2="$(sed -n 's/.*n_ubatch [0-9]* -> \([0-9]*\):.*/\1/p' "$d.split_vk2.log" | tail -1)"
    echo "  store, 2 slots: $(store "$d.split_vk2.log"); ubatch ${ub2:-not limited}"
    adds_up "$d.split_vk2.log" "$v (2)"
    if [ $v = fewfmt ]; then
        [ "${ub2:-}" = 1 ]; check $? "$v (2) the store limits the ubatch to 1 token with 2 slots (${ub2:-not limited})"
        compare "$d.whole_vk1.npy" "$d.split_vk2.npy" "$v (2) split with 2 cache slots vs whole, Vulkan, both ubatch 1" - - 1e-4
        ev="$(cnt "$d.split_vk2.log" evictions)"
        [ -n "$ev" ] && [ "$ev" -gt 0 ]; check $? "$v (2) evictions > 0 (${ev:-?})"
        store "$d.split_vk2.log" | grep -q "in 4 of 4 layers"; check $? "$v (2) evictions in every layer"
        echo "  for scale: split with 2 slots (ubatch 1) vs whole in one batch: $(kl_line "$d.whole_vk.npy" "$d.split_vk2.npy")"
    else
        compare "$d.whole_vk.npy" "$d.split_vk2.npy" "$v (2) split with 2 cache slots vs whole, Vulkan (no slab has 2 cold experts: no evictions)" - - 1e-4
    fi

    compare "$d/split_${MODE2}_logits.npy" "$d.split_vkm.npy" "$v (4) split in router mode $MODE2, Vulkan vs LAMQ PyTorch runtime in that mode" 1e-3 $TOP1 -
    grep -aq "router mode $MODE2 " "$d.split_vkm.log"; check $? "$v (4) the log names the mode ($(grep -a 'router mode' "$d.split_vkm.log" | sed 's/.*load_routers: //'))"
    line="$(kl_line "$d.split_vk.npy" "$d.split_vkm.npy")"
    ! lt "$(field "$line" max_rel)" 5e-3; check $? "$v (4) the mode changes the logits (max_rel $(field "$line" max_rel) against the default mode)"
    line="$(kl_line "$d/split_logits.npy" "$d.split_vkm.npy")"
    echo "  for scale: mode $MODE2 on Vulkan against the reference in the default mode: $line"
    adds_up "$d.split_vkm.log" "$v (4)"
    "$PY" "$PORT/tools/lamq_ref.py" qwen4-router-pack "$d" $MODE2 "$d/qwen4_whole_$MODE2" > "$d.router_pack.log" 2>&1
    check $? "$v (4a) $(tail -1 "$d.router_pack.log" | sed "s|$OUT/||")"
    (cd "$PORT/llama.cpp" && "$PY" -m conversion.lamq "$d/qwen4_whole_$MODE2" --outfile "$d.whole_$MODE2.gguf" --outtype f32 --indexer-top-k 16) > "$d.whole_$MODE2.index.log" 2>&1
    check $? "$v (4a) its index GGUF"
    logits "$d.whole_$MODE2.gguf" "$d.whole_vkm.npy" "$d.whole_vkm.log" -ngl 99; check $? "$v (4a) whole pack with the $MODE2 routers, Vulkan"
    compare "$d.whole_vkm.npy" "$d.split_vkm.npy" "$v (4a) split in mode $MODE2 vs the whole pack with those routers, Vulkan" - - 1e-4
    line="$(kl_line "$d.whole_vkm.npy" "$d.split_vk.npy")"
    ! lt "$(field "$line" max_rel)" 1e-3; check $? "$v (4a) the default mode fails that (max_rel $(field "$line" max_rel))"
    logits "$S" "$d.bad.npy" "$d.bad.log" -ngl 99 --lamq-router-mode nosuchmode
    [ $? -ne 0 ] && grep -aq "unknown router mode nosuchmode" "$d.bad.log"; check $? "$v (4) an unknown router mode is a load error"

    grep -aq "direct I/O on" "$d.split_vkd.log"; check $? "$v (5) the run used O_DIRECT"
    compare "$d.whole_vk.npy" "$d.split_vkd.npy" "$v (5) split with direct I/O vs whole, Vulkan" - - 1e-4
    adds_up "$d.split_vkd.log" "$v (5)"

    compare "$d.whole_cpu.npy" "$d.split_cpu.npy" "$v (6) split vs whole, CPU" - - 1e-4
    adds_up "$d.split_cpu.log" "$v (6)"
    ub2c="$(sed -n 's/.*n_ubatch [0-9]* -> \([0-9]*\):.*/\1/p' "$d.split_cpu2.log" | tail -1)"
    compare "$d.whole_cpu$([ "${ub2c:-}" = 1 ] && echo 1).npy" "$d.split_cpu2.npy" "$v (6) split with 2 cache slots vs whole, CPU (ubatch ${ub2c:-not limited})" - - 1e-4
    echo "  store, CPU, 2 slots: $(store "$d.split_cpu2.log")"
    adds_up "$d.split_cpu2.log" "$v (6) 2 slots"
    compare "$d/split_logits.npy" "$d.split_cpu.npy" "$v (6) split CPU vs LAMQ PyTorch runtime on the split pack (BF16)" 1e-3 $TOP1 -
    LLAMA_LAMQ_CACHE_SLOTS=2 logits "$S" "$d.split_ngl2.npy" "$d.split_ngl2.log" -ngl 2;  check $? "$v: split, -ngl 2, 2 cache slots"
    ubn="$(sed -n 's/.*n_ubatch [0-9]* -> \([0-9]*\):.*/\1/p' "$d.split_ngl2.log" | tail -1)"
    logits "$W" "$d.whole_ngl2.npy" "$d.whole_ngl2.log" -ngl 2 ${ubn:+-ub "$ubn"};        check $? "$v: whole, -ngl 2"
    grep -aq "offloaded 2/5 layers" "$d.split_ngl2.log"; check $? "$v (6) -ngl 2: two of the five layers are on the GPU"
    compare "$d.whole_ngl2.npy" "$d.split_ngl2.npy" "$v (6) split with 2 cache slots vs whole, both -ngl 2 (ubatch ${ubn:-not limited})" - - 1e-4
    adds_up "$d.split_ngl2.log" "$v (6) -ngl 2"

    ties="$("$PY" "$PORT/tools/lamq_ties.py" "$d.split_cpu.dump")"
    check $? "$v: positions where the indexer's top-k has a tie to break: ${ties:-none}"
    rm -f "$d.split_cpu.dump.bin" "$d.split_cpu.dump.idx"
    n_ties="$(echo "$ties" | tr ',' '\n' | grep -c . || true)"
    [ "$n_ties" -le 9 ]; check $? "$v: at least 36 of the 45 positions have no tie ($n_ties tied)"
    compare "$d.split_cpu.npy" "$d.split_vk.npy" "$v (7) split Vulkan vs split CPU" 1e-3 $TOP1 -
    compare "$d.split_cpu.npy" "$d.split_vk.npy" "$v (7) split Vulkan vs split CPU, positions without a tie" - - 1e-3 ${ties:+--skip "$ties"}

    sweep "$W" "$d.sw_whole_cpu" "$d.sw_whole_cpu.log" --no-gpu
    check $? "$v (8) sweep of the whole pack on the CPU, the reference ($(grep -a '^sweep: [0-9]' "$d.sw_whole_cpu.log" | cut -c8-))"
    sweep "$S" "$d.sw_split_cpu" "$d.sw_split_cpu.log" --no-gpu --ref "$d.sw_whole_cpu"
    check $? "$v (8) sweep, split on the CPU vs whole on the CPU at 1e-4 ($(sweep_line "$d.sw_split_cpu.log"))"
    sweep "$S" "$d.sw_split_vk" "$d.sw_split_vk.log" -ngl 99 --ref "$d.sw_whole_cpu"
    check $? "$v (8) sweep, split on Vulkan vs whole on the CPU at 1e-4 ($(sweep_line "$d.sw_split_vk.log"))"
    grep -aq "^backend: Vulkan" "$d.sw_split_vk.log"; check $? "$v (8) the sweep ran on Vulkan"
    echo "  $(grep -a '^sweep: [0-9]' "$d.sw_split_vk.log"); $(grep -a '^sweep: lamq store' "$d.sw_split_vk.log" | cut -c8-)"
    LLAMA_LAMQ_CACHE_SLOTS=2 sweep "$S" "$d.sw_split_vk2" "$d.sw_split_vk2.log" -ngl 99 --ref "$d.sw_whole_cpu"
    check $? "$v (8) sweep, split on Vulkan with 2 cache slots vs whole on the CPU at 1e-4 ($(sweep_line "$d.sw_split_vk2.log"))"
    echo "  $(grep -a '^sweep: [0-9]' "$d.sw_split_vk2.log"); $(grep -a '^sweep: lamq store' "$d.sw_split_vk2.log" | cut -c8-)"
    grep -aq "^backend: Vulkan" "$d.sw_split_vk2.log"; check $? "$v (8) the sweep with 2 slots ran on Vulkan"
    # every expert of every layer and side went through the store: 4 layers x 2 sides x 8 experts, each case once
    calls="$(cnt "$d.sw_split_vk2.log" calls)"; misses="$(cnt "$d.sw_split_vk2.log" misses)"; hot="$(cnt "$d.sw_split_vk2.log" "hot hits")"
    [ -n "$calls" ] && [ "$calls" -ge 64 ] && [ "$hot" -ge 32 ] && [ "$misses" -ge 32 ]
    check $? "$v (8) the sweep looked up every expert through the store (calls ${calls:-?}, hot ${hot:-?}, misses ${misses:-?}; 64 expert sides, 32 of them cold)"
    if [ $v = fewfmt ]; then
        ev="$(cnt "$d.sw_split_vk2.log" evictions)"
        [ -n "$ev" ] && [ "$ev" -gt 0 ] && grep -a '^sweep: lamq store' "$d.sw_split_vk2.log" | grep -q "in 4 of 4 layers"
        check $? "$v (8) the sweep with 2 slots evicted in every layer (${ev:-?} evictions)"
    fi
    for l in sw_split_cpu sw_split_vk sw_split_vk2; do
        ! grep -aq "do not add up" "$d.$l.log" && grep -aq "^sweep: lamq store" "$d.$l.log"; check $? "$v (3) $l: the store's statistics add up"
    done
done

echo "== negative controls (fixture fewfmt): one changed bit must fail =="
d="$OUT/fewfmt"
S="$d.split.gguf"
# where expert <e> of layer <l> has its <side> <name> in the cold file
cold_at() {
    "$PY" - "$d/qwen4_split/layer_$1_meta.json" "$2" "$3" "$4" <<'PYEOF'
import json, sys
rec = json.load(open(sys.argv[1]))["experts"]["cold_index"][sys.argv[2]]
at = rec["offset"]
for p in rec["parts"]:
    if (p["side"], p["name"]) == (sys.argv[3], sys.argv[4]):
        print(at)
    at += p["nbytes"]
PYEOF
}
# control <name> <file>:<tensor>:<index>:<change> <logits: must|info>
control() {
    local name="$1" spec="$2" mode="$3" line rel
    "$PY" "$PORT/tools/lamq_ref.py" qwen4-perturb "$d/qwen4_split" "$OUT/pert" "$spec" > "$OUT/pert.log" 2>&1
    check $? "control $name: $(tail -1 "$OUT/pert.log")"
    LLAMA_LAMQ_PACK_DIR="$OUT/pert" logits "$S" "$OUT/pert_vk.npy" "$OUT/pert_vk.log" -ngl 99
    check $? "control $name: the changed pack loads and runs on Vulkan"
    line="$(kl_line "$d.whole_vk.npy" "$OUT/pert_vk.npy")"
    rel="$(field "$line" max_rel)"
    if [ "$mode" = must ]; then
        [ -n "$rel" ] && ! lt "$rel" 1e-4; check $? "control $name: fails (1), max relative difference $rel >= 1e-4"
    else
        echo "  control $name: (1) would give $rel (limit 1e-4; not required to fail)"
    fi
    LLAMA_LAMQ_CACHE_SLOTS=2 LLAMA_LAMQ_PACK_DIR="$OUT/pert" sweep "$S" "$OUT/pert_sweep" "$OUT/pert_sweep.log" -ngl 99 --ref "$d.sw_whole_cpu"
    [ $? -eq 1 ] && grep -aq "^FAIL .* against the reference run" "$OUT/pert_sweep.log"
    check $? "control $name: fails the sweep through the store ($(grep -a "^FAIL" "$OUT/pert_sweep.log" | head -1 | cut -c6-80))"
}
control "cold code bit"      "layer_01_cold.bin:@:$(( $(cold_at 01 5 gu codes) + 21 )):bit1" must
control "cold sign bit"      "layer_02_cold.bin:@:$(cold_at 02 6 dn s_in_bits):bit3" must
control "cold scale"         "layer_03_cold.bin:@:$(( $(cold_at 03 7 dn scales) + 9 )):bit5" must
control "hot expert sign"    "layer_02_packed.safetensors:exp.dn.rtr2.s_in_bits:0:bit3" info

# without a GPU device the sweep must not pass against itself
VK_DRIVER_FILES=/nonexistent VK_ICD_FILENAMES=/nonexistent sweep "$S" "$OUT/nogpu" "$OUT/nogpu.log" -ngl 99 --ref "$d.sw_whole_cpu"
[ $? -eq 1 ] && grep -aq "^FAIL: -ngl 99, but the model has no GPU device" "$OUT/nogpu.log"
check $? "(9) the sweep fails by itself when -ngl is given and no GPU device comes up ($(grep -a '^FAIL' "$OUT/nogpu.log" | head -1))"

if [ "${LAMQ_GATE_KEEP:-0}" != 1 ]; then
    rm -rf "$OUT"
fi
[ $fail -eq 0 ] && echo "GATE M6: PASS" || echo "GATE M6: FAIL"
exit $fail
