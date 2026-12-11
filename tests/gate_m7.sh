#!/usr/bin/env bash
# Gate M7: the real Qwen4-35B-A3B 3.5+10.6 GB split pack (models/qwen4-3.5-10.6, downloaded with
# tools/fetch_pack.py; the pack is data, nothing from it is run).
# The plan's checks:
# (1) at least 25 GB free on /home, before and after.
# (2) every file has the hash of the saved tree listing (SHA-256 for LFS files, git blob SHA-1 for the others).
#     The listing was compared with the Hub's when the pack was fetched (logs/m7_download.log, logs/m7_hashes.log);
#     LAMQ_GATE_ONLINE=1 asks the Hub again.
# (3) the index GGUF is built, is at most 0.5 GB, and every byte range it refers to lies inside its file: checked
#     from the GGUF with gguf-py (tools/verify_pack.py ranges) and through the loader's reader (test-lamq-rows).
# (4) layers 0, 1, 3, 20, 39: every linear, 4 resident and 4 cold experts per side, 64 random rows each: LAMQ's
#     NumPy decoders against the port's CPU dequant op on the bytes the index points at: 0 differing float32
#     values (tools/verify_pack.py rows). Negative control: three samples that read another row must fail.
# (5) 256 token embedding rows (every bucket) and 256 random PLE rows plus 8 of every PLE bucket, read by the
#     loaded model's readers, against LAMQ's NumPy readers within 1e-5 (test-lamq-ple). Negative control: the
#     same with one id changed in each list must fail.
# (6) the PLE hash with the pack's multipliers, head sizes and offsets from steering.safetensors: 0 mismatches.
# RSS: verify_pack.py and its tool stay under 3 GB (run under MemoryMax=3G). (5) reads through the loaded model,
# which is the model's size (under MemoryMax=5G).
# Added (PROGRESS.md, "Review M6" and "Next step"):
# (7) sweep through the store on the real pack: every packed weight and every expert of all 40 layers, the CPU
#     (256 MiB cache) against Vulkan (default cache): < 1e-4, no packed op off the GPU.
# (8) the real pack on Vulkan with an explicit -ngl and the default 1 GiB cache: loads, decodes 16 tokens (the
#     prompt went token by token before M9a and is one batch with scratch slots since), device memory under
#     5000 MiB, the store's statistics add up (calls = 16 x lookups without batch lookups, more with them). The same for a few tokens on the CPU.
#     The text and the speed are printed, not gated (M8 checks correctness).
# (9) the run-time guard for lookups that do not reach the store (Review M6, note 2) is live: with
#     LLAMA_LAMQ_GUARD_TEST=1 (the guard expects one lookup more) the run aborts with the guard's message.
# (10) a part with cold experts and a bfloat16 tensor is a load error (Review M6, note 3).
# LAMQ_GATE_KEEP=1 keeps the work files in out/m7_gate.
set -u
ulimit -c 0 # the negative controls abort: no core dumps of a 4 GB process
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
OUT="$PORT/out/m7_gate"
REPO="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
TREE="$PORT/hf-meta/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/_tree.json"
PACK="$PORT/models/qwen4-3.5-10.6"
INDEX="$PORT/models/qwen4-3.5-10.6.index.gguf"
PROMPT="The capital of France is"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
run()  { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
run3() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=3G -p MemorySwapMax=0 "$@"; }
run2c() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=200% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
store() { grep -a "lamq store: lookups" "$1" | tail -1 | sed 's/.*lamq store: //'; }
# adds_up <log> <what>: hot hits + cache hits + misses = calls. Every lookup counts 2 calls per distinct expert
# (the layer's 2 weights), so without batch lookups calls = 16 x lookups (one token, 8 experts). A batch lookup
# (M9a: a prompt batch, the sweep) carries more ids, 8 to 256 distinct experts, and the store does not print the
# calls of its batch lookups. With them the check is a range: calls less 16 for every single lookup is even and
# between 16 and 512 per batch lookup. (The few single lookups of the two-token warmup can count up to 32;
# their surplus stays in that remainder.)
# The counters are read from the part of the line before "; batches:", which has its own lookups and misses.
cnt() { store "$1" | sed 's/; batches:.*//' | sed -n "s/.*$2 = \([0-9]*\).*/\1/p"; }
adds_up() {
    local c h k m l b r ok
    l="$(cnt "$1" lookups)"; c="$(cnt "$1" calls)"; h="$(cnt "$1" "hot hits")"; k="$(cnt "$1" "cache hits")"; m="$(cnt "$1" misses)"
    b="$(store "$1" | sed -n 's/.*; batches: lookups = \([0-9]*\).*/\1/p')"; b="${b:-0}"
    ok=1
    if [ -n "$c" ] && [ "$c" -gt 0 ] && [ $((h + k + m)) -eq "$c" ]; then
        if [ "$b" -eq 0 ]; then [ $((16 * l)) -eq "$c" ] && ok=0
        else r=$((c - 16 * (l - b)))
             [ "$b" -le "$l" ] && [ $((r % 2)) -eq 0 ] && [ "$r" -ge $((16 * b)) ] && [ "$r" -le $((512 * b)) ] && ok=0; fi
    fi
    [ -n "$c" ] && [ -n "$l" ] && r=$((c - 16 * (l - b)))
    if [ "$b" -eq 0 ]; then check $ok "$2 store: hot hits ${h:-?} + cache hits ${k:-?} + misses ${m:-?} = calls ${c:-?} = 16 x lookups ${l:-?}"
    else check $ok "$2 store: hot hits ${h:-?} + cache hits ${k:-?} + misses ${m:-?} = calls ${c:-?} = 16 x $((l - b)) single lookups + ${r:-?} for $b batch lookups (even, 16 to 512 each)"; fi
}
temp() { sensors macsmc_hwmon-isa-0000 2>/dev/null | grep Tp0 | awk '{print $4}' | tr -d '+°C' | sort -n | tail -1; }

rm -rf "$OUT"; mkdir -p "$OUT"

echo "== (1) disk =="
g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "(1) $g GB free on /home before (at least 25)"

echo "== (2) hashes =="
if [ "${LAMQ_GATE_ONLINE:-0}" = 1 ]; then
    HF_HUB_OFFLINE=0 run3 "$PY" -I "$PORT/tools/fetch_pack.py" "$REPO" "$TREE" "$PACK" --verify > "$OUT/hashes.log" 2>&1
else
    run3 "$PY" -I "$PORT/tools/fetch_pack.py" "$REPO" "$TREE" "$PACK" --verify --offline > "$OUT/hashes.log" 2>&1
fi
check $? "(2) $(grep '^verified' "$OUT/hashes.log") ($(grep -m1 '^offline\|^hub revision' "$OUT/hashes.log"))"

echo "== (3) index GGUF and byte ranges =="
(cd "$PORT/llama.cpp" && run "$PY" -m conversion.lamq "$PACK" --outfile "$INDEX") > "$OUT/index.log" 2>&1
check $? "(3) index GGUF written ($(stat -c %s "$INDEX" 2>/dev/null) bytes; $(grep -o 'LAMQ: [0-9]* packed weights.*' "$OUT/index.log" | head -1))"
run3 "$PY" -I "$PORT/tools/verify_pack.py" ranges "$PACK" "$INDEX" > "$OUT/ranges.log" 2>&1
check $? "(3) gguf-py: $(grep '^ranges:' "$OUT/ranges.log"); $(grep '^index size' "$OUT/ranges.log"); $(grep '^peak RSS' "$OUT/ranges.log")"
run3 "$BIN/test-lamq-rows" -m "$INDEX" --check-ranges > "$OUT/ranges_tool.log" 2>&1
check $? "(3) loader's reader: $(grep -a '^ranges:' "$OUT/ranges_tool.log")"

echo "== (4) sampled rows against LAMQ's NumPy decoders =="
run3 "$PY" -I "$PORT/tools/verify_pack.py" rows "$PACK" "$INDEX" --tool "$BIN/test-lamq-rows" --work "$OUT/rows" > "$OUT/rows.log" 2>&1
rc=$?
grep -a '^  [a-z]' "$OUT/rows.log" | grep -v 'tool:' | sed 's/^/  /'
check $rc "(4) $(grep '^rows:' "$OUT/rows.log"); $(grep '^peak RSS' "$OUT/rows.log")"
grep -aq '^rows: 134 samples, 8576 rows, .* float32 values: 0 differ (0 differ in their bits), 0 all-zero' "$OUT/rows.log"
check $? "(4) 5 layers: 54 linears and 80 experts (40 resident, 40 cold), 64 rows each, identical bit for bit ($(grep -a 'tool: rows:' "$OUT/rows.log" | sed 's/.*tool: //'))"
run3 "$PY" -I "$PORT/tools/verify_pack.py" rows "$PACK" "$INDEX" --tool "$BIN/test-lamq-rows" --work "$OUT/rows_neg" --negative > "$OUT/rows_neg.log" 2>&1
[ $? -eq 1 ] && [ "$(grep -ac '^  DIFF' "$OUT/rows_neg.log")" -eq 3 ]
check $? "(4) negative control: 3 samples that read another row fail, the others pass ($(grep '^rows:' "$OUT/rows_neg.log" | cut -d: -f3-))"

echo "== (5) (6) embedding rows, PLE rows, PLE hash =="
G="$OUT/ple"
run3 "$PY" "$PORT/tools/lamq_ref.py" ple-golden "$PACK" "$G" > "$OUT/ple_golden.log" 2>&1
check $? "(5) PLE golden rows and hashes from LAMQ ($(grep 'hash set fixture' "$OUT/ple_golden.log" | sed 's/ple-golden: //'))"
run3 "$PY" -I "$PORT/tools/verify_pack.py" ple-strata "$PACK" "$G" > "$OUT/ple_strata.log" 2>&1
check $? "(5) $(grep '^ple-strata:' "$OUT/ple_strata.log")"
run3 "$PY" -I "$PORT/tools/verify_pack.py" embd-golden "$PACK" "$G" > "$OUT/embd_golden.log" 2>&1
check $? "(5) $(grep '^embd-golden:' "$OUT/embd_golden.log")"
run /usr/bin/time -v "$BIN/test-lamq-ple" "$G" "$INDEX" 99 > "$OUT/ple.log" 2>&1
rc=$?
grep -a '^PASS\|^FAIL' "$OUT/ple.log" | sed 's/^/  /'
check $rc "(5) (6) test-lamq-ple on the real pack, model on Vulkan (peak RSS $(($(grep -a 'Maximum resident' "$OUT/ple.log" | tr -dc 0-9) / 1024)) MiB)"
grep -aq '^PASS hash fixture: 10000 n-grams of 3 tokens, 16 heads: 0 mismatches' "$OUT/ple.log"; check $? "(6) PLE hash with the pack's multipliers: 0 mismatches"
grep -aq '^PASS rows: 424 rows of 128 (424 not zero), 21 buckets' "$OUT/ple.log";               check $? "(5) 424 PLE rows of 21 buckets within 1e-5"
grep -aq '^PASS embedding rows: 256 rows of 2048' "$OUT/ple.log";                                check $? "(5) 256 embedding rows within 1e-5"
# negative control: another id in each list
cp -r "$G" "$OUT/ple_neg"
"$PY" -I - "$OUT/ple_neg" <<'PYEOF'
import sys
import numpy as np
for name in ("rows.ids.i32", "embd.ids.i32"):
    ids = np.fromfile(f"{sys.argv[1]}/{name}", dtype=np.int32)
    ids[len(ids) // 2] += 1
    ids.tofile(f"{sys.argv[1]}/{name}")
PYEOF
run "$BIN/test-lamq-ple" "$OUT/ple_neg" "$INDEX" 99 > "$OUT/ple_neg.log" 2>&1
[ $? -eq 1 ] && grep -aq '^FAIL rows:' "$OUT/ple_neg.log" && grep -aq '^FAIL embedding rows:' "$OUT/ple_neg.log" && [ "$(grep -ac '^PASS hash' "$OUT/ple_neg.log")" -eq 3 ]
check $? "(5) negative control: one changed id fails the PLE rows and the embedding rows"

echo "== (7) sweep through the store, CPU against Vulkan =="
run2c "$BIN/test-lamq-sweep" -m "$INDEX" -o "$OUT/sw_cpu" --no-gpu --lamq-cache-mib 256 > "$OUT/sw_cpu.log" 2>&1
check $? "(7) sweep on the CPU ($(grep -a '^sweep: [0-9]* dense' "$OUT/sw_cpu.log" | cut -c8-))"
run "$BIN/test-lamq-sweep" -m "$INDEX" -o "$OUT/sw_vk" -ngl 99 --ref "$OUT/sw_cpu" > "$OUT/sw_vk.log" 2>&1
check $? "(7) sweep on Vulkan against the CPU: $(grep -a '^sweep: worst' "$OUT/sw_vk.log" | cut -c8-); $(grep -a '^sweep: packed ops' "$OUT/sw_vk.log" | cut -c8-)"
grep -aq '^sweep: 413 dense matrices, 80 expert weights' "$OUT/sw_vk.log" && grep -aq '^sweep: packed ops off the device: 0' "$OUT/sw_vk.log"
check $? "(7) 413 dense matrices and 80 expert weights swept, none off the device"
adds_up "$OUT/sw_vk.log" "(7) Vulkan sweep,"
rm -f "$OUT"/sw_cpu.bin "$OUT"/sw_vk.bin

echo "== (8) the real pack on Vulkan: load, memory, 16 tokens =="
run /usr/bin/time -v "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 1024 -n 16 --temp 0 -no-cnv -v -p "$PROMPT" > "$OUT/vk.out" 2> "$OUT/vk.log" < /dev/null
check $? "(8) llama-completion -ngl 99, 16 tokens"
echo "  text: $(tr '\n' ' ' < "$OUT/vk.out" | cut -c1-200)"
echo "  $(grep -a 'prompt eval time' "$OUT/vk.log" | tail -1 | sed 's/.*common_perf_print: *//')"
echo "  $(grep -a ' eval time' "$OUT/vk.log" | grep -v prompt | tail -1 | sed 's/.*common_perf_print: *//')"
echo "  $(grep -a 'LAMQ buffer size' "$OUT/vk.log" | tail -1 | sed 's/.*load_tensors: *//'); $(grep -a 'expert store:' "$OUT/vk.log" | tail -1 | sed 's/.*load_tensors: //')"
echo "  $(grep -a 'memory breakdown' "$OUT/vk.log" | tail -1 | sed 's/.*print: //')"
echo "  $(grep -a -- '- Vulkan0' "$OUT/vk.log" | tail -1 | sed 's/.*print: //')"
echo "  peak RSS $(($(grep -a 'Maximum resident' "$OUT/vk.log" | tr -dc 0-9) / 1024)) MiB; store: $(store "$OUT/vk.log")"
self="$(grep -a -- '- Vulkan0' "$OUT/vk.log" | tail -1 | sed -n 's/.*+ (\([0-9]*\) =.*/\1/p')"
[ -n "$self" ] && [ "$self" -gt 3000 ] && [ "$self" -lt 5000 ]; check $? "(8) device memory of the process: ${self:-?} MiB (under 5000)"
[ "$(tr -d '\n' < "$OUT/vk.out" | wc -c)" -gt "${#PROMPT}" ]; check $? "(8) text came out"
adds_up "$OUT/vk.log" "(8) Vulkan,"
! grep -aq 'expert lookups' "$OUT/vk.log"; check $? "(8) the lookup guard did not fire"
run2c /usr/bin/time -v "$BIN/llama-completion" -m "$INDEX" -ngl 0 --lamq-cache-mib 256 -t 2 -c 1024 -n 4 --temp 0 -no-cnv -v -p "$PROMPT" > "$OUT/cpu.out" 2> "$OUT/cpu.log" < /dev/null
check $? "(8) llama-completion on the CPU, 4 tokens (peak RSS $(($(grep -a 'Maximum resident' "$OUT/cpu.log" | tr -dc 0-9) / 1024)) MiB): $(tr '\n' ' ' < "$OUT/cpu.out" | cut -c1-120)"
adds_up "$OUT/cpu.log" "(8) CPU,"

echo "== (9) the lookup guard is live =="
LLAMA_LAMQ_GUARD_TEST=1 run "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 1024 -n 2 --temp 0 -no-cnv -p "$PROMPT" > "$OUT/guard_vk.out" 2> "$OUT/guard_vk.log" < /dev/null
[ $? -ne 0 ] && grep -aq 'lamq store: the graph has [0-9]* expert lookups, [0-9]* reached the store' "$OUT/guard_vk.log"
check $? "(9) Vulkan: $(grep -a -o 'lamq store: the graph has.*' "$OUT/guard_vk.log" | head -1)"
LLAMA_LAMQ_GUARD_TEST=1 run2c "$BIN/llama-completion" -m "$INDEX" -ngl 0 --lamq-cache-mib 256 -t 2 -c 1024 -n 2 --temp 0 -no-cnv -p "$PROMPT" > "$OUT/guard_cpu.out" 2> "$OUT/guard_cpu.log" < /dev/null
[ $? -ne 0 ] && grep -aq 'lamq store: the graph has [0-9]* expert lookups, [0-9]* reached the store' "$OUT/guard_cpu.log"
check $? "(9) CPU: $(grep -a -o 'lamq store: the graph has.*' "$OUT/guard_cpu.log" | head -1)"

echo "== (10) a bfloat16 tensor in a part with cold experts =="
cp "$INDEX" "$OUT/bf16.gguf"
"$PY" -I - "$OUT/bf16.gguf" > "$OUT/bf16.patch.log" 2>&1 <<'PYEOF'
import sys
import gguf
r = gguf.GGUFReader(sys.argv[1], "r+")
cold = r.get_field("lamq.part.cold_count").contents()
scales = r.get_field("lamq.part.scales").contents()
ip = next(i for i, c in enumerate(cold) if c > 0)
f = r.get_field("lamq.tensor.type")
part = f.parts[f.data[scales[ip]]]
assert int(part[0]) == 1, part  # float16
part[0] = 30                    # bfloat16
print(f"part {ip}: tensor {scales[ip]} ({r.get_field('lamq.tensor.names').contents()[scales[ip]]}) float16 -> bfloat16")
PYEOF
check $? "(10) index copy patched ($(tail -1 "$OUT/bf16.patch.log"))"
LLAMA_LAMQ_PACK_DIR="$PACK" run3 "$BIN/test-lamq-rows" -m "$OUT/bf16.gguf" --check-ranges > "$OUT/bf16.log" 2>&1
[ $? -ne 0 ] && grep -aq 'bfloat16 tensor, which the expert store cannot read' "$OUT/bf16.log"
check $? "(10) load error: $(grep -a 'bfloat16' "$OUT/bf16.log" | head -1 | cut -c1-200)"
LLAMA_LAMQ_PACK_DIR="$PACK" run3 "$BIN/test-lamq-rows" -m "$INDEX" --check-ranges > "$OUT/bf16_ok.log" 2>&1
check $? "(10) the unpatched index loads with LLAMA_LAMQ_PACK_DIR set the same way"

echo "== (1) disk =="
g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "(1) $g GB free on /home after (at least 25)"
echo "  temperature now: $(temp) C"

if [ "${LAMQ_GATE_KEEP:-0}" != 1 ]; then
    rm -rf "$OUT"
fi
[ $fail -eq 0 ] && echo "GATE M7: PASS" || echo "GATE M7: FAIL"
exit $fail
