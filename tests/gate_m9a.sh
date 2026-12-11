#!/usr/bin/env bash
# Gate M9a: speed of the real Qwen4 split pack on the GPU, and the batch path that the prompt speed needs.
#
# The batch path (llama.cpp: scratch slots of the expert store, dequant + mat-mat for dense batches):
# (A) on the synthetic fewfmt fixture of M6 (rebuilt here by tests/gate_m6.sh, which is also the M6 regression):
#     a split pack with 2 cache slots per slab and the scratch slots on (LLAMA_LAMQ_CACHE_SLOTS=2
#     LLAMA_LAMQ_SCRATCH=1) against the whole pack, same ubatch: max relative difference <= 1e-6 on Vulkan and on
#     the CPU, as one batch, as batches of 9 tokens, and as a batch of 20 tokens followed by single tokens;
#     n_ubatch is not limited; the sweep through the store passes with the scratch slots.
# (B) on the real pack: 2 x 32 positions as one batch each, the ids of LAMQ's float32 diagnostic replayed
#     (out/m8/qwen4_f32diag_*): mean KL <= 1e-4, top-1 64/64; 40 lookups per prompt, lookup guard quiet.
# The plan's gates (PLAN.md M9; the configuration is CONFIG below):
# (1) decode, 128 new tokens after a 64-token prompt, stock routers, second run: >= 3.0 tok/s (target 5 to 10).
# (2) prompt processing, 512 tokens: >= 20 tok/s; with the time in reads and uploads.
# (3) the store statistics of those runs: hit rates and MiB read per token.
# (4) tests/gate_m8.sh passes (its log: logs/m9a_gate_m8_rerun.log).
# (6) a 2,000-token generation: no Tp0* sensor above 95 C, at least 25 GB free on /home.
# Also: the lookup guard is quiet in every run; resident memory of the runs (anonymous + mapped device buffers)
# stays under 5,000 MiB. The fast routers are measured for the record.
#
# usage: tests/gate_m9a.sh    (about 25 minutes; LAMQ_GATE_SKIP_M6=1 / LAMQ_GATE_SKIP_M8=1 reuse out/m6_gate and the last M8 log)
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
INDEX="$PORT/models/qwen4-3.5-10.6.index.gguf"
REF="$PORT/out/m8"
OUT="$PORT/out/m9a_gate"
M6="$PORT/out/m6_gate"
LOGS="$PORT/logs"
# the configuration M9a measured as best within 5 GB per process: 768 MiB of cache slots, direct I/O
CONFIG=(--lamq-cache-mib 768 -c 4096 -ub 512)
export LLAMA_LAMQ_DIRECT_IO=1 LLAMA_LAMQ_STATS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
ulimit -c 0
mkdir -p "$OUT" "$LOGS"

fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
run() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
field() { echo "$1" | sed -n "s/.*$2 \([^ ]*\).*/\1/p"; }
ge() { "$PY" -I -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "${1:-nan}" "$2"; }
le() { "$PY" -I -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "${1:-nan}" "$2"; }
store() { grep -a "lamq store: lookups" "$1" | tail -1 | sed 's/.*lamq store: //'; }
cnt() { store "$1" | sed -n "s/.*[;,] $2 = \([0-9.]*\).*/\1/p" | head -1; }
quiet() { ! grep -aq 'expert lookups' "$1"; }
kl() { "$PY" "$PORT/tools/lamq_kl.py" "$@" 2>&1; }

echo "== (A) the batch path on the fewfmt fixture =="
if [ "${LAMQ_GATE_SKIP_M6:-0}" != 1 ] || [ ! -f "$M6/fewfmt.split.gguf" ]; then
    LAMQ_GATE_KEEP=1 "$PORT/tests/gate_m6.sh" > "$LOGS/m9a_gate_m6_rerun.log" 2>&1
    check $? "tests/gate_m6.sh ($(grep -c '^PASS' "$LOGS/m9a_gate_m6_rerun.log") checks pass, $(grep -c '^FAIL' "$LOGS/m9a_gate_m6_rerun.log") fail; logs/m9a_gate_m6_rerun.log)"
fi
TOKENS="$("$PY" -c 'print(",".join(str((37 * i + 11) % 227) for i in range(45)))')"
W="$M6/fewfmt.whole.gguf"; S="$M6/fewfmt.split.gguf"
# pair <name> <args...>: the whole pack, and the split pack with 2 cache slots and the scratch slots, same arguments
pair() {
    local name="$1" line; shift
    run "$BIN/llama-lamq-logits" -m "$W" --tokens "$TOKENS" -o "$OUT/fx_${name}_whole.npy" -t 4 "$@" > "$OUT/fx_${name}_whole.log" 2>&1
    check $? "fixture, $name: whole pack"
    LLAMA_LAMQ_CACHE_SLOTS=2 LLAMA_LAMQ_SCRATCH=1 LLAMA_LAMQ_DIRECT_IO=0 run "$BIN/llama-lamq-logits" -m "$S" --tokens "$TOKENS" -o "$OUT/fx_${name}_split.npy" -t 4 "$@" > "$OUT/fx_${name}_split.log" 2>&1
    check $? "fixture, $name: split pack, 2 cache slots, scratch slots"
    line="$(kl "$OUT/fx_${name}_whole.npy" "$OUT/fx_${name}_split.npy")"
    le "$(field "$line" max_rel)" 1e-6 && [ "$(field "$line" finite)" = 1 ]
    check $? "fixture, $name: split vs whole, max relative difference $(field "$line" max_rel) <= 1e-6"
    ! grep -aq 'n_ubatch .* -> ' "$OUT/fx_${name}_split.log" && [ "$(cnt "$OUT/fx_${name}_split.log" 'batches: lookups')" -gt 0 ] 2>/dev/null && quiet "$OUT/fx_${name}_split.log"
    check $? "fixture, $name: n_ubatch not limited, batches served with scratch slots, guard quiet ($(store "$OUT/fx_${name}_split.log" | sed 's/, read = .*; batches/; batches/'))"
}
pair vk_batch -ngl 99
pair vk_ub9 -ngl 99 -ub 9
pair vk_b20_decode -ngl 99 --decode-from 20
pair cpu_batch --no-gpu
pair cpu_b20_decode --no-gpu --decode-from 20
run "$BIN/test-lamq-sweep" -m "$W" -o "$OUT/sw_whole_cpu" --no-gpu > "$OUT/sw_whole_cpu.log" 2>&1
check $? "fixture: sweep of the whole pack on the CPU (the reference)"
LLAMA_LAMQ_CACHE_SLOTS=2 LLAMA_LAMQ_SCRATCH=1 LLAMA_LAMQ_DIRECT_IO=0 run "$BIN/test-lamq-sweep" -m "$S" -o "$OUT/sw_split_vk" -ngl 99 --ref "$OUT/sw_whole_cpu" > "$OUT/sw_split_vk.log" 2>&1
check $? "fixture: sweep, split on Vulkan with 2 cache slots and scratch slots vs whole on the CPU at 1e-4 ($(grep -a '^sweep: worst' "$OUT/sw_split_vk.log" | cut -c8-); $(grep -a '^sweep: lamq store' "$OUT/sw_split_vk.log" | cut -c8- | sed 's/, read = .*; batches/; batches/'))"

echo "== (B) the batch path on the real pack against the float32 diagnostic =="
toks() { "$PY" -I -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1]))[sys.argv[2]][:int(sys.argv[3])])))" "$REF/qwen4_ref_tokens.json" "$1" "$2"; }
for p in chat code; do
    LLAMA_LAMQ_REPLAY_IDS="$REF/qwen4_f32diag_${p}_ids.npy" run "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$(toks "$p" 32)" -o "$OUT/batch_$p.npy" \
        -ngl 99 -c 64 -t 4 --lamq-cache-mib 768 > "$OUT/batch_$p.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && grep -aq "lamq store: lookups = 40," "$OUT/batch_$p.log" && quiet "$OUT/batch_$p.log" && [ "$(cnt "$OUT/batch_$p.log" 'batches: lookups')" = 40 ]
    check $? "real pack, $p: 32 positions as one batch, exit $rc, 40 lookups, all with scratch slots, guard quiet"
done
"$PY" -I -c "import sys, numpy as np; np.save(sys.argv[1], np.concatenate([np.load(p) for p in sys.argv[2:]]))" "$OUT/batch.npy" "$OUT/batch_chat.npy" "$OUT/batch_code.npy"
"$PY" -I -c "import sys, numpy as np; np.save(sys.argv[1], np.concatenate([np.load(p) for p in sys.argv[2:]]))" "$OUT/f32.npy" "$REF/qwen4_f32diag_chat_logits.npy" "$REF/qwen4_f32diag_code_logits.npy"
line="$(kl "$OUT/f32.npy" "$OUT/batch.npy")"
echo "  $line"
le "$(field "$line" kl_mean)" 1e-4 && [ "$(field "$line" top1)" = 64/64 ]
check $? "(B) batch path vs the float32 diagnostic, its ids replayed: mean KL $(field "$line" kl_mean) <= 1e-4, top-1 $(field "$line" top1)"
rm -f "$OUT/batch.npy" "$OUT/f32.npy" "$OUT"/batch_c*.npy

echo "== speed (${CONFIG[*]}, LLAMA_LAMQ_DIRECT_IO=1, 4 threads) =="
[ -f "$OUT/p64.txt" ] || "$PY" "$PORT/tools/mk_prompt.py" "$BIN/llama-tokenize" "$INDEX" "$PORT/tests/m9a_prompt.txt" 64 "$OUT/p64.txt"
[ -f "$OUT/p512.txt" ] || "$PY" "$PORT/tools/mk_prompt.py" "$BIN/llama-tokenize" "$INDEX" "$PORT/tests/m9a_prompt.txt" 512 "$OUT/p512.txt"
peak=0
# timed <name> <prompt> <n_predict> [args]: sets pp (prompt tok/s), tg (decode tok/s), rc; the log is $OUT/<name>.log
timed() {
    local name="$1" prompt="$2" n="$3" t; shift 3
    "$PORT/tools/m9_run.sh" "$prompt" "$n" "$OUT/$name.log" "${CONFIG[@]}" "$@" > "$OUT/$name.sum" 2>&1; rc=$?
    pp="$(sed -n 's/.*prompt eval time.*, *\([0-9.]*\) tokens per second.*/\1/p' "$OUT/$name.log" | tail -1)"
    tg="$(grep -a ' eval time' "$OUT/$name.log" | grep -av prompt | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p' | tail -1)"
    mem="$(awk '{ print $1 + $2 }' "$OUT/$name.log.mem")"
    t="$(sort -k2 -n "$OUT/$name.log.temp" | tail -1 | cut -d' ' -f2)"
    [ "${t%.*}" -gt "${peak%.*}" ] 2>/dev/null && peak="$t"
    quiet "$OUT/$name.log" && [ "$mem" -le 5000 ]
    check $? "$name: guard quiet, resident memory $mem MiB <= 5000 ($(cat "$OUT/$name.log.mem" | sed 's/ / anonymous + /') mapped), hottest sensor $t C"
}
# per_token <log> <tokens>: MiB read per token
per_token() { "$PY" -I -c "import sys; print('%.1f' % (float(sys.argv[1]) / float(sys.argv[2])))" "$(store "$1" | sed -n 's/.*misses = [0-9]*, evictions[^,]*, read = \([0-9.]*\) MiB.*/\1/p')" "$2"; }

timed prompt512 "$OUT/p512.txt" 1
ge "$pp" 20; check $? "(2) prompt processing, 512 tokens: $pp tok/s >= 20 (exit $rc)"
echo "  (2) stages: $(sed -n 's/.*prompt eval time = *\([0-9.]*\) ms.*/\1/p' "$OUT/prompt512.log" | tail -1) ms in all; store: $(store "$OUT/prompt512.log" | sed 's/.*read = /read = /')"

timed decode_warmup "$OUT/p64.txt" 128
timed decode "$OUT/p64.txt" 128
ge "$tg" 3.0; check $? "(1) decode, 128 tokens after a 64-token prompt, stock routers, second run: $tg tok/s >= 3.0 (prompt $pp tok/s; exit $rc)"
s="$(store "$OUT/decode.log")"
[ -n "$s" ] && echo "$s" | grep -q 'hit rate'
check $? "(3) store statistics: $s"
echo "  (3) $(per_token "$OUT/decode.log" 191) MiB read per token over the 64 + 127 tokens of the run"

timed decode_fast "$OUT/p64.txt" 128 --lamq-router-mode fast
echo "  for the record, fast routers: decode $tg tok/s, prompt $pp tok/s, $(per_token "$OUT/decode_fast.log" 191) MiB read per token; $(store "$OUT/decode_fast.log" | sed 's/.*(hit rate/(hit rate/;s/;.*//')"

echo "== (6) 2,000 tokens =="
timed long "$OUT/p64.txt" 2000 --ignore-eos
n_gen="$(grep -a ' eval time' "$OUT/long.log" | grep -av prompt | sed -n 's/.*\/ *\([0-9]*\) runs.*/\1/p' | tail -1)"
t_long="$(sort -k2 -n "$OUT/long.log.temp" | tail -1 | cut -d' ' -f2)"
[ "$rc" -eq 0 ] && [ "${n_gen:-0}" -ge 1999 ] && le "$t_long" 95 && [ "$(free_gb)" -ge 25 ]
check $? "(6) ${n_gen:-?} tokens generated at $tg tok/s (exit $rc), hottest Tp0* sensor $t_long C <= 95, $(free_gb) GB free >= 25"
echo "  (6) store: $(store "$OUT/long.log"); $(per_token "$OUT/long.log" 2063) MiB read per token"
echo "  (6) the text ends: $(tail -c 160 "$OUT/long.log.out" | tr '\n' ' ')"

echo "== (4) gate M8 =="
if [ "${LAMQ_GATE_SKIP_M8:-0}" != 1 ]; then
    "$PORT/tests/gate_m8.sh" > "$LOGS/m9a_gate_m8_rerun.log" 2>&1
fi
tail -1 "$LOGS/m9a_gate_m8_rerun.log" | grep -q 'GATE M8: PASS'
check $? "(4) tests/gate_m8.sh: $(tail -1 "$LOGS/m9a_gate_m8_rerun.log") ($(grep -c '^PASS' "$LOGS/m9a_gate_m8_rerun.log") checks; $(grep -a '^PASS: (1)' "$LOGS/m9a_gate_m8_rerun.log" | head -1 | cut -c1-140))"

echo "hottest Tp0* sensor over the speed runs: $peak C; /home: $(free_gb) GB free"
[ "$(free_gb)" -ge 25 ]; check $? "at least 25 GB free on /home"
if [ $fail -eq 0 ]; then echo "GATE M9a: PASS"; else echo "GATE M9a: FAIL"; fi
exit $fail
