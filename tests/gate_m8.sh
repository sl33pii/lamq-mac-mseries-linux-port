#!/usr/bin/env bash
# Gate M8: the real Qwen4 pack on the GPU against LAMQ's own PyTorch runtime on the CPU.
# The reference is not run here. It was made once with tools/qwen4_ref_run.py (see logs/m8_ref.log) and is kept in
# out/m8: qwen4_ref_tokens.json (two prompts of 32 tokens: one chat-templated, one code) and, per prompt, the
# logits, the MoE router's top-8 of every layer and position, and the router's probabilities.
# Gates as ruled by the orchestrator (PROGRESS.md, Log, "ruling on M8 gates"):
# (1) Vulkan against the reference over the 64 teacher-forced positions, with the reference's expert ids replayed
#     (LLAMA_LAMQ_REPLAY_IDS): mean KL(ref || port) <= 0.01 nats, top-1 agreement >= 95%.
#     Beside it, not gated: the routing flips of the port's own router under replay, and the free-running KL,
#     top-1 and flips.
# (2) Vulkan against the port on the CPU for the first 8 positions, with the CPU run's ids replayed: mean KL <= 1e-3.
#     Beside it, not gated: the same free-running. The CPU run is at CPUQuota=200%, 2 threads.
# (3) Greedy generation for the chat-templated "What is 17 times 23? Show the steps.", thinking off, free-running:
#     the text contains "391". Deviation: up to 192 new tokens, not 64 (the model writes the steps out in
#     Markdown and reaches the product after about 120 tokens; it stops by itself). Whether the first 64 tokens
#     hold "391" is printed.
# (4) during (3): device memory of the process <= 5000 MiB (llama.cpp's memory breakdown) and host memory
#     RssAnon <= 1500 MiB (sampled from /proc/<pid>/status twice a second; VmHWM is printed, it holds the mapped
#     device buffers and the mapped pack files).
# (5) no Tp0* sensor above 95 C during the gate (sampled every 3 s).
# Added:
# (6) negative control for (1): the chat prompt with the code prompt's ids replayed must fail (1)'s KL limit,
#     which also shows that the replay is live.
# (7) if the float32 diagnostic of the reference is there (out/m8/qwen4_f32diag_*: the same runtime with a float32
#     residual stream, REF_F32=1): Vulkan with its ids replayed against its logits, mean KL <= 1e-4 and top-1 >= 95%.
#     LAMQ's CPU path rounds the stream and the logits to bfloat16, which is most of what (1) measures; (7) is
#     the tighter check of the port's arithmetic. The free-running comparison is printed.
# Every run: the store's lookups = 40 x positions, and the lookup guard did not fire.
# LAMQ_GATE_KEEP=1 keeps the work files in out/m8_gate.
set -u
ulimit -c 0
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
OUT="$PORT/out/m8_gate"
REF="$PORT/out/m8"
INDEX="$PORT/models/qwen4-3.5-10.6.index.gguf"
FILTER="ffn_moe_topk,ffn_moe_probs-"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run()   { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
run2c() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=200% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
store() { grep -a "lamq store: lookups" "$1" | tail -1 | sed 's/.*lamq store: //'; }
toks() { "$PY" -I -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1]))[sys.argv[2]][:int(sys.argv[3])])))" "$REF/qwen4_ref_tokens.json" "$1" "$2"; }
field() { echo "$1" | sed -n "s/.*$2 \([^ ]*\).*/\1/p"; }
le() { "$PY" -I -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$2"; }
# cat2 <out.npy> <a.npy> <b.npy>: the positions of both prompts as one file
cat2() { "$PY" -I -c "import sys, numpy as np; np.save(sys.argv[1], np.concatenate([np.load(p) for p in sys.argv[2:]]))" "$@"; }
kl() { "$PY" "$PORT/tools/lamq_kl.py" "$@"; }
flips() { "$PY" "$PORT/tools/lamq_ids.py" flips "$@"; }
# top1_ok <kl line> <percent>: top-1 agreement at least that
top1_ok() { "$PY" -I -c "import sys; a, b = sys.argv[1].split('/'); sys.exit(0 if 100 * int(a) >= float(sys.argv[2]) * int(b) else 1)" "$(field "$1" top1)" "$2"; }
# drop <name>...: work files of the gate
drop() { local f; for f in "$@"; do rm -f "${OUT:?}/${f:?}"; done; }
# vk <name> <prompt> <positions> [ids.npy]: teacher-forced logits on Vulkan, token by token, with the routing dumped
vk() {
    local name="$1" prompt="$2" n="$3" ids="${4:-}"
    LLAMA_LAMQ_REPLAY_IDS="$ids" run "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$(toks "$prompt" "$n")" -o "$OUT/$name.npy" -ngl 99 -c 64 \
        --decode-from 0 -t 4 --dump "$OUT/$name" --dump-filter "$FILTER" > "$OUT/$name.log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] && grep -aq "lamq store: lookups = $((40 * n))," "$OUT/$name.log" && ! grep -aq 'expert lookups' "$OUT/$name.log"
    check $? "run $name: exit $rc, $((40 * n)) lookups, guard quiet ($(store "$OUT/$name.log" | cut -c1-110))"
    if [ -n "$ids" ]; then
        grep -aq 'replaying the expert ids' "$OUT/$name.log"; check $? "run $name: the replay was on"
        "$PY" "$PORT/tools/lamq_ids.py" extract "$OUT/$name" "$OUT/${name}_router" --router > /dev/null
    else
        "$PY" "$PORT/tools/lamq_ids.py" extract "$OUT/$name" "$OUT/$name" > /dev/null
    fi
    drop "$name.bin" "$name.idx"
}

mkdir -p "$OUT" "$PORT/logs"
find "${OUT:?}" -mindepth 1 -delete
: > "$OUT/temps.log"
"$PORT/tools/temp_watch.sh" $$ "$OUT/temps.log" 3 &

echo "== disk, reference =="
g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "$g GB free on /home before (at least 25)"
"$PY" -I - "$REF" <<'PYEOF'
import json, sys
import numpy as np
ref = sys.argv[1]
t = json.load(open(ref + "/qwen4_ref_tokens.json"))
n = 0
for p in ("chat", "code"):
    lg, ids, pr = (np.load(f"{ref}/qwen4_ref_{p}_{k}.npy") for k in ("logits", "ids", "probs"))
    assert lg.shape == (len(t[p]), 248320) and np.isfinite(lg).all(), lg.shape
    assert ids.shape == (len(t[p]), 40, 8) and ids.min() >= 0 and ids.max() < 256, ids.shape
    assert pr.shape == (len(t[p]), 40, 256)
    assert all(len(set(r.tolist())) == 8 for r in ids.reshape(-1, 8))
    # the saved ids are the top-8 of the saved probabilities
    assert all(set(np.argsort(-pr[q, l], kind="stable")[:8].tolist()) == set(ids[q, l].tolist()) or np.sort(pr[q, l])[-8] == np.sort(pr[q, l])[-9]
               for q in range(ids.shape[0]) for l in range(40))
    n += lg.shape[0]
assert n >= 48, n
print(n)
PYEOF
check $? "reference in out/m8: logits, router ids and probabilities of the chat and the code prompt, at least 48 positions"
[ -f "$PORT/logs/m8_ref.log" ] && echo "  reference run (logs/m8_ref.log): $(grep -a '^total' "$PORT/logs/m8_ref.log" | tail -1), wall $(grep -a 'Elapsed' "$PORT/logs/m8_ref.log" | sed 's/.*): //')"

echo "== (1) Vulkan against the reference, 64 positions =="
for p in chat code; do
    vk "vk_refids_$p" "$p" 32 "$REF/qwen4_ref_${p}_ids.npy"
    vk "vk_free_$p" "$p" 32
    echo "  $p, replayed:     $(kl "$REF/qwen4_ref_${p}_logits.npy" "$OUT/vk_refids_$p.npy")"
    echo "  $p, the port's own router under replay: $(flips "$REF/qwen4_ref_${p}_ids.npy" "$OUT/vk_refids_${p}_router_ids.npy" "$REF/qwen4_ref_${p}_probs.npy")"
    echo "  $p, free-running: $(kl "$REF/qwen4_ref_${p}_logits.npy" "$OUT/vk_free_$p.npy")"
    echo "  $p, free-running: $(flips "$REF/qwen4_ref_${p}_ids.npy" "$OUT/vk_free_${p}_ids.npy" "$REF/qwen4_ref_${p}_probs.npy")"
done
cat2 "$OUT/ref.npy" "$REF/qwen4_ref_chat_logits.npy" "$REF/qwen4_ref_code_logits.npy"
cat2 "$OUT/vk_refids.npy" "$OUT/vk_refids_chat.npy" "$OUT/vk_refids_code.npy"
cat2 "$OUT/vk_free.npy" "$OUT/vk_free_chat.npy" "$OUT/vk_free_code.npy"
r="$(kl "$OUT/ref.npy" "$OUT/vk_refids.npy")"
le "$(field "$r" kl_mean)" 0.01; check $? "(1) replayed, 64 positions: mean KL $(field "$r" kl_mean) <= 0.01 ($r)"
top1_ok "$r" 95; check $? "(1) replayed, 64 positions: top-1 $(field "$r" top1), at least 95%"
[ "$(field "$r" finite)" = 1 ]; check $? "(1) logits finite"
echo "  (1) free-running, 64 positions, not gated: $(kl "$OUT/ref.npy" "$OUT/vk_free.npy")"

echo "== (6) negative control: the chat prompt with the code prompt's ids =="
vk "vk_wrongids_chat" chat 32 "$REF/qwen4_ref_code_ids.npy"
r="$(kl "$REF/qwen4_ref_chat_logits.npy" "$OUT/vk_wrongids_chat.npy")"
! le "$(field "$r" kl_mean)" 0.01; check $? "(6) wrong ids fail (1): mean KL $(field "$r" kl_mean) > 0.01 ($r)"

if [ -f "$REF/qwen4_f32diag_chat_logits.npy" ]; then
    echo "== (7) Vulkan against the float32 diagnostic of the reference =="
    for p in chat code; do
        vk "vk_f32ids_$p" "$p" 32 "$REF/qwen4_f32diag_${p}_ids.npy"
        echo "  $p, replayed:     $(kl "$REF/qwen4_f32diag_${p}_logits.npy" "$OUT/vk_f32ids_$p.npy")"
        echo "  $p, free-running: $(kl "$REF/qwen4_f32diag_${p}_logits.npy" "$OUT/vk_free_$p.npy"); $(flips "$REF/qwen4_f32diag_${p}_ids.npy" "$OUT/vk_free_${p}_ids.npy" "$REF/qwen4_f32diag_${p}_probs.npy")"
        echo "  $p, the reference against its own float32 diagnostic: $(kl "$REF/qwen4_ref_${p}_logits.npy" "$REF/qwen4_f32diag_${p}_logits.npy"); $(flips "$REF/qwen4_ref_${p}_ids.npy" "$REF/qwen4_f32diag_${p}_ids.npy" "$REF/qwen4_ref_${p}_probs.npy")"
    done
    cat2 "$OUT/f32.npy" "$REF/qwen4_f32diag_chat_logits.npy" "$REF/qwen4_f32diag_code_logits.npy"
    cat2 "$OUT/vk_f32ids.npy" "$OUT/vk_f32ids_chat.npy" "$OUT/vk_f32ids_code.npy"
    r="$(kl "$OUT/f32.npy" "$OUT/vk_f32ids.npy")"
    le "$(field "$r" kl_mean)" 1e-4; check $? "(7) replayed, 64 positions: mean KL $(field "$r" kl_mean) <= 1e-4 ($r)"
    top1_ok "$r" 95; check $? "(7) replayed, 64 positions: top-1 $(field "$r" top1), at least 95%"
    echo "  (7) free-running, 64 positions, not gated: $(kl "$OUT/f32.npy" "$OUT/vk_free.npy")"
else
    echo "== (7) skipped: no float32 diagnostic in out/m8 =="
fi
drop ref.npy f32.npy vk_refids.npy vk_refids_chat.npy vk_refids_code.npy vk_f32ids.npy vk_f32ids_chat.npy vk_f32ids_code.npy vk_wrongids_chat.npy vk_free.npy

echo "== (2) Vulkan against the port on the CPU, first 8 positions of the chat prompt =="
run2c "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$(toks chat 8)" -o "$OUT/cpu8.npy" --no-gpu --lamq-cache-mib 256 -c 64 --decode-from 0 -t 2 \
    --dump "$OUT/cpu8" --dump-filter "$FILTER" > "$OUT/cpu8.log" 2>&1
rc=$?
[ $rc -eq 0 ] && grep -aq "lamq store: lookups = 320," "$OUT/cpu8.log" && ! grep -aq 'expert lookups' "$OUT/cpu8.log"
check $? "(2) CPU run: exit $rc, 320 lookups, guard quiet"
"$PY" "$PORT/tools/lamq_ids.py" extract "$OUT/cpu8" "$OUT/cpu8" > /dev/null
drop cpu8.bin cpu8.idx
vk "vk_cpuids8" chat 8 "$OUT/cpu8_ids.npy"
vk "vk_free8" chat 8
r="$(kl "$OUT/cpu8.npy" "$OUT/vk_cpuids8.npy")"
le "$(field "$r" kl_mean)" 1e-3; check $? "(2) replayed: mean KL $(field "$r" kl_mean) <= 1e-3 ($r)"
echo "  (2) the Vulkan router under replay: $(flips "$OUT/cpu8_ids.npy" "$OUT/vk_cpuids8_router_ids.npy" "$OUT/cpu8_probs.npy")"
echo "  (2) free-running, not gated: $(kl "$OUT/cpu8.npy" "$OUT/vk_free8.npy"); $(flips "$OUT/cpu8_ids.npy" "$OUT/vk_free8_ids.npy" "$OUT/cpu8_probs.npy")"

echo "== (3), (4) greedy generation, memory =="
"$PY" -I -c "import json,sys; open(sys.argv[2], 'w').write(json.load(open(sys.argv[1]))['q391_text'])" "$REF/qwen4_ref_tokens.json" "$OUT/q391.txt"
# systemd-run itself, not the run function: a scope execs the command, so $! is the process that is measured
systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 \
    "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 1024 -n 192 --temp 0 -no-cnv -v -f "$OUT/q391.txt" > "$OUT/gen.out" 2> "$OUT/gen.log" < /dev/null &
pid=$!
anon=0; hwm=0; parts=""
while kill -0 $pid 2>/dev/null; do
    st="$(cat "/proc/$pid/status" 2>/dev/null)"
    a="$(echo "$st" | awk '/^RssAnon/ { print $2 }')"; h="$(echo "$st" | awk '/^VmHWM/ { print $2 }')"
    [ -n "$a" ] && [ "$a" -gt "$anon" ] && anon="$a"
    [ -n "$h" ] && [ "$h" -gt "$hwm" ] && { hwm="$h"; parts="$(echo "$st" | awk '/^Rss(Anon|File|Shmem)/ { printf "%s %d MiB ", $1, $2 / 1024 }')"; }
    sleep 0.5
done
wait $pid; rc=$?
check $rc "(3) llama-completion -ngl 99, up to 192 tokens"
sed "s/^/  | /" "$OUT/gen.out"; echo
n_prompt="$(grep -a 'prompt eval time' "$OUT/gen.log" | tail -1 | sed -n 's|.*/ *\([0-9]*\) tokens.*|\1|p')"
[ "$n_prompt" = "$(toks q391 999 | tr ',' '\n' | wc -l)" ]; check $? "(3) the prompt is the chat template's $n_prompt tokens (thinking off)"
grep -aq 391 "$OUT/gen.out"; check $? "(3) the text contains 391"
echo "  $(grep -a ' eval time' "$OUT/gen.log" | grep -v prompt | tail -1 | sed 's/.*common_perf_print: *//')"
echo "  store: $(store "$OUT/gen.log")"
! grep -aq 'expert lookups' "$OUT/gen.log"; check $? "(3) the lookup guard did not fire"
run "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 1024 -n 64 --temp 0 -no-cnv -f "$OUT/q391.txt" > "$OUT/gen64.out" 2> /dev/null < /dev/null
echo "  the plan's 64 tokens, not gated: $(grep -aq 391 "$OUT/gen64.out" && echo "contain 391" || echo "do not reach 391; they end with: $(tail -c 60 "$OUT/gen64.out" | tr '\n' ' ')")"
echo "  $(grep -a -- '- Vulkan0' "$OUT/gen.log" | tail -1 | sed 's/.*print: //')"
self="$(grep -a -- '- Vulkan0' "$OUT/gen.log" | tail -1 | sed -n 's/.*+ (\([0-9]*\) =.*/\1/p')"
[ -n "$self" ] && [ "$self" -gt 3000 ] && [ "$self" -le 5000 ]; check $? "(4) device memory of the process: ${self:-?} MiB (at most 5000)"
# a VmHWM under 3000 MiB would mean that another process was sampled
[ $((hwm / 1024)) -gt 3000 ] && [ $((anon / 1024)) -le 1500 ]; check $? "(4) host memory, largest RssAnon: $((anon / 1024)) MiB (at most 1500); VmHWM $((hwm / 1024)) MiB with the mapped device buffers and pack files (at the peak: $parts)"

echo "== (5) temperature, disk =="
t="$(sort -k2 -n "$OUT/temps.log" | tail -1 | awk '{ print $2 }')"
le "${t:-999}" 95; check $? "(5) hottest Tp0* sensor during the gate: ${t:-?} C (at most 95; $(wc -l < "$OUT/temps.log") samples)"
g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "$g GB free on /home after (at least 25)"

if [ "${LAMQ_GATE_KEEP:-0}" != 1 ]; then
    find "${OUT:?}" -mindepth 1 -delete
    rmdir "${OUT:?}"
fi
[ $fail -eq 0 ] && echo "GATE M8: PASS" || echo "GATE M8: FAIL"
exit $fail
