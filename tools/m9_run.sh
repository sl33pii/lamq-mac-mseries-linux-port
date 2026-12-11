#!/bin/sh
# One timed llama-completion run of the real pack on the GPU, capped as the hard rules ask.
# m9_run.sh <prompt file> <n_predict> <log> [extra llama-completion arguments]
# Prints the timing and store lines of the log. Environment (LLAMA_LAMQ_*, GGML_VK_*) passes through.
PORT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LAMQ_BIN:-$PORT/llama.cpp/build/bin}"
INDEX="${LAMQ_INDEX:-$PORT/models/qwen4-3.5-10.6.index.gguf}"
prompt="$1"; n="$2"; log="$3"; shift 3
ulimit -c 0
systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 \
    "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 4096 -n "$n" --temp 0 -no-cnv -f "$prompt" "$@" > "$log.out" 2> "$log" < /dev/null &
pid=$!
: > "$log.temp"; : > "$log.mem"
"$PORT/tools/temp_watch.sh" $pid "$log.temp" 3 &
# the largest anonymous and shared (mapped device buffers) resident sizes, in MiB
( a=0; s=0
  while kill -0 $pid 2>/dev/null; do
      x=$(awk '/^RssAnon/ { print int($2 / 1024) }' /proc/$pid/status 2>/dev/null); y=$(awk '/^RssShmem/ { print int($2 / 1024) }' /proc/$pid/status 2>/dev/null)
      [ "${x:-0}" -gt $a ] && a=$x; [ "${y:-0}" -gt $s ] && s=$y
      echo "$a $s" > "$log.mem"; sleep 1
  done ) &
wait $pid; rc=$?
sleep 1.2
grep -E 'prompt eval time|^.* eval time|lamq store|n_ubatch|lamq prompt|lamq time' "$log" | sed 's/^llama_perf_context_print: *//'
echo "memory: RssAnon $(cut -d' ' -f1 "$log.mem") MiB, RssShmem $(cut -d' ' -f2 "$log.mem") MiB at most"
echo "exit $rc, peak $(sort -k2 -n "$log.temp" 2>/dev/null | tail -1 | cut -d' ' -f2) C"
exit $rc
