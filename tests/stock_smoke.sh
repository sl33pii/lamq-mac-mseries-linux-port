#!/usr/bin/env bash
# Stock llama.cpp still works with the port's libraries: run after every change to src/ or ggml/, next to the
# milestone gates. The test binaries must be as new as the libraries (run a full tools/build.sh 2 first).
# (1) test-llama-archs for the llama, inkling2, qwen4exp and qwen35 architectures on the CPU: models made with
#     llama_model_init_from_user, without a file. The last three are the stock graphs the port hooks into.
# (2) test-quantize-target: the same call, through the quantizer.
# (3) test-kv-cache.
# (4) With STOCK_SMOKE_MODEL=<gguf> (default: the Gemma Q4_K_M file, if it is there): 48 greedy tokens on
#     Vulkan equal those of the unmodified build in ~/src/llama.cpp/build.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$PORT/llama.cpp/build/bin"
BASE="${STOCK_SMOKE_BASELINE:-$HOME/src/llama.cpp/build/bin}"
MODEL="${STOCK_SMOKE_MODEL:-$HOME/src/lookatmyquant-out/gemma-4-E2B-it/stock_Q4_K_M.gguf}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
run() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }

stale="$(find "$PORT/llama.cpp/src" "$PORT/llama.cpp/ggml/src" "$PORT/llama.cpp/ggml/include" "$PORT/llama.cpp/include" -type f -newer "$BIN/test-llama-archs" 2>/dev/null | head -3)"
[ -z "$stale" ]; check $? "test binaries are newer than the sources${stale:+ (newer: $(echo $stale))}"

ARCHS='^(llama|inkling2|qwen4exp|qwen35)$'
run "$BIN/test-llama-archs" -a "$ARCHS" -b CPU > "$TMP/archs.log" 2>&1
check $? "test-llama-archs -a '$ARCHS' -b CPU ($(tail -1 "$TMP/archs.log" | cut -c1-80))"
for a in llama inkling2 qwen4exp qwen35; do
    grep -aq "$a" "$TMP/archs.log"; check $? "test-llama-archs ran $a"
done
run "$BIN/test-quantize-target" > "$TMP/quant.log" 2>&1
check $? "test-quantize-target ($(tail -1 "$TMP/quant.log" | cut -c1-80))"
run "$BIN/test-kv-cache" > "$TMP/kv.log" 2>&1
check $? "test-kv-cache"

if [ -f "$MODEL" ] && [ -x "$BASE/llama-completion" ]; then
    args=(-m "$MODEL" -ngl 99 -t 4 -c 1024 -b 64 -n 48 --temp 0 -no-cnv -p "The three laws of thermodynamics are")
    run "$BIN/llama-completion"  "${args[@]}" > "$TMP/port.out" 2> "$TMP/port.err"; check $? "stock model on the port build"
    run "$BASE/llama-completion" "${args[@]}" > "$TMP/base.out" 2> "$TMP/base.err"; check $? "stock model on the unmodified build"
    cmp -s "$TMP/port.out" "$TMP/base.out"
    check $? "same output ($(wc -c < "$TMP/port.out") bytes)"
else
    echo "SKIP: stock model or unmodified build not found"
fi

[ $fail -eq 0 ] && echo "STOCK SMOKE: PASS" || echo "STOCK SMOKE: FAIL"
exit $fail
