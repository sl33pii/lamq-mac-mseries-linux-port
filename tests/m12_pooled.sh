#!/usr/bin/env bash
# M12, pooled embeddings on a packed head, CPU only (no Vulkan device is opened): the mean-pooled embedding of
# an input of more than 32 tokens is the mean of the rows that --pooling none gives. A pooled embeddings context
# has no head in its graph, so llama_context::decode must not cut its batch into ubatches of 32 tokens: each
# ubatch would write the pooled vector again, and the result would be the mean of the last one only.
# The --pooling none run has the head in its graph and is split (the positive control for the log check).
# Called by tests/gate_m12.sh; runs on its own too. -np 2: llama-embedding otherwise makes 256 sequence slots.
set -u
ulimit -c 0
PORT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$PORT/llama.cpp/build/bin"
INDEX="${1:-$PORT/models/qwen35-4b-1.2.index.gguf}"
OUT="${2:-$PORT/out/m12/pooled}"
TEXT="The quick brown fox jumps over the lazy dog near the river bank, while seven small birds watch from the old oak tree and the wind carries the smell of rain across the wide green valley toward the distant hills where shepherds keep their flocks until the evening."
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
rm -rf "$OUT"; mkdir -p "$OUT"
for p in mean none; do
    "$PORT/tools/capped" -- "$BIN/llama-embedding" -m "$INDEX" --device none -ngl 0 -t 4 -np 2 -c 256 -b 96 -ub 96 -lv 4 \
        --embd-normalize -1 --pooling $p --embd-output-format json -p "$TEXT" > "$OUT/$p.json" 2> "$OUT/$p.log" < /dev/null
    check $? "(3) pooled: llama-embedding --pooling $p on the CPU ($(sed -n 's/.*batch_decode: \(n_tokens = [0-9]*\).*/\1/p' "$OUT/$p.log"); $(grep -ao 'offloaded [0-9/]* layers to GPU' "$OUT/$p.log"))"
done
n="$(sed -n 's/.*batch_decode: n_tokens = \([0-9]*\).*/\1/p' "$OUT/mean.log")"
r="$(python3 -I - "$OUT/mean.json" "$OUT/none.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))["data"]
n = json.load(open(sys.argv[2]))["data"]
assert len(m) == 1, len(m)
m = m[0]["embedding"]
avg = [sum(r["embedding"][j] for r in n) / len(n) for j in range(len(m))]
num = sum((a - b) ** 2 for a, b in zip(avg, m)) ** 0.5
den = sum(a * a for a in avg) ** 0.5
print("%d %.2e" % (len(n), num / den))
PY
)"
rows="${r% *}"; rel="${r#* }"
[ "${n:-0}" -gt 32 ] && [ "$rows" = "$n" ] && awk -v a="$rel" 'BEGIN { exit !(a != "" && a + 0 <= 1e-5) }'
check $? "(3) pooled: mean embedding of ${n:-?} tokens (more than 32) against the mean of the ${rows:-?} rows of --pooling none: rel ${rel:-none} (at most 1e-5)"
! grep -aq 'LAMQ packed head' "$OUT/mean.log"
check $? "(3) pooled: the pooled run was not split (no head in its graph)"
ub="$(sed -n 's/.*LAMQ packed head: ubatch of \([0-9]*\) tokens with \([0-9]*\) outputs$/\2/p' "$OUT/none.log" | tr '\n' '+' | sed 's/+$//')"
[ -n "$ub" ] && [ "$((ub))" -eq "${n:-0}" ] && [ "$(echo "$ub" | tr '+' '\n' | sort -n | tail -1)" -le 32 ]
check $? "(3) pooled: the --pooling none run (head in the graph) was split, no pass above 32 outputs (${ub:-no split})"
rm -f "$OUT"/*.json
exit $fail
