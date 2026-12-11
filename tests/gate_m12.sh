#!/usr/bin/env bash
# Gate M12: the Qwen3.5-4B LookAtMyQuant 2 pack, 1.2 GB (models/qwen35-4b-1.2, downloaded with
# tools/fetch_pack.py; the pack is data, nothing from it is run). Layout "opgraph-packed-1": artifact.json and
# one blob; every linear is row groups of scalar trellis codes (1 to 4 bits) behind one input rotation, the
# embedding, which is also the head, is 11 buckets of trellis or Lloyd-Max rows. PLAN.md, M12.
#
# (0) at least 25 GB free on /home; every file has the hash of the saved tree listing.
# (1) format inventory: the converter takes every tensor of the pack (it refuses a format, a metadata key or a
#     tensor it does not know) and the index GGUF's byte ranges lie inside the blob; 64 random rows of 10 linears
#     (every kind) and of all 11 embedding buckets: LAMQ's compiler_artifact.decode_rotated against the port's CPU
#     dequant op: 0 differing float32 values. Negative control: two samples that read another row must fail.
#     The two rotation widths of the model (2560 = 128 x Paley 20, 9216 = 128 x Paley 72) against LAMQ's own
#     rotation: CPU within 1e-5, Vulkan within 1e-4.
# (2) sweep (test-lamq-sweep): all 201 packed weights (200 linears and the head) on the CPU against Vulkan:
#     at most 1e-4, no packed op off the GPU. Added: the CPU results against W x in float64, W being the matrix
#     the pack stands for (decode_rotated, then the rotation of LAMQ's pack_dense.forward): at most 1e-5.
# (3) the whole model on Vulkan against the reference on 3 fixed prompts x 128 generated tokens: mean KL < 1e-2
#     and top-1 at least 95% for each prompt, token by token (the decode path) and as one batch with logits at
#     every position (the prompt path). The reference is transformers' Qwen3_5TextModel in float32 with the matrices the pack stands for
#     (LAMQ has no CPU runtime for this model; its own reference, pack_dense.write_reference, is this one), fed
#     the tokens the port generated. It takes about 5 minutes and is kept in out/m12/ref; the gate makes it
#     again when the port generates other tokens, or with LAMQ_GATE_REF=run.
#     Logits at all of 179 positions in one pass make GPU work of the packed head that runs into the driver's
#     timeout (lost device, and the GPU stays off until a reboot), so llama_context::decode splits a batch
#     with more than 32 outputs into ubatches of at most 32 tokens. The gate checks that every such batch was
#     split, that no pass had more than 32 outputs, and that a batch with at most 32 outputs was left alone.
#     Pooled embeddings (tests/m12_pooled.sh, CPU only): a pooled embeddings context has no head in its graph and
#     is not split; the mean-pooled embedding of more than 32 tokens is the mean of the --pooling none rows.
# (4) llama-completion -ngl 99 answers "What is 17 times 23?" with 391 through the chat template; the graph has
#     no CPU fallback; prompt and decode speed are printed.
# (5) tests/stock_smoke.sh (with qwen35) and tools/qwen4-check are separate: run them after a full build.
# LAMQ_GATE_KEEP=1 keeps the port's logit files in out/m12/gate.
set -u
ulimit -c 0
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
BIN="$PORT/llama.cpp/build/bin"
OUT="$PORT/out/m12/gate"
REF="$PORT/out/m12/ref"
NAME="Qwen3.5-4B-LookAtMyQuant-1.2GB"
TREE="$PORT/hf-meta/$NAME/_tree.json"
PACK="$PORT/models/qwen35-4b-1.2"
INDEX="$PORT/models/qwen35-4b-1.2.index.gguf"
DEV="${LAMQ_GATE_DEVICE:-Vulkan0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
run()  { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=5G -p MemorySwapMax=0 "$@"; }
run3() { systemd-run --user --scope -q --slice=lamq.slice -p CPUQuota=400% -p MemoryMax=3G -p MemorySwapMax=0 "$@"; }
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
le() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a != "" && a == a + 0 && a + 0 <= b + 0) }'; }
free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
temp() { sensors macsmc_hwmon-isa-0000 2>/dev/null | grep Tp0 | awk '{print $4}' | tr -d '+°C' | sort -n | tail -1; }

rm -rf "$OUT"; mkdir -p "$OUT" "$REF"

vulkaninfo --summary 2>/dev/null | grep -q deviceName || { echo "FAIL: no Vulkan device (after a lost device the GPU stays off until a reboot)"; echo "GATE M12: FAIL"; exit 1; }

echo "== (0) disk, hashes =="
g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "(0) $g GB free on /home (at least 25)"
run3 "$PY" -I "$PORT/tools/fetch_pack.py" "shinmegamiboson/$NAME" "$TREE" "$PACK" --verify --offline > "$OUT/hashes.log" 2>&1
check $? "(0) $(grep '^verified' "$OUT/hashes.log")"

echo "== (1) formats, index, sampled rows, rotations =="
"$PY" -I "$PORT/probes/opgraph_inventory.py" "$PACK" > "$OUT/inventory.log" 2>&1
grep -q '^unknown metadata keys: \[\]$' "$OUT/inventory.log" && grep -q '^tensors not referenced: \[\] missing: \[\]$' "$OUT/inventory.log"
check $? "(1) inventory: $(grep -c "^   ('" "$OUT/inventory.log") group variants ($(sed -n "s/^   ('[a-z]*', '\([a-z]*\)', \([0-9]\).*/\1 \2/p" "$OUT/inventory.log" | sort -u | tr '\n' ',' | sed 's/,$//')), no unknown metadata key, every tensor of the blob referenced"
(cd "$PORT/llama.cpp" && run "$PY" -m conversion.lamq "$PACK" --outfile "$INDEX") > "$OUT/index.log" 2>&1
check $? "(1) the converter takes the whole pack: index GGUF of $(stat -c %s "$INDEX" 2>/dev/null) bytes ($(grep -o 'LAMQ: [0-9]* packed weights.*' "$OUT/index.log" | head -1))"
run3 "$PY" "$PORT/tools/q35_ref.py" rows "$PACK" "$INDEX" --tool "$BIN/test-lamq-rows" --work "$OUT/rows" > "$OUT/rows.log" 2>&1
rc=$?
grep -aq 'tool: ranges: 1 files, [0-9]* tensors, .*: 0 outside their file' "$OUT/rows.log"
check $? "(1) loader's reader: $(grep -a 'tool: ranges:' "$OUT/rows.log" | sed 's/.*tool: ranges: //')"
check $rc "(1) $(grep '^rows:' "$OUT/rows.log"); $(grep '^peak RSS' "$OUT/rows.log")"
grep -aq '^rows: 21 samples (10 linears, 11 embedding buckets), 1344 rows, .* float32 values: 0 differ (0 differ in their bits), 0 all-zero' "$OUT/rows.log"
check $? "(1) 10 linears and 11 embedding buckets, 64 rows each, identical bit for bit"
run3 "$PY" "$PORT/tools/q35_ref.py" rows "$PACK" "$INDEX" --tool "$BIN/test-lamq-rows" --work "$OUT/rows_neg" --negative > "$OUT/rows_neg.log" 2>&1
[ $? -eq 1 ] && [ "$(grep -ac '^  DIFF' "$OUT/rows_neg.log")" -eq 2 ]
check $? "(1) negative control: 2 samples that read another row fail, the others pass ($(grep '^rows:' "$OUT/rows_neg.log" | cut -d: -f3-))"
"$PY" "$PORT/tools/lamq_ref.py" golden-m3 "$OUT/golden" > "$OUT/golden.log" 2>&1 && "$BIN/test-lamq-rot" "$OUT/golden" "$DEV" > "$OUT/rot.log" 2>&1
check $? "(1) test-lamq-rot exits 0"
rm -rf "$OUT/golden"
for n in 2560 9216; do
    l="$(grep -a "^rot rot_${n}_paley " "$OUT/rot.log")"
    c="$(echo "$l" | sed 's/.*CPU vs ref: \([^|]*\)|.*/\1/' | grep -o '[0-9.]*e[+-][0-9]*' | sort -g | tail -1)"
    v="$(echo "$l" | sed -n "s/.*| $DEV vs ref \([0-9.e+-]*\),.*/\1/p")"
    echo "$l" | grep -q "| OK$" && le "$c" 1e-5 && le "$v" 1e-4
    check $? "(1) rotation of width $n: CPU $c (at most 1e-5), $DEV ${v:-not run} (at most 1e-4)"
done

echo "== (2) every packed weight: CPU against $DEV, and against the matrix the pack stands for =="
run "$BIN/test-lamq-sweep" -m "$INDEX" -o "$OUT/sw_cpu" --no-gpu > "$OUT/sw_cpu.log" 2>&1
check $? "(2) sweep on the CPU ($(grep -a '^sweep: [0-9]* dense' "$OUT/sw_cpu.log" | cut -c8-))"
run "$BIN/test-lamq-sweep" -m "$INDEX" -o "$OUT/sw_vk" -ngl 99 --ref "$OUT/sw_cpu" > "$OUT/sw_vk.log" 2>&1
check $? "(2) sweep on $DEV against the CPU: $(grep -a '^sweep: worst' "$OUT/sw_vk.log" | cut -c8-)"
grep -aq '^sweep: 201 dense matrices, 0 expert weights, 201 cases' "$OUT/sw_vk.log"; check $? "(2) 201 packed weights swept"
grep -aq '^sweep: packed ops off the device: 0' "$OUT/sw_vk.log"; check $? "(2) no packed op left the GPU ($(grep -a '^sweep: packed ops' "$OUT/sw_vk.log" | cut -c8-))"
run "$PY" "$PORT/tools/q35_ref.py" effective "$PACK" "$INDEX" "$OUT/sw_cpu" > "$OUT/effective.log" 2>&1
check $? "(2) $(grep '^effective:' "$OUT/effective.log"); $(grep '^peak RSS' "$OUT/effective.log")"
rm -f "$OUT"/sw_cpu.bin "$OUT"/sw_vk.bin

echo "== (3) whole model on $DEV against the reference =="
G="$OUT/seq"; mkdir -p "$G"
run "$PY" "$PORT/tools/q35_ref.py" prompts "$PACK" "$G" > "$OUT/prompts.log" 2>&1
check $? "(3) 3 prompts through the pack's chat template ($(grep -c '^prompt' "$OUT/prompts.log"))"
for i in 0 1 2; do
    run "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 1024 -n 160 --temp 0 -no-cnv --no-display-prompt --special -f "$G/prompt$i.txt" > "$G/gen$i.txt" 2> "$OUT/gen$i.log" < /dev/null
    check $? "(3) prompt $i: 160 greedy tokens on $DEV ($(grep -a 'eval time' "$OUT/gen$i.log" | grep -v prompt | sed 's/.*( *//; s/)//'); hottest sensor $(temp) C): $(tr '\n' ' ' < "$G/gen$i.txt" | cut -c1-70)..."
done
run "$PY" "$PORT/tools/q35_ref.py" tokens "$PACK" "$G" > "$OUT/tokens.log" 2>&1
check $? "(3) prompt + 128 generated tokens each ($(sed 's/^prompt [0-9]: //' "$OUT/tokens.log" | tr '\n' ';'))"
same=1
for i in 0 1 2; do cmp -s "$G/ids$i.txt" "$REF/ids$i.txt" || same=0; [ -f "$REF/ref$i.npy" ] || same=0; done
if [ "$same" = 0 ] || [ "${LAMQ_GATE_REF:-}" = run ]; then
    rm -f "$REF"/ref?.npy; cp "$G"/ids?.txt "$G"/n_prompt?.txt "$G"/prompt?.txt "$G"/gen?.txt "$REF/"
    run /usr/bin/time -v "$PY" "$PORT/tools/q35_ref.py" reference "$PACK" "$REF" > "$REF/reference.log" 2>&1
    check $? "(3) reference made: $(grep -c '^reference [0-9]' "$REF/reference.log") sequences, $(grep 'Elapsed' "$REF/reference.log" | sed 's/.*: //') elapsed, $(grep '^peak RSS' "$REF/reference.log")"
else
    echo "      reference of out/m12/ref reused: the port generated the same tokens ($(grep -c '^reference [0-9]' "$REF/reference.log") sequences, $(grep '^peak RSS' "$REF/reference.log"))"
fi
kl() { "$PY" "$PORT/tools/lamq_kl.py" "$@"; }
field() { echo "$1" | sed -n "s/.*$2 \([^ ]*\).*/\1/p"; }
for i in 0 1 2; do
    np="$(cat "$G/n_prompt$i.txt")"; ids="$(cat "$G/ids$i.txt")"
    n="$(echo "$ids" | tr ',' '\n' | wc -l)"
    # the positions whose logits predict the 128 generated tokens
    only="$(seq -s, $((np - 1)) $((n - 2)))"
    run "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$ids" -o "$OUT/dec$i.npy" -ngl 99 -t 4 -c 1024 --decode-from "$np" > "$OUT/logits_dec$i.log" 2>&1
    check $? "(3) prompt $i: logits on $DEV, the prompt as a batch and $((n - np)) tokens one by one"
    run "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$ids" -o "$OUT/batch$i.npy" -ngl 99 -t 4 -c 1024 > "$OUT/logits_batch$i.log" 2>&1
    check $? "(3) prompt $i: logits on $DEV, all $n positions as one batch"
    # the split of the batches with more than 32 outputs: the whole sequence here, and the prompt of the run before
    for how in dec batch; do
        [ $how = dec ] && nb=$np || nb=$n
        l="$OUT/logits_$how$i.log"
        sp="$(grep -ac "LAMQ packed head: batch of $nb tokens with $nb outputs split into ubatches of at most 32 tokens" "$l")"
        ub="$(sed -n 's/.*LAMQ packed head: ubatch of \([0-9]*\) tokens with \([0-9]*\) outputs$/\2/p' "$l" | tr '\n' '+' | sed 's/+$//')"
        if [ "$nb" -gt 32 ]; then
            [ "$sp" -eq 1 ] && [ "$((ub))" -eq "$nb" ] && [ "$(echo "$ub" | tr '+' '\n' | sort -n | tail -1)" -le 32 ]
            check $? "(3) prompt $i, $how: the batch of $nb outputs was split, no pass above 32 outputs ($ub)"
        else
            [ "$sp" -eq 0 ] && [ -z "$ub" ] && ! grep -aq 'LAMQ packed head' "$l"
            check $? "(3) prompt $i, $how: the batch of $nb outputs was not split"
        fi
    done
    for how in dec batch; do
        r="$(kl "$REF/ref$i.npy" "$OUT/$how$i.npy" --only "$only" 2>&1)"
        a="$(kl "$REF/ref$i.npy" "$OUT/$how$i.npy" 2>&1)"
        k="$(field "$r" kl_mean)"; t="$(field "$r" top1)"
        le "$k" 1e-2 && [ "${t%/*}" -ge 122 ] 2>/dev/null && [ "${t#*/}" = 128 ] && [ "$(field "$r" finite)" = 1 ]
        check $? "(3) prompt $i, $how: 128 generated positions: mean KL $k (below 1e-2), top-1 $t (at least 122 of 128), max KL $(field "$r" kl_max), max rel $(field "$r" max_rel); all $n positions: mean KL $(field "$a" kl_mean), top-1 $(field "$a" top1)"
    done
    r="$(kl "$OUT/dec$i.npy" "$OUT/batch$i.npy" 2>&1)"
    echo "      prompt $i: one batch against token by token: mean KL $(field "$r" kl_mean), top-1 $(field "$r" top1), max rel $(field "$r" max_rel)"
done
# The device is really used (a run that finds no Vulkan device falls back to the CPU without an error), and the only
# node the scheduler leaves on the CPU is the rotation of the decoded input rows: they are host data, as the rows
# of a stock embedding are, and ggml moves host work to the device only from 32 positions on.
n="$(cat "$OUT"/logits_dec?.log "$OUT"/logits_batch?.log | grep -ac 'offloaded 33/33 layers to GPU')"
[ "$n" -eq 6 ]; check $? "(3) all 33 layers on $DEV in the 6 logit runs above ($n)"
GGML_SCHED_DEBUG=2 run "$BIN/llama-lamq-logits" -m "$INDEX" --tokens "$(cut -d, -f1-3 "$G/ids0.txt")" -o "$OUT/sched.npy" -ngl 99 -t 4 -c 256 --decode-from 1 > "$OUT/sched.log" 2>&1
cpu="$(grep -a '^node #' "$OUT/sched.log" | grep -a '^node # *[0-9]* ([^)]*): *[^ ]* *([^)]*) \[ *CPU')"
other="$(echo "$cpu" | grep -avc '^node # *0 (  LAMQ_ROT): .* inp_lamq_rows ')"
s="$(grep -ah 'sched_reserve: graph' "$OUT/sched.log" | tail -1 | sed -n 's/.*splits = \([0-9 /]*\),.*/\1/p')"
[ -n "$cpu" ] && [ "$other" -eq 0 ] && [ "$s" = "2 / 2" ]
check $? "(3) no CPU fallback: of $(grep -ac '^node #' "$OUT/sched.log") scheduled nodes, $(echo "$cpu" | grep -ac .) are on the CPU, all of them the rotation of the input rows ($other others); graph splits $s"
rm -f "$OUT/sched.npy" "$OUT/sched.log"
[ "${LAMQ_GATE_KEEP:-0}" = 1 ] || rm -f "$OUT"/dec?.npy "$OUT"/batch?.npy
bash "$PORT/tests/m12_pooled.sh" "$INDEX" "$OUT/pooled" || fail=1

echo "== (4) chat on $DEV =="
# llama-completion renders the template with thinking on: the pack's template gets the switch set in a first line
{ printf '%s\n' '{%- set enable_thinking = false -%}'; cat "$PACK/chat_template.jinja"; } > "$OUT/template.jinja"
run "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 4096 -ub 512 --jinja --chat-template-file "$OUT/template.jinja" -cnv -st --no-display-prompt \
    -n 256 --temp 0 -p "What is 17 times 23? Show the steps." > "$OUT/chat.out" 2> "$OUT/chat.log" < /dev/null
rc=$?
grep -q 391 "$OUT/chat.out"
check $? "(4) the answer has 391 (exit $rc; $(wc -c < "$OUT/chat.out") bytes): $(tr '\n' ' ' < "$OUT/chat.out" | cut -c1-110)..."
echo "      decode: $(grep -a 'eval time' "$OUT/chat.log" | grep -v prompt | sed 's/.*= *//')"
run "$BIN/llama-completion" -m "$INDEX" -ngl 99 -t 4 -c 4096 -ub 512 -n 64 --temp 0 -no-cnv --no-display-prompt -f "$PORT/tests/m9a_prompt.txt" > "$OUT/long.out" 2> "$OUT/long.log" < /dev/null
check $? "(4) a long prompt and 64 tokens (hottest sensor $(temp) C)"
echo "      prompt: $(grep -a 'prompt eval time' "$OUT/long.log" | sed 's/.*= *//')"
echo "      decode: $(grep -a 'eval time' "$OUT/long.log" | grep -v prompt | sed 's/.*= *//')"
echo "      $(grep -a 'model buffer size\|Vulkan0 compute buffer size' "$OUT/long.log" | sed 's/.*: *//' | tr '\n' ';')"

g="$(free_gb)"; [ "$g" -ge 25 ]; check $? "(0) $g GB free on /home after (at least 25)"
[ $fail -eq 0 ] && echo "GATE M12: PASS" || echo "GATE M12: FAIL"
exit $fail
