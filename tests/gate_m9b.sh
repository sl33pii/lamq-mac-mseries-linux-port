#!/usr/bin/env bash
# Gate M9b: the task check and the launchers for the real Qwen4 split pack on the GPU (PLAN.md M9).
#
# (L3) cache sizing of the launchers (LAMQ_DRY_RUN=1, nothing is loaded): with LAMQ_GPU_BUDGET_MIB forced low,
#      in between and high the chosen size changes (512, 562, 768) and stays within 512 to 768 MiB; the real
#      budget gives a size in that range; LAMQ_CACHE_MIB and --lamq-cache-mib override it.
# (L1) tools/qwen4-chat "What is 17 * 23?" exits 0, its answer has 391, it prints the cache choice and the
#      store statistics.
# (L2) tools/qwen4-server starts and listens on 127.0.0.1 only; / serves the web chat; /v1/chat/completions
#      (OpenAI) answers 17 * 23 with 391; /v1/messages (Anthropic) answers with a "message" that has "Paris";
#      SIGTERM stops it within 30 s with exit code 0 and the store statistics; its resident memory (anonymous +
#      mapped device buffers) stays under the scope's 5,120 MiB.
# (5)  task check: the first 30 problems of the GSM8K test split (tests/gsm8k_first30.jsonl), greedy, chat
#      template, thinking off, at most 384 new tokens, through the server of (L2): at least 24 correct.
#      By default the answers saved in out/m9b_gsm8k (from tools/gsm8k_eval.py against tools/qwen4-server) are
#      scored again from their text; LAMQ_GATE_GSM8K=run asks the model again (about 25 minutes more).
#      The summary is copied to tests/m9b_gsm8k_summary.json.
#
# usage: tests/gate_m9b.sh    (about 3 minutes; LAMQ_GATE_PORT=<port> if 18080 is taken)
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$PORT/out/m9b_gate"
ANS="$PORT/out/m9b_gsm8k"
LOGS="$PORT/logs"
P="${LAMQ_GATE_PORT:-18080}"
URL="http://127.0.0.1:$P"
mkdir -p "$OUT" "$LOGS"
unset LAMQ_CACHE_MIB LAMQ_GPU_BUDGET_MIB LAMQ_DRY_RUN LAMQ_REASONING LAMQ_ROUTER_MODE LAMQ_CTX LAMQ_MEMORY_MAX

fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }
hottest() { sensors macsmc_hwmon-isa-0000 2>/dev/null | sed -n 's/.*Tp0[^:]*: *+\([0-9.]*\).*/\1/p' | sort -n | tail -1; }
jget() { python3 -I -c "$1" "${@:2}"; }

echo "== (L3) cache sizing =="
size() { "$PORT/tools/$1" "${@:2}" 2>&1 >/dev/null | sed -n 's/.*expert cache \([0-9]*\) MiB.*/\1/p'; }
export LAMQ_DRY_RUN=1
for tool in qwen4-chat qwen4-server; do
    lo="$(LAMQ_GPU_BUDGET_MIB=3000 size $tool)"; mid="$(LAMQ_GPU_BUDGET_MIB=5050 size $tool)"; hi="$(LAMQ_GPU_BUDGET_MIB=16000 size $tool)"
    [ "$lo" = 512 ] && [ "$mid" = 562 ] && [ "$hi" = 768 ]
    check $? "(L3) $tool: budget 3,000 / 5,050 / 16,000 MiB gives $lo / $mid / $hi MiB (512 / 562 / 768)"
    now="$(size $tool)"
    [ -n "$now" ] && [ "$now" -ge 512 ] && [ "$now" -le 768 ]; check $? "(L3) $tool: the GPU's own budget gives $now MiB, within 512 to 768"
    e="$(LAMQ_GPU_BUDGET_MIB=3000 LAMQ_CACHE_MIB=600 size $tool)"; a="$(LAMQ_CACHE_MIB=600 size $tool --lamq-cache-mib 900)"
    [ "$e" = 600 ] && [ "$a" = 900 ]; check $? "(L3) $tool: LAMQ_CACHE_MIB=600 gives $e, --lamq-cache-mib 900 over it gives $a"
    n="$(LAMQ_GPU_BUDGET_MIB=3000 "$PORT/tools/$tool" 2>/dev/null | grep -o -- '--lamq-cache-mib [0-9]*' | tr '\n' ' ')"
    [ "$n" = "--lamq-cache-mib 512 " ]; check $? "(L3) $tool: the command line carries the size once ($n)"
done
unset LAMQ_DRY_RUN

echo "== (L1) tools/qwen4-chat \"What is 17 * 23?\" =="
"$PORT/tools/qwen4-chat" "What is 17 * 23?" > "$OUT/l1.out" 2> "$OUT/l1.err"; rc=$?
check $rc "(L1) exit code $rc"
grep -aq 391 "$OUT/l1.out"; check $? "(L1) the answer has 391 ($(wc -c < "$OUT/l1.out") bytes: $(tr '\n' ' ' < "$OUT/l1.out" | cut -c1-100)...)"
! grep -aq 'end of text\|im_end\|im_start' "$OUT/l1.out"; check $? "(L1) no template or end marker in the answer"
grep -aq 'expert cache [0-9]* MiB' "$OUT/l1.err"; check $? "(L1) the cache choice is printed ($(grep -a -o 'expert cache [0-9]* MiB' "$OUT/l1.err"))"
grep -aq '^lamq store: lookups = [1-9]' "$OUT/l1.err"; check $? "(L1) store statistics on exit ($(grep -a '^lamq store' "$OUT/l1.err" | cut -c1-110)...)"
echo "      $(grep -a ' eval time' "$OUT/l1.err" | grep -v prompt | sed 's/  */ /g')"

echo "== (L2) tools/qwen4-server $P =="
"$PORT/tools/qwen4-server" "$P" > "$OUT/server.log" 2>&1 < /dev/null &
launcher=$!
for i in $(seq 90); do curl -s -m 2 "$URL/health" 2>/dev/null | grep -q '"ok"' && break; kill -0 $launcher 2>/dev/null || break; sleep 1; done
curl -s -m 2 "$URL/health" | grep -q '"ok"'; check $? "(L2) the server is up after ${i} s"
spid="$(pgrep -f "llama-server .*--port $P " | head -1)"
: > "$OUT/server.mem"
( a=0; s=0
  while kill -0 "$spid" 2>/dev/null; do
      x=$(awk '/^RssAnon/ { print int($2 / 1024) }' /proc/$spid/status 2>/dev/null); y=$(awk '/^RssShmem/ { print int($2 / 1024) }' /proc/$spid/status 2>/dev/null)
      [ "${x:-0}" -gt $a ] && a=$x; [ "${y:-0}" -gt $s ] && s=$y
      echo "$a $s" > "$OUT/server.mem"; sleep 1
  done ) &
l="$(ss -Hltn 2>/dev/null | awk -v p=":$P" '$4 ~ p"$" { print $4 }' | tr '\n' ' ')"
[ "$l" = "127.0.0.1:$P " ]; check $? "(L2) listening on 127.0.0.1 only ($l)"
code="$(curl -s -m 10 -o "$OUT/index.html" -w '%{http_code}' --compressed "$URL/")"
[ "$code" = 200 ] && grep -aqi '<html' "$OUT/index.html"; check $? "(L2) / serves the web chat (HTTP $code, $(wc -c < "$OUT/index.html") bytes)"
curl -s -m 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is 17 * 23? Answer in one short sentence."}],"temperature":0,"max_tokens":128}' > "$OUT/openai.json"
t="$(jget 'import json,sys; r=json.load(open(sys.argv[1])); c=r["choices"][0]; print(c["finish_reason"], "|", c["message"]["content"].replace("\n"," ")[:120])' "$OUT/openai.json" 2>&1)"
case "$t" in "stop | "*391*) r=0 ;; *) r=1 ;; esac; check $r "(L2) /v1/chat/completions: $t"
curl -s -m 300 "$URL/v1/messages" -H 'Content-Type: application/json' -H 'x-api-key: none' -H 'anthropic-version: 2023-06-01' \
    -d '{"model":"qwen4-35b-a3b","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Name the capital of France in one word."}]}' > "$OUT/anthropic.json"
t="$(jget 'import json,sys; r=json.load(open(sys.argv[1])); print(r["type"], r["role"], r["stop_reason"], "|", "".join(b.get("text","") for b in r["content"]).replace("\n"," ")[:120], "| output_tokens", r["usage"]["output_tokens"])' "$OUT/anthropic.json" 2>&1)"
case "$t" in "message assistant end_turn | "*Paris*) r=0 ;; *) r=1 ;; esac; check $r "(L2) /v1/messages: $t"

echo "== (5) GSM8K, first 30 test problems =="
if [ "${LAMQ_GATE_GSM8K:-saved}" = run ]; then
    rm -rf "$ANS"; mkdir -p "$ANS"
    python3 -I "$PORT/tools/gsm8k_eval.py" run "$PORT/tests/gsm8k_first30.jsonl" "$ANS" --url "$URL" \
        --note "tools/qwen4-server defaults: stock routers, cache 768 MiB, -c 4096 -ub 512, direct I/O, thinking off" | grep -a WRONG
fi

echo "== (L2) stop =="
kill -TERM "$spid" 2>/dev/null
for i in $(seq 30); do kill -0 $launcher 2>/dev/null || break; sleep 1; done
if kill -0 $launcher 2>/dev/null; then check 1 "(L2) the server stops within 30 s of SIGTERM"; kill -KILL "$spid"; else
    wait $launcher; rc=$?
    check $rc "(L2) the server stops ${i} s after SIGTERM with exit code $rc"
fi
sleep 1.2
! ss -Hltn 2>/dev/null | grep -q ":$P "; check $? "(L2) port $P is free again"
grep -aq '^lamq store: lookups = [1-9]' "$OUT/server.log"; check $? "(L2) store statistics on exit ($(grep -a '^lamq store' "$OUT/server.log" | tail -1 | cut -c1-110)...)"
read -r anon shm < "$OUT/server.mem"
[ $((anon + shm)) -gt 3000 ] && [ $((anon + shm)) -lt 5120 ]; check $? "(L2) resident memory at most $anon MiB anonymous + $shm MiB mapped = $((anon + shm)) MiB (under 5,120)"

n="$(ls "$ANS" 2>/dev/null | grep -c '^[0-9][0-9]\.json$')"
[ "$n" = 30 ]; check $? "(5) 30 saved answers in out/m9b_gsm8k ($n)"
s="$(python3 -I "$PORT/tools/gsm8k_eval.py" score "$ANS")"; r=$?
check $r "(5) $s"
jget 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if "stock" in (s["settings"] or "") and "thinking off" in s["settings"] else 1)' "$ANS/summary.json"
check $? "(5) the answers come from tools/qwen4-server with its defaults (stock routers, thinking off)"
cp "$ANS/summary.json" "$PORT/tests/m9b_gsm8k_summary.json"

free="$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)"
[ "$free" -ge 25 ]; check $? "$free GB free on /home (at least 25)"
echo "hottest Tp0* sensor now: $(hottest) C"
if [ $fail -eq 0 ]; then echo "GATE M9b: PASS"; else echo "GATE M9b: FAIL"; fi
exit $fail
