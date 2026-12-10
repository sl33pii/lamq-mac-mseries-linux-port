#!/usr/bin/env bash
# Gate M0: workspace, baseline, references. Prints the measured numbers, exits non-zero on failure.
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
LAMQ="${LAMQ_REPO:-$HOME/src/lookatmyquant}"
PY="$LAMQ/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
fail=0
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2"; fail=1; fi; }

echo "== (1) llama-cli --version, Vulkan device =="
out="$("$PORT/llama.cpp/build/bin/llama-cli" --version 2>&1)"; rc=$?
echo "$out"
check $rc "llama-cli --version exits 0"
# --version exits before the backends load, so the device comes from --list-devices
out="$("$PORT/llama.cpp/build/bin/llama-cli" --list-devices 2>&1)"
echo "$out" | grep -A2 "^Available devices"
echo "$out" | grep -q "^ *Vulkan0: Apple M3"
check $? "llama-cli --list-devices reports the Vulkan device"
git -C "$PORT/llama.cpp" rev-parse --abbrev-ref HEAD | grep -qx lamq-vulkan
check $? "worktree is on branch lamq-vulkan"

echo "== (2) Inkling mini fixture accepted by validate_packed_dir =="
out="$("$PY" "$PORT/tools/lamq_ref.py" inkling-fixture "$PORT/out/inkling_mini" 2>&1)"; rc=$?
echo "$out" | tail -4
[ $rc -eq 0 ] && echo "$out" | grep -q "^validate_packed_dir: OK"
check $? "validate_packed_dir accepts out/inkling_mini"

echo "== (3) Qwen4 CPU reference probe: whole vs split =="
out="$("$PY" "$PORT/probes/qwen4_cpu_oracle_probe.py" "$LAMQ" "$PORT/out/qwen4_mini" 2>&1)"; rc=$?
echo "$out" | grep -E "^(whole|split)"
[ $rc -eq 0 ] && echo "$out" | grep -q "whole vs split: max abs logit diff 0.000e+00,"
check $? "whole vs split max logit difference = 0"
"$PY" - "$PORT" <<'EOF'
import sys, numpy as np
a = np.load(sys.argv[1] + "/out/qwen4_mini/whole_logits.npy")
b = np.load(sys.argv[1] + "/probes/out/qwen4_mini/whole_logits.npy")
d = float(np.abs(a - b).max())
print(f"regenerated fixture vs planner's fixture: max abs logit diff {d:.3e}")
sys.exit(d != 0.0)
EOF
check $? "regenerated Qwen4 fixture reproduces the planner's logits"

echo "== (4) Vulkan trellis probe =="
out="$(cd "$PORT/probes/vk_trellis" && ./probe 0 2 3072 64 8 2>&1)"; rc=$?
echo "$out"
err="$(echo "$out" | sed -n 's/.*max rel err vs CPU ref (64 rows) \([0-9.e+-]*\).*/\1/p')"
[ $rc -eq 0 ] && [ -n "$err" ] && awk -v e="$err" 'BEGIN { exit !(e <= 1e-6) }'
check $? "probe relative error ${err:-?} <= 1e-6"

echo "== machine =="
df -h /home | tail -1
sensors macsmc_hwmon-isa-0000 2>/dev/null | grep Tp0 | awk '{print $4}' | sort -r | head -1

[ $fail -eq 0 ] && echo "GATE M0: PASS" || echo "GATE M0: FAIL"
exit $fail
