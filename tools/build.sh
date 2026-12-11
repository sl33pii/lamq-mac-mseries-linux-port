#!/usr/bin/env bash
# Build the llama.cpp worktree under a CPU and memory cap, logging the hottest Tp0* sensor every 10 s
# to logs/temps.log. Above 88 C the build is throttled to one core until it is back under 78 C.
#
# usage: build.sh <jobs: 2 for a full build, 3 for an incremental one> [targets...]
set -u
PORT="$(cd "$(dirname "$0")/.." && pwd)"
JOBS="${1:?jobs}"; shift
UNIT="lamq-build-$$"
mkdir -p "$PORT/logs"
QUOTA=$((JOBS * 100))
[ "$QUOTA" -gt 300 ] && { echo "at most 3 jobs"; exit 1; }

temp() { sensors macsmc_hwmon-isa-0000 | awk '/Tp0/ { gsub(/[+°C]/, "", $4); if ($4 > t) t = $4 } END { print t }'; }

(
    throttled=0
    while sleep 10; do
        t="$(temp)"
        echo "$(date +%H:%M:%S) $t" >> "$PORT/logs/temps.log"
        if [ "${t%.*}" -ge 88 ] && [ $throttled -eq 0 ]; then
            systemctl --user set-property --runtime "$UNIT.scope" CPUQuota=100% && throttled=1
            echo "$(date +%H:%M:%S) throttled to 100%" >> "$PORT/logs/temps.log"
        elif [ "${t%.*}" -lt 78 ] && [ $throttled -eq 1 ]; then
            systemctl --user set-property --runtime "$UNIT.scope" CPUQuota="$QUOTA%" && throttled=0
        fi
    done
) &
mon=$!
trap 'kill $mon 2>/dev/null' EXIT

targets=()
for t in "$@"; do targets+=(--target "$t"); done
systemd-run --user --scope -q --slice=lamq.slice --unit "$UNIT" -p CPUQuota="$QUOTA%" -p MemoryMax=5G -p MemorySwapMax=0 \
    cmake --build "$PORT/llama.cpp/build" -j "$JOBS" "${targets[@]}"
