# Shared by tools/qwen4-chat and tools/qwen4-server (sourced, POSIX sh).
#
# Environment:
#   LAMQ_BIN             directory of the llama.cpp binaries   (default: <port>/llama.cpp/build/bin)
#   LAMQ_INDEX           index GGUF of the split pack          (default: <port>/models/qwen4-3.5-10.6.index.gguf)
#   LAMQ_PACK            pack directory, if it is not next to the index GGUF (default: <port>/models/qwen4-3.5-10.6)
#   LAMQ_CACHE_MIB       expert cache size in MiB, instead of sizing it from the GPU budget
#   LAMQ_GPU_BUDGET_MIB  the GPU budget in MiB to size the cache from, instead of asking Vulkan (for tests)
#   LAMQ_ROUTER_MODE     stock (default) or fast
#   LAMQ_CTX             context size (default 4096)
#   LAMQ_THREADS         CPU threads (default 4)
#   LAMQ_REASONING       off (default), on or auto: the model's thinking
#   LAMQ_MEMORY_MAX      memory limit of the systemd scope (default 5G)
#   LAMQ_CPU_QUOTA       CPU quota of the systemd scope (default 400%)
#   LAMQ_DRY_RUN=1       print the cache choice and the command, do not run it
# A --lamq-cache-mib N among the arguments wins over everything else.

PORT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
BIN="${LAMQ_BIN:-$PORT/llama.cpp/build/bin}"
INDEX="${LAMQ_INDEX:-$PORT/models/qwen4-3.5-10.6.index.gguf}"
PACK="${LAMQ_PACK:-${INDEX%.index.gguf}}"

# Measured in M9a at -c 4096 -ub 512 (PROGRESS.md, "Next step"): everything on the device but the expert cache
# is about 3,720 MiB (hot weights, KV, compute buffers, 466 MiB of scratch slots).
LAMQ_DEVICE_BASE_MIB=3720
LAMQ_MARGIN_MIB=768
LAMQ_CACHE_MIN_MIB=512
LAMQ_CACHE_MAX_MIB=768   # above this a 5 GB scope has no room left

die() { echo "$(basename "$0"): $*" >&2; exit 1; }

# The Vulkan heap budget in MiB: what the driver says this process may still allocate.
lamq_gpu_budget_mib() {
    if [ -n "${LAMQ_GPU_BUDGET_MIB:-}" ]; then echo "$LAMQ_GPU_BUDGET_MIB"; return; fi
    b="$(vulkaninfo 2>/dev/null | awk '$1 == "budget" && $2 == "=" { if ($3 > m) m = $3 } END { if (m) printf "%d", m / 1048576 }')"
    if [ -z "$b" ]; then   # no vulkaninfo: llama.cpp's own device list, "(8772 MiB, 6582 MiB free)"
        b="$("$BIN/llama-server" --list-devices 2>/dev/null | sed -n 's/.*, \([0-9][0-9]*\) MiB free).*/\1/p' | sort -n | tail -1)"
    fi
    echo "$b"
}

# Sets CACHE_MIB and CACHE_WHY. "$@" are the user's arguments (looked at for --lamq-cache-mib).
lamq_pick_cache() {
    CACHE_MIB=""; CACHE_ARG=1; prev=""
    for a in "$@"; do
        case "$a" in --lamq-cache-mib=*) CACHE_MIB="${a#*=}" ;; esac
        [ "$prev" = "--lamq-cache-mib" ] && CACHE_MIB="$a"
        prev="$a"
    done
    if [ -n "$CACHE_MIB" ]; then CACHE_ARG=0; CACHE_WHY="--lamq-cache-mib"; return; fi
    if [ -n "${LAMQ_CACHE_MIB:-}" ]; then CACHE_MIB="$LAMQ_CACHE_MIB"; CACHE_WHY="LAMQ_CACHE_MIB"; return; fi
    budget="$(lamq_gpu_budget_mib)"
    case "$budget" in
        ''|*[!0-9]*) CACHE_MIB=$LAMQ_CACHE_MIN_MIB; CACHE_WHY="no GPU budget found, the smallest size"; return ;;
    esac
    want=$((budget - LAMQ_DEVICE_BASE_MIB - LAMQ_MARGIN_MIB))
    CACHE_MIB=$want
    [ "$CACHE_MIB" -lt $LAMQ_CACHE_MIN_MIB ] && CACHE_MIB=$LAMQ_CACHE_MIN_MIB
    [ "$CACHE_MIB" -gt $LAMQ_CACHE_MAX_MIB ] && CACHE_MIB=$LAMQ_CACHE_MAX_MIB
    CACHE_WHY="GPU budget $budget MiB - $LAMQ_DEVICE_BASE_MIB model - $LAMQ_MARGIN_MIB margin = $want, kept within $LAMQ_CACHE_MIN_MIB to $LAMQ_CACHE_MAX_MIB"
    if [ "$want" -lt $LAMQ_CACHE_MIN_MIB ]; then
        echo "$(basename "$0"): warning: the GPU budget is short by $((LAMQ_CACHE_MIN_MIB - want)) MiB; close other programs if loading fails" >&2
    fi
}

# lamq_setup "$@": checks the files, picks the cache size, prints the choice, sets COMMON (arguments for every
# llama.cpp binary) and the environment.
lamq_setup() {
    [ -f "$INDEX" ] || die "index GGUF not found: $INDEX (set LAMQ_INDEX)"
    [ -d "$PACK" ] || die "pack directory not found: $PACK (set LAMQ_PACK)"
    lamq_pick_cache "$@"
    case "$CACHE_MIB" in ''|*[!0-9]*) die "bad cache size: $CACHE_MIB" ;; esac
    echo "$(basename "$0"): expert cache $CACHE_MIB MiB ($CACHE_WHY)" >&2
    COMMON="-m $INDEX -ngl 99 -t ${LAMQ_THREADS:-4} -c ${LAMQ_CTX:-4096} -ub 512 --lamq-router-mode ${LAMQ_ROUTER_MODE:-stock}"
    [ "$CACHE_ARG" = 1 ] && COMMON="$COMMON --lamq-cache-mib $CACHE_MIB"
    export LLAMA_LAMQ_DIRECT_IO="${LLAMA_LAMQ_DIRECT_IO:-1}"
    export LLAMA_LAMQ_STATS=1
    [ -n "${LAMQ_PACK:-}" ] && export LLAMA_LAMQ_PACK_DIR="$PACK"
    ulimit -c 0
}

# lamq_run <binary> [arguments]: under a systemd scope with the CPU and memory limits.
lamq_run() {
    b="$1"; shift
    [ -x "$BIN/$b" ] || die "$b not found in $BIN (build llama.cpp first, or set LAMQ_BIN)"
    if [ "${LAMQ_DRY_RUN:-0}" = 1 ]; then echo "$BIN/$b $*"; return 0; fi
    systemd-run --user --scope -q --slice=lamq.slice -p "CPUQuota=${LAMQ_CPU_QUOTA:-400%}" -p "MemoryMax=${LAMQ_MEMORY_MAX:-5G}" -p MemorySwapMax=0 \
        "$BIN/$b" "$@"
}
