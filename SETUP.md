# Setup, and porting to other M-series Macs running Linux

How to get Qwen4-35B-A3B (the LookAtMyQuant 3.5 + 10.6 GB split pack) running on the GPU of an M-series Mac running Linux, how to check that it computes correctly there, and how to compare its speed with the machine it was developed on.

## The reference machine

Everything in this repository was developed and measured on one machine:

| | |
|---|---|
| Mac | MacBook Pro 14-inch, M3 Pro (11 cores: 5 performance, 6 efficiency), 18 GB |
| OS | Aurora Fedora Remix 44 (Linux), kernel 7.3.0 |
| Vulkan driver | Mesa 26.3.0-devel, "Borealis", derived from Honeykrisp (Mesa's Vulkan driver for Apple GPUs), Vulkan 1.4 |
| GPU as the driver reports it | Apple M3 Pro (G15S B1): subgroup size 32, 32 KiB of shared memory per workgroup, 16-bit floats, an 8.57 GiB heap |
| Build | GCC 16, CMake 4.3, Ninja 1.13, glslc 2026.1 |

Its numbers: `RESULTS.md` (all milestones) and `bench/macbook-pro-14-inch-m3-pro-nov-2023-2026-12-10.md` (the `tools/qwen4-bench` file). In short: about 45 tok/s reading a 512-token prompt, 5.5 to 6 tok/s generating, 4.9 GB resident, 60 to 76 °C.

No other machine has been tried yet. The sections below say what should carry over and what to check.

## What a machine needs

| | Needed | Why |
|---|---|---|
| GPU driver | Mesa's Vulkan driver for Apple GPUs (Honeykrisp), so that `vulkaninfo --summary` lists an Apple GPU | The port runs on llama.cpp's Vulkan backend. Metal and MLX do not exist on Linux. |
| GPU features | `subgroupSize = 32`, `maxComputeSharedMemorySize` ≥ 32768, `shaderFloat16 = true` (check with `vulkaninfo`) | The packed mat-vec and rotation shaders are written for 32-wide subgroups; the largest rotation (n = 8,192) uses all 32 KiB of shared memory; tables and scales can be 16-bit. |
| Memory | 16 GB or more | About 3.7 GiB of device buffers (hot weights, KV cache, compute and scratch) plus a 0.5 to 0.75 GiB expert cache, under a 5 GB process limit. The driver's heap is about half of RAM, so an 8 GB Mac does not have room. |
| Disk | About 19 GB for the pack and its index, plus room to spare, on the internal NVMe | The cold experts are read from flash while generating: about 85 MiB per token, reads only, so no wear to speak of. |
| CPU | 4 performance cores (every M-series chip has at least 4) | Graph work on the CPU, and the threads that read cold experts. Set `LAMQ_THREADS` to the number of performance cores if it is not 4. |

## Step by step

On a fresh Fedora-based Linux install on an M-series Mac, or another distribution with Mesa's Vulkan driver for Apple GPUs. The package names below are Fedora's.

### 1. Packages

    sudo dnf install git gh cmake ninja-build gcc-c++ glslc vulkan-headers vulkan-loader-devel \
        spirv-headers-devel vulkan-tools python3 lm_sensors

`vulkan-tools` gives `vulkaninfo`, which the launchers use to size the expert cache. `lm_sensors` gives `sensors`, which `tools/build.sh` and `tools/qwen4-bench` use to watch the temperature; both work without it, without the watching.

### 2. A memory limit for everything the port runs

    mkdir -p ~/.config/systemd/user
    printf '[Slice]\nMemoryMax=6G\nMemorySwapMax=0\nCPUQuota=400%%\n' > ~/.config/systemd/user/lamq.slice
    systemctl --user daemon-reload

The launchers, the build and the tests run in this slice, and `tools/capped -- command` runs anything else there. All of them together then stay under 6 GB of memory and 4 cores, without swap. A job that grows past its limit is killed on its own, and the rest of the system is untouched. On a 24 GB or larger Mac, `MemoryMax=8G` leaves room for `LAMQ_MEMORY_MAX=7G` (see below).

### 3. This repository, and llama.cpp with the patches

    gh repo clone sl33pii/lamq-mac-mseries-linux-port && cd lamq-mac-mseries-linux-port
    git clone https://github.com/ggml-org/llama.cpp llama.cpp
    git -C llama.cpp checkout 0bc838c
    git -C llama.cpp -c user.name=lamq -c user.email=lamq@localhost am ../patches/*.patch
    cmake -S llama.cpp -B llama.cpp/build -G Ninja -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON
    tools/build.sh 2

`patches/BASE` and `patches/HEAD` name the upstream commit and the port's last commit. Clone llama.cpp in full (not `--depth 1`), so that `0bc838c` is there.

`tools/build.sh 2` builds with two jobs under a CPU cap, and slows to one core above 88 °C. A full build at more jobs took the reference machine past 100 °C. On a Mac with a fan and more cores, `cmake --build llama.cpp/build -j 4` is fine; on a fanless MacBook Air, keep to `tools/build.sh 2`.

### 4. Python for the download and the index

    python3 -m venv .venv
    .venv/bin/pip install huggingface_hub numpy
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -e llama.cpp/gguf-py

### 5. The pack, checked, and its index

    R=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
    curl -s https://huggingface.co/api/models/$R/tree/main > qwen4_tree.json
    .venv/bin/python tools/fetch_pack.py $R qwen4_tree.json models/qwen4-3.5-10.6
    (cd llama.cpp && ../.venv/bin/python -m conversion.lamq ../models/qwen4-3.5-10.6 --outfile ../models/qwen4-3.5-10.6.index.gguf)

This is an 18.6 GB download. `fetch_pack.py` takes only data files (safetensors, raw arrays, JSON, the tokenizer and the chat template) and checks every file's hash after the download. It runs nothing from the pack.

The index (71 MB) holds the model's metadata, its vocabulary, and a table of where each packed weight lives in the pack files. llama.cpp reads the pack files in place through it.

### 6. Check, measure, use

    tools/qwen4-check     # about 1 to 5 minutes; must end with "QWEN4 CHECK: PASS"
    tools/qwen4-bench     # about 2 to 3 minutes; writes bench/<your Mac>-<date>.md
    tools/qwen4-chat      # or tools/qwen4-server; see README.md, "Running Qwen4"

Run `tools/qwen4-check` first on a new machine. It does two things:

- **Every packed weight on both processors.** That is 413 dense matrices and a sample of hot and cold experts, run on the CPU and on the GPU with the same inputs. Each GPU result must be within 1e-4 of the CPU's, and no packed operation may fall back to the CPU.
- **One question with a known answer.**

A GPU generation the shaders were not developed on would show up here, rather than as slightly odd text later.

## Porting to another Mac: what may need changing

Nothing in the shaders depends on the M3 generation. They have no per-generation code paths and use only the features in the table above. Some settings are tuned to the reference machine:

| What | Where | When to change it |
|---|---|---|
| Device memory the model uses besides the expert cache: 3,720 MiB | `LAMQ_DEVICE_BASE_MIB` in `tools/qwen4-common.sh` | If the cache size the launcher picks looks wrong. llama.cpp prints the real figure at load (`llama_memory_breakdown_print`, the "self" figure on the `Vulkan0` line); subtract the cache size from it. |
| Expert cache 512 to 768 MiB, process limit 5 GB | `LAMQ_CACHE_MIN_MIB` and `LAMQ_CACHE_MAX_MIB` in `tools/qwen4-common.sh`; `LAMQ_MEMORY_MAX`, `LAMQ_CACHE_MIB` | With 24 GB or more, `LAMQ_MEMORY_MAX=7G LAMQ_CACHE_MIB=2048` keeps more experts on the GPU and reads less from flash. On the reference machine generation speed was flat from 512 to 1,280 MiB, so expect gains mainly where flash is slower. |
| 4 CPU threads, `CPUQuota=400%` | `LAMQ_THREADS`, `LAMQ_CPU_QUOTA` | Pro and Max chips have more performance cores. Try `LAMQ_THREADS=6` (or 8) with `LAMQ_CPU_QUOTA=600%`, and compare with `tools/qwen4-bench`. |
| Temperature watch | `tools/build.sh` reads `sensors macsmc_hwmon-isa-0000`, labels `Tp0*` | Other models may name their sensors differently. Without a match the build runs unthrottled, so keep its jobs low. |
| Context 4,096 tokens | `LAMQ_CTX` | Larger contexts need room: pair with a smaller cache or a larger `LAMQ_MEMORY_MAX` (see the README). |

If `tools/qwen4-check` fails on a new machine:

1. Note which weights fail and by how much (`~/.cache/lamq-check/gpu.log`), and the output of `vulkaninfo --summary`.
2. Run it again with `GGML_VK_DISABLE_F16=1`. If it passes then, the problem is in the 16-bit paths.
3. With a LookAtMyQuant checkout (`~/src/lookatmyquant` with its `.venv`, or set `LAMQ_REPO`), run `tests/gate_m1.sh` and `tests/gate_m2.sh`. They test each packed format on the CPU and on the GPU against LookAtMyQuant's own decoders, which narrows the problem to one format or one shader.

## Sharing results

`tools/qwen4-bench` writes one Markdown file per run to `bench/`, named after the Mac and the date. It records the Mac, the driver, the settings and the numbers. Commit it next to the reference file to compare machines. The generation figure varies by about ±0.3 tok/s between runs on the same machine.
