# lamq-mac-mseries-linux-port

Run LookAtMyQuant packed models (Qwen4-35B-A3B, Inkling-2-Mini) on the GPU of an M-series Mac running Linux, through Vulkan, as an extension of llama.cpp.

- `PLAN.md`: design and milestones (M0–M11), each with its test gate.
- `patches/`: the llama.cpp changes, on top of upstream `0bc838c`.
- `tools/`, `tests/`: reference tooling (needs a LookAtMyQuant checkout) and the milestone gate scripts.
- `SETUP.md`: setup from scratch on an M-series Mac running Linux, the correctness check and benchmark for a new machine, and what to change when porting to another Mac.
- `RESULTS.md` and `bench/`: measured speed and quality on the reference M3 Pro, and per-machine benchmark files from `tools/qwen4-bench`.

Build:

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    git checkout 0bc838c && git am ../patches/*.patch
    cmake -B build -G Ninja -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON && cmake --build build -j 2

## Running Qwen4

Qwen4-35B-A3B from the LookAtMyQuant 3.5 + 10.6 GB split pack: 3.5 GB of weights stay on the GPU, and the experts each token selects are read from the 10.6 GB cold files on flash. Measured numbers are in `RESULTS.md`.

### 1. Build llama.cpp with the patches

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    git checkout 0bc838c && git am ../patches/*.patch
    cmake -B build -G Ninja -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON && cmake --build build -j 2

The launchers look for the binaries in `llama.cpp/build/bin` under this directory; set `LAMQ_BIN` if they are elsewhere. `tools/build.sh` does the same build with a CPU cap (a full build at more than two jobs gets this machine above 100 °C).

### 2. Get the pack and make its index

The pack goes to `models/qwen4-3.5-10.6/` (18.6 GB on disk) and its index GGUF (71 MB: the model's metadata, vocabulary and the table of packed weights) next to it:

    R=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
    curl -s https://huggingface.co/api/models/$R/tree/main > qwen4_tree.json
    python tools/fetch_pack.py $R qwen4_tree.json models/qwen4-3.5-10.6
    (cd llama.cpp && python -m conversion.lamq ../models/qwen4-3.5-10.6 --outfile ../models/qwen4-3.5-10.6.index.gguf)

`fetch_pack.py` needs `huggingface_hub`. It takes the pack's file listing (paths, sizes, SHA-256), refuses anything but data files, and checks every hash after the download. `conversion.lamq` needs `numpy`, `torch` and llama.cpp's `gguf-py` (the requirements of llama.cpp's other converters). For other locations set `LAMQ_INDEX` (the index GGUF) and `LAMQ_PACK` (the pack directory).

### 3. Chat

    tools/qwen4-chat                          # interactive chat in the terminal
    tools/qwen4-chat "What is 17 * 23?"       # one answer on stdout, then exit
    tools/qwen4-chat "Write a haiku about rain" --temp 0.7 -n 64

Arguments from the first one that starts with `-` are passed to llama.cpp. A one-shot answer is greedy and at most 512 tokens unless told otherwise (`--temp`, `-n`).

### 4. Server

    tools/qwen4-server            # http://127.0.0.1:8080/
    tools/qwen4-server 9000       # another port; further arguments go to llama-server

It listens on 127.0.0.1 only and serves one request at a time. Stop it with Ctrl-C.

| | |
|---|---|
| Web chat | `http://127.0.0.1:8080/` |
| OpenAI-compatible API | base URL `http://127.0.0.1:8080/v1` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) |
| Anthropic-compatible API | base URL `http://127.0.0.1:8080` (`/v1/messages`) |

No API key is checked; clients that insist on one can send any string. The model name is `qwen4-35b-a3b`, and any other name is accepted too.

    curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"messages": [{"role": "user", "content": "What is 17 * 23?"}]}'

    curl http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
        -d '{"model": "qwen4-35b-a3b", "max_tokens": 256, "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'

An OpenAI client: `OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none`. An Anthropic client: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=none`. The context is 4,096 tokens by default, which is small for clients that send long system prompts or many tool definitions; `LAMQ_CTX=8192 LAMQ_CACHE_MIB=512 tools/qwen4-server` raises it; the KV cache grows with the context, and at the defaults the server has only about 200 MiB of room under its 5 GB limit, so pair a larger context with a smaller expert cache (or a larger `LAMQ_MEMORY_MAX`).

### Qwen3.5-4B

The smaller Qwen3.5-4B pack (1.2 GB, dense) runs too, about twice as fast as Qwen4 here (about 200 tok/s prompt, 10 tok/s answer) and weaker. Get it and make its index the same way:

    R=shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB
    curl -s https://huggingface.co/api/models/$R/tree/main > qwen35_tree.json
    python tools/fetch_pack.py $R qwen35_tree.json models/qwen35-4b-1.2
    (cd llama.cpp && python -m conversion.lamq ../models/qwen35-4b-1.2 --outfile ../models/qwen35-4b-1.2.index.gguf)

Then `tools/qwen35-server` serves it like `tools/qwen4-server` (same port, endpoints and environment; model name `qwen35-4b`). It has no expert cache, so the GPU budget is not consulted.

### What the launchers do

- Run llama.cpp with `-ngl 99 -t 4 -c 4096 -ub 512`, the pack's `stock` routers and direct I/O for the cold files, the settings measured in `RESULTS.md`.
- Run it in a systemd user scope with `CPUQuota=400%`, `MemoryMax=5G` and no swap, with core dumps off, so a runaway process cannot take the desktop down or fill the disk.
- Size the expert cache from the GPU's current Vulkan heap budget (`vulkaninfo`), kept within 512 to 768 MiB, and print the choice. More than 768 MiB does not fit under the 5 GB limit, and decode speed is flat across that range.
- Turn the model's thinking off. At about 6 tokens per second a thinking phase is a long wait.
- Print the expert store's statistics on exit (hit rates, MiB read from flash).

| Environment | Meaning | Default |
|---|---|---|
| `LAMQ_BIN`, `LAMQ_INDEX`, `LAMQ_PACK` | binaries, index GGUF, pack directory | under this directory |
| `LAMQ_CACHE_MIB` | expert cache size, no sizing from the budget (`--lamq-cache-mib N` as an argument does the same and wins) | sized, 512 to 768 |
| `LAMQ_GPU_BUDGET_MIB` | the budget to size from, for testing | asked from Vulkan |
| `LAMQ_ROUTER_MODE` | `stock` or `fast` (faster; it uses other experts, and its quality is not measured) | `stock` |
| `LAMQ_REASONING` | `off`, `on` or `auto` | `off` |
| `LAMQ_CTX`, `LAMQ_THREADS` | context size, CPU threads | 4096, 4 |
| `LAMQ_MEMORY_MAX`, `LAMQ_CPU_QUOTA` | limits of the scope | `5G`, `400%` |
| `LAMQ_DRY_RUN=1` | print the command, do not run it | |

### What to expect

| | |
|---|---|
| Start-up | a few seconds |
| Prompt processing | 44 to 47 tokens per second on a 512-token prompt, about 14 to 27 on a short one |
| Generation | about 6 tokens per second (`stock` routers; about 7 with `fast`) |
| Memory | 4.8 to 5.0 GB resident, almost all of it GPU buffers in unified memory |
| Flash | about 85 to 92 MiB read per generated token, reads only |
| Temperature | 60 to 76 °C on the SoC during long generations |

## License

MIT, see [LICENSE](LICENSE). The patches in `patches/` change llama.cpp, which is MIT-licensed by its own authors. The packed formats, their decoders and the reference tools follow [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) (MIT, copyright (c) 2026 Shin Megami Boson): the CPU op, the Vulkan shaders and the converter implement its formats, and the tools in `tools/` that check against it (`lamq_ref.py`, `q35_ref.py` and others) import its code from a local checkout (`LAMQ_REPO`, default `~/src/lookatmyquant`) rather than copying it. The model packs are not part of this repository and keep their own licenses.
