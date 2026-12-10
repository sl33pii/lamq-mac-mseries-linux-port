# lamq-mac-mseries-linux-port

Run LookAtMyQuant packed models (Qwen4-35B-A3B, Inkling-2-Mini) on the GPU of an M-series Mac running Linux, through Vulkan, as an extension of llama.cpp.

- `PLAN.md`: design and milestones (M0–M11), each with its test gate.
- `PROGRESS.md`: status per milestone, rules and log.
- `patches/`: the llama.cpp changes, on top of upstream `0bc838c`.
- `tools/`, `tests/`: reference tooling (needs a LookAtMyQuant checkout) and the milestone gate scripts.

Build:

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    git checkout 0bc838c && git am ../patches/*.patch
    cmake -B build -G Ninja -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON && cmake --build build -j 2
