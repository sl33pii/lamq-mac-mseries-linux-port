# Results

Qwen4-35B-A3B, LookAtMyQuant split pack (3.5 GB hot + 10.6 GB cold on flash), on the GPU (Vulkan) of an M3 Pro MacBook running Linux with 18 GB of RAM.

## Summary

| | |
|---|---|
| What runs | The whole model on the GPU through llama.cpp (`llama-cli`, `llama-completion`, `llama-server`): the hot weights stay on the device, and the experts each token selects are read from the cold files on flash. Terminal chat, a web chat, an OpenAI-compatible and an Anthropic-compatible API. |
| Speed | Generation about 6 to 6.5 tok/s with the pack's `stock` routers (7.4 with `fast`). Prompt processing 44 to 47 tok/s on a 512-token prompt, about 26 tok/s on prompts of 80 to 250 tokens. Start-up about 4 s. |
| Memory | 4.8 to 4.9 GB resident under a 5 GB limit: about 4.45 GB of GPU buffers in unified memory and 0.35 to 0.47 GB anonymous. Flat over 32 server requests. |
| Quality | 29 of the first 30 GSM8K test problems correct (greedy, thinking off). Against LAMQ's own runtime with its expert choices replayed: mean KL 7.4e-04 and 62/64 top-1 on the shipped bfloat16 path, 1.7e-06 and 64/64 against its float32 run. |
| Temperature | 60 to 72 °C on the SoC during long runs. |
| How to start | `tools/qwen4-chat` (interactive), `tools/qwen4-chat "What is 17 * 23?"` (one answer), `tools/qwen4-server` (http://127.0.0.1:8080/). Setup and options: `README.md`, "Running Qwen4". |

## Speed

Measured on 2026-12-10 with llama.cpp branch `lamq-vulkan` at `624d3d2` (patches `patches/`), by `tests/gate_m9a.sh` (log `logs/m9a_gate.log`, not tracked). Where two numbers are given, the first is the final gate run and the second the run before it; run-to-run noise on decode is about ±0.2 to 0.3 tok/s.

### Settings

| Setting | Value |
|---|---|
| Binary | `llama-completion`, `-ngl 99 -t 4` |
| Expert cache | `--lamq-cache-mib 768` |
| Context and batch | `-c 4096 -ub 512` |
| Cold-file reads | direct I/O (`LLAMA_LAMQ_DIRECT_IO=1`), 4 reading threads (`LLAMA_LAMQ_IO_THREADS`, the default) |
| Routers | `stock` (the default); `fast` measured for the record |
| Limits | `CPUQuota=400%`, `MemoryMax=5G`, no swap |

### Headline numbers

| Measurement | Result | Gate |
|---|---:|---:|
| Prompt processing, 512 tokens | 44.2 tok/s (46.8 the run before) | ≥ 20 |
| Decode, 128 tokens after a 64-token prompt, `stock` routers, second run | 5.98 tok/s (5.41) | ≥ 3.0 |
| Decode, same, `fast` routers | 7.42 tok/s (6.7 to 6.9) | not gated |
| 2,000-token generation | 5.91 tok/s (5.45), 1,999 tokens | completes |
| Resident memory (anonymous + mapped device buffers) | 4,784 to 4,822 MiB | ≤ 5,000 |

Before this work both prompt and decode ran token by token at 4.1 to 5.6 tok/s.

### Prompt processing, per stage

512 tokens in one ubatch of 512.

| Stage | Time | Notes |
|---|---:|---|
| Reads and uploads of cold experts | 1.71 s | 5,479 MiB from flash, 4 threads, direct I/O |
| Compute on the GPU | about 9.9 s | experts through the packed kernel, dense linears as dequant + stock mat-mat |
| **Total** | **11.58 s** | 44.2 tok/s (the run before: 10.95 s, 1.72 s of it reads, 46.8 tok/s) |

How the prompt path got there (512 tokens):

| Step | tok/s |
|---|---:|
| Token by token (before) | 4.1 to 5.6 |
| Scratch slots for batches, ubatch 32 / 128 / 512 | 13.3 / 17.6 / 20.7 |
| + dequant and stock mat-mat for dense batches | 38.0 |
| + direct I/O and the RTR window decode | 46.8 |

By ubatch size, final code: 64: 29.5, 128: 35.9, 256: 42.0, 512: 46.8 tok/s. A short prompt (64 tokens) runs at about 27 tok/s.

### Decode and the expert store

`stock` routers, 64-token prompt + 127 decoded tokens:

- 85.3 MiB read from flash per token; hit rate 10.2% hot + 51.6% cache, so about 38% of expert calls miss.
- Reads are about 45 to 50 ms of about 180 ms per token.
- Over 2,000 tokens: 92.2 MiB per token, hit rate 15.9% hot + 52.7% cache, 190 GiB read in all.

Reading threads (direct I/O, decode tok/s): 1: 4.71, 2: 5.48, 4: 5.5, 8: 5.35. Buffered reads with 4 threads: 4.9 to 5.0; under a 5 GB memory limit the page cache cannot hold the cold files, so direct I/O is faster.

### Cache size

Decode tok/s with direct I/O and `stock` routers:

| `--lamq-cache-mib` | tok/s | Notes |
|---:|---:|---|
| 512 | 5.34 | |
| 768 | 5.29 to 5.60 | recommended: 4.79 to 4.82 GB resident |
| 1,024 (default) | 5.49 to 5.63 | 5.03 to 5.07 GB resident, at the 5 GB limit |
| 1,280 | 5.57 | |
| 1,792, scratch slots off | 5.84 | no fast prompt path |

The differences are within the noise, so 768 MiB is the recommended size. 2 and 3 GiB do not fit (Vulkan budget 4.48 GiB).

### Router modes

| Routers | Decode tok/s | MiB read per token | Hit rate |
|---|---:|---:|---|
| `stock` | 5.98 (5.41) | 85.3 | 10.2% hot + 51.6% cache |
| `fast` | 7.42 (6.7 to 6.9) | 34.4 | 50.5% hot + 34.3% cache |

`fast` changes which experts are used, so its output differs from `stock`; its quality is not measured here.

### Temperatures

Hottest `Tp0*` sensor (`sensors macsmc_hwmon-isa-0000`):

| Run | Peak |
|---|---:|
| 512-token prompt | 49.7 °C |
| Decode runs | 53.9 to 59.9 °C |
| 2,000-token generation | 69.2 °C (75.6 the run before; limit 95) |
| Correctness re-run on the CPU at 2 threads (`tests/gate_m8.sh`) | 84.7 °C |

### Correctness of the fast path

- Synthetic split pack with 2 cache slots per slab and scratch slots, against the whole pack: max relative difference 0 on Vulkan and on the CPU (one batch, ubatches of 9, batch then decode); per-weight sweep 2.4e-07.
- Real pack, 2 × 32 positions as one batch each, against a float32 run of LAMQ's own runtime with its expert ids replayed: mean KL 6.4e-06, top-1 64/64.

## Quality

Measured on 2026-12-10 with the same binaries (`lamq-vulkan` at `624d3d2`).

### Task check: GSM8K

The first 30 problems of the `openai/gsm8k` test split (`tests/gsm8k_first30.jsonl`), asked through `tools/qwen4-server` with its defaults (`stock` routers, 768 MiB expert cache, `-c 4096 -ub 512`, direct I/O, thinking off), by `tools/gsm8k_eval.py` inside `tests/gate_m9b.sh` (log `logs/m9b_gate.log`, not tracked; summary `tests/m9b_gsm8k_summary.json`). Greedy, one user message per problem (the question plus "Solve this step by step, briefly. Then give the final answer on its own last line as `#### <number>`"), at most 384 new tokens.

| Measurement | Result | Gate |
|---|---:|---:|
| Correct | **29 of 30** | ≥ 24 |
| Answers cut at the token limit | 0 | |
| Answers ending in `#### x` | 30 | |
| Decode | 6.53 tok/s (3,776 tokens) | |
| Prompt processing | 26.3 tok/s (3,250 tokens, prompts of 80 to 250 tokens) | |
| Hottest sensor | 71.5 °C | ≤ 95 |

The one failure is problem 12 (the lemon tree: "how many years before he starts earning money"; 13 expected, 12 given). The model computes 90 / 7.5 = 12 correctly, writes "He starts earning money in year 13", and then puts 12 on the answer line. It is a reading of the question, not an arithmetic error. An earlier partial run of problems 0 to 25 gave 25 of 26 with the same failure.

The published score of this pack is not re-measured here; 30 problems only show that the port answers like a working model (29 of 30 is a 95% interval of roughly 83 to 99%).

### Agreement with LAMQ's own runtime (M8)

Real pack on Vulkan against LAMQ's PyTorch runtime on the CPU, 64 teacher-forced positions (two prompts of 32), `tests/gate_m8.sh`:

| Check | Result | Limit |
|---|---:|---:|
| Against the shipped bfloat16 path, its expert ids replayed: mean KL | 7.4e-04 | ≤ 0.01 |
| Same: top-1 agreement | 62/64 (96.9%) | ≥ 95% |
| Against a float32 run of the same runtime, ids replayed: mean KL | 1.7e-06 | ≤ 1e-4 |
| Same: top-1 agreement | 64/64 | |
| Greedy answer to "What is 17 times 23? Show the steps." | has 391 | |

The reference rounds the residual stream to bfloat16, and that rounding is most of the 7.4e-04; the two top-1 misses are positions where the reference's top two logits are one or two bfloat16 steps apart. The port computes in float32, so free-running (without replayed ids) it sits on the float32 side of LAMQ's runtime: near-ties in the expert routing can go the other way, and long outputs can differ in wording from the reference's.

### Correctness of the fast paths (M9a)

- The batch prompt path on the real pack, 2 × 32 positions as one batch each, against the float32 run with its ids replayed: mean KL 6.4e-06, top-1 64/64.
- One batch of 128 real-pack positions against the same tokens decoded one by one, ids replayed: mean KL 2.2e-06, top-1 128/128 (the reviewer's check).
- A 3,321-token prompt at `-ub 512` (7 ubatches) recalls a code from its first sentence.
- Synthetic split pack with 2 cache slots per slab, against the whole pack: max relative difference 0 on Vulkan and on the CPU.
- Stock (non-LAMQ) models give the same output on the port build as on the unmodified build (`tests/stock_smoke.sh`).

### Launchers

`tests/gate_m9b.sh`, 26 checks, all pass:

- `tools/qwen4-chat "What is 17 * 23?"`: exit code 0, "17 × 23 = **391**" with a short breakdown, 60 tokens at 6.52 tok/s, thinking off (the launcher sets `enable_thinking = false` in the chat template, since `llama-completion` does not pass `--reasoning` to it).
- `tools/qwen4-server`: up in 4 s, on 127.0.0.1 only; the web chat page loads; `/v1/chat/completions` answers "17 × 23 = 391."; `/v1/messages` answers "Paris" (`end_turn`); SIGTERM stops it in 2 s with exit code 0 and the store statistics.
- Server memory over 32 requests (2 API checks + 30 problems, 11 minutes): at most 468 MiB anonymous + 4,462 MiB mapped = 4,930 MiB under the 5,120 MiB limit. Sampled after each of the first 5 requests and every 5 after: anonymous 342 to 405 MiB, mapped 4,450 to 4,462 MiB, no growth; the system's available memory stayed at 10.5 to 10.9 GB.
- Cache sizing: a GPU budget of 3,000 / 5,050 / 16,000 MiB gives 512 / 562 / 768 MiB; the machine's own budget (about 6,500 MiB) gives 768; `LAMQ_CACHE_MIB` and `--lamq-cache-mib` override it.
