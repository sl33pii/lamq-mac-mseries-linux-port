# Results

Qwen4-35B-A3B, LookAtMyQuant split pack (3.5 GB hot + 10.6 GB cold on flash), on the GPU (Vulkan) of an M3 Pro MacBook running Linux with 18 GB of RAM.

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
