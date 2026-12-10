# LookAtMyQuant packs on the GPU of an M-series Mac running Linux (Vulkan): implementation plan

Status: plan only, nothing is implemented. Written 2026-12-09 against LAMQ `c705297` and llama.cpp `0bc838c`.

**End goal:** `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` (flash split) generating on the M3 Pro GPU through Vulkan, with output quality checked against LAMQ's own reference runtime. Inkling-2-Mini is the stepping stone.

Path conventions used in citations:

- `lamq/…` = `~/src/lookatmyquant/…` (upstream `c705297`)
- `llama/…` = `~/src/llama.cpp/…` (upstream `0bc838c`)
- `port/…` = `~/src/lamq-mac-mseries-linux-port/…` (this directory: probes, fetched metadata, outputs)

---

## 0. Summary

| Question | Answer |
|---|---|
| Approach | Extend llama.cpp on a local branch. Do **not** add ggml quant types. Add one new ggml op family (packed mat-vec, CPU + Vulkan) and a per-weight side table consulted in `build_lora_mm` / `build_lora_mm_id`, the same pattern llama.cpp already uses for Hadamard-folded weights. |
| Model graphs | Reuse llama.cpp's existing `inkling2` / `inkling2_loop` and `qwen4exp` graphs unchanged. Both are complete in `src/` (not converter-only). |
| Files on disk | A small "index GGUF" (hparams, tokenizer, the small 16-bit tensors) plus the **original pack files read in place**. No second copy of the weights, because the disk cannot hold one. |
| Flash split | A LAMQ expert store modelled on `llama_moe_cache`: hot experts resident in GPU buffers, cold experts read with `pread` into a GPU slot cache, Linux page cache as an elastic second tier. |
| Reference for correctness | NumPy decoders per tensor (bit-exact), then LAMQ's own PyTorch Qwen4 runtime on CPU (`device="cpu"`, verified to run here) for end-to-end logits. |
| Expected speed (estimate) | Qwen4 split: 5–10 tok/s warm, 2–6 tok/s cold. Inkling: 4–9 tok/s. See §7.3. |
| Effort (estimate) | About 23–25 working days to the Qwen4 goal (M0–M9). Real Inkling packs add 5 days, the Inkling flash split 5–8 more. |
| Blocker to decide first | The approved Qwen4 download is **18.56 GB, not ~14 GB**. It fits above the 25 GB floor with about 2 GB to spare, and only if nothing else is added. See §8. |

---

## 1. Format inventory

All of this comes from the repository code and from metadata fetched from the model repos (JSON, model cards, and tensor headers read with HTTP range requests; no weights were downloaded). Raw material: `port/hf-meta/`, summary in `port/probes/out/format_inventory.txt`, scripts in `port/probes/` (`hf_fetch_meta.py`, `hf_headers.py`, `format_inventory.py`).

### 1.1 The code types

Every LAMQ weight matrix is stored row by row in a rotated basis. A linear layer computes `y = R_out( (R_in(x)) · Qᵀ )`, where `Q` is what the codes decode to (`lamq/runtime_cuda/inkling/formats.py:15-16`, `:206-213`).

| Code | Definition | Where defined |
|---|---|---|
| `rtr1..rtr4` (scalar row trellis) | Bitshift trellis, state length **L = 12**, **k** bits per weight, 1 weight per state. Row = little-endian `uint32` stream of `n·k/32` words. State of column `j` = 12 bits at bit offset `(n-1-j)·k`, zero-extended past the row end (start state 0). Weight = `lut[state] · scale[row]`; `lut` has 4,096 float16 entries, `scale` is float16 per row. | `lamq/runtime_cuda/qwen4/codec.py:309-336` (`decode_trellis_np`), `lamq/runtime_cuda/inkling/formats.py:143-176`, encoder `lamq/opgraph/codes.py:151-181`, `:386-413` |
| `ht1/ht2/ht3` (hashed vector trellis) | Same stream, but one state emits **g** weights (g = 4, 4, 2) and consumes `k·g` bits. Table index = `(state · 0x9E3779B1 mod 2³²) >> (32 − log2 K)`, K = 512, 512, 1024 rows of g float16 values. | `lamq/runtime_cuda/format_metadata.py:6`, `:44-50`; `formats.py:163-167` |
| Periodic `rtr1p5, rtr2p25, rtr2p5, rtr2p75, rtr3p5`, and `rtr5` | Scalar trellis whose step width repeats with a period, e.g. `rtr2p5` = (2, 3). Still L = 12 and a 4,096-entry table. | `format_metadata.py:11-36` |
| `lm4/lm5/lm6/lm8` (Lloyd–Max scalar) | One index per weight, row-major. `lm6` packs 4 indices in 3 bytes, `lm5` is a 5-bit stream in `uint32` words, `lm4` two per byte. Weight = `levels[idx] · scale[row]`. | `formats.py:179-203`, `codec.py:283-306` |
| `nvfp4` (Inkling experts) | Native NVFP4: E2M1 nibbles (low nibble first), one E4M3 scale byte per 16 weights, one float32 outer scale per expert. **Reads the unrotated activation.** | `formats.py:12-14`, `:234-242`; tables `format_metadata.py:52-68` |
| `nvfp4r` (Qwen4) | NVFP4 behind a block-16 Hadamard rotation with a 16-entry sign vector, plus an optional per-row scale. | `lamq/runtime_mlx/qwen4/model.py:114-123`, `:406-415` |
| `fp16`, `mean`, `zero` | Dense 16-bit rows; a bucket replaced by its mean vector; a zero bucket (PLE table only). | `codec.py:181-187`, `:582-587` |
| Rotations (RHT) | `R_in = H·diag(signs)/√n`. `H` = Sylvester (n a power of two) or Sylvester ⊗ Paley when n = 2^a·p with p−1 a prime ≡ 3 mod 4. Output rotation only where the metadata says `out_rot`. | `formats.py:60-102`; `lamq/runtime_mlx/inkling/kernels.py:54-106`; `lamq/runtime_mlx/lamq.py:48-59` |

Trellis parameters in the names of `lamq/cache/codes/trellis_L12_k*_T256_s0_ema.pt`: L = state bits, k = bits per step. **T is only the sequence length used when fitting the table**, not a file-format parameter (`lamq/opgraph/codes.py:187-221`). The tables themselves ship inside each pack (`luts.npz` / `luts.safetensors`).

### 1.2 What the published packs actually use

From `port/probes/out/format_inventory.txt`:

| Pack | Linears | Experts | Embed / head | Extras |
|---|---|---|---|---|
| Inkling 3.9 GB (`inkling2-packed-v1-sqyfr`, `rg128-f16signs-v3`) | ht3, rtr4 | ht2, rtr1, chosen **per 128-row group** (18 groups per expert side) | lm6, rtr1–rtr4 buckets | float16 input "signs" (really column scales in v3) |
| Inkling 4.7 / 5.4 GB (same v3 layout) | ht3, rtr4, lm6 (lm6 with `out_rot`) | ht2, ht3, rtr1 per row group | lm6, lm8, rtr1–rtr4 | |
| Inkling 8.9 / 11.2 / 12.8 GB | ht3, rtr4, lm6, lm8 (lm with `out_rot`) | ht2, ht3, rtr4, **nvfp4**, per expert | lm6, lm8, rtr2–rtr4 | |
| Inkling 3.9+5.6 GB split (`inkling2-split-v2`, built from 8.9 GB) | as 8.9 GB | as 8.9 GB; 1,059 kept, 2,013 cold | head as 8.9 GB; **int8 + float16 row-scale embedding** (`embed_int8.bin`) | layer-18 flash memory, dual routers |
| Qwen4 11.4 GB (`qwen4-packed-1`) | lm4, lm5, lm6, lm8, rtr2–rtr4, nvfp4r (2 linears); **rank-16 adapters on 220 linears**, row scale on 2 | rtr2, rtr3, rtr4 per expert, **all with per-expert output rotation** | fp16, lm5/6/8, rtr2–rtr4 buckets | PLE n-gram table (below) |
| **Qwen4 3.5+10.6 GB split** (`qwen4-packed-1-split`, same weights as 11.4 GB) | as 11.4 GB | 1,345 hot, 8,895 cold (8.54 GB) | as 11.4 GB | two router sets (`stock`, `fast`) |
| Qwen4 14.7 GB and 5.3+13.5 GB split | lm4–lm8, rtr4, nvfp4r; no adapters | rtr3, rtr4 | same shape | |
| Qwen4 19.1 GB | lm5, lm6, lm8 | lm4–lm8, rtr3, rtr4, nvfp4r | | too large for this machine |

Findings that shape the plan:

- **The periodic L = 12 decoders and `ht1` are not used by any published Inkling or Qwen4 pack.** They can wait.
- **Qwen4 needs no Paley factor.** Every rotated width in Qwen4 is a power of two (256, 512, 1024, 2048, 4096, 8192), so plain fast Walsh–Hadamard suffices. Inkling's widths (2304, 3072, 1152, 384) all need Sylvester ⊗ Paley.
- **Qwen4 needs no hashed (`ht`) code and no row groups.** Those are Inkling-only.

### 1.3 Tensor layouts

Inkling layer file (`layer_NN_packed.npz`, stored uncompressed, so members can be read in place). Example headers: `port/hf-meta/Inkling-2-Mini-LookAtMyQuant-3.9GB/layer_07_packed.npz.header.json`.

| Tensor | dtype, shape | Meaning |
|---|---|---|
| `lin_<name>_codes` | `u4 [m, n·k/32]` (trellis) or `u1 [bytes]` (lm) | six attention linears: q, k, v, o, gate, relative-position (`lamq/runtime_cuda/inkling/schema.py:22-25`) |
| `lin_<name>_scales`, `_signs_in`, `_signs_out`, `_levels` | `f2 [m]`, `f2 [n]`, `i1 [m]`, `f4 [2^k]` | row scales, input diagonal, output signs, Lloyd–Max levels |
| `gu_<fmt>_codes`, `dn_<fmt>_codes` | `u4 [slots, rows, words]` | expert slabs per format. `gu` = gate+up `[2I, H]` (gate rows first), `dn` = down `[H, I]` |
| `gu_map` / `dn_map` | `i2 [128, 2]` | per expert: (format id, slab index) |
| `gu_rg_map` / `dn_rg_map` | `i2 [128, 18, 2]` | v3: per expert **and row group** (`lamq/runtime_mlx/inkling/model.py:993-1008`) |
| `gu_signs_in`, `dn_signs_in` | `f2 [2304]`, `f2 [1152]` | one input rotation per layer side, shared by all experts |
| `gu_nvfp4_codes/_scales/_outer` | `u1 [e, rows, n/2]`, `u1 [e, rows, n/16]`, `f4 [e]` | NVFP4 experts |

Embedding and head (`embed_packed`, `head_packed`): 8 frequency buckets `b0..b7`, each with its own format, codes, scales and `signs_in`, plus an `order` permutation (`lamq/runtime_mlx/inkling/model.py:1265`, `:1391`).

Qwen4 layer file (`layer_NN_packed.safetensors`). Example: `port/hf-meta/Qwen4-35B-A3B-LookAtMyQuant-11.4GB/layer_03_packed.safetensors.header.json`.

| Tensor | dtype, shape | Meaning |
|---|---|---|
| `lin.<name>.codes / .scales / .s_in` | `I32 [m, words]` or `U8`, `F16 [m]`, `I8 [n]` | 10–11 linears per layer: hyper-connection down/up (attn and mlp), `in_proj_qkv`, `in_proj_z`, `out_proj` or `q/k/v/o_proj`, shared expert gate/up/down, PLE key/value on the PLE layer |
| `exp.gu.<fmt>.codes / .scales / .eids / .s_out_bits` | `I32 [slots, 1024, words]`, `F16 [slots, 1024]`, `I32 [slots]`, `U8 [slots, 128]` | expert gate+up slab per format, with bit-packed per-expert output signs |
| `exp.dn.<fmt>.codes / .scales / .s_in_bits / .s_out_bits` | `I32 [slots, 2048, words]`, …, `U8 [slots, 64]`, `U8 [slots, 256]` | expert down slab; **input and output signs are per expert** |
| `exp.gu.s_in` | `I8 [2048]` | one input rotation for the gate+up side of the layer |
| `exp.gu.fmt`, `exp.dn.fmt`, `exp.*.slot` (`hot_slot` in splits, −1 = cold) | `U8 [256]`, `I32 [256]` | format id per expert (`codec.py:181-187`) and its slab index |

`steering.safetensors` (Qwen4): 16-bit norms, routers (`mlp.gate.weight`), hyper-connection inject weights, indexer weights, PLE conv/norms and the int64 hash constants, `lora.<layer>.<linear>.A/B` (F16, rank 16), `stage4_row_scale.*`, and in splits `split.routers.<mode>.layer_NN` and `split.ram_mask` (`port/hf-meta/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/steering.safetensors.header.json`).

Qwen4 PLE n-gram table (`ple_ngram.bin` 6.71 GB, `ple_ngram_index.bin` 163 MB, `ple_ngram_meta.*`): 160,003,584 rows × 128 dims in 21 frequency buckets coded as lm4 / lm6 / rtr2 / rtr3 (rows also carry a 2-byte float16 scale). A row lookup is: bucket id from the index, rank within its 4,096-row block, `pread` of 34–98 bytes, decode, inverse FWHT-128, multiply by the bucket's signs (`codec.py:540-631`). Sixteen rows per token (`(ngram_size−1)·heads_per_ngram`, `codec.py:634-689`).

Split cold files:

- Qwen4: `layer_NN_cold.bin`, one record per cold expert, 4,096-byte aligned. `layer_NN_meta.json` → `experts.cold_index[eid] = {offset, nbytes, gu_fmt, dn_fmt, parts[…]}`; parts are gu codes, gu scales, gu `s_out_bits`, dn codes, dn scales, dn `s_in_bits`, dn `s_out_bits` (`codec.py:692-763`). Record sizes in the 3.5+10.6 split: 0.79, 0.92 or 1.19 MB.
- Inkling: `layer_NN_cold.bin`, 16,384-byte aligned, indexed by `split.json` → `layers[l].experts[e] = {kept, gu{fid,codes,scales}, dn{…}, off, len}`; 2.0–4.5 MB per record (`lamq/runtime_mlx/inkling/split.py:245-274`).

### 1.4 Required for plain greedy decoding vs optional

| Needed | Not needed (skip) |
|---|---|
| Packed mat-vec for the formats in §1.2; rotations; MoE expert selection of mixed formats; embedding row decode; bucketed head; for Qwen4 also adapters, row scales, PLE row decode, cold-expert store, router sets | Speculative decoding: DSpark, EAGLE trees, n-gram drafts, the drafters (`lamq/runtime_mlx/inkling/drafter.py`, `specevolve_kernels.py`, `generate.py` `stream_dspark`) |
| Everything else in the model (attention, convolutions, GatedDeltaNet, hyper-connections, QSA indexer, norms, sampling): **already in llama.cpp** | Continuous batching and paged KV (`batch.py`, `batch_kernels.py`) |
| | Compressed KV caches: K2V1, K2V1-disk, q8/q4/lm* (`k2v1_kernels.py`, `k2v1_disk.py`, `nested_kv_kernels.py`) |
| | `--codec latin` head slicing (`lamq/runtime_mlx/inkling_codec.py`), prompt cache on disk, the HTTP server |
| | M5-only "Metal 4" kernels and `mx.quantized_matmul` repacks (speed variants of the same math) |

Of the ~157 Metal kernels, the ones that carry weight-format semantics are few: `make_halfwarp_trellis_kernel`, `…_dense_bt_kernel`, `…_moe_grouped_kernel`, `make_halfwarp_lm_kernel`, `make_halfwarp_nvfp4_kernel` (`lamq/runtime_mlx/inkling/kernels.py:158`, `:323`, `:469`, `:700`, `:939`), their fused forms `DenseStage` and `UnifiedMoESide` (`fast_kernels.py:1563`, `:2900`), the rotation kernels (`fast_kernels.py:179-880`, `lamq.py:79-121`), and `embed_lookup_gpu` (`fast_kernels.py:6264`). The remaining kernels fuse model operations that llama.cpp expresses with its own ops. The three Qwen4-specific kernels are GatedDeltaNet steps (`lamq/runtime_mlx/qwen4/model.py:321-340`); llama.cpp has `gated_delta_net*.comp`.

---

## 2. Architecture choice

### 2.1 What llama.cpp already provides (verified in `src/`, not only the converter)

| Piece | Evidence |
|---|---|
| Inkling-2 looped graph: 24 physical layers, core looped 3×, message gates, block attention residuals, short convolutions, relative-position bias and sinks, sigmoid top-k MoE with combined gate+up experts | `llama/src/models/inkling2.cpp:86-157`, `:343-433`; `llama/src/models/inkling2-loop.cpp:66-123` |
| Qwen4 graph: hyper-connections, GatedDeltaNet, QSA sparse attention with indexer, PLE n-gram embedding with host-side hashing, shared expert, MTP head | `llama/src/models/qwen4exp.cpp` (1,518 lines): `:26`, `:175`, `:460`, `:1231`, `:1291-1386` |
| Per-weight activation transforms keyed by weight tensor (block Hadamard with signs), applied in `build_lora_mm` and `build_lora_mm_id` | `llama/src/llama-model.h:737-798`, `llama/src/llama-graph.cpp:1828-1857`, `:1908-1913`, `:1979-1994`, loader `llama/src/llama-model.cpp:2195-2470` |
| Vulkan fast Walsh–Hadamard shader | `llama/ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp`, hint `GGML_HINT_SRC0_IS_HADAMARD` (`llama/src/llama-impl.h:57-73`) |
| Per-row and per-expert weight scales fused into Vulkan mat-vec | `llama/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl:91-99`; `llama/src/llama-model.h:761-784` |
| Native `GGML_TYPE_NVFP4` with Vulkan shaders, and a converter that repacks Inkling's native NVFP4 experts without requantizing | `llama/ggml/include/ggml.h` (type 40), `llama/ggml/src/ggml-common.h:221-227`, `llama/conversion/inkling2.py:68-86` |
| MoE expert cache: experts kept in host memory, hot ones in a device buffer, class-LRU, direct I/O when the model exceeds RAM, scheduler copy callback | `llama/src/llama-moe-cache.h:44-52`, `llama/src/llama-moe-cache.cpp:49-56`, `:1046-1110`; `llama/docs/moe-cache.md` |
| Chat template parser for Inkling | `llama/common/parsers/inkling.cpp` |

### 2.2 Options compared

| | (a1) New ggml quant types | **(a2) New ggml op + side table (recommended)** | (b) Standalone Vulkan runtime | (c) Dequantize to native GGUF |
|---|---|---|---|---|
| Model graph, tokenizer, sampling, server | reused | reused | all rewritten (two exotic architectures) | reused |
| Change to ggml core | Large. A type needs a fixed block size and context-free `to_float`. LAMQ rows are bit streams whose first states read past the row end, tables ship per pack (and per layer in some packs), formats vary per expert or per 128-row group inside one tensor. NVFP4, a much simpler type, touches 25 files. | Small. One op (with an optional expert-id source), CPU and Vulkan. Codes live in plain I32/U8 tensors. | none | none |
| GGUF compatibility | new type ids, forks every GGUF tool | standard GGUF with extra `lamq.*` keys | n/a | standard |
| Size on disk / in RAM | same as pack | same as pack | same as pack | 2–4× larger: a 1.2–2 bit trellis code has no native equivalent. Inkling at Q8_0 is ~28 GB, Qwen4 worse. Does not fit this machine at all. |
| Effort to Qwen4 goal | 6–8 weeks | **~5 weeks** | 3–4 months | not viable as a product |
| Use | — | the port | — | **test oracle only**: a tiny "dense twin" GGUF of the synthetic fixtures |

**Recommendation: (a2).** Reasons:

1. llama.cpp already contains both model graphs and most of the plumbing (§2.1). The missing part is only "multiply by a packed matrix".
2. The Hadamard side table is an exact precedent for "this weight needs something done around its matmul". LAMQ support is the same mechanism with a different inner product.
3. A dedicated op avoids fighting ggml's type system, keeps the branch easy to rebase, and keeps files readable by stock tools.
4. Option (c) cannot fit on this disk or in this RAM, so it survives only as a small-fixture oracle (§5).

### 2.3 Prior art

| | QTIP (Tseng et al., NeurIPS 2024) | ik_llama.cpp `IQ{1,2,3,4}_KT` | LAMQ |
|---|---|---|---|
| Structure | Bitshift trellis, L = 16, k = 2, V = 1 or 2; tail-biting; 16×16 weight blocks (T = 256) | Not a sliding trellis: an L-bit index per group of 4–8 weights (L = 16/12/15), blocks of 32 with 4/8-bit block scales | Bitshift trellis, **L = 12**, k = 1–5, one sequence per **row**, start state 0 |
| Values | Computed (1MAD, 3INST) or hashed 2^9×2 table (HYB) | Computed 3INST-style integer generator, no table | **Stored 4,096-entry float16 table** per pack; hashed 512×4 / 1024×2 tables for `ht` |
| Rotation | Random Hadamard both sides | None | Random Hadamard input side, optional output side |
| Vulkan | none published | Only `iq4_kt` has shaders (`dequant_iq4_kt.comp`, `mul_mat_vec_iq4_kt.comp`, `get_rows_iq4_kt.comp`); CUDA, Metal, NEON for the rest | none |

Conclusion: the ideas match (LAMQ's `ht` is QTIP's HYB with a different hash and table shape; `rtr` is QTIP's table-lookup code at L = 12), but **no existing decoder is bit-compatible**. Nothing can be reused as is. The ik_llama.cpp `iq4_kt` shader is useful only as proof that a trellis-style decode fits llama.cpp's Vulkan mat-vec framework.

Sources: [QTIP paper](https://arxiv.org/html/2406.11235v4), [ik_llama.cpp PR 113](https://github.com/ikawrakow/ik_llama.cpp/pull/113), [ik_llama.cpp `ggml-common.h`](https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/ggml/src/ggml-common.h), [ik_llama.cpp Vulkan shaders](https://github.com/ikawrakow/ik_llama.cpp/tree/main/ggml/src/vulkan-shaders).

### 2.4 Design of (a2)

Work happens in a git worktree `port/llama.cpp` on a new local branch `lamq-vulkan` of `~/src/llama.cpp`, so the verified build in `~/src/llama.cpp/build` stays untouched as the baseline.

**New ggml ops** (`ggml.h`, `ggml.c`, `ggml-cpu/ops.cpp`, `ggml-vulkan.cpp`, new shaders):

| Op | Sources | Result |
|---|---|---|
| `GGML_OP_LAMQ_MUL_MAT` | codes (I32/U8, opaque), x `[n, T]`, scales `[m]` or `[m, slots]`, table, optional `ids [k, T]`; params: kind (rtr / ht / lm), step widths, g, K, hash, m, n, words per row | `[m, T]`, or `[m, k, T]` with ids. Rows whose id is −1 give zeros. |
| `GGML_OP_LAMQ_ROT` | x, signs `[n]` or `[n, slots]` (+ ids), params: Sylvester size, Paley order (1 = none), direction (in / out) | rotated x. Power-of-two case may instead compose `ggml_mul` + the existing Hadamard mat-mul; a dedicated op is needed for Paley widths and for per-expert signs. |
| `GGML_OP_LAMQ_DEQUANT` (later, for prompt processing) | codes, scales, table | dense F16 `[n, m]`, fed to the stock mat-mat pipelines |

**Model side** (new `src/llama-lamq.{h,cpp}`):

- `struct llama_lamq { unordered_map<const ggml_tensor *, lamq_weight> w; … }`, next to `llama_hadamard` in `llama_model`.
- `lamq_weight` = list of parts (codes, format params, table, scales), input signs, optional output signs, optional adapter A/B, optional row scale, optional expert tables.
- `build_lora_mm(w, cur)`: if `w` is in the table, emit `ROT(in) → LAMQ_MUL_MAT → ROT(out) → ·row_scale → + B(A·cur)`. Same for `build_lora_mm_id` with slot ids. Order follows `lamq/runtime_mlx/qwen4/model.py:487-502`.
- The handle tensor `w` is a small placeholder created by the LAMQ loader, so the arch code (`layer.wq`, `layer.ffn_gate_up_exps`, …) is unchanged. Arch loaders mark those tensors `TENSOR_NOT_REQUIRED` when `lamq.format` is present.
- Use the **unmerged** tensor variants that `qwen4exp.cpp` already accepts (`hc_attn_down` + `hc_attn_inject`, `wqkv` + `wqkv_gate`, `ffn_gate_up_exps`; `llama/src/models/qwen4exp.cpp:261`, `:282`, `:1246-1254`), because LAMQ stores those matrices separately with different codes.

**Files** (new `conversion/lamq.py`, driven by `convert_hf_to_gguf.py`-style classes):

- Subclass the stock `Inkling2LoopModel` / `Qwen4ExpTextModel` converters and feed them the pack's `steering.safetensors` (its tensor names are the upstream names). All upstream fix-ups then apply unchanged: norm folding (`llama/conversion/qwen4exp.py:206-210`), indexer split (`:199-204`), exact int64 PLE constants (`:101-114`).
- Write an **index GGUF**: hparams, tokenizer, steering tensors, and `lamq.*` keys describing every packed tensor as (file name, byte offset, byte length, dtype, shape, format). Safetensors and uncompressed `.npz` members are plain byte ranges.
- The loader reads those ranges straight from the pack files into backend buffers (as `load_tensors_hadamard` allocates and fills its own tensors, `llama/src/llama-model.cpp:2368-2460`).
- NVFP4 experts (larger Inkling packs only) are repacked to `GGML_TYPE_NVFP4` blocks at load, reusing the layout of `_repack_nvfp4_rows` (`llama/conversion/inkling2.py:68-77`).

**Embedding and PLE rows** stay on the CPU: one token needs one embedding row (2,048 or 2,304 table lookups) and sixteen 128-wide PLE rows. A custom graph input decodes them and uploads floats. For Qwen4 PLE this replaces the stock gather from a 100+ GB tensor (`llama/src/models/qwen4exp.cpp:1377-1386`) with the compact-table reader.

**Head**: one `LAMQ_MUL_MAT` per bucket (each bucket has its own input signs), concatenate, then gather through the inverse of `order` / `b*.rows`.

---

## 3. Flash split on Linux

### 3.1 How LAMQ does it

| Runtime | Mechanism | Where |
|---|---|---|
| MLX, Inkling | Per-layer file descriptors with `F_NOCACHE` and read-ahead off; `os.pread` of one page-aligned record per missed expert; byte-bounded LRU (default 256 MB) keyed by (layer, expert), never evicting experts needed by the current token; decode: kept + cached experts in one batch, misses read in file-offset order; prefill: group tokens by expert so each cold expert is read once | `lamq/runtime_mlx/inkling/split.py:124-309`, `:502-623` |
| Swift, Inkling | Same, plus a double buffer and asynchronous `pread` so NVMe overlaps GPU work | `lamq/runtime_swift/Sources/LookAtMyQuantInkling/InklingSplit.swift:113-416`, `:790` |
| MLX and CUDA, Qwen4 | Shared `ColdExpertBlobStore`: `os.pread` at 4,096-byte aligned offsets, 256 MB LRU, one expert at a time; routers switchable by mode | `lamq/runtime_cuda/qwen4/codec.py:692-763`, `:249-266`; `lamq/runtime_mlx/qwen4/model.py:950-988`, `:1045-1064`; `lamq/runtime_cuda/qwen4/model.py:751` |
| CUDA, Inkling | No split support | — |
| Inkling only | Layer-18 "flash memory" (product-key memory + oblique trees, NumPy on CPU, stateful per conversation) and effort-0 router swap | `split.py:671-942`, `:191-236` |

Published traffic: Qwen4 3.5+10.6 reads 141 MB/token with the `stock` routers and 59 MB/token with `fast`, at a 256 MB cache (`port/hf-meta/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/README.md`). Inkling split: 33.8 MB/token.

### 3.2 Options in llama.cpp

| Option | Verdict |
|---|---|
| Plain `mmap` of everything, GPU offload of all layers | Not possible: the Vulkan heap is 8.57 GiB with ~5.6 GiB budget (`port/probes/out/vulkaninfo.txt:1169-1173`), and the driver has no `VK_EXT_external_memory_host`, so file pages cannot back GPU buffers. Every GPU-resident byte is a copy. |
| Stock `-cmoe` + `--moe-cache-mib` | Right mechanism, wrong data model: it assumes each layer's experts are one uniform tensor (`llama_moe_cache_same_layout`, `llama/src/llama-moe-cache.cpp:363`, `:1096`). LAMQ experts have mixed formats and carry per-expert signs. Its in-graph path is CUDA-only and is disabled for rotated weights anyway (`:1178`). |
| **LAMQ expert store built on the same pattern (recommended)** | See below. |

### 3.3 The LAMQ expert store (`src/llama-lamq-store.cpp`)

- **Slabs.** Per layer, side and format: one device tensor `codes [words, rows, slots]` plus `scales`, `s_in`, `s_out` tables indexed by the same slot. Slots = hot experts (fixed, loaded at start) followed by cache slots.
- **Lookup.** After the router's top-k, a host step maps expert ids to slots, exactly as `llama_moe_cache` does with its slot-map tensor and scheduler copy callback (`llama/src/llama-moe-cache.h:44-46`, `:72-73`). Misses are read and written into free or least-recently-used cache slots before the GPU continues. Experts selected for the current token are pinned.
- **Reads.** `pread` of the whole aligned record into a reusable aligned staging buffer, then one upload per part. Misses are sorted by file offset. A small thread pool overlaps reads (8 threads, as `llama/docs/moe-cache.md` does).
- **Page cache policy.** Default: buffered reads. On this machine the Linux page cache is the second tier: it uses whatever RAM is free (5–10 GB typically, against 8.5 GB of cold data), costs nothing when memory is tight, and turns a miss into a ~1 MB memcpy. Option `LLAMA_LAMQ_DIRECT_IO=1` switches to `O_DIRECT` (logical block size is 4,096, records are 4,096-aligned; note `/home` is btrfs with `compress=zstd`, where direct I/O needs testing).
- **First version**: fixed cache slots per slab, sized in proportion to that slab's cold count. **Later, if the hit rate is the bottleneck**: one global arena with size classes and a global LRU.
- **Statistics**: calls, hot hits, cache hits, misses, bytes read, read seconds, as `SplitStore.stats` (`split.py:144-154`). These feed the M9 gate.
- **Routers.** Qwen4: load `split.routers.<mode>.layer_NN` from steering instead of `mlp.gate.weight`; default `stock` (`codec.py:249-266`). New flag `--lamq-router-mode`.

### 3.4 Memory budget for the Qwen4 3.5+10.6 split on 18 GB

| Item | Size | Where it lives |
|---|---:|---|
| Dense layers + 1,345 hot experts | 2.50 GB | GPU buffers |
| Output head | 0.19 GB | GPU buffers |
| Steering tensors actually loaded (one router set, norms, adapters, hyper-connection weights) | ~0.16 GB | GPU buffers |
| Cold-expert slot cache (default; flag `--lamq-cache-mib`) | 1.00 GB | GPU buffers |
| KV cache, recurrent state, compute buffers at 8K context | ~0.6 GB | GPU buffers |
| **GPU total** | **~4.5 GB** | under the ~5.6 GiB heap budget |
| Process heap: index, tokenizer, cold index (binary, not the 14 MB JSON), staging buffers | ~0.5 GB | process |
| **Committed total** | **~5.0 GB** | within the "no process over ~5–6 GB" rule |
| Embedding (0.19 GB), PLE index (0.16 GB), PLE rows, cold expert files | elastic | Linux page cache, reclaimable |

- With 10 GB free the page cache ends up holding most of the 8.5 GB cold set, and disk reads nearly stop after warm-up.
- With 5 GB free, about half the calls to cold experts hit the disk; the store still works, more slowly.
- Never raise the slot cache above ~2 GB on this machine: GPU buffers are unswappable and count against the desktop.
- The 11.4 GB whole pack is **not** a target here: it needs 11.4 GB of GPU-resident memory against an 8.57 GiB heap.

For reference, Inkling: the 3.9, 4.7 and 5.4 GB packs fit GPU-resident (5.4 GB is at the edge of the 5–6 GB rule); 8.9 GB and up do not, so they would use the Inkling split.

---

## 4. Kernel mapping (Metal → Vulkan)

### 4.1 Probe results on this machine

`port/probes/vk_trellis/` holds a throwaway GLSL shader and C host for the scalar trellis mat-vec; results are in `port/probes/out/vk_trellis_probe.txt`.

| Variant (n = 2304, 24,576 rows) | Throughput | Note |
|---|---:|---|
| rtr1–rtr4, table read from a storage buffer | 47–53 G weights/s | independent of k |
| Same, table staged in shared memory | 36–37 G weights/s | **slower** on this driver |
| Dense float16 mat-vec, same structure | 55–57 G weights/s | near memory bandwidth |
| Agreement with a CPU decode of the same rows | relative error ≤ 1e-8 | 64 rows checked |

So an unoptimized trellis shader already runs within 15% of a dense float16 mat-vec, and `subgroupAdd` with full 32-wide subgroups works on the Borealis driver.

### 4.2 Mapping table

| LAMQ Metal kernel (file:line) | Metal features it leans on | Vulkan plan |
|---|---|---|
| `make_halfwarp_trellis_kernel` (`kernels.py:158-285`): one launch for dense or top-k expert mat-vec | 256-thread threadgroups of 8 simdgroups; each 16-lane "half warp" owns 4 rows; table staged in `threadgroup` memory (`:201-208`); reduction by four `simd_shuffle_xor` steps (`:266-270`) | `lamq_mul_mat_vec.comp` on `mul_mat_vec_base.glsl`. One 32-wide subgroup per row block, `subgroupAdd` for the reduction (`USE_SUBGROUP_ADD_NO_SHMEM` path). Table in a storage buffer (probe: faster than shared memory). Expert ids through the existing `MUL_MAT_ID` interface. |
| `_TrellisWindow` (`kernels.py:115-155`): constant shifts for a 16-column chunk | compile-time unrolled word loads | Same trick with spec constants per (k, chunk); generic two-word extraction first (probe), unrolled constants as an optimization. |
| `make_halfwarp_trellis_dense_bt_kernel` (`kernels.py:323`), `DenseStage` (`fast_kernels.py:1563`): several matrices and tokens per launch | `simdgroup_half8x8` matrix tiles for T = 2–8, FP16 GEMM for prefill | First: loop the mat-vec over ≤ 8 columns (`NUM_COLS` in the base shader). Prefill: `LAMQ_DEQUANT` to F16 then the stock cooperative-matrix `mul_mm` (the driver has `VK_KHR_cooperative_matrix`). |
| `make_halfwarp_trellis_moe_grouped_kernel` (`kernels.py:469`), `UnifiedMoESide` (`fast_kernels.py:2900-3160`): all formats of a MoE side in one launch, per-expert (format, slab) map, row-group map | format switch inside the kernel; planning kernels | One dispatch per format present in the layer side, ids = −1 for experts of other formats, outputs summed. Row groups: the same shader with a per-(expert, group) offset table. Fuse later if dispatch count hurts. |
| `build_rtr_multitable` (`fast_kernels.py:121-134`): 2–3 weights per lookup for rtr1–rtr3 | 32–128 KB tables kept in L1 | Optional optimization; tables go in a storage buffer (shared memory is 32 KB and slower here). |
| `make_halfwarp_lm_kernel`, `…_lm_dense_bt_kernel` (`kernels.py:700`, `:807`); `lamq_gemv` (`lamq.py:281-311`) | same half-warp layout | `lamq_mul_mat_vec_lm.comp`: byte / 6-bit / 5-bit / nibble unpack, 16–256 entry level table. |
| `make_halfwarp_nvfp4_kernel` (`kernels.py:939`) | — | None needed: repack to `GGML_TYPE_NVFP4`, use stock shaders. Qwen4 `nvfp4r`: stock NVFP4 behind a block-16 Hadamard, which the existing folded-weight path already expresses. |
| `_make_rht2304_in_kernel`, `…_out_kernel`, `rht1024_out`, `swiglu_rht1152`, `rht3072_gated` (`fast_kernels.py:179-880`); `lamq_rot` (`lamq.py:79-121`) | whole vector in threadgroup memory, barriers between butterfly stages | Power-of-two widths: `fwht.comp` (already has a subgroup-shuffle and a shared-memory variant). Paley widths: Sylvester FWHT across one axis plus a dense 12×12 or 72×72 multiply on the other (`lamq_rot.comp`). Per-expert signs: gather sign rows by slot id inside the shader. |
| `sigmoid_top8_norm*`, `block_attn_res*`, `msg_blend*`, `*_sconv4_*`, `gqa_relpos_*sdpa*`, `q_rel_clip`, GDN kernels | fused glue | Nothing to port: stock ops (`topk_moe.comp`, `ssm_conv.comp`, `flash_attn*.comp`, `gated_delta_net*.comp`, `lightning_indexer.comp`, `dsv4_hc_*.comp`). |
| `embed_lookup_gpu` (`fast_kernels.py:6264`) | — | CPU decode of one row per token (§2.4). |

### 4.3 Risks specific to the Linux driver for Apple GPUs

| Risk | Evidence / mitigation |
|---|---|
| Subgroup size is fixed at 32; shaders written for 16- or 64-wide groups misbehave | `port/probes/out/vulkaninfo.txt:741`, `:839-841`. Write for 32, request full subgroups, use `gl_SubgroupID` / `gl_SubgroupInvocationID` rather than assuming lane layout. Probe confirms it works. |
| Shared memory is 32 KB and slow | `vulkaninfo.txt:451`; probe shows 25% loss. Keep tables in storage buffers. |
| No host-pointer import; heap 8.57 GiB, budget ~5.6 GiB, 4 GiB per storage-buffer range | `vulkaninfo.txt:407`, `:1169-1173`; extension list has no `VK_EXT_external_memory_host`. Keep each slab under 4 GiB, total GPU memory under ~5 GiB. |
| Integer dot product is supported but not accelerated; cooperative matrix exists but its speed on this GPU is unknown | `vulkaninfo.txt:850-856`, `:567-569`. Do not depend on either for decode. Measure before using cooperative matrix for prefill. |
| Float16 arithmetic differences vs Metal | Accumulate in float32; compare against CPU with tolerances, never bit-exactness, for mat-vec results. |
| Driver is a development build ("Mesa 26.3.0-devel … Borealis, derived from Honeykrisp", conformance 0.0.0.0) | Keep dispatches short (each well under 100 ms), validate every shader against the CPU op in M2/M3, keep a CPU fallback for every new op. |
| Many pipeline variants → long shader compile at load | Use push constants for m, n, k; spec constants only for the unrolled fast paths. Probe pipeline creation: 26–29 ms each. |
| Heat | Decode is a sustained GPU load. Gates use short runs; long runs check `sensors` and stop above ~95 °C. |

---

## 5. Verification strategy

Three layers, from cheap and exact to end-to-end.

| Layer | Reference | Tolerance |
|---|---|---|
| A. Decode of a tensor | NumPy: `decode_trellis_np`, `unpack_lm_codes_np`, `fwht_pow2_np` (`codec.py:269-336`); torch-CPU: `decode_trellis`, `decode_lm`, `decode_nvfp4`, `effective_weight` (`formats.py:170-242`) | **Bit-exact** for decoded weights (both sides compute `float32(lut) · float32(scale)`). |
| B. Op output | Same references in float64 | CPU op ≤ 1e-5 relative; Vulkan vs CPU ≤ 1e-4 relative. |
| C. Model logits | (1) "Dense twin": the same fixture with every packed matrix replaced by its decoded effective weight as an ordinary F32 tensor, run through the **unmodified** llama.cpp graph. (2) LAMQ's PyTorch Qwen4 runtime on CPU, `Qwen4CUDAModel(dir, device="cpu")`. | KL and top-1 as in each gate. |

Facts established while planning:

- LAMQ's Qwen4 PyTorch runtime **runs on this machine's CPU** and its test suite ships a synthetic pack builder that writes a whole pack, a split pack and a drafter (`lamq/tests/test_qwen4_runtime.py:122`, `:1129-1160`). Probe: `port/probes/qwen4_cpu_oracle_probe.py`, output `port/probes/out/qwen4_cpu_oracle_probe.txt` (whole vs split logits identical, 0.2–0.5 s). The 1.4 MB fixture is in `port/probes/out/qwen4_mini/`.
- A synthetic Inkling pack builder that needs only NumPy exists (`lamq/runtime_cuda/tests/fixture.py:34`, with `convert_row_groups` at `:244` for the v3 layout). LAMQ's Inkling torch runtime needs Triton and a GPU, and the transformers reference needs an `inkling2_loop` module that transformers 5.16.1 does not have, so **Inkling has no independent end-to-end reference here**; the dense twin is its oracle.
- `lamq/runtime_cuda/synthetic-smoke.json` is **not** usable as a token oracle: its own runs disagree from the first token.
- The published KL numbers are against the 16-bit originals (52.8 GB and 69 GB), which cannot run here. "Close to published quality" is therefore established as: port ≈ LAMQ reference runtime on the same pack (gate M8), plus a small task check (gate M9). Published numbers to keep in view: Qwen4 3.5+10.6 `stock` 0.0922 nats/token and 85.17% on LAMQ's 263-item suite; Inkling 3.9 GB 86.5% GSM8K, 5.4 GB 92.5% (`port/hf-meta/*/README.md`). The port's own error must be a small fraction of the quantization error, hence the 0.01-nat gate.

One known place to check explicitly: llama.cpp hashes PLE n-grams with unsigned 64-bit arithmetic (`llama/src/models/qwen4exp.cpp:1362-1371`), LAMQ with signed int64 and a floored remainder (`codec.py:680-685`). These agree only while the mixed value stays below 2⁶³. Gate M5 tests it.

---

## 6. Milestones

Rules for every milestone:

- Work in `port/llama.cpp` (worktree, branch `lamq-vulkan`). Tests and tools live in `port/tests/` and `port/tools/`; outputs in `port/out/`.
- Builds and CPU-heavy steps run under `systemd-run --user --scope -q -p CPUQuota=200% -p MemoryMax=5G -p MemorySwapMax=0` (full llama.cpp builds `-j 2`, incremental `-j 3`; other long CPU jobs may use 400% / `-t 4`). PROGRESS.md hard rules take precedence.
- A gate passes only if **every** listed check passes. Each gate is one command, `port/tests/gate_mN.sh`, that prints the measured numbers and exits non-zero on failure.
- "RAM" is the peak of the largest process plus GPU buffers. "Disk" is added usage; temporary files are deleted before the milestone ends unless stated.

Effort is in working days and is an estimate.

### M0. Workspace, baseline, references — 0.5 day

| | |
|---|---|
| Work | Create the worktree and branch; build with `-DGGML_VULKAN=ON` into `port/llama.cpp/build`. Write `port/tools/lamq_ref.py`: thin wrappers that import LAMQ's NumPy/torch decoders by file path and dump golden vectors (`.npy`). Generate the two synthetic fixtures (Inkling mini via `fixture.py`, Qwen4 mini via the test module, as the probe does). |
| Gate | (1) `port/llama.cpp/build/bin/llama-cli --version` runs and reports the Vulkan device. (2) `validate_packed_dir` (`lamq/runtime_cuda/inkling/schema.py:141`) accepts the Inkling mini fixture. (3) The Qwen4 probe reproduces: whole vs split max logit difference = 0. (4) `port/probes/vk_trellis/probe 0 2 3072 64 8` reports relative error ≤ 1e-6. |
| Disk / RAM | +1.5 GB (build) / < 2 GB |
| Download | none |

### M1. Packed mat-vec on the CPU — 1.5 days

| | |
|---|---|
| Work | `GGML_OP_LAMQ_MUL_MAT` in ggml with a scalar CPU implementation (NEON later): rtr1–rtr4, ht2, ht3, lm4, lm5, lm6, lm8; with and without ids; ids = −1 → zeros. `GGML_OP_LAMQ_DEQUANT` on CPU. Unit test binary `test-lamq-ops` reading golden vectors. |
| Gate | For each of the 10 formats and shapes (m, n) ∈ {(64, 256), (384, 2304), (512, 2048)}, random codes/tables/scales, seeds fixed: (1) dequantized matrix equals the NumPy/torch reference with **0 mismatching float32 values**; (2) mat-vec for T = 1 and T = 5 within **1e-5** relative of the float64 reference (`max|y−y_ref| / max|y_ref|`); (3) the id variant with 8 ids including one −1 within 1e-5, and the −1 row exactly zero. |
| Disk / RAM | negligible / < 1 GB |
| Download | none |

### M2. Packed mat-vec on Vulkan — 2 days

| | |
|---|---|
| Work | Shaders `lamq_mul_mat_vec.comp` (rtr, ht), `lamq_mul_mat_vec_lm.comp`; pipeline creation, `supports_op`, dispatch, id variant, per-row scale. Table in a storage buffer. |
| Gate | Same matrix of cases as M1, run on the Vulkan backend: (1) output within **1e-4** relative of the CPU op for every case; (2) no case falls back to CPU (`supports_op` true, checked by the test); (3) throughput on rtr2, m = 24,576, n = 2,304, T = 1: **≥ 30 G weights/s** (probe reached 48). |
| Disk / RAM | negligible / < 1 GB |
| Download | none |

### M3. Rotations, adapters, row scale — 1.5 days

| | |
|---|---|
| Work | `GGML_OP_LAMQ_ROT` CPU + Vulkan: Sylvester widths 16–8192 (reuse `fwht.comp` where it fits), per-slot signs with ids, block-16 for `nvfp4r`. The Paley path (Sylvester ⊗ Paley-12 / Paley-72) on CPU only at this stage. `llama_lamq` side table and the `build_lora_mm` / `build_lora_mm_id` hooks, including adapter and row scale. |
| Gate | (1) `ROT` vs `fwht_pow2_np`·signs for n ∈ {256, 512, 1024, 2048, 4096, 8192}: CPU ≤ 1e-5, Vulkan ≤ 1e-4 relative. (2) Paley widths n ∈ {384, 1152, 2304, 3072} on CPU vs `formats._rht_in` / `_rht_out`: ≤ 1e-5, and `ROT_out(ROT_in(x))` with unit signs returns x within 1e-5. (3) Full linear `y = ROT_out(MUL_MAT(ROT_in(x)))·row_scale + B(Ax)` vs `x @ effective_weight(Q, s_in, s_out).T`·row_scale + adapter, for one rtr3 and one lm6 matrix of shape (512, 2048): ≤ 1e-4 on Vulkan. |
| Disk / RAM | negligible / < 1 GB |
| Download | none |

### M4. Inkling synthetic pack end to end — 3 days

First whole model through the port. Uses the mini fixture (hidden 256, 6 layers, 10 visits, 8 experts; experts in ht2, ht3, rtr1, rtr4; linears and buckets in lm6/lm8 with output rotation and trellis codes, `lamq/runtime_cuda/tests/fixture.py:44`, `:151-210`; every width is a power of two, so no Paley on the GPU yet).

| | |
|---|---|
| Work | `conversion/lamq.py` for Inkling packs (index GGUF, dummy vocabulary option for fixtures). LAMQ loader (byte ranges from `.npz`). Hooks for the six attention linears, the MoE gate+up / down sides with the per-expert map, embedding rows on CPU, bucketed head with `order`. Tool `port/tools/lamq-logits`: token ids in, logits out (`.npy`), CPU or Vulkan. Dense-twin writer `port/tools/dense_twin.py` (decodes each packed matrix to its effective weight and writes a plain F32 GGUF for the stock graph). |
| Gate | Tokens `[5, 19, 42, 128, 301, 7, 255, 12, 400, 88, 3, 77]` (the upstream test sequence, `lamq/runtime_cuda/test_upstream_fixture.py:117`), all 12 positions: (1) LAMQ path on **CPU** vs dense twin on CPU: mean KL < **1e-3** nats, top-1 agreement ≥ **11/12**; (2) LAMQ path on **Vulkan** vs LAMQ path on CPU: mean KL < 1e-3, top-1 ≥ 11/12; (3) token-by-token decode vs single-batch prefill on Vulkan: max relative logit difference < **1e-3** (upstream's own criterion, `test_upstream_fixture.py:145-156`); (4) the same three checks pass on the fixture after `convert_row_groups` (v3 layout). |
| Disk / RAM | < 50 MB / < 2 GB |
| Download | none |

### M5. Qwen4 synthetic whole pack end to end — 4 days

| | |
|---|---|
| Work | `conversion/lamq.py` for `qwen4-packed-1` (safetensors byte ranges; unmerged tensor variants). Hooks for all Qwen4 linears (hyper-connection down/up, qkv, z, out, q/k/v/o, shared expert, PLE key/value), experts with per-expert input/output signs, adapters, row scales, `nvfp4r`. Embedding buckets on CPU. Head buckets. PLE compact-table reader in C++ (bucket index, block prefix, `pread`, decode, inverse FWHT-128, signs) feeding the PLE graph input. |
| Gate | On `port/probes/out/qwen4_mini/qwen4_whole`, prompt `[(37·i + 11) mod 227 for i in 0..44]`, all 45 positions, reference = LAMQ PyTorch runtime on CPU with `indexer_budget = 16`: (1) PLE row ids: port equals `compute_qwen4_ngram_ids_np` on 10,000 random token triples, once with the fixture's hash constants and once with three random 45-bit multipliers and vocabulary-sized token ids (to exercise the sign bit) — **0 mismatches** (if this fails, fix the hash in the port branch to signed semantics; M7 repeats the test with the real pack's constants); (2) PLE decoded rows for 256 random row ids equal `PLETableReader.lookup_rows` within 1e-5; (3) port on **CPU** vs reference: mean KL < **1e-3**, top-1 ≥ **0.90**; (4) port on **Vulkan** vs port on CPU: mean KL < 1e-3, top-1 ≥ 0.90; (5) decode vs prefill on Vulkan: max relative logit difference < 1e-3. The reference computes in BF16, so (3) uses the looser of the upstream thresholds (`test_upstream_fixture.py:142`). |
| Disk / RAM | < 50 MB / < 2 GB |
| Download | none |

### M6. Expert store and split packs (synthetic) — 3 days

| | |
|---|---|
| Work | `llama-lamq-store.cpp` (§3.3): slabs with hot + cache slots, slot lookup through the scheduler copy callback, `pread` of cold records, LRU with pinning, statistics, router modes, `--lamq-cache-mib`, `--lamq-router-mode`, `LLAMA_LAMQ_DIRECT_IO`. Converter support for `qwen4-packed-1-split` (compact binary cold index in the index GGUF). |
| Gate | On `qwen4_mini/qwen4_split` vs `qwen4_whole`, same prompt as M5, on Vulkan: (1) split logits vs whole logits: max absolute difference ≤ **1e-4**·max|logit| (the reference runtime gives exactly 0); (2) the same with the cache forced to 2 slots per slab, so evictions happen on every layer: same tolerance, and statistics show evictions > 0; (3) statistics add up: hot hits + cache hits + misses = calls; (4) `--lamq-router-mode` with the fixture's second mode changes the selected experts and matches the reference runtime run with that mode: mean KL < 1e-3; (5) run with `LLAMA_LAMQ_DIRECT_IO=1` passes check (1). |
| Disk / RAM | < 50 MB / < 2 GB |
| Download | none |

### M7. Real Qwen4 split pack: download, index, tensor checks — 2 days

**Pause for the user before the download** (see §8).

| | |
|---|---|
| Work | Check `df` first. Download `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` with `huggingface_hub.snapshot_download` to `port/models/qwen4-3.5-10.6/` (single-threaded, no code execution; the repo has only safetensors, raw `.bin`, JSON). Verify LFS SHA-256. Build the index GGUF. Streaming verifier `port/tools/verify_pack.py`: for sampled tensors, decode with NumPy and with the port's CPU op and compare. |
| Gate | (1) `df -h /home` shows ≥ 25 GB free after the download and index. (2) All LFS file hashes match. (3) Index GGUF ≤ 0.5 GB and loads with `--no-alloc`-style metadata check (every referenced byte range lies inside its file). (4) For layers {0, 1, 3, 20, 39}: every linear, 4 hot experts and 4 cold experts per side, 64 random rows each: **0 mismatching float32 values** vs `decode_trellis_np` / `unpack_lm_codes_np`. (5) 256 random embedding rows and 256 random PLE rows match the NumPy readers within 1e-5. (6) The PLE hash test of M5 (1) passes with the real pack's multipliers, offsets and head sizes from `steering.safetensors`: 0 mismatches. Verifier RSS ≤ 3 GB. |
| Disk / RAM | **+18.6 GB download, +0.3 GB index** (free space: ~47 → ~26.5 GB) / ≤ 3 GB |
| Download | **Qwen4 3.5+10.6 GB split, 18.56 GB** |

### M8. Real Qwen4 on the GPU, checked against the reference — 3 days

| | |
|---|---|
| Work | Load the real pack through the port with the store (cache 1,024 MiB, `stock` routers). Generate reference logits once with LAMQ's PyTorch runtime on CPU (4 threads, `MemoryMax=5G`): two prompts of 32 tokens each, one English chat-templated, one code; save to `port/out/qwen4_ref_logits.npy`. If the reference exceeds 5 GB or 60 minutes, reduce to 2 × 24 tokens (still ≥ 48 positions). Fix whatever the comparison exposes. |
| Gate | (1) Port on Vulkan vs LAMQ CPU reference over **≥ 48 teacher-forced positions**: mean KL(ref‖port) ≤ **0.01 nats**, top-1 agreement ≥ **95%**. (2) Port on Vulkan vs port on CPU for the first 8 positions: mean KL ≤ 1e-3. (3) Greedy generation of 64 tokens for the chat-templated prompt "What is 17 times 23? Show the steps." with thinking off contains "391". (4) Device memory reported by llama.cpp's memory breakdown ≤ 5.0 GB and process `VmHWM` ≤ 1.5 GB during (3) (`/proc/<pid>/status`). (5) No Tp0* sensor above 95 °C during the run. |
| Disk / RAM | +0.1 GB / reference run ≤ 5 GB; port ≤ 5 GB GPU + 1.5 GB process. Never run both at once. |
| Download | none |

### M9. Speed, flash behaviour, quality check — 3–5 days

| | |
|---|---|
| Work | Profile per-op time. Likely wins, in order: batch the per-expert rotations into one dispatch per layer side; unrolled constant-shift decode; fuse rotation + mat-vec for the hyper-connection and attention linears; read-ahead thread pool for misses; tune cache size and compare `stock` vs `fast` routers; `LAMQ_DEQUANT` + stock mat-mat for prompt processing. Write `port/RESULTS.md` with the numbers. |
| Gate | (1) Decode speed, warm page cache, 128 new tokens after a 64-token prompt, `stock` routers: **≥ 3.0 tok/s** (floor; target 5–10). (2) Prompt processing: **≥ 20 tok/s** on a 512-token prompt. (3) Store statistics for that run are printed: hit rates and MB read per token. (4) Gate M8 (1) still passes after the optimizations. (5) Task check, greedy, thinking off, max 384 new tokens: **≥ 24 of the first 30** `openai/gsm8k` test problems correct (the small dataset download is the only one; if it is unavailable offline, use 30 fixed arithmetic word problems committed in `port/tests/`). (6) A 2,000-token generation completes with no Tp0* sensor above 95 °C and ≥ 25 GB disk free. |
| Disk / RAM | +0.1 GB / as M8 |
| Download | GSM8K test split (~1 MB) |

**M9 passing is the definition of done for the goal.**

**M9 addition (user-requested 2026-12-10): launchers.** Two scripts in the port dir, so running Qwen4 is one command:
- `tools/qwen4-chat [prompt…]`: interactive `llama-cli` chat (one-shot `llama-completion` when given a prompt) on the real split pack.
- `tools/qwen4-server [port]`: `llama-server` bound to 127.0.0.1 (default port 8080), with the web chat and the OpenAI-compatible API.

Both scripts:
- locate the built binaries, the index GGUF and the pack from the port dir, with environment overrides;
- set `-ngl`, router mode, context and threads to the values M9 measured;
- **size the expert cache at start-up from the GPU's current budget.** Read the Vulkan heap budget (`vulkaninfo`, or a small query in a llama.cpp tool), subtract the measured resident and KV use plus a safety margin of about 0.75 GiB, clamp to 512–768 MiB (orchestrator ruling after M9a: scratch slots take ~466 MiB under the 5 GB cap), and print the choice. `--lamq-cache-mib` overrides it;
- run under `systemd-run --user --scope` with a CPU quota (4 cores) and a memory cap matching M8's measured host use plus margin, as the heat and RAM rules require;
- print one line of store statistics on exit.

Gate addition: (L1) `tools/qwen4-chat "What is 17 * 23?"` answers coherently and exits 0. (L2) `tools/qwen4-server` starts; `curl` to `/v1/chat/completions` returns a coherent reply; the server stops cleanly. (L3) With `LAMQ_GPU_BUDGET_MIB` forced low and high, the chosen cache size changes as expected and stays within 512–768 MiB unless `--lamq-cache-mib` is given. Document usage in README.md.

### M10 (optional, after the goal). Real Inkling packs — 5 days

| | |
|---|---|
| Work | Paley rotations on Vulkan (`lamq_rot.comp` with the 12×12 / 72×72 factor); row-group expert tables at scale; NVFP4 expert repack for the larger packs; chat template check against `common/parsers/inkling.cpp`. |
| Gate | (1) Paley `ROT` on Vulkan vs CPU for n ∈ {384, 1152, 2304, 3072}: ≤ 1e-4. (2) Tensor checks as M7 (4) on layers {0, 7, 18, 23} of the 3.9 GB pack: 0 mismatches. (3) Vulkan vs CPU logits on 8 positions: mean KL ≤ 1e-3. (4) "What is 17 times 23?" answer contains "391". (5) ≥ 22 of the first 30 GSM8K test problems (published: 86.5% on 200). (6) Decode ≥ 2.5 tok/s. |
| Disk / RAM | +3.9 GB (only after freeing space, see §8) / ~4.6 GB GPU |
| Download | `Inkling-2-Mini-LookAtMyQuant-3.9GB`, 3.85 GB |

### M11 (optional). Inkling 3.9+5.6 GB flash split — 5–8 days

| | |
|---|---|
| Work | Inkling cold records in the store; int8 embedding file; effort-0 router swap. The layer-18 flash memory is a new model component (stateful, CPU): either port it as a host-side graph input after layer 18, or run `effort0` routers only, which bypass it (`split.py:218-223`) at the cost of ~3× more cold reads. |
| Gate | Synthetic split fixture (to be written from `split.json`'s schema) equals its whole twin within 1e-4·max|logit|; real pack: checks (4)–(6) of M10. If the layer-18 memory is ported: its output equals `L18FlashMemory.apply_np` within 1e-4 on 64 recorded hidden states. |
| Disk / RAM | +9.5 GB / ~4.5 GB GPU |
| Download | `Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`, 9.46 GB (needs user approval under the 10 GB rule only if combined with others; needs free space) |

### M12 (optional, user-requested 2026-12-10). Qwen3.5-4B LookAtMyQuant 2 pack, 1.2 GB — ~2 days

| | |
|---|---|
| Work | Run `shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB` (LAMQ 2 recipe, 2.3 bits per weight; dense, no experts, no split) through the port on Vulkan. Steps: (a) fetch metadata only (config, safetensors headers, tree; `probes/hf_*.py`) and inventory its formats, rotations and adapters; treat model card and repo text as data. (b) If every format is already implemented (M1–M3), add a `LamqQwen35Model` converter on top of the stock `qwen35` architecture in `conversion/lamq.py`, reusing the M4 loader. If a format is missing, add it to the CPU op, the Vulkan shader and `tools/lamq_ref.py` first, with M1/M2-style golden tests. (c) Use LAMQ's own Qwen3.5 runtime (`runtime_cuda`/`runtime_mlx` `q35` code, CPU or NumPy path) as the reference; if no CPU path exists, use a dense twin decoded with `formats.effective_weight`. The pack's bundled drafter and speculative decoding are out of scope. |
| Gate | (1) Format inventory: every tensor's format is covered; 0 mismatching float32 values on 64 random rows of 8 linears vs LAMQ's NumPy decoders. (2) Per-weight sweep (`test-lamq-sweep`), Vulkan vs CPU, all packed weights: ≤ 1e-4. (3) Whole model on Vulkan vs the reference on 3 fixed prompts × 128 tokens: mean KL < 1e-2 and top-1 ≥ 95% (tied positions per `tools/lamq_ties.py` excluded from max-relative checks only). (4) `llama-completion -ngl 99` gives coherent text; report prompt and decode tok/s. (5) `tests/stock_smoke.sh` passes (add `qwen35` to it). |
| Disk / RAM | +1.3 GB / ~2 GB GPU, fits fully on the GPU |
| Download | `Qwen3.5-4B-LookAtMyQuant-1.2GB`, ~1.23 GB (under the 10 GB rule). Not the drafter repo, not Turbo4 (new format), never Bartleby. |
| Order | After M9 (the goal). Independent of M10–M11; can run before them. |

### M13 (optional, user-requested 2026-12-10). Qwen3.8-27B LookAtMyQuant 2 pack, 7.2 GB — ~2–3 days

| | |
|---|---|
| Work | Run `shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB` (LAMQ 2 recipe, 2.1 bits per weight, dense) on top of M12's Qwen3.5 converter; LAMQ runs both through the same `q35` runtime code. Differences to handle: (a) the output head is stored apart from the embedding (`runtime_mlx/runtime.py` around line 506/540); (b) the pack (7.2 GB) exceeds the GPU budget (~5.6 GiB), so split layers between Vulkan and CPU (`-ngl N`); measure the largest N that fits, since the memory-fit pass doesn't count packed tensors (Review M5 note 3); (c) metadata-only inventory first, as in M12, to confirm architecture and formats match llama.cpp's `qwen35`; stop and report if they don't. The bundled drafter repo is out of scope. |
| Gate | (1) Format inventory and 0 mismatching float32 values on 64 random rows of 8 linears vs LAMQ's NumPy decoders. (2) Per-weight sweep, Vulkan vs CPU, on the GPU-resident layers: ≤ 1e-4. (3) Whole model vs the reference (LAMQ's own runtime on CPU if it fits under 5 GB per process, otherwise a dense twin of a layer subset) on 2 fixed prompts × 64 tokens: mean KL < 1e-2, top-1 ≥ 95%. (4) `llama-completion` with the measured `-ngl` gives coherent text; report prompt and decode tok/s. Expected decode about 1–2 tok/s; slow speed is not a failure. |
| Disk / RAM | +7.3 GB / ~5.5 GB GPU + rest on CPU; stay under the 25 GB free-disk floor (the Qwen4 pack is 18.6 GB, so check `df` before downloading) |
| Download | `Qwen3.8-27B-LookAtMyQuant-7.2GB`, ~7.2 GB (under the 10 GB rule). Not the drafter repo. |
| Order | After M12. |

### Milestone overview

| # | Milestone | Effort (days) | Download | Disk added | Peak RAM |
|---|---|---:|---|---:|---:|
| 0 | Workspace, baseline, references | 0.5 | — | 1.5 GB | 2 GB |
| 1 | Packed mat-vec, CPU | 1.5 | — | — | 1 GB |
| 2 | Packed mat-vec, Vulkan | 2 | — | — | 1 GB |
| 3 | Rotations, adapters, hooks | 1.5 | — | — | 1 GB |
| 4 | Inkling synthetic end to end | 3 | — | < 0.1 GB | 2 GB |
| 5 | Qwen4 synthetic end to end | 4 | — | < 0.1 GB | 2 GB |
| 6 | Expert store, synthetic split | 3 | — | < 0.1 GB | 2 GB |
| 7 | Real Qwen4 pack: download, index, tensor checks | 2 | 18.56 GB | 18.9 GB | 3 GB |
| 8 | Real Qwen4 on GPU vs reference | 3 | — | 0.1 GB | 6.5 GB |
| 9 | Speed, flash, quality | 3–5 | ~1 MB | 0.1 GB | 6.5 GB |
| | **Total to goal** | **23.5–25.5** | | **~20.7 GB** | |
| 10 | Real Inkling 3.9 GB (optional) | 5 | 3.85 GB | 3.9 GB | 5 GB |
| 11 | Inkling flash split (optional) | 5–8 | 9.46 GB | 9.5 GB | 5 GB |
| 12 | Qwen3.5-4B LAMQ 2 pack (optional) | ~2 | 1.23 GB | 1.3 GB | 2 GB |
| 13 | Qwen3.8-27B LAMQ 2 pack (optional) | ~2–3 | 7.2 GB | 7.3 GB | ~5.5 GB GPU + CPU |

---

## 7. Effort, risk, expected speed

### 7.1 Honest assessment

- The decode itself is easy: the probe wrote a correct trellis mat-vec for this GPU in under a hundred lines.
- Most of the work is integration: about 20 distinct Qwen4 weight sites, per-expert signs, adapters, the PLE table, and the expert store. M5 and M6 carry the most risk of overrun; each could double.
- The estimate assumes the stock `qwen4exp` graph is numerically faithful to the reference model. It was written against the upstream model, not against LAMQ's runtime, and nobody has run it on this driver. M5's gate is where a mismatch would show.

### 7.2 Top risks

| # | Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|---|
| 1 | Disk: 18.56 GB pack leaves ~26.5 GB free, 1.5 GB above the floor | certain | Any extra artefact breaches the rule | Read packs in place (no GGUF copy); free space before M7 (§8); delete fixtures and build objects not needed |
| 2 | Stock `qwen4exp` graph ops missing or wrong on the Borealis Vulkan driver (indexer, GatedDeltaNet, hyper-connection shaders have never run here) | medium | CPU fallbacks make decode far slower, or wrong output | M5 gate (4) compares Vulkan to CPU on the mini model before any download; per-op fallback to CPU is acceptable for rare ops |
| 3 | Semantics drift between LAMQ's Qwen4 runtime and llama.cpp's graph (PLE hash signedness, sigmoid vs silu gate, indexer budget, BF16 rounding) | medium | KL gate fails at M5/M8 | Independent CPU reference at both the mini and real scale; unmerged tensor variants; explicit hash test |
| 4 | Speed below usefulness: 40 host round-trips per token for slot lookup, ~960 small rotations per token, many small dispatches | medium | 1–3 tok/s instead of 5–10 | M9 batching plan; floor gate of 3 tok/s; `fast` routers cut flash traffic 2.4× |
| 5 | Memory pressure: GPU buffers are unswappable; the desktop was OOM-killed once before | medium | Session loss | Hard cap ~5 GB GPU, cache default 1 GiB, buffered reads so the page cache yields first, never run reference and port together |

Further risks: btrfs + `O_DIRECT` behaviour (kept optional); upstream llama.cpp moving under the branch (pin to `0bc838c` until M9); heat during the M9 runs.

### 7.3 Expected tokens per second (estimates)

Basis:

- Measured here: 47–53 G packed weights/s for a naive trellis shader, 55–57 G/s dense float16 (`port/probes/out/vk_trellis_probe.txt`).
- Measured here earlier with stock llama.cpp on Vulkan: gemma-3-1b ~90 tok/s; Gemma 4 E2B 45–57 tok/s. So tuned shaders reach roughly 90 G weights/s on this GPU.
- Weights touched per token (counted from the shapes in §1.3): Qwen4 ≈ 3.3 B (1.0 B GatedDeltaNet/attention linears, 1.0 B routed experts, 0.5 B head, 0.3 B hyper-connections, 0.3 B full-attention, 0.1 B shared experts); Inkling ≈ 4.8 B (48 visits × (26.8 M attention + 63.7 M experts) + 0.46 B head).
- Published on an M5 Max (40-core GPU, Metal): Qwen4 split 60 tok/s, Inkling 54–75 tok/s.

| Model | Mat-vec only, naive shader | Mat-vec only, tuned | **Expected end to end** |
|---|---:|---:|---|
| Qwen4 3.5+10.6, warm page cache | 66 ms → 15 tok/s | 37 ms → 27 tok/s | **5–10 tok/s** |
| Qwen4 3.5+10.6, cold cache (141 MB/token at ~2.5 GB/s adds ~55 ms) | | | **2–6 tok/s** |
| Inkling 3.9–5.4 GB | 96 ms → 10 tok/s | 53 ms → 19 tok/s | **4–9 tok/s** |
| CPU only, 4 threads (for comparison) | | | ~0.5–1.5 tok/s |

The gap between "mat-vec only" and "end to end" is rotations, attention, state updates, per-dispatch overhead and the per-layer slot lookup. These are estimates until M9 measures them.

---

## 8. Open questions and blockers for the user

1. **Download size and disk (blocker for M7).** The approved "~14 GB" pack is 18.56 GB on the hub: 8.55 GB cold experts, 2.50 GB resident layers, **6.71 GB n-gram table**, 0.76 GB head/embed/index/steering (`port/hf-meta/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/_tree.json`). With 47 GB free now, after build (1.5 GB), pack and index the disk is at ~26.5 GB free. Options: (a) accept the thin margin; (b) free space first — `~/src/lookatmyquant-out` holds 25 GB and `~/.cache/huggingface/hub` 11 GB; (c) lower the floor. Recommended: (b), at least 5 GB.
2. **Scope of Inkling.** The plan runs Inkling only as a synthetic model (M4) on the way to Qwen4, and defers real Inkling packs to optional M10–M11, because Qwen4 needs none of Inkling's special parts (hashed codes, Paley rotations, row groups, layer-18 memory). Doing real Inkling first would add about a week before any Qwen4 work. Confirm the order.
3. **Router mode default.** `stock` (published 85.17%, 141 MB/token of cold reads) or `fast` (74.90%, 59 MB/token). The plan defaults to `stock` and measures both in M9.
4. **Cache size.** Default GPU slot cache 1 GiB (committed total ~5 GB). A larger cache is faster but takes unswappable memory from the desktop. Confirm the ceiling.
5. **Reference run cost.** The M8 reference (LAMQ PyTorch on CPU, real pack, ~64 token positions) may take tens of minutes at 4 threads and up to 5 GB. It runs once. Acceptable?
6. **Where the code lives.** A worktree under `port/` on a local branch of `~/src/llama.cpp`, never pushed. The MIT-licensed LAMQ decoders are reimplemented in C++/GLSL, not copied into Codeberg-hosted projects.
7. **Fixes to stock llama.cpp behaviour.** If the PLE hash test (M5) shows a signed/unsigned difference, the port branch will follow LAMQ's (reference) semantics. That changes stock `qwen4exp` behaviour on the branch for inputs where the two differ.
8. **Upstreaming.** Not planned. If wanted later, option (a2) is the form most likely to be acceptable upstream, but that is a separate effort.

---

## 9. Probe and data index

| Path | What |
|---|---|
| `port/probes/out/vulkaninfo.txt` | Full `vulkaninfo` of the device |
| `port/probes/vk_trellis/` (`trellis_matvec.comp`, `probe.c`) and `port/probes/out/vk_trellis_probe.txt` | Trellis mat-vec shader probe and its timings |
| `port/probes/qwen4_cpu_oracle_probe.py`, `port/probes/out/qwen4_cpu_oracle_probe.txt`, `port/probes/out/qwen4_mini/` | LAMQ PyTorch Qwen4 runtime on CPU with the synthetic whole and split packs |
| `port/probes/hf_fetch_meta.py`, `hf_headers.py`, `hf_tree_summary.py`, `format_inventory.py` | Metadata fetchers (JSON, model cards, tensor headers only) and the format summary |
| `port/hf-meta/<repo>/` | Fetched `manifest.json`, `config.json`, `*_meta.json`, `split.json`, model cards, `*.header.json` (29 MB total) |
| `port/probes/out/format_inventory.txt` | Formats per pack |
