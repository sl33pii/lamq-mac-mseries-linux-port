#!/usr/bin/env python3
"""Dense twin of a LAMQ Inkling or Qwen4 pack: an ordinary F32 GGUF for the stock llama.cpp graph.

Every packed matrix is decoded to its effective weight (rotations folded in) by LookAtMyQuant's own reference
code, not by the port: runtime_cuda/inkling/reference.py and formats.py for Inkling; for Qwen4 the runtime's own
linear, head and expert code (runtime_cuda/qwen4/model.py) applied to an identity matrix in float32, so adapters
and row scales are folded in as that runtime applies them. The steering tensors, the hparams and
the placeholder vocabulary go through the same converter class as the index GGUF, so the two files differ only
in how the packed matrices are stored.

Usage (with the LAMQ venv's python):
  dense_twin.py <pack dir> <out.gguf> [--indexer-top-k N]

The LAMQ repo is imported read-only from its checkout (LAMQ_REPO, default ~/src/lookatmyquant).
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep the LAMQ checkout untouched
PORT = Path(__file__).resolve().parents[1]
LAMQ = Path(os.environ.get("LAMQ_REPO", Path.home() / "src" / "lookatmyquant"))
sys.path.insert(0, str(LAMQ))
sys.path.insert(0, str(PORT / "llama.cpp"))
sys.path.insert(0, str(PORT / "llama.cpp" / "gguf-py"))

import numpy as np
import torch


def dense_tensors(pack: Path) -> dict:
    """The packed matrices of a pack as dense float32 tensors under the names of the original checkpoint."""
    from runtime_cuda.inkling import formats as F
    from runtime_cuda.inkling.reference import LINEAR_NAMES, PackedExperts, PackedLinear, _Buckets
    from runtime_cuda.inkling.schema import validate_packed_dir

    validate_packed_dir(pack)
    cfg = json.loads((pack / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    hidden, inter, n_expert = tc["hidden_size"], tc["intermediate_size"], tc["n_routed_experts"]
    luts = dict(np.load(pack / "luts.npz"))
    # the names the llama.cpp converter maps (the pack calls the relative-position projection
    # relative_position_bias.linear)
    names = {
        "self_attn.q_proj.linear": "self_attn.q_proj.linear.weight",
        "self_attn.k_proj.linear": "self_attn.k_proj.linear.weight",
        "self_attn.v_proj.linear": "self_attn.v_proj.linear.weight",
        "self_attn.o_proj.linear": "self_attn.o_proj.linear.weight",
        "self_attn.o_proj.gate_proj": "self_attn.o_proj.gate_proj.weight",
        "self_attn.relative_position_bias.linear": "self_attn.r_proj.weight",
    }
    assert set(names) == set(LINEAR_NAMES)

    out = {}
    for i in range(tc["num_hidden_layers"]):
        meta = json.loads((pack / f"layer_{i:02d}_meta.json").read_text())
        with np.load(pack / f"layer_{i:02d}_packed.npz") as z:
            arrays = {k: z[k] for k in z.files}
        p = f"model.layers.{i}."
        for name in LINEAR_NAMES:
            lin = PackedLinear(meta["linears"][name], arrays, luts, "cpu")
            out[p + names[name]] = F.effective_weight(lin.Q, lin.signs_in, lin.signs_out)

        experts = PackedExperts(arrays, luts, None, hidden, inter, "cpu")
        assert experts.num_experts == n_expert
        gate_up, down = [], []
        for e in range(n_expert):
            W, rotated = experts.decode("gu", e)
            assert rotated, "NVFP4 experts are not handled here"
            W = F.effective_weight(W, experts.gu_signs)  # [2 * inter, hidden], gate rows first
            # the checkpoint's w13_weight interleaves them: gate 0, up 0, gate 1, up 1, ...
            gate_up.append(W.reshape(2, inter, hidden).transpose(0, 1).reshape(2 * inter, hidden))
            W, rotated = experts.decode("dn", e)
            assert rotated
            down.append(F.effective_weight(W, experts.dn_signs))
        out[p + "mlp.experts.w13_weight"] = torch.stack(gate_up)
        out[p + "mlp.experts.w2_weight"] = torch.stack(down)

    # embedding: decoded rows rotated back, in token order
    b = _Buckets(pack, "embed", luts, "cpu")
    out["model.embed_tokens.weight"] = torch.cat([F.rht_out(Q.float(), s) for Q, s in zip(b.Qs, b.signs)])[b.inv_order]

    # head: one effective weight per bucket, in token order, padded with zero rows to the embedding's vocabulary
    b = _Buckets(pack, "head", luts, "cpu")
    head = torch.cat([F.effective_weight(Q, s) for Q, s in zip(b.Qs, b.signs)])[b.inv_order]
    assert head.shape[0] == tc["unpadded_vocab_size"]
    out["model.unembed.weight"] = torch.cat([head, torch.zeros(tc["vocab_size"] - head.shape[0], hidden)])

    return {k: v.float().contiguous() for k, v in out.items()}


def qwen4_dense_tensors(pack: Path) -> dict:
    """The packed matrices of a Qwen4 pack as dense float32 tensors under the names of the original checkpoint,
    and the whole PLE table as "ple_table"."""
    from runtime_cuda.qwen4 import model as Q4
    from runtime_cuda.qwen4.codec import ID_TO_FMT

    m = Q4.Qwen4CUDAModel(pack, device="cpu", kv_mode="bf16")
    cfg = m.config
    H, I, E = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
    eye = lambda n: torch.eye(n, dtype=torch.float32)
    weight = lambda lin: lin(eye(lin.n)).T  # PackedQwen4Linear: rotations, row scale and adapter included

    out = {}
    for i, L in enumerate(m.layers):
        p = f"model.language_model.layers.{i}."
        for hc, name in ((L.attn_hc, "attn_hyper_connection"), (L.mlp_hc, "mlp_hyper_connection")):
            out[p + name + ".input_mix_weight_down.weight"] = weight(hc.down)
            out[p + name + ".input_mix_weight_up.weight"] = weight(hc.up)
        if L.layer_type == "linear_attention":
            out[p + "linear_attn.in_proj_qkv.weight"] = weight(L.in_proj_qkv)
            out[p + "linear_attn.in_proj_z.weight"] = weight(L.in_proj_z)
            out[p + "linear_attn.out_proj.weight"] = weight(L.out_proj)
        else:
            for w in "qkvo":
                out[p + f"self_attn.{w}_proj.weight"] = weight(getattr(L, f"{w}_proj"))
        if L.has_ple:
            out[p + "ple.key_proj.weight"] = weight(L.ple_key_proj)
            out[p + "ple.value_proj.weight"] = weight(L.ple_value_proj)
        mlp = L.mlp
        for w in ("gate", "up", "down"):
            out[p + f"mlp.shared_expert.{w}_proj.weight"] = weight(getattr(mlp, f"shared_{w}"))

        # the experts, as PackedQwen4MoE._run_one_expert runs each side
        def side(e, slabs, fmt_ids, slot_ids, luts, rows, n, s_in_shared):
            fmt, sl = ID_TO_FMT[int(fmt_ids[e])], int(slot_ids[e])
            assert sl >= 0, "cold experts are not handled here"
            s = slabs[fmt]
            if fmt == "nvfp4r":
                y = Q4._packed_matvec_or_matmul(eye(n), "nvfp4r", s["codes"][sl], None, None, rows, n,
                                                block_scales=s["block_scales"][sl], outer=s["outer"][sl:sl + 1], s_blk=s["s_blk"][sl])
            elif s_in_shared is not None:
                y = Q4._packed_matvec_or_matmul(Q4._fast_rht_in(eye(n), s_in_shared), fmt, s["codes"][sl], s["scales"][sl], luts[fmt], rows, n,
                                                s_out=s["s_out"][sl] if "s_out" in s else None, pre_rotated=True)
            else:
                y = Q4._packed_matvec_or_matmul(eye(n), fmt, s["codes"][sl], s["scales"][sl], luts[fmt], rows, n,
                                                s_in=s["s_in"][sl], s_out=s["s_out"][sl] if "s_out" in s else None)
            return y.float().T

        out[p + "mlp.experts.gate_up_proj"] = torch.stack([side(e, mlp.gu_slabs, mlp.gu_fmt, mlp.gu_slot, mlp.gu_luts, 2 * I, H, mlp.gu_s_in) for e in range(E)])
        out[p + "mlp.experts.down_proj"] = torch.stack([side(e, mlp.dn_slabs, mlp.dn_fmt, mlp.dn_slot, mlp.dn_luts, H, I, None) for e in range(E)])

    # embedding: PackedQwen4Embed.lookup without its rounding to bfloat16
    emb = m.embed
    assert emb._stream is None, "a single dense embedding bucket is not handled here"
    W = torch.empty((emb.V, emb.D), dtype=torch.float32)
    for kb, bk in enumerate(emb.buckets):
        pos = np.flatnonzero(emb.row_to_bucket == kb)
        loc = torch.from_numpy(emb.row_to_local[pos].astype(np.int64))
        if bk["fmt"] == "fp16":
            W[pos] = bk["dense"][loc].float()
        else:
            c, sc = bk["codes"][loc], bk["scales"][loc]
            if Q4.is_rtr_fmt(bk["fmt"]):
                Q = Q4.decode_trellis(c, sc, bk["lut"], emb.D, bk["fmt"])
            else:
                Q = Q4.decode_lm(c, sc, bk["lut"], len(pos), emb.D, int(bk["fmt"][2:]))
            W[pos] = Q4._ref_rht_out(Q, bk["s_in"]).float()
    out["model.language_model.embed_tokens.weight"] = W
    out["lm_head.weight"] = m.lm_head(eye(H)).T

    if m.ple_reader is not None:
        out["ple_table"] = torch.from_numpy(m.ple_reader.lookup_rows(np.arange(m.ple_reader.num_rows)))
    m.close()
    return {k: v.float().contiguous() for k, v in out.items()}


def main():
    args = sys.argv[1:]
    top_k = None
    if "--indexer-top-k" in args:
        i = args.index("--indexer-top-k")
        top_k = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    pack, outfile = Path(args[0]), Path(args[1])
    torch.set_num_threads(4)

    import logging
    logging.basicConfig(level=logging.WARNING)
    import gguf
    from conversion.lamq import LamqInkling2LoopModel, LamqQwen4Model

    arch = json.loads((pack / "config.json").read_text()).get("architectures", [""])[0]
    with torch.inference_mode():
        if arch.startswith("Qwen4"):
            dense = qwen4_dense_tensors(pack)
            model = LamqQwen4Model(pack, gguf.LlamaFileType.ALL_F32, outfile, dense=dense, indexer_top_k=top_k)
        else:
            dense = dense_tensors(pack)
            model = LamqInkling2LoopModel(pack, gguf.LlamaFileType.ALL_F32, outfile, dense=dense)
        model.write()
    print(f"dense twin: {model.fname_out} ({model.fname_out.stat().st_size / 1e6:.1f} MB, {len(dense)} decoded tensors)")


if __name__ == "__main__":
    main()
