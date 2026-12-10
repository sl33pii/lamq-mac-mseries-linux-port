#!/usr/bin/env python3
"""Dense twin of a LAMQ Inkling pack: an ordinary F32 GGUF for the stock llama.cpp graph.

Every packed matrix is decoded to its effective weight (rotations folded in) by LookAtMyQuant's own reference
code (runtime_cuda/inkling/reference.py and formats.py), not by the port. The steering tensors, the hparams and
the placeholder vocabulary go through the same converter class as the index GGUF, so the two files differ only
in how the packed matrices are stored.

Usage (with the LAMQ venv's python):
  dense_twin.py <pack dir> <out.gguf>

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


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pack, outfile = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(4)

    import logging
    logging.basicConfig(level=logging.WARNING)
    import gguf
    from conversion.lamq import LamqInkling2LoopModel

    with torch.inference_mode():
        dense = dense_tensors(pack)
        model = LamqInkling2LoopModel(pack, gguf.LlamaFileType.ALL_F32, outfile, dense=dense)
        model.write()
    print(f"dense twin: {model.fname_out} ({model.fname_out.stat().st_size / 1e6:.1f} MB, {len(dense)} decoded tensors)")


if __name__ == "__main__":
    main()
