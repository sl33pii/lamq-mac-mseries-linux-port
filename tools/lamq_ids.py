#!/usr/bin/env python3
"""Expert routing out of a llama-lamq-logits node dump, and the routing flips between two runs.

  lamq_ids.py extract <dump prefix> <out prefix> [--router]
      reads <dump prefix>.idx/.bin (made with --dump-filter ffn_moe_topk,ffn_moe_probs-) and writes
      <out prefix>_ids.npy   int32   [positions, layers, experts per token]  (ffn_moe_topk-N; with --router ffn_moe_topk_router-N)
      <out prefix>_probs.npy float32 [positions, layers, experts]            (ffn_moe_probs-N, when dumped)
  lamq_ids.py flips <a_ids.npy> <b_ids.npy> [<a_probs.npy>]
      counts the (position, layer) pairs whose expert sets differ. With the probabilities of run a it also gives the
      margin of each flip: a's probability of its weakest chosen expert that b dropped, minus that of the strongest
      expert b took in its place, relative to the first.

Prints one line: flips <pairs> of <pairs> experts <differing experts> first_pos <position or -1> positions <with a flip>
  [margin_max <..> margin_median <..>]
"""
import sys

import numpy as np


def extract(dump, out, router):
    want = "ffn_moe_topk_router-" if router else "ffn_moe_topk-"
    ids, probs = {}, {}
    off = 0
    with open(dump + ".bin", "rb") as fb:
        for line in open(dump + ".idx"):
            name, _op, typ, ne, nbytes = line.rstrip("\n").split("\t")
            nbytes = int(nbytes)
            ne = [int(v) for v in ne.split(",")]
            if (name.startswith(want) or name.startswith("ffn_moe_probs-")) and " " not in name:
                fb.seek(off)
                raw = fb.read(nbytes)
                layer = int(name.rsplit("-", 1)[1])
                if name.startswith(want):
                    assert typ == "i32", line
                    ids.setdefault(layer, []).append(np.frombuffer(raw, dtype="<i4").reshape(ne[1], ne[0]))
                else:
                    assert typ == "f32", line
                    probs.setdefault(layer, []).append(np.frombuffer(raw, dtype="<f4").reshape(ne[1], ne[0]))
            off += nbytes
    if not ids:
        sys.exit(f"no {want}N node in {dump}.idx")
    layers = sorted(ids)
    assert layers == list(range(len(layers))), layers
    a = np.stack([np.concatenate(ids[i]) for i in layers], axis=1)
    np.save(out + "_ids.npy", a.astype(np.int32))
    msg = f"{out}_ids.npy {a.shape}"
    if probs:
        p = np.stack([np.concatenate(probs[i]) for i in layers], axis=1)
        np.save(out + "_probs.npy", p.astype(np.float32))
        msg += f", {out}_probs.npy {p.shape}"
    print(msg)


def flips(pa, pb, pp):
    a, b = np.load(pa), np.load(pb)
    if a.shape != b.shape:
        sys.exit(f"shapes differ: {a.shape} and {b.shape}")
    probs = np.load(pp) if pp else None
    n_flip = n_exp = 0
    first = -1
    pos_with = set()
    margins = []
    for p in range(a.shape[0]):
        for l in range(a.shape[1]):
            sa, sb = set(a[p, l].tolist()), set(b[p, l].tolist())
            if sa != sb:
                n_flip += 1
                n_exp += len(sa - sb)
                pos_with.add(p)
                if first < 0:
                    first = p
                if probs is not None:
                    pr = probs[p, l]
                    lo = min(pr[e] for e in sa - sb)
                    hi = max(pr[e] for e in sb - sa)
                    margins.append((lo - hi) / lo)
    line = f"flips {n_flip} of {a.shape[0] * a.shape[1]} experts {n_exp} first_pos {first} positions {len(pos_with)}"
    if margins:
        line += f" margin_max {max(margins):.3e} margin_median {float(np.median(margins)):.3e}"
    print(line)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3], "--router" in sys.argv[4:])
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "flips":
        flips(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) == 5 else None)
    else:
        sys.exit(__doc__)
