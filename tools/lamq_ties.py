#!/usr/bin/env python3
"""Positions where the stock qwen4exp graph has to break a tie: the indexer's top-k (ggml_top_k over the pool
scores of a token) when the k-th and the (k+1)-th largest score are equal.

  lamq_ties.py <dump prefix>      a dump of llama-lamq-logits --dump, all tokens in one batch

The scores are sums of rectified values, so several pools of a token can score exactly 0; when fewer than k pools
score above 0, which of the zeros are picked is up to the backend (ggml_top_k is unordered and promises nothing
for ties), and the attention then reads other pools. Prints the positions, comma separated (nothing if none).
"""
import sys

import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    nodes = {}
    with open(sys.argv[1] + ".bin", "rb") as f:
        for line in open(sys.argv[1] + ".idx"):
            name, op, dtype, shape, size = line.rstrip("\n").split("\t")
            raw = f.read(int(size))
            if name.startswith(("indexer_score-", "indexer_top_k-")):
                ne = [int(v) for v in shape.split(",")]
                nodes[name] = np.frombuffer(raw, dtype=np.float32 if dtype == "f32" else np.int32).reshape(ne[1], ne[0])
    tied = set()
    n_top = 0
    for name, ids in nodes.items():
        if not name.startswith("indexer_top_k-"):
            continue
        n_top += 1
        score = nodes["indexer_score-" + name.split("-", 1)[1]]
        k = ids.shape[1]
        if score.shape[1] <= k:
            continue
        s = -np.sort(-score, axis=1)
        tied.update(np.nonzero(np.isfinite(s[:, k]) & (s[:, k - 1] == s[:, k]))[0].tolist())
    if n_top == 0:
        sys.exit("no indexer_top_k node in the dump")
    print(",".join(str(p) for p in sorted(tied)))


if __name__ == "__main__":
    main()
