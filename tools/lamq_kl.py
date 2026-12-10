#!/usr/bin/env python3
"""Compare two logit files [positions, vocabulary] (float32 .npy): KL, top-1 agreement, largest difference.

  lamq_kl.py <reference.npy> <test.npy> [--skip 3,44 | --only 3,44]

--skip leaves the listed positions out, --only keeps nothing else. max_rel stays relative to the largest
reference logit of all positions.

Prints one line:
  kl_mean <mean over positions of KL(reference || test), nats> kl_max <..> top1 <agreeing>/<positions>
  max_rel <max |test - reference| / max |reference|> finite <0|1>
"""
import sys

import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    if len(sys.argv) not in (3, 5) or (len(sys.argv) == 5 and sys.argv[3] not in ("--skip", "--only")):
        sys.exit(__doc__)
    ref, test = np.load(sys.argv[1]), np.load(sys.argv[2])
    if ref.shape != test.shape or ref.ndim != 2:
        sys.exit(f"shapes differ: {ref.shape} and {test.shape}")
    scale = np.abs(ref).max()
    if len(sys.argv) == 5:
        listed = [int(p) for p in sys.argv[4].split(",") if p != ""]
        keep = np.zeros(ref.shape[0], dtype=bool)
        keep[listed] = True
        if sys.argv[3] == "--skip":
            keep = ~keep
        if not keep.any():
            sys.exit("no position left")
        ref, test = ref[keep], test[keep]
    finite = bool(np.isfinite(ref).all() and np.isfinite(test).all())
    lr, lt = log_softmax(ref), log_softmax(test)
    kl = (np.exp(lr) * (lr - lt)).sum(-1)
    top1 = int((ref.argmax(-1) == test.argmax(-1)).sum())
    max_rel = np.abs(test.astype(np.float64) - ref).max() / scale
    print(f"kl_mean {kl.mean():.3e} kl_max {kl.max():.3e} top1 {top1}/{ref.shape[0]} max_rel {max_rel:.3e} finite {int(finite)}")


if __name__ == "__main__":
    main()
