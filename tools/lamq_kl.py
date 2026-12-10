#!/usr/bin/env python3
"""Compare two logit files [positions, vocabulary] (float32 .npy): KL, top-1 agreement, largest difference.

  lamq_kl.py <reference.npy> <test.npy>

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
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref, test = np.load(sys.argv[1]), np.load(sys.argv[2])
    if ref.shape != test.shape or ref.ndim != 2:
        sys.exit(f"shapes differ: {ref.shape} and {test.shape}")
    finite = bool(np.isfinite(ref).all() and np.isfinite(test).all())
    lr, lt = log_softmax(ref), log_softmax(test)
    kl = (np.exp(lr) * (lr - lt)).sum(-1)
    top1 = int((ref.argmax(-1) == test.argmax(-1)).sum())
    max_rel = np.abs(test.astype(np.float64) - ref).max() / np.abs(ref).max()
    print(f"kl_mean {kl.mean():.3e} kl_max {kl.max():.3e} top1 {top1}/{ref.shape[0]} max_rel {max_rel:.3e} finite {int(finite)}")


if __name__ == "__main__":
    main()
