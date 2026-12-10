#!/usr/bin/env python3
"""Reference side of the LAMQ port: wrappers around LookAtMyQuant's own decoders.

The LAMQ repo is imported read-only from its checkout (nothing is installed or written there).

Usage (with the LAMQ venv's python):
  lamq_ref.py inkling-fixture <out dir>   build the synthetic Inkling pack and validate it
  lamq_ref.py golden <out dir>            golden vectors for test-lamq-ops (gate M1)

Golden layout: <out dir>/manifest.txt, one case per line:
  name kind k g log2K m n slots
and per case the files <name>.<what>.npy. Arrays are saved in C order, so a NumPy shape
[a, b, c] is the ggml shape [c, b, a].
"""
import ast
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep the LAMQ checkout untouched
LAMQ = Path(os.environ.get("LAMQ_REPO", Path.home() / "src" / "lookatmyquant"))
sys.path.insert(0, str(LAMQ))

import numpy as np

# name -> (kind, bits per weight, weights per state, log2 of table rows)
# kind: 0 = rtr (scalar trellis), 1 = ht (hashed vector trellis), 2 = lm (Lloyd-Max)
FORMATS = {
    "rtr1": (0, 1, 1, 12), "rtr2": (0, 2, 1, 12), "rtr3": (0, 3, 1, 12), "rtr4": (0, 4, 1, 12),
    "ht2": (1, 2, 4, 9), "ht3": (1, 3, 2, 10),
    "lm4": (2, 4, 1, 4), "lm5": (2, 5, 1, 5), "lm6": (2, 6, 1, 6), "lm8": (2, 8, 1, 8),
}
SHAPES = [(64, 256), (384, 2304), (512, 2048)]
SLOTS = 6
IDS = [3, 0, -1, 5, 1, 1, 2, 4]  # 8 ids, one of them -1
# the same for 3 tokens: with one x per token, each row of ids reads another x
IDS3 = [[3, 0, -1, 5, 1, 1, 2, 4], [5, 5, 2, -1, 0, 3, -1, 1], [0, 4, 4, 2, 1, 5, 3, 0]]
# beside the gate matrix: lm5 rows that do not fill their last 32-bit word, in a matrix whose row count
# is not a multiple of 4 (the Vulkan shader takes 4 rows at a time)
EXTRA_SHAPES = {"lm5": [(50, 272)]}


def random_codes(rng, fmt, lead, n):
    """Random packed rows in the pack's own dtype: uint32 words (trellis, lm5) or bytes."""
    kind, k, _, _ = FORMATS[fmt]
    if kind != 2 or k == 5:
        words = (n * k + 31) // 32
        return rng.integers(0, 2**32, size=(*lead, words), dtype=np.uint32)
    return rng.integers(0, 256, size=(*lead, n * k // 8), dtype=np.uint8)


def random_table(rng, fmt):
    kind, _, g, log2K = FORMATS[fmt]
    t = rng.standard_normal((1 << log2K, g)).astype(np.float32)
    return t if kind == 2 else t.astype(np.float16)  # lm levels are float32 in the packs, trellis tables float16


def decode(fmt, codes, scales, table, n):
    """Dense float32 [..., m, n] (rotated basis) from LAMQ's decoders. Where both a NumPy and a
    torch decoder exist, they must agree exactly."""
    import torch
    torch.set_num_threads(2)
    from runtime_cuda.inkling import formats as F
    from runtime_cuda.qwen4 import codec as C

    kind, k, g, log2K = FORMATS[fmt]
    lead = codes.shape[:-1]
    if kind == 2:
        idx = C.unpack_lm_codes_np(codes, n, k)
        W = table.reshape(-1).astype(np.float32)[idx] * scales.astype(np.float32)[..., None]
        m = lead[-1]
        for s in np.ndindex(*lead[:-1]):
            Wt = F.decode_lm(torch.from_numpy(codes[s].view(np.int32) if k == 5 else codes[s]),
                             torch.from_numpy(scales[s]), torch.from_numpy(table.reshape(-1)), m, n, k).numpy()
            assert np.array_equal(Wt, W[s]), f"{fmt}: torch and NumPy lm decoders disagree"
        return W
    assert F.FMT_PARAMS[fmt][:3] == (k, g, 1 << log2K), fmt
    W = F.decode_trellis(torch.from_numpy(codes.view(np.int32)), torch.from_numpy(scales),
                         torch.from_numpy(table), n, fmt).numpy()
    if kind == 0:
        Wn = C.decode_trellis_np(codes.view(np.int32), scales, table.astype(np.float32), n, k)
        assert np.array_equal(Wn, W), f"{fmt}: torch and NumPy trellis decoders disagree"
    return W


def cmd_golden(out):
    out.mkdir(parents=True, exist_ok=True)
    save = lambda path, a: np.save(path, np.ascontiguousarray(a))  # C order, whatever the decoder returned
    lines = []
    seed = 20261210
    for fmt, (kind, k, g, log2K) in FORMATS.items():
        for m, n in SHAPES + EXTRA_SHAPES.get(fmt, []):
            seed += 1
            rng = np.random.default_rng(seed)
            name = f"{fmt}_{m}x{n}"
            # plain matrix: dequant, mat-vec with T = 1 and T = 5
            codes = random_codes(rng, fmt, (m,), n)
            scales = rng.uniform(0.5, 2.0, size=m).astype(np.float16)
            table = random_table(rng, fmt)
            W = decode(fmt, codes, scales, table, n)
            assert W.dtype == np.float32 and W.shape == (m, n)
            save(out / f"{name}.codes.npy", codes)
            save(out / f"{name}.scales.npy", scales)
            save(out / f"{name}.table.npy", table)
            save(out / f"{name}.w.npy", W)
            for T in (1, 5):
                x = rng.standard_normal((T, n)).astype(np.float32)
                save(out / f"{name}.x{T}.npy", x)
                save(out / f"{name}.y{T}.npy", x.astype(np.float64) @ W.astype(np.float64).T)  # [T, m]
            # id variant: SLOTS matrices, 8 ids (one -1), T = 1; x shared by all ids, and one x per id
            ids = np.array([IDS], dtype=np.int32)  # [T = 1, 8]
            codes = random_codes(rng, fmt, (SLOTS, m), n)
            scales = rng.uniform(0.5, 2.0, size=(SLOTS, m)).astype(np.float16)
            W = decode(fmt, codes, scales, table, n).astype(np.float64)  # [SLOTS, m, n]
            x = rng.standard_normal((1, n)).astype(np.float32)
            xk = rng.standard_normal((1, len(IDS), n)).astype(np.float32)
            y = np.zeros((1, len(IDS), m))
            yk = np.zeros((1, len(IDS), m))
            for i, e in enumerate(IDS):
                if e >= 0:
                    y[0, i] = W[e] @ x[0].astype(np.float64)
                    yk[0, i] = W[e] @ xk[0, i].astype(np.float64)
            for what, a in (("id_codes", codes), ("id_scales", scales), ("ids", ids), ("id_x", x), ("id_y", y),
                            ("id_xk", xk), ("id_yk", yk)):
                save(out / f"{name}.{what}.npy", a)
            # the same slots with T = 3
            ids3 = np.array(IDS3, dtype=np.int32)  # [T = 3, 8]
            x = rng.standard_normal((3, n)).astype(np.float32)
            xk = rng.standard_normal((3, len(IDS), n)).astype(np.float32)
            y = np.zeros((3, len(IDS), m))
            yk = np.zeros((3, len(IDS), m))
            for t in range(3):
                for i, e in enumerate(IDS3[t]):
                    if e >= 0:
                        y[t, i] = W[e] @ x[t].astype(np.float64)
                        yk[t, i] = W[e] @ xk[t, i].astype(np.float64)
            for what, a in (("ids3", ids3), ("id3_x", x), ("id3_y", y), ("id3_xk", xk), ("id3_yk", yk)):
                save(out / f"{name}.{what}.npy", a)
            lines.append(f"{name} {kind} {k} {g} {log2K} {m} {n} {SLOTS}")
    (out / "manifest.txt").write_text("\n".join(lines) + "\n")
    print(f"golden: {len(lines)} cases in {out}")


def cmd_inkling_fixture(out):
    import shutil
    from runtime_cuda.tests.fixture import build_mini_packed_dir
    from runtime_cuda.inkling.schema import validate_packed_dir

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    build_mini_packed_dir(out)
    # The raw fixture leaves out config fields the schema requires (layer_types, rel_extent ==
    # sliding_window_size). LAMQ's own test fills them in with _add_model_type before validating
    # (runtime_cuda/test_upstream_fixture.py); that module needs pytest, so lift the one function.
    src = LAMQ / "runtime_cuda" / "test_upstream_fixture.py"
    fn = [n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_add_model_type"]
    ns = {"np": np, "json": json, "Path": Path}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(src), "exec"), ns)
    ns["_add_model_type"](out)
    summary = validate_packed_dir(out)
    print(f"inkling mini fixture: {out} ({sum(p.stat().st_size for p in out.iterdir()) / 1e6:.1f} MB)")
    print(f"validate_packed_dir: OK {summary}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("golden", "inkling-fixture"):
        sys.exit(__doc__)
    {"golden": cmd_golden, "inkling-fixture": cmd_inkling_fixture}[sys.argv[1]](Path(sys.argv[2]))
