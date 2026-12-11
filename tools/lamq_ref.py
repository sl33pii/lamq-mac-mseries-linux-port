#!/usr/bin/env python3
"""Reference side of the LAMQ port: wrappers around LookAtMyQuant's own decoders.

The LAMQ repo is imported read-only from its checkout (nothing is installed or written there).

Usage (with the LAMQ venv's python):
  lamq_ref.py inkling-fixture <out dir> [v1|rg|rg-mixed]
                                          build the synthetic Inkling pack and validate it; rg: in the v3 layout
                                          (expert rows in 128-row groups), rg-mixed: with mixed formats per expert
  lamq_ref.py golden <out dir>            golden vectors for test-lamq-ops (gate M1)
  lamq_ref.py golden-m3 <out dir>         golden vectors for test-lamq-rot (gate M3)
  lamq_ref.py qwen4-fixture <out dir> [rowscale|fewfmt]
                                          build LAMQ's synthetic Qwen4 packs (<out dir>/qwen4_whole, qwen4_split,
                                          qwen4_drafter) and the logits of LAMQ's PyTorch runtime on the CPU for the
                                          whole pack (<out dir>/whole_logits.npy; 45 tokens, indexer budget 16).
                                          rowscale: with a stage4 row scale on two linears, which the fixture lacks
                                          fewfmt: the experts in two formats (rtr2, rtr3) as in the released packs, so
                                          that several cold experts share a slab (the fixture has one format each).
                                          Also the logits of the split pack: split_logits.npy with the default
                                          routers and split_<mode>_logits.npy for the manifest's other router modes
  lamq_ref.py ple-golden <pack dir> <out dir>
                                          golden files for test-lamq-ple (gate M5): n-gram row ids and table rows
  lamq_ref.py qwen4-router-pack <fixture dir> <mode> <out dir>
                                          a copy of <fixture dir>/qwen4_whole whose routers (mlp.gate.weight) are
                                          those of the split pack's router mode <mode>: the whole pack that a split
                                          pack in that mode has to equal
  lamq_ref.py qwen4-perturb <pack dir> <out dir> <file>:<tensor>:<flat index>:<neg|bitK|mulF>
                                          a copy of the pack with one value changed in place (negated, bit K
                                          flipped, or multiplied by F); every file keeps its size

Golden layout: <out dir>/manifest.txt, one case per line:
  name kind k g log2K m n slots
and per case the files <name>.<what>.npy. Arrays are saved in C order, so a NumPy shape
[a, b, c] is the ggml shape [c, b, a].

M3 layout: manifest.txt has one case per line, the first word is its type (see cmd_golden_m3):
  rot <name> <n> <block> <paley>
  lin <name> <kind> <k> <g> <log2K> <m> <n>
  exp <name> <m> <n> <n_expert> then per slab: <kind> <k> <g> <log2K>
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


# rotation cases: (n, block, dtype of the signs). block == n is a whole-vector rotation, block 16 the
# nvfp4r one. The six power-of-two widths and the four Paley widths are the gate's.
ROT_POW2 = [(256, 256, np.float32), (512, 512, np.float16), (1024, 1024, np.int8), (2048, 2048, np.float32),
            (4096, 4096, np.float16), (8192, 8192, np.int8), (2048, 16, np.float32), (1024, 16, np.int8)]
# the last two are the widths of Qwen3.5-4B (Sylvester 128 x Paley 20, Sylvester 128 x Paley 72; M12)
ROT_PALEY = [(384, np.float32), (1152, np.float16), (2304, np.int8), (3072, np.float32), (2560, np.int8), (9216, np.int8)]
ROT_SLOTS = 5
ROT_IDS = [[3, 0, -1, 4, 1, 1], [2, 2, 4, -1, 0, 3]]  # [T = 2, 6 ids]


def random_signs(rng, shape, dtype):
    return (rng.integers(0, 2, size=shape) * 2 - 1).astype(dtype)


def cmd_golden_m3(out):
    """Golden vectors for gate M3: rotations, whole linears, a MoE side.

    rot:  x [3, n], signs [block], y_in, y_out [3, n]; with ids: ids [2, 6], id_signs [slots, block],
          id_x [2, 6, n], id_y_in, id_y_out [2, 6, n] (zeros where the id is -1)
    lin:  codes, scales, table, s_in [n], s_out [m], row_scale [m], lora_a [r, n], lora_b [m, r], x [3, n],
          y_q = x Q^T (no rotation), y_plain = x W_in^T with W_in = effective_weight(Q, s_in),
          y = (x W^T) * row_scale + (x A^T) B^T with W = effective_weight(Q, s_in, s_out)
    exp:  two slabs p0, p1 of three experts each: p<i>_codes [3, m, bytes], p<i>_scales [3, m], p<i>_table,
          p<i>_map [n_expert] (slot of each expert in the slab, -1 if it is in the other one),
          p<i>_s_in [3, n], p<i>_s_out [3, m]; s_in [n] shared; ids [2, 4]; x [2, 4, n];
          y_shared: shared input signs, output signs per expert (Qwen4 gate+up side)
          y_each:   input and output signs per expert (Qwen4 down side)
          xb [T, n], yb_shared, yb_each: the same for one activation per token
          x_swapped [T, n, ids], ids_swapped [ids, T]: x and ids with the first two ggml dimensions swapped
    """
    import torch
    torch.set_num_threads(2)
    from runtime_cuda.inkling import formats as F
    from runtime_cuda.qwen4 import codec as C
    from runtime_cuda.qwen4 import model as Q4

    out.mkdir(parents=True, exist_ok=True)
    save = lambda path, a: np.save(path, np.ascontiguousarray(a))
    f64 = lambda t: (t.numpy() if isinstance(t, torch.Tensor) else t).astype(np.float64)
    lines = []
    rng = np.random.default_rng(20261211)
    ids = np.array(ROT_IDS, dtype=np.int32)

    def save_rot(name, n, block, signs, id_signs, rot_in, rot_out):
        x = rng.standard_normal((3, n)).astype(np.float32)
        id_x = rng.standard_normal((*ids.shape, n)).astype(np.float32)
        id_y = [np.zeros(id_x.shape), np.zeros(id_x.shape)]
        for t, i in np.ndindex(*ids.shape):
            if ids[t, i] >= 0:
                id_y[0][t, i] = f64(rot_in(id_x[t, i][None], id_signs[ids[t, i]]))[0]
                id_y[1][t, i] = f64(rot_out(id_x[t, i][None], id_signs[ids[t, i]]))[0]
        for what, a in (("x", x), ("signs", signs), ("y_in", f64(rot_in(x, signs))), ("y_out", f64(rot_out(x, signs))),
                        ("ids", ids), ("id_signs", id_signs), ("id_x", id_x), ("id_y_in", id_y[0]), ("id_y_out", id_y[1])):
            save(out / f"{name}.{what}.npy", a)
        lines.append(f"rot {name} {n} {block} {F.hadamard_factors_np(block)[1].shape[0] if block & (block - 1) else 1}")

    # power-of-two blocks: fwht_pow2_np and the signs, checked against the Inkling and Qwen4 torch forms
    for n, block, dtype in ROT_POW2:
        signs = random_signs(rng, block, dtype)
        id_signs = random_signs(rng, (ROT_SLOTS, block), dtype)

        def rot_in(x, s, block=block):
            y = C.fwht_pow2_np((x.reshape(-1, block) * s.astype(np.float32))).reshape(x.shape)
            ts = torch.from_numpy(s.astype(np.float32))
            alt = Q4._block16_rht_in(torch.from_numpy(x), ts) if block == 16 and x.shape[-1] != 16 else \
                F.rht_in(torch.from_numpy(x), ts)
            assert np.allclose(y, alt.numpy(), atol=2e-5), "rotation references disagree"
            return y

        def rot_out(x, s, block=block):
            y = (C.fwht_pow2_np(x.reshape(-1, block)) * s.astype(np.float32)).reshape(x.shape)
            if block == x.shape[-1]:
                alt = F.rht_out(torch.from_numpy(x), torch.from_numpy(s.astype(np.float32)))
                assert np.allclose(y, alt.numpy(), atol=2e-5), "rotation references disagree"
            return y

        save_rot(f"rot_{n}_b{block}", n, block, signs, id_signs, rot_in, rot_out)

    # Paley widths: formats._rht_in / _rht_out with LAMQ's factors
    for n, dtype in ROT_PALEY:
        A, B = F._factors(n, torch.device("cpu"))
        assert B.shape[0] in (12, 20, 72) and A.shape[0] * B.shape[0] == n
        signs = random_signs(rng, n, dtype)
        id_signs = random_signs(rng, (ROT_SLOTS, n), dtype)
        rot_in = lambda x, s, A=A, B=B: F._rht_in(torch.from_numpy(x), torch.from_numpy(s.astype(np.float32)), A, B)
        rot_out = lambda x, s, A=A, B=B: F._rht_out(torch.from_numpy(x), torch.from_numpy(s.astype(np.float32)), A, B)
        save_rot(f"rot_{n}_paley", n, n, signs, id_signs, rot_in, rot_out)

    # whole linears
    m, n, r = 512, 2048, 16
    for fmt in ("rtr3", "lm6"):
        kind, k, g, log2K = FORMATS[fmt]
        name = f"lin_{fmt}_{m}x{n}"
        codes = random_codes(rng, fmt, (m,), n)
        scales = rng.uniform(0.5, 2.0, size=m).astype(np.float16)
        table = random_table(rng, fmt)
        Qm = torch.from_numpy(decode(fmt, codes, scales, table, n))
        s_in = random_signs(rng, n, np.int8)
        s_out = random_signs(rng, m, np.int8)
        row_scale = rng.uniform(0.8, 1.25, size=m).astype(np.float32)
        lora_a = (rng.standard_normal((r, n)) / np.sqrt(n)).astype(np.float16)
        lora_b = rng.standard_normal((m, r)).astype(np.float16)
        x = rng.standard_normal((3, n)).astype(np.float32)
        x64 = x.astype(np.float64)
        W_in = f64(F.effective_weight(Qm, torch.from_numpy(s_in)))
        W = f64(F.effective_weight(Qm, torch.from_numpy(s_in), torch.from_numpy(s_out)))
        y = (x64 @ W.T) * row_scale.astype(np.float64) + (x64 @ lora_a.astype(np.float64).T) @ lora_b.astype(np.float64).T
        # the same through LAMQ's Qwen4 linear, which is what the port has to reproduce
        lin = Q4.PackedQwen4Linear(fmt, (m, n), {"codes": torch.from_numpy(codes.view(np.int32) if codes.dtype == np.uint32 else codes),
                                                 "scales": torch.from_numpy(scales), "lut": torch.from_numpy(table.reshape(-1) if kind == 2 else table),
                                                 "s_in": torch.from_numpy(s_in), "s_out": torch.from_numpy(s_out)},
                                   {}, torch.device("cpu"), lora_A=torch.from_numpy(lora_a), lora_B=torch.from_numpy(lora_b),
                                   row_scale=torch.from_numpy(row_scale))
        y_rt = lin(torch.from_numpy(x)).numpy()
        err = np.abs(y_rt - y).max() / np.abs(y).max()
        assert err < 1e-5, f"{name}: effective weight and the Qwen4 linear disagree ({err:.2e})"
        for what, a in (("codes", codes), ("scales", scales), ("table", table), ("s_in", s_in), ("s_out", s_out),
                        ("row_scale", row_scale), ("lora_a", lora_a), ("lora_b", lora_b), ("x", x),
                        ("y_q", x64 @ f64(Qm).T), ("y_plain", x64 @ W_in.T), ("y", y)):
            save(out / f"{name}.{what}.npy", a)
        lines.append(f"lin {name} {kind} {k} {g} {log2K} {m} {n}")

    # a MoE side: 6 experts in two slabs of different formats
    m, n, n_expert = 256, 512, 6
    name = f"exp_{m}x{n}"
    slabs = ("ht2", "rtr3")
    where = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (1, 2)]  # expert -> (slab, slot)
    eids = np.array([[4, 1, 0, 5], [2, 3, 3, 0]], dtype=np.int32)  # [T = 2, 4 experts per token]
    x = rng.standard_normal((*eids.shape, n)).astype(np.float32)
    s_in = random_signs(rng, n, np.int8)
    Qs, s_in_e, s_out_e = [], [], []
    for i, fmt in enumerate(slabs):
        codes = random_codes(rng, fmt, (3, m), n)
        scales = rng.uniform(0.5, 2.0, size=(3, m)).astype(np.float16)
        table = random_table(rng, fmt)
        Qs.append(torch.from_numpy(decode(fmt, codes, scales, table, n)))
        s_in_e.append(random_signs(rng, (3, n), np.int8))
        s_out_e.append(random_signs(rng, (3, m), np.int8))
        slot_map = np.array([[s if p == i else -1 for p, s in where]], dtype=np.int32).reshape(n_expert)
        for what, a in (("codes", codes), ("scales", scales), ("table", table), ("map", slot_map),
                        ("s_in", s_in_e[i]), ("s_out", s_out_e[i])):
            save(out / f"{name}.p{i}_{what}.npy", a)
    y_shared = np.zeros((*eids.shape, m))
    y_each = np.zeros((*eids.shape, m))
    for t, i in np.ndindex(*eids.shape):
        p, s = where[eids[t, i]]
        xt = torch.from_numpy(x[t, i][None])
        so = torch.from_numpy(s_out_e[p][s])
        y_shared[t, i] = f64(F.rht_out(F.rht_in(xt, torch.from_numpy(s_in)) @ Qs[p][s].T, so))[0]
        y_each[t, i] = f64(F.rht_out(F.rht_in(xt, torch.from_numpy(s_in_e[p][s])) @ Qs[p][s].T, so))[0]
    # one activation per token that all its experts read, the gate and up side of llama.cpp's build_moe_ffn
    xb = rng.standard_normal((eids.shape[0], n)).astype(np.float32)
    yb_shared = np.zeros((*eids.shape, m))
    yb_each = np.zeros((*eids.shape, m))
    for t, i in np.ndindex(*eids.shape):
        p, s = where[eids[t, i]]
        xt = torch.from_numpy(xb[t][None])
        so = torch.from_numpy(s_out_e[p][s])
        yb_shared[t, i] = f64(F.rht_out(F.rht_in(xt, torch.from_numpy(s_in)) @ Qs[p][s].T, so))[0]
        yb_each[t, i] = f64(F.rht_out(F.rht_in(xt, torch.from_numpy(s_in_e[p][s])) @ Qs[p][s].T, so))[0]
    # x and ids with their first two ggml dimensions swapped: the test swaps them back, as views
    for what, a in (("s_in", s_in), ("ids", eids), ("x", x), ("y_shared", y_shared), ("y_each", y_each),
                    ("xb", xb), ("yb_shared", yb_shared), ("yb_each", yb_each),
                    ("x_swapped", x.transpose(0, 2, 1)), ("ids_swapped", eids.T)):
        save(out / f"{name}.{what}.npy", a)
    lines.append(f"exp {name} {m} {n} {n_expert} " + " ".join(" ".join(str(v) for v in FORMATS[f]) for f in slabs))

    (out / "manifest.txt").write_text("\n".join(lines) + "\n")
    print(f"golden-m3: {len(lines)} cases in {out}")


def cmd_inkling_fixture(out, layout="v1"):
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
    if layout != "v1":
        # the v3 layout: expert rows in groups of 128, each with its own (format, slab index). "rg-mixed" also
        # moves one row group of every expert to its neighbour's slab entry, so that the groups of an expert differ
        # in format, and replaces the +-1 input signs of the expert sides by float16 column scales
        from runtime_cuda.tests.fixture import convert_row_groups
        convert_row_groups(out, mixed=layout == "rg-mixed")
    summary = validate_packed_dir(out)
    print(f"inkling mini fixture: {out} ({sum(p.stat().st_size for p in out.iterdir()) / 1e6:.1f} MB)")
    print(f"validate_packed_dir: OK {summary}")


QWEN4_TOKENS = [(37 * i + 11) % 227 for i in range(45)]
QWEN4_ROW_SCALES = ("stage4_row_scale.1.mlp.shared_expert.down_proj", "stage4_row_scale.3.self_attn.q_proj")


def cmd_qwen4_fixture(out, variant=None):
    import importlib.util
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    sys.path.insert(0, str(LAMQ / "tests"))
    spec = importlib.util.spec_from_file_location("t_q4", LAMQ / "tests" / "test_qwen4_runtime.py")
    tq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tq)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    formats = ("rtr2", "rtr2", "rtr3", "rtr2") if variant == "fewfmt" else None
    whole, split, drafter = tq._make_mini_qwen4_fixture(out, expert_formats=formats)

    if variant == "rowscale":
        # the pack format has a per-row scale on a linear (stage 4 of LAMQ's pipeline); the fixture has none
        from safetensors import safe_open
        for d in (whole, split):
            path = d / "steering.safetensors"
            steering = load_file(str(path))
            rng = np.random.default_rng(54)
            for name in QWEN4_ROW_SCALES:
                layer, sub = name.split(".", 2)[1:]
                with safe_open(str(d / f"layer_{int(layer):02d}_packed.safetensors"), "np") as f:
                    rows = f.get_slice(f"lin.{sub}.scales").get_shape()[0]
                steering[name] = torch.from_numpy(rng.uniform(0.5, 1.5, rows).astype(np.float32))
            save_file(steering, str(path))

    from runtime_cuda.qwen4 import Qwen4CUDAModel
    m = Qwen4CUDAModel(whole, device="cpu", kv_mode="bf16")
    m.config.indexer_budget = 16
    logits = m.forward(torch.tensor([QWEN4_TOKENS])).detach().float().numpy()[0]
    m.close()
    np.save(out / "whole_logits.npy", logits)

    # the split pack, with each router mode
    manifest = json.loads((split / "manifest.json").read_text())
    for mode in manifest.get("router_modes", []):
        m = Qwen4CUDAModel(split, device="cpu", kv_mode="bf16", router_mode=mode)
        m.config.indexer_budget = 16
        split_logits = m.forward(torch.tensor([QWEN4_TOKENS])).detach().float().numpy()[0]
        stats = (m.cold_store.hits, m.cold_store.misses)
        m.close()
        default = mode == manifest.get("default_router_mode")
        np.save(out / ("split_logits.npy" if default else f"split_{mode}_logits.npy"), split_logits)
        print(f"split pack, router mode {mode}: max |difference| to the whole pack {np.abs(split_logits - logits).max():.3e}, "
              f"cold store hits {stats[0]}, misses {stats[1]}")
    print(f"qwen4 mini fixture{' (' + variant + ')' if variant else ''}: {whole} ({sum(p.stat().st_size for p in whole.iterdir()) / 1e6:.1f} MB), "
          f"reference logits {logits.shape}")


def cmd_ple_golden(pack, out):
    import torch
    from safetensors.torch import load_file
    from runtime_cuda.qwen4.codec import PLETableReader, compute_qwen4_ngram_ids_np

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(55)
    n = 10000
    config = json.loads((pack / "config.json").read_text())
    tc = config.get("text_config", config)
    steering = load_file(str(pack / "steering.safetensors"))
    pref = [k for k in steering if k.endswith(".ple.ple_embedding.layer_multipliers")][0].rsplit(".", 1)[0]
    mult = steering[pref + ".layer_multipliers"].numpy().astype(np.int64)
    sizes = steering[pref + ".ngram_heads_vocab_sizes"].numpy().astype(np.int64)
    offsets = steering[pref + ".ngram_heads_offsets"].numpy().astype(np.int64)
    n_gram = len(mult)
    per_gram = len(sizes) // (n_gram - 1)

    # the released model's shape: 3 tokens, 8 heads per n-gram, a vocabulary of 248,320; random 45-bit multipliers
    wide_mult = rng.integers(1 << 44, 1 << 45, 3, dtype=np.int64) | 1
    wide_sizes = rng.integers(100_000, 4_000_000, 16, dtype=np.int64) | 1
    wide_offsets = np.concatenate([[0], np.cumsum(wide_sizes)[:-1]]).astype(np.int64)
    # 45 + 18 bits stay below the sign bit, so a third set has 62-bit multipliers: its products wrap
    wrap_mult = rng.integers(1 << 61, 1 << 62, 3, dtype=np.int64) | 1
    sets = [("fixture", mult, sizes, offsets, n_gram, per_gram, int(tc.get("vocab_size", 256))),
            ("wide", wide_mult, wide_sizes, wide_offsets, 3, 8, 248_320),
            ("wrap", wrap_mult, wide_sizes, wide_offsets, 3, 8, 248_320)]
    lines = []
    for name, mu, vs, of, ng, pg, vocab in sets:
        # ctx[:, 0] is the token, ctx[:, s] the token s places before it; -1 as the EOS id, so that nothing is cut
        ctx = rng.integers(0, vocab, (n, ng), dtype=np.int64)
        rows, _ = compute_qwen4_ngram_ids_np(ctx[:, :1], ctx[:, :0:-1], mu, vs, of, eos_token_id=-1, ngram_size=ng, heads_per_ngram=pg)
        rows = rows[:, 0, :].astype(np.int64)
        assert rows.shape == (n, (ng - 1) * pg) and rows.min() >= 0 and rows.max() < 2 ** 31
        ctx.tofile(out / f"{name}.ctx.i64")
        rows.tofile(out / f"{name}.rows.i64")
        lines += [f"{name} {ng} {pg} {n}", " ".join(map(str, mu)), " ".join(map(str, vs)), " ".join(map(str, of))]
        print(f"ple-golden: hash set {name}: {n} n-grams, multipliers {mu.tolist()}")
    (out / "hash.txt").write_text("\n".join(lines) + "\n")

    luts = {k: v.numpy() for k, v in load_file(str(pack / "luts.safetensors")).items()}
    reader = PLETableReader(pack, luts, 0.0)
    ids = rng.integers(0, reader.num_rows, 256, dtype=np.int64)
    ref = reader.lookup_rows(ids).astype(np.float32).reshape(256, reader.dim)
    bucket_ids = np.fromfile(pack / "ple_ngram_index.bin", dtype=np.uint8, count=reader.num_rows)
    reader.close()
    ids.astype(np.int32).tofile(out / "rows.ids.i32")
    ref.tofile(out / "rows.ref.f32")
    (out / "rows.txt").write_text(f"256 {reader.dim}\n")
    print(f"ple-golden: 256 of {reader.num_rows} rows, rows per bucket {np.bincount(bucket_ids[ids]).tolist()}")


def cmd_qwen4_router_pack(fixture, mode, out):
    import shutil
    from safetensors.torch import load_file, save_file

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(fixture / "qwen4_whole", out)
    split = load_file(str(fixture / "qwen4_split" / "steering.safetensors"))
    steering = load_file(str(out / "steering.safetensors"))
    n = 0
    for name in list(steering):
        if name.endswith(".mlp.gate.weight"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            router = split[f"split.routers.{mode}.layer_{layer:02d}"]
            assert router.shape == steering[name].shape and router.dtype == steering[name].dtype
            steering[name] = router.clone()
            n += 1
    assert n > 0
    save_file(steering, str(out / "steering.safetensors"))
    print(f"qwen4-router-pack: {out} with the {n} routers of mode {mode}")


def cmd_qwen4_perturb(pack, out, spec):
    import shutil
    import struct

    file, tensor, index, op = spec.split(":")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(pack, out)
    path = out / file
    if tensor == "@":
        # a file without a header (a cold expert file): the byte at <index>
        with open(path, "r+b") as f:
            f.seek(int(index))
            old = f.read(1)[0]
            assert op.startswith("bit")
            f.seek(int(index))
            f.write(bytes([old ^ (1 << int(op[3:]))]))
        print(f"qwen4-perturb: {file} byte {index} {old} -> {old ^ (1 << int(op[3:]))}")
        return
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(n))[tensor]
        bf16 = info["dtype"] == "BF16"
        dtype = {"I8": np.int8, "U8": np.uint8, "I32": np.int32, "F16": np.float16, "F32": np.float32, "BF16": np.uint16}[info["dtype"]]
        pos = 8 + n + info["data_offsets"][0] + int(index) * np.dtype(dtype).itemsize
        assert pos < 8 + n + info["data_offsets"][1]
        f.seek(pos)
        old = np.frombuffer(f.read(np.dtype(dtype).itemsize), dtype=dtype)[0]
        if op == "neg":
            new = dtype(-old)
        elif op.startswith("bit"):
            new = (np.array([old]).view(f"u{np.dtype(dtype).itemsize}") ^ (1 << int(op[3:]))).view(dtype)[0]
        elif op.startswith("mul"):
            if bf16:  # the upper half of a float32
                value = (np.array([old], dtype=np.uint32) << 16).view(np.float32)[0] * np.float32(op[3:])
                new = np.uint16(np.array([value], dtype=np.float32).view(np.uint32)[0] >> 16)
            else:
                new = dtype(old * float(op[3:]))
        else:
            sys.exit(f"unknown change {op}")
        assert new.tobytes() != old.tobytes(), "the change changes nothing"
        f.seek(pos)
        f.write(new.tobytes())
    print(f"qwen4-perturb: {file} {tensor}[{index}] {old} -> {new}")


if __name__ == "__main__":
    cmds = {"golden": cmd_golden, "golden-m3": cmd_golden_m3, "inkling-fixture": cmd_inkling_fixture}
    if len(sys.argv) in (3, 4) and sys.argv[1] == "qwen4-fixture" and sys.argv[3:] in ([], ["rowscale"], ["fewfmt"]):
        cmd_qwen4_fixture(Path(sys.argv[2]), *sys.argv[3:])
    elif len(sys.argv) == 4 and sys.argv[1] == "ple-golden":
        cmd_ple_golden(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 5 and sys.argv[1] == "qwen4-router-pack":
        cmd_qwen4_router_pack(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif len(sys.argv) == 5 and sys.argv[1] == "qwen4-perturb":
        cmd_qwen4_perturb(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 4 and sys.argv[1] == "inkling-fixture" and sys.argv[3] in ("v1", "rg", "rg-mixed"):
        cmd_inkling_fixture(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) != 3 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    else:
        cmds[sys.argv[1]](Path(sys.argv[2]))
