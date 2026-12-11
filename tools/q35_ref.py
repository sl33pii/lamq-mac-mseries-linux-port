#!/usr/bin/env python3
"""Checks of a LAMQ "opgraph-packed-1" pack (Qwen3.5, LookAtMyQuant 2 layout: artifact.json and weights.bin)
against LAMQ's own decoders and against transformers (PLAN.md, M12).

  q35_ref.py rows PACK INDEX.gguf --tool test-lamq-rows --work DIR [--rows 64] [--negative]
      sampled rows of ten linears (every kind) and of every embedding bucket: LAMQ's compiler_artifact.decode_rotated
      on the pack's own tensors, found by name, against the port's CPU dequant op on the bytes the index points at
      (test-lamq-rows). Passes with 0 differing float32 values.
  q35_ref.py effective PACK INDEX.gguf SWEEP
      every packed weight as a whole: the results of `test-lamq-sweep -o SWEEP --no-gpu` (the weight on three
      random columns, through the port's rotation, row groups and row orders) against W x in float64, where W is
      the matrix the pack stands for: decode_rotated, then the rotation of runtime_mlx/pack_dense.py (forward).
  q35_ref.py prompts PACK DIR
      the three fixed prompts through the pack's chat template (thinking off): DIR/prompt<i>.txt
  q35_ref.py tokens PACK DIR [--new 128]
      DIR/prompt<i>.txt + DIR/gen<i>.txt (what the port generated) as token ids, cut to the prompt plus --new
      tokens: DIR/ids<i>.txt (comma separated) and DIR/n_prompt<i>.txt
  q35_ref.py reference PACK DIR
      logits of the dense model on DIR/ids<i>.txt: DIR/ref<i>.npy [positions, vocabulary]. The model is
      transformers' Qwen3_5TextModel in float32 with the matrices the pack stands for, as LAMQ's own reference
      (pack_dense.write_reference) runs it; the weights of one layer are in memory at a time.

The pack is data: JSON and raw arrays only. The LAMQ repo is imported read-only from its checkout.
"""
import argparse
import importlib.util
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
LAMQ = Path(os.environ.get("LAMQ_REPO", Path.home() / "src/lookatmyquant"))
sys.path.insert(0, str(LAMQ))

NP_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "U32": "<u4", "I32": "<i4", "I8": "i1", "U8": "u1"}
PROMPTS = [
    "A train leaves at 9:40 and arrives at 13:05. It stops for 12 minutes at each of 4 stations. How long is it moving?",
    "Explain why the sky is blue, in three short paragraphs.",
    "Write a Python function that returns the n-th Fibonacci number, with a docstring and a loop.",
]
ROW_LINEARS = [
    "model.layers.0.linear_attn.in_proj_qkv.weight", "model.layers.0.linear_attn.in_proj_z.weight",
    "model.layers.1.linear_attn.out_proj.weight", "model.layers.3.self_attn.q_proj.weight",
    "model.layers.7.self_attn.k_proj.weight", "model.layers.11.self_attn.v_proj.weight",
    "model.layers.15.self_attn.o_proj.weight", "model.layers.16.mlp.gate_proj.weight",
    "model.layers.30.mlp.up_proj.weight", "model.layers.31.mlp.down_proj.weight",
]


def lamq_modules():
    """LAMQ's artifact reader and the rotation of its packer. runtime_mlx/__init__ needs MLX, so pack_dense is
    loaded from its file."""
    import ast
    import types
    import compiler_artifact as CA
    if "opgraph.codes" not in sys.modules:
        # opgraph/codes.py cannot be imported here: opgraph/model.py reads a SmolLM2 checkpoint from the Hub cache
        # at import. The Hadamard factors are four plain functions, taken from the file's source as they stand.
        import torch
        path = LAMQ / "opgraph" / "codes.py"
        tree = ast.parse(path.read_text())
        want = {"_is_prime", "_paley", "_sylvester", "hadamard_factors"}
        defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in want]
        assert {d.name for d in defs} == want
        codes = types.ModuleType("opgraph.codes")
        codes.__dict__.update(math=math, torch=torch)
        exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), codes.__dict__)
        pkg = types.ModuleType("opgraph")
        pkg.__path__ = []
        pkg.codes = codes
        sys.modules["opgraph"], sys.modules["opgraph.codes"] = pkg, codes
    spec = importlib.util.spec_from_file_location("lamq_pack_dense", LAMQ / "runtime_mlx" / "pack_dense.py")
    PD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PD)
    return CA, PD


class Pack:
    """artifact.json and the blob as a memory map"""

    def __init__(self, path):
        self.dir = Path(path)
        self.art = json.loads((self.dir / "artifact.json").read_text())
        assert self.art["format"] == "opgraph-packed-1", self.art["format"]
        self.blob = np.memmap(self.dir / self.art["blob"], dtype=np.uint8, mode="r")
        assert self.blob.size == self.art["blob_bytes"]

    def get(self, name):
        t = self.art["tensors"][name]
        raw = self.blob[t["offset"]:t["offset"] + t["nbytes"]]
        return raw.view(NP_DTYPES[t["dtype"]]).reshape(t["shape"])

    def floats(self, name):
        import torch
        t = self.art["tensors"][name]
        a = np.array(self.get(name))
        if t["dtype"] == "BF16":
            return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).float()
        return torch.from_numpy(a).float()

    def matrix_meta(self, name):
        """(meta of a grouped matrix, the token of each row or None)"""
        return self.art["matrices"][name]

    def decode(self, CA, meta, gi, local):
        """rows `local` of group gi as LAMQ decodes them: float32, in the rotated basis"""
        g = meta["groups"][gi]
        key = g["key"]
        sub = {key + ".codes": np.ascontiguousarray(self.get(key + ".codes")[local]),
               key + ".rows": np.arange(len(local)),
               key + ".scales": np.ascontiguousarray(self.get(key + ".scales")[local]),
               key + ".table": np.array(self.get(key + ".table"))}
        q = CA.decode_rotated(sub, {"shape": [len(local), g["columns"]], "groups": [g]})
        assert q.dtype == np.float32
        return q


def read_index(path):
    try:
        import gguf
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py"))
        import gguf
    r = gguf.GGUFReader(str(path))
    idx = {k: r.get_field("lamq." + k).contents() for k in ("format", "tensor.names", "weight.names", "weight.kind", "weight.part_count", "part.codes")}
    # the weights that have a part with these codes
    owner, at = {}, 0
    for w, pc in zip(idx["weight.names"], idx["weight.part_count"]):
        for ip in range(at, at + pc):
            owner.setdefault(idx["tensor.names"][idx["part.codes"][ip]], []).append(w)
        at += pc
    idx["owner"] = owner
    return idx


def gguf_name(idx, pack, meta, dense=True):
    """the weight of the index that holds a grouped matrix (for the embedding's buckets: the head)"""
    key = meta["groups"][0]["key"] + ".codes"
    stem = pack.art["blob"].rsplit(".", 1)[0]
    names = idx["owner"].get(f"{stem}.{key}") or idx["owner"].get(f"{stem}.{key}#bytes")
    assert names, key
    names = [n for n in names if n != "token_embd.weight"] if dense else names
    assert len(names) == 1, (key, names)
    return names[0]


def finish(ok, what, limit_mib=3072):
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_ok = max(own, kids) <= limit_mib * 1024
    print(f"peak RSS: {own / 1024:.0f} MiB, largest child {kids / 1024:.0f} MiB (limit {limit_mib} MiB): {'ok' if rss_ok else 'TOO LARGE'}")
    print(f"q35_ref {what}: {'PASS' if ok and rss_ok else 'FAIL'}")
    sys.exit(0 if ok and rss_ok else 1)


# ------------------------------------------------------------------------------------------------- rows

def cmd_rows(args):
    CA, _ = lamq_modules()
    pack = Pack(args.pack)
    idx = read_index(args.index)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    samples = []  # (what, weight of the index, meta, first row of the matrix among the weight's rows)
    for name in ROW_LINEARS:
        meta = pack.art["matrices"][name]
        samples.append((name.replace("model.layers.", "layer ").replace(".weight", ""), gguf_name(idx, pack, meta), meta, 0))
    emb = pack.art["matrices"]["model.embed_tokens.weight"]
    start = 0
    for kb, b in enumerate(emb["buckets"]):
        meta = b["matrix"]
        samples.append((f"embedding bucket {kb}", gguf_name(idx, pack, meta), meta, start))
        start += meta["shape"][0]

    spec, refs, what = [], [], []
    for label, wname, meta, first in samples:
        m, n = meta["shape"]
        rows = np.sort(rng.choice(m, size=min(args.rows, m), replace=False))
        ref, g0 = [], 0
        kinds = []
        for gi, g in enumerate(meta["groups"]):
            local = rows[(rows >= g0) & (rows < g0 + g["rows"])] - g0
            if len(local):
                ref.append(pack.decode(CA, meta, gi, local))
                kinds.append(f"{g['kind']} {g['bits']}")
            g0 += g["rows"]
        refs.append(np.concatenate(ref))
        spec.append(f"{wname} -1 " + " ".join(str(first + r) for r in rows))
        what.append(f"{label} ({wname}; {len(meta['groups'])} groups; sampled: {', '.join(sorted(set(kinds)))})")

    if args.negative:
        for k in (0, len(ROW_LINEARS) + 5):
            f = spec[k].split()
            f[2] = str(int(f[2]) + 1)
            spec[k] = " ".join(f)
            print(f"  negative control: {what[k]}: first row moved by one")
    (work / "rows.txt").write_text("\n".join(spec) + "\n")
    out = work / "rows.f32"
    if out.exists():
        out.unlink()
    res = subprocess.run([args.tool, "-m", str(args.index), "--check-ranges", "--spec", str(work / "rows.txt"), "-o", str(out)],
                         capture_output=True, text=True)
    for line in (res.stdout + res.stderr).strip().splitlines()[-4:]:
        print("  tool: " + line)
    if res.returncode != 0:
        finish(False, "rows")
    got = np.memmap(out, dtype=np.float32, mode="r")
    total = sum(r.size for r in refs)
    if got.size != total:
        print(f"the tool wrote {got.size} values, expected {total}")
        finish(False, "rows")
    at = n_diff = n_bits = n_rows = n_zero = 0
    for r, w in zip(refs, what):
        g = np.asarray(got[at:at + r.size]).reshape(r.shape)
        at += r.size
        d = int((g != r).sum()) + int((~np.isfinite(g)).sum())
        n_diff += d
        n_bits += int((g.view(np.uint32) != r.view(np.uint32)).sum())
        n_rows += r.shape[0]
        n_zero += int((np.abs(r).max(axis=1) == 0).sum())
        print(f"  {'DIFF' if d else 'ok  '} {w}: {r.shape[0]} rows of {r.shape[1]}, {d} values differ, max |ref| {np.abs(r).max():.4g}")
    out.unlink()
    print(f"rows: {len(refs)} samples ({len(ROW_LINEARS)} linears, {len(emb['buckets'])} embedding buckets), {n_rows} rows, {total} float32 values: "
          f"{n_diff} differ ({n_bits} differ in their bits), {n_zero} all-zero reference rows")
    finish(n_diff == 0 and n_rows > 0 and n_zero == 0, "rows")


# ------------------------------------------------------------------------------------------------- effective

def sweep_input(name, count):
    """the activation test-lamq-sweep makes for a weight (its xorshift generator, seeded by the name)"""
    mask = (1 << 64) - 1
    s = 0x9E3779B97F4A7C15
    for c in name.encode():
        s = ((s ^ c) * 0x100000001B3) & mask
    s |= 1
    out = np.empty(count, dtype=np.float32)
    for i in range(count):
        s ^= (s << 13) & mask
        s ^= s >> 7
        s ^= (s << 17) & mask
        out[i] = np.float32((s >> 40) / float(1 << 23) - 1.0)
    return out


class Rotation:
    """R x for the rotation R of pack_dense.forward: forward(Q) = Q R, with R = (A (x) B)^T-applied rows, the signs
    and 1 / sqrt(n). For a row q and V = (signs * x) as [len A, len B]:  forward(q) . x = q . vec(A V B^T) / sqrt(n)."""

    def __init__(self, PD):
        self.PD = PD
        self.factors = {}

    def get(self, n):
        if n not in self.factors:
            self.factors[n] = self.PD.factors(n)
        return self.factors[n]

    def apply(self, x, signs):
        """x [n, columns] float64 -> R x"""
        import torch
        n = x.shape[0]
        A, B = self.get(n)
        v = (torch.from_numpy(x).double() * torch.from_numpy(signs.astype(np.float64))[:, None]).T.reshape(-1, len(A), len(B))
        return ((A @ v @ B.T).reshape(-1, n) / math.sqrt(n)).T.numpy()

    def forward(self, q, signs):
        """pack_dense.forward itself, with the pack's stored signs in place of the seed's"""
        import torch
        PD = self.PD
        keep = PD.signs
        PD.signs = lambda n, seed: torch.from_numpy(signs.astype(np.float64))
        try:
            return PD.forward(torch.from_numpy(q), 0).numpy()
        finally:
            PD.signs = keep


def v_perm(text, head_dim):
    nk, nv = text["linear_num_key_heads"], text["linear_num_value_heads"]
    return np.arange(nv * head_dim).reshape(nk, nv // nk, head_dim).transpose(1, 0, 2).reshape(-1)


def cmd_effective(args):
    CA, PD = lamq_modules()
    pack = Pack(args.pack)
    idx = read_index(args.index)
    text = json.loads((pack.dir / "config.json").read_text())["text_config"]
    nk, hk, hv = text["linear_num_key_heads"], text["linear_key_head_dim"], text["linear_value_head_dim"]
    rot = Rotation(PD)
    rng = np.random.default_rng(3)

    cases, at = {}, 0
    for line in open(args.sweep + ".idx"):
        name, what, size = line.split()
        cases[name] = (what, at, int(size))
        at += int(size) * 4
    got_all = np.memmap(args.sweep + ".bin", dtype=np.float32, mode="r")
    assert got_all.size * 4 == at, "the sweep's files do not fit together"

    def matrix_times(meta, signs, x):
        """W x in the row order of the pack's matrix, float64, and the largest error of the check with forward()"""
        m, n = meta["shape"]
        xr = rot.apply(x, signs)
        y = np.empty((m, x.shape[1]))
        worst = 0.0
        for gi, g in enumerate(meta["groups"]):
            rows = np.asarray(pack.get(g["key"] + ".rows")).astype(np.int64)
            for a in range(0, g["rows"], 16384):
                local = np.arange(a, min(a + 16384, g["rows"]))
                q = pack.decode(CA, meta, gi, local)
                y[rows[local]] = q.astype(np.float64) @ xr
                if a == 0:
                    # a few rows through LAMQ's forward() itself
                    pick = rng.choice(len(local), size=min(4, len(local)), replace=False)
                    w = rot.forward(q[pick], signs)
                    worst = max(worst, float(np.abs(w @ x - y[rows[local[pick]]]).max()))
        return y, worst

    n_ok = n_bad = 0
    worst = worst_fwd = 0.0
    worst_name = ""
    seen = set()
    t0 = time.time()
    names = {gguf_name(idx, pack, m if m["kind"] == "grouped" else m["buckets"][0]["matrix"]): n for n, m in pack.art["matrices"].items()}
    for wname, mname in sorted(names.items()):
        if wname not in cases:
            print(f"  FAIL {wname}: not in the sweep")
            n_bad += 1
            continue
        what, at, size = cases[wname]
        seen.add(wname)
        meta = pack.art["matrices"][mname]
        m, n = meta["shape"]
        got = np.asarray(got_all[at // 4:at // 4 + size]).reshape(3, -1).T.astype(np.float64)  # [rows, 3]
        x = sweep_input(wname, n * 3).reshape(3, n).T.astype(np.float64)
        if meta["kind"] == "table":
            # the head: each bucket has its own signs; row i of the result is token i
            y = np.empty((m, 3))
            fwd = 0.0
            for b in meta["buckets"]:
                tokens = np.asarray(pack.get(b["rows"])).astype(np.int64)
                yb, f = matrix_times(b["matrix"], np.asarray(pack.get(b["matrix"]["signs"])), x)
                y[tokens] = yb
                fwd = max(fwd, f)
        else:
            if mname.endswith("linear_attn.out_proj.weight"):
                # the port's activation j is the checkpoint's column perm[j]: x_checkpoint[perm[j]] = x[j]
                xc = np.empty_like(x)
                xc[v_perm(text, hv)] = x
                x = xc
            y, fwd = matrix_times(meta, np.asarray(pack.get(meta["signs"])), x)
            if mname.endswith("linear_attn.in_proj_qkv.weight"):
                y = y[np.concatenate([np.arange(2 * nk * hk), 2 * nk * hk + v_perm(text, hv)])]
            elif mname.endswith("linear_attn.in_proj_z.weight"):
                y = y[v_perm(text, hv)]
        scale = np.abs(y).max()
        err = float(np.abs(got - y).max() / scale) if got.shape == y.shape else math.inf
        fwd = fwd / scale
        ok = err <= args.tol and fwd <= 1e-9
        n_ok += ok
        n_bad += not ok
        worst_fwd = max(worst_fwd, fwd)
        if err > worst:
            worst, worst_name = err, wname
        if not ok or args.verbose:
            print(f"  {'ok  ' if ok else 'FAIL'} {wname} ({mname}, {m} x {n}): {err:.3e}; forward() on sampled rows {fwd:.1e}")
    extra = sorted(set(cases) - seen)
    if extra:
        print(f"  FAIL: the sweep has weights the pack does not: {extra[:4]}")
    print(f"effective: {n_ok + n_bad} packed weights ({len(names) - 1} linears and the head) on 3 columns each: {n_bad} outside {args.tol:.0e}, "
          f"worst {worst:.3e} ({worst_name}); against pack_dense.forward on sampled rows: worst {worst_fwd:.1e}; {time.time() - t0:.0f} s")
    finish(n_bad == 0 and not extra and n_ok == len(names), "effective", 4096)


# ------------------------------------------------------------------------------------------------- prompts, tokens

def tokenizer(pack_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(pack_dir), local_files_only=True, trust_remote_code=False)


def cmd_prompts(args):
    tok = tokenizer(args.pack)
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(PROMPTS):
        text = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        (out / f"prompt{i}.txt").write_text(text)
        print(f"prompt {i}: {len(tok(text, add_special_tokens=False)['input_ids'])} tokens: {q!r}")


def cmd_tokens(args):
    tok = tokenizer(args.pack)
    out = Path(args.dir)
    ok = True
    for i in range(len(PROMPTS)):
        prompt = (out / f"prompt{i}.txt").read_text()
        gen = (out / f"gen{i}.txt").read_text()
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        ids = tok(prompt + gen, add_special_tokens=False)["input_ids"]
        n_new = len(ids) - n_prompt
        ids = ids[:n_prompt + args.new]
        (out / f"ids{i}.txt").write_text(",".join(map(str, ids)))
        (out / f"n_prompt{i}.txt").write_text(str(n_prompt))
        print(f"prompt {i}: {n_prompt} prompt tokens + {len(ids) - n_prompt} of the {n_new} generated")
        ok = ok and len(ids) == n_prompt + args.new
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------------- reference

def cmd_reference(args):
    import torch
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from transformers.initialization import no_init_weights

    CA, PD = lamq_modules()
    torch.set_num_threads(args.threads)
    pack = Pack(args.pack)
    out = Path(args.dir)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)

    seqs = [[int(v) for v in (out / f"ids{i}.txt").read_text().split(",")] for i in range(len(PROMPTS))]
    longest = max(len(s) for s in seqs)

    def dense_matrix(meta):
        """the matrix a grouped entry stands for, float32: decode_rotated and forward, as pack_dense.pack checks it"""
        signs = np.asarray(pack.get(meta["signs"])).astype(np.float64)
        keep = PD.signs
        PD.signs = lambda n, seed: torch.from_numpy(signs)
        try:
            tensors = {}
            for g in meta["groups"]:
                for part in (".codes", ".rows", ".scales", ".table"):
                    tensors[g["key"] + part] = np.asarray(pack.get(g["key"] + part))
            return PD.forward(torch.from_numpy(CA.decode_rotated(tensors, meta)), 0).float()
        finally:
            PD.signs = keep

    # the model without its weights: nothing is initialised, a layer's memory is touched when its weights arrive
    text = dict(json.loads((pack.dir / "config.json").read_text())["text_config"])
    n_vocab = text["vocab_size"]
    text.pop("model_type", None)
    text["vocab_size"] = 8  # the embedding and the head are applied here, a bucket at a time
    config = Qwen3_5TextConfig(**text)
    keep_linear, keep_emb = torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters
    torch.nn.Linear.reset_parameters = lambda self: None
    torch.nn.Embedding.reset_parameters = lambda self: None
    try:
        with no_init_weights():
            model = Qwen3_5TextModel(config).eval()
    finally:
        torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters = keep_linear, keep_emb
    for p in model.parameters():
        p.requires_grad_(False)

    used = set()

    def layer_state(i):
        state = {}
        prefix = f"model.layers.{i}."
        for name in pack.art["dense"]:
            if name.startswith(prefix):
                state[name[len(prefix):]] = pack.floats(name)
                used.add(name)
        for name, meta in pack.art["matrices"].items():
            if name.startswith(prefix):
                state[name[len(prefix):]] = dense_matrix(meta)
                used.add(name)
        return state

    def load(module, i):
        module.load_state_dict(layer_state(i), strict=True)  # every tensor of the layer, and nothing else

    def unload(module):
        for p in module.parameters():
            p.data = torch.empty(0)

    for i, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(lambda module, a, i=i: load(module, i))
        layer.register_forward_hook(lambda module, a, r, i=i: (unload(module), log(f"layer {i}"))[0])
    model.norm.load_state_dict({"weight": pack.floats("model.norm.weight")}, strict=True)
    used.add("model.norm.weight")

    # embedding rows of the tokens; the sequences are padded on the right, which a causal model does not see
    emb = pack.art["matrices"]["model.embed_tokens.weight"]
    used.add("model.embed_tokens.weight")
    row_of = {}
    for kb, b in enumerate(emb["buckets"]):
        for r, t in enumerate(np.asarray(pack.get(b["rows"]))):
            row_of[int(t)] = (kb, r)
    assert len(row_of) == n_vocab
    wanted = sorted({t for s in seqs for t in s})
    vec = {}
    for kb, b in enumerate(emb["buckets"]):
        meta = b["matrix"]
        local = np.array(sorted(r for t in wanted for k, r in [row_of[t]] if k == kb), dtype=np.int64)
        if not len(local):
            continue
        signs = np.asarray(pack.get(meta["signs"])).astype(np.float64)
        keep = PD.signs
        PD.signs = lambda n, seed: torch.from_numpy(signs)
        try:
            rows = PD.forward(torch.from_numpy(pack.decode(CA, meta, 0, local)), 0).float()
        finally:
            PD.signs = keep
        tokens = np.asarray(pack.get(b["rows"]))
        for j, r in enumerate(local):
            vec[int(tokens[r])] = rows[j]
    x = torch.zeros(len(seqs), longest, config.hidden_size)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.stack([vec[t] for t in s])
        x[i, len(s):] = vec[s[-1]]
    log(f"{len(seqs)} sequences of {[len(s) for s in seqs]} tokens, {len(wanted)} distinct tokens")

    with torch.no_grad():
        hidden = model(inputs_embeds=x, use_cache=False).last_hidden_state
    missing = (set(pack.art["dense"]) | set(pack.art["matrices"])) - used
    assert not missing, f"tensors of the pack the model did not take: {sorted(missing)[:5]}"

    # the head is the embedding: a bucket at a time
    logits = [np.empty((len(s), n_vocab), dtype=np.float32) for s in seqs]
    for kb, b in enumerate(emb["buckets"]):
        tokens = np.asarray(pack.get(b["rows"])).astype(np.int64)
        meta = b["matrix"]
        assert len(meta["groups"]) == 1 and meta["groups"][0]["rows"] == len(tokens)
        for a in range(0, len(tokens), 16384):
            local = np.arange(a, min(a + 16384, len(tokens)))
            signs = np.asarray(pack.get(meta["signs"])).astype(np.float64)
            keep = PD.signs
            PD.signs = lambda n, seed: torch.from_numpy(signs)
            try:
                w = PD.forward(torch.from_numpy(pack.decode(CA, meta, 0, local)), 0).float()
            finally:
                PD.signs = keep
            for i, s in enumerate(seqs):
                logits[i][:, tokens[local]] = (hidden[i, :len(s)] @ w.T).numpy()
        log(f"head bucket {kb}")
    for i, lg in enumerate(logits):
        assert np.isfinite(lg).all()
        np.save(out / f"ref{i}.npy", lg)
        print(f"reference {i}: {lg.shape[0]} positions x {lg.shape[1]} logits, next token after the last: {int(lg[-1].argmax())}")
    finish(True, "reference", 5120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("pack")
    p.add_argument("index")
    p.add_argument("--tool", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--negative", action="store_true", help="two samples read another row: the check has to fail on exactly those")
    p = sub.add_parser("effective")
    p.add_argument("pack")
    p.add_argument("index")
    p.add_argument("sweep")
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--verbose", action="store_true")
    for name in ("prompts", "tokens", "reference"):
        p = sub.add_parser(name)
        p.add_argument("pack")
        p.add_argument("dir")
        if name == "tokens":
            p.add_argument("--new", type=int, default=128)
        if name == "reference":
            p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"rows": cmd_rows, "effective": cmd_effective, "prompts": cmd_prompts, "tokens": cmd_tokens, "reference": cmd_reference}[args.cmd](args)


if __name__ == "__main__":
    main()
