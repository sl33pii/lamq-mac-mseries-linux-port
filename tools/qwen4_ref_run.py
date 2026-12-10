#!/usr/bin/env python3
"""M8 reference: teacher-forced logits of LAMQ's own PyTorch Qwen4 runtime on the CPU, with the MoE routing.

  ~/src/lookatmyquant/.venv/bin/python tools/qwen4_ref_run.py <lamq repo> <pack dir> <tokens.json> <out prefix> name[,name..]

tokens.json maps a name to a token list. For each name this writes
  <out prefix>_<name>_logits.npy   float32 [positions, vocabulary]
  <out prefix>_<name>_ids.npy      int32   [positions, layers, 8]    the router's top-8, as torch.topk orders them
  <out prefix>_<name>_probs.npy    float32 [positions, layers, 256]  the router's softmax
The LAMQ repo is not changed: the routing is read by wrapping torch.topk while a layer's MoE runs.
REF_F32=1 is a diagnostic (the same runtime with a float32 residual stream in place of bfloat16), REF_TRACE=1
prints the memory and the stack once a second.
Run it under systemd-run with CPUQuota=400%, MemoryMax=5G, MemorySwapMax=0, and never beside the port.
"""
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

repo, pack, tokens_json, prefix, names = sys.argv[1:6]
sys.path.insert(0, repo)
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 4)

from runtime_cuda.qwen4 import Qwen4CUDAModel  # noqa: E402
from runtime_cuda.qwen4 import model as q4  # noqa: E402

tokens = json.loads(Path(tokens_json).read_text())


def mem():
    st = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/self/status") if l.startswith(("RssAnon", "RssFile", "VmHWM"))}
    return f"RssAnon {st['RssAnon']} MiB, RssFile {st['RssFile']} MiB, VmHWM {st['VmHWM']} MiB"


if os.environ.get("REF_TRACE"):  # where the memory goes: the main thread's stack once a second
    import threading
    import traceback

    main_id = threading.main_thread().ident

    def trace():
        while True:
            time.sleep(1.0)
            fr = sys._current_frames().get(main_id)
            where = " < ".join(f"{f.name}:{f.lineno}" for f in reversed(traceback.extract_stack(fr)[-5:])) if fr else "?"
            print(f"  trace {mem()} | {where}", flush=True)

    threading.Thread(target=trace, daemon=True).start()

t0 = time.time()
m = Qwen4CUDAModel(pack, device="cpu", kv_mode="bf16", router_mode="stock")
print(f"loaded in {time.time() - t0:.1f} s, router mode {m.active_router_mode}, indexer budget {m.config.indexer_budget}; {mem()}", flush=True)

if os.environ.get("REF_F32"):  # diagnostic, not the reference: the same runtime with a float32 residual stream
    lookup_cpu = m.embed.lookup_cpu
    m.embed.lookup_cpu = lambda ids_np: lookup_cpu(ids_np).float()

    def widen(obj, seen, depth=0):  # the bfloat16 weights of the layers as float32 (the same values)
        if id(obj) in seen or depth > 6:
            return 0
        seen.add(id(obj))
        items = obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else \
            vars(obj).items() if hasattr(obj, "__dict__") and type(obj).__module__.startswith("runtime_cuda") else ()
        n = 0
        for k, v in list(items):
            if isinstance(v, torch.Tensor):
                if v.dtype == torch.bfloat16:
                    if isinstance(obj, (dict, list)):
                        obj[k] = v.float()
                    else:
                        setattr(obj, k, v.float())
                    n += 1
            elif isinstance(v, (dict, list)) or hasattr(v, "__dict__"):
                n += widen(v, seen, depth + 1)
        return n

    seen = {id(m.steering), id(m.luts), id(m.cold_store), id(m.ple_reader), id(m.config)}
    n_wide = sum(widen(layer, seen) for layer in m.layers) + widen(m.final_mixer, seen)
    print(f"REF_F32: the embedding rows enter as float32, so the stream and the logits are not rounded to bfloat16 ({n_wide} bfloat16 weights widened)", flush=True)

n_layer = m.config.num_hidden_layers
n_used = m.config.num_experts_per_tok
n_expert = m.config.num_experts
rec = {}
cur = {"layer": None}
real_topk = torch.topk


def topk(inp, k, *a, **kw):
    out = real_topk(inp, k, *a, **kw)
    if cur["layer"] is not None and k == n_used and inp.ndim == 2 and inp.shape[-1] == n_expert:
        assert cur["layer"] not in rec, "two router top-k calls in one layer"
        rec[cur["layer"]] = (out.indices.detach().cpu().numpy().astype(np.int32), inp.detach().float().cpu().numpy())
    return out


def wrap(layer_idx, mlp):
    call = type(mlp).__call__

    class Recorded(type(mlp)):
        def __call__(self, hidden_states):
            cur["layer"] = layer_idx
            try:
                return call(self, hidden_states)
            finally:
                cur["layer"] = None

    mlp.__class__ = Recorded


HEAD_ROWS = 8192
# buckets up to this many rows are also computed whole in the first forward and compared bit for bit, with one
# log line per bucket. The whole-bucket call takes about 24 bytes per weight for a moment: 16,384 rows fit beside
# the model in 5 GB; REF_HEAD_CHECK_ROWS=32768 adds the rtr4 bucket (about 1.6 GB more, so only with room).
HEAD_CHECK_ROWS = int(os.environ.get("REF_HEAD_CHECK_ROWS", "16384"))


def head_chunked(x, check_rows=0):
    """PackedQwen4LMHead.__call__ on the CPU, a bucket's rows in chunks: the runtime decodes a whole bucket to
    float32 through int64 indices, which is far over 5 GB for the 117,215-row bucket. Rows decode independently,
    and each chunk goes through the runtime's own _packed_matvec_or_matmul."""
    head = m.lm_head
    orig = x.shape[:-1]
    x2 = x.reshape(-1, head.D)
    logits = torch.empty((x2.shape[0], head.V), dtype=torch.float32)
    for bk in head.buckets:
        fmt, rows = bk["fmt"], bk["m"]
        if fmt == "fp16":
            logits[:, bk["rows"]] = q4._packed_matvec_or_matmul(x2, fmt, bk["dense"], None, None, rows, head.D).float()
            continue
        codes = bk["codes"].reshape(rows, -1)
        scales = bk["scales"]
        assert scales.shape[0] == rows, (fmt, tuple(scales.shape), rows)
        check = rows <= check_rows  # buckets up to this size: the chunks against the whole-bucket call
        # a checked bucket is cut as the others are (HEAD_ROWS), or in two if it is smaller than one chunk
        step = HEAD_ROWS if rows > HEAD_ROWS else (max(1, rows // 2 + 1) if check else HEAD_ROWS)
        parts = [q4._packed_matvec_or_matmul(x2, fmt, codes[r:r + step], scales[r:r + step], bk.get("lut"), min(step, rows - r), head.D,
                                             s_in=bk.get("s_in")).float() for r in range(0, rows, step)]
        y = torch.cat(parts, dim=-1)
        if check:
            whole = q4._packed_matvec_or_matmul(x2, fmt, bk["codes"], scales, bk.get("lut"), rows, head.D, s_in=bk.get("s_in")).float()
            assert torch.equal(y, whole), f"head bucket {fmt} with {rows} rows: chunked decode differs"
        if check_rows > 0:
            print(f"head bucket {fmt}, {rows} rows, {len(parts)} chunk(s): "
                  + ("equal bit for bit to the whole-bucket call" if check else f"not checked (over {check_rows} rows)"), flush=True)
        logits[:, bk["rows"]] = y
    return logits.reshape(*orig, head.V)


for i, layer in enumerate(m.layers):
    wrap(i, layer.mlp)
q4.torch.topk = topk  # the runtime calls torch.topk through the module

checked = False
for name in names.split(","):
    ids = tokens[name]
    rec.clear()
    t1 = time.time()
    with torch.no_grad():
        _, h_final = m.forward(torch.tensor([ids]), return_hidden=True, logits_mode="none")
        logits = head_chunked(h_final, check_rows=HEAD_CHECK_ROWS if not checked else 0).detach().float().numpy()[0]
        checked = True
    dt = time.time() - t1
    assert sorted(rec) == list(range(n_layer)), f"routing recorded for layers {sorted(rec)}"
    top = np.stack([rec[i][0] for i in range(n_layer)], axis=1)
    probs = np.stack([rec[i][1] for i in range(n_layer)], axis=1)
    assert top.shape == (len(ids), n_layer, n_used) and logits.shape[0] == len(ids)
    np.save(f"{prefix}_{name}_logits.npy", logits.astype(np.float32))
    np.save(f"{prefix}_{name}_ids.npy", top)
    np.save(f"{prefix}_{name}_probs.npy", probs.astype(np.float32))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{name}: {len(ids)} positions in {dt:.1f} s, logits {logits.shape}, finite {bool(np.isfinite(logits).all())}, "
          f"argmax of the last position {int(logits[-1].argmax())}, peak RSS {peak:.0f} MiB; {mem()}", flush=True)

print(f"total {time.time() - t0:.1f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB")
m.close()
