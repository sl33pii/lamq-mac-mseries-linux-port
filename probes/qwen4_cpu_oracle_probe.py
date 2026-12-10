#!/usr/bin/env python3
"""Probe: does LAMQ's own PyTorch Qwen4 runtime run on CPU here (device="cpu"), on its synthetic mini fixture?
If yes it is the independent reference for the port (whole pack vs split pack, teacher-forced logits).
Usage: ~/src/lookatmyquant/.venv/bin/python qwen4_cpu_oracle_probe.py <lamq repo> <out dir>"""
import sys, time, json
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo / "tests"))
import numpy as np, torch
torch.set_num_threads(1)
import importlib.util
spec = importlib.util.spec_from_file_location("t_q4", repo / "tests" / "test_qwen4_runtime.py")
tq = importlib.util.module_from_spec(spec); spec.loader.exec_module(tq)
import shutil
if out.exists(): shutil.rmtree(out)
out.mkdir(parents=True)
whole, split, drafter = tq._make_mini_qwen4_fixture(out)
from runtime_cuda.qwen4 import Qwen4CUDAModel
prompt = [(37 * i + 11) % 227 for i in range(45)]
res = {}
for name, d in (("whole", whole), ("split", split)):
    t0 = time.time()
    m = Qwen4CUDAModel(d, device="cpu", kv_mode="bf16")
    m.config.indexer_budget = 16
    logits = m.forward(torch.tensor([prompt])).detach().float().numpy()[0]
    res[name] = logits
    print(f"{name}: logits {logits.shape}, {time.time()-t0:.1f}s, router modes {getattr(m, 'router_modes', None)}, files {sorted(p.name for p in d.iterdir())[:12]}")
    m.close()
a, b = res["whole"], res["split"]
def lsm(x): x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
la, lb = lsm(a), lsm(b)
print("whole vs split: max abs logit diff %.3e, mean KL %.3e, top-1 agree %.3f" % (np.abs(a - b).max(), float((np.exp(la) * (la - lb)).sum(-1).mean()), float((a.argmax(-1) == b.argmax(-1)).mean())))
np.save(out / "whole_logits.npy", a)
print("config:", json.dumps({k: v for k, v in json.loads((whole / 'config.json').read_text()).get('text_config', {}).items() if k in ('hidden_size','num_hidden_layers','num_experts','vocab_size','hc_count','ple_layer_ids','layer_types')})[:400])
