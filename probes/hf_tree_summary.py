#!/usr/bin/env python3
"""Summarise HF tree listings saved as <repo>/_tree.json (sizes only; no weights are fetched)."""
import json, re, sys
from pathlib import Path
root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if (p / "_tree.json").is_file()):
    try:
        t = json.loads((d / "_tree.json").read_text())
    except Exception as e:
        print(d.name, "unreadable", e); continue
    if not isinstance(t, list):
        print(d.name, "->", str(t)[:120]); continue
    groups = {}
    for f in t:
        if f["type"] != "file": continue
        key = re.sub(r"\d+", "N", f["path"])
        g = groups.setdefault(key, [0, 0]); g[0] += 1; g[1] += f["size"]
    tot = sum(g[1] for g in groups.values())
    print(f"=== {d.name}: {tot/1e9:.3f} GB, {sum(g[0] for g in groups.values())} files")
    for k, (n, s) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        if s > 1e6 or k.endswith(("json", "md")):
            print(f"   {s/1e6:10.2f} MB  x{n:<3d} {k}")
