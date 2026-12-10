#!/usr/bin/env python3
"""Fetch only small text metadata (json/md/jinja) from the listed HF repos. Never fetches weights.
Usage: python3 -I hf_fetch_meta.py <hf-meta dir>"""
import json, sys, time, urllib.request
from pathlib import Path
root = Path(sys.argv[1])
OWNER = "shinmegamiboson"
LIMIT = 2_000_000  # per file
total = 0
for d in sorted(p for p in root.iterdir() if (p / "_tree.json").is_file()):
    t = json.loads((d / "_tree.json").read_text())
    for f in t:
        p = f.get("path", "")
        if f.get("type") != "file" or not p.endswith((".json", ".md", ".jinja")):
            continue
        if p in ("tokenizer.json", "vocab.json") or f["size"] > LIMIT:
            continue
        out = d / p
        if out.exists() and out.stat().st_size == f["size"]:
            total += f["size"]; continue
        url = f"https://huggingface.co/{OWNER}/{d.name}/resolve/main/{p}"
        req = urllib.request.Request(url, headers={"User-Agent": "curl"})
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(req, timeout=60).read()
                break
            except Exception as e:
                data = None; time.sleep(2)
        if data is None:
            print("FAILED", d.name, p); continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data); total += len(data)
print(f"metadata on disk: {total/1e6:.1f} MB")
