#!/usr/bin/env python3
"""Format inventory from the fetched metadata (no weights). Usage: python3 -I format_inventory.py <hf-meta dir>"""
import json, sys, collections
from pathlib import Path
root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if (p / "manifest.json").is_file()):
    man = json.loads((d / "manifest.json").read_text())
    fmt = man.get("format")
    if not fmt or not (fmt.startswith("inkling2") or fmt.startswith("qwen4")):
        continue
    lin = collections.Counter(); exp = {"gu": collections.Counter(), "dn": collections.Counter()}
    outrot = collections.Counter(); lora = 0; rowscale = 0; nlin = 0; exp_outrot = collections.Counter()
    hot = cold = 0; cold_bytes = 0
    for mp in sorted(d.glob("layer_*_meta.json")):
        m = json.loads(mp.read_text())
        for name, lm in m.get("linears", {}).items():
            nlin += 1; lin[lm["fmt"]] += 1
            if lm.get("out_rot"): outrot[lm["fmt"]] += 1
            lora += 1 if lm.get("lora_rank") else 0
            rowscale += 1 if lm.get("has_row_scale") else 0
        e = m.get("experts", {})
        if "gu" in e:  # inkling: counts are experts or row groups
            for side in ("gu", "dn"):
                for f, c in e[side].items(): exp[side][f] += c
        else:
            for side in ("gu", "dn"):
                for f, info in e.get(f"{side}_formats", {}).items():
                    exp[side][f] += info["count"]
                    if info.get("out_rot", True): exp_outrot[f] += info["count"]
            for ce in e.get("cold_index", {}).values():
                cold += 1; cold_bytes += ce["nbytes"]; exp["gu"][ce["gu_fmt"] + "(cold)"] += 1; exp["dn"][ce["dn_fmt"] + "(cold)"] += 1
            hot += e.get("hot_count", 0)
    print(f"\n=== {d.name}  [{fmt}{' / ' + man['subformat'] if 'subformat' in man else ''}]")
    if "n_rg" in man: print(f"   row groups: n_rg={man['n_rg']} rg_rows={man['rg_rows']} (expert counts below are row groups)")
    print("   linears:", dict(sorted(lin.items())), f"(n={nlin}; out_rot: {dict(outrot)}; lora_rank16: {lora}; row_scale: {rowscale})")
    for side in ("gu", "dn"): print(f"   experts {side}:", dict(sorted(exp[side].items())))
    if exp_outrot: print("   experts with out_rot:", dict(exp_outrot))
    if cold: print(f"   split: hot={hot} cold={cold} cold_bytes={cold_bytes/1e9:.3f} GB")
    for kind in ("embed", "head"):
        mp = d / f"{kind}_meta.json"
        if mp.is_file():
            hm = json.loads(mp.read_text()); b = hm["buckets"] if isinstance(hm, dict) else hm
            print(f"   {kind}:", " ".join(f"{x.get('opt', x.get('fmt'))}x{x['rows']}" for x in b))
    sp = d / "split.json"
    if sp.is_file():
        s = json.loads(sp.read_text()); c = collections.Counter(); kb = cb = 0; lens = []
        for L in s["layers"]:
            for e in L["experts"]:
                c[("kept" if e["kept"] else "cold", e["gu"]["fid"], e["dn"]["fid"])] += 1
                if not e["kept"]: lens.append(e["len"])
        print(f"   split.json: kept={s['kept_experts']} cold={s['cold_experts']} page={s['page']} cache={s['cache_bytes']/1e6:.0f}MB cold_bytes={s['cold_bytes']/1e9:.3f}GB")
        print(f"   cold record bytes: min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.0f}")
        print("   (state, gu_fid, dn_fid) counts:", dict(sorted(c.items())))
    pm = d / "ple_ngram_meta.json"
    if pm.is_file():
        p = json.loads(pm.read_text())
        if "buckets" in p:
            c = collections.Counter(); 
            for b in p["buckets"]: c[b["fmt"]] += b.get("rows", 0)
            print(f"   ple_ngram: rows={p['num_rows']} dim={p['dim']} buckets={p['n_buckets']} rows by fmt: {dict(c)}")
        else:
            print("   ple_ngram:", {k: p[k] for k in p if k != 'shards'})
