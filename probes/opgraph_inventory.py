#!/usr/bin/env python3
"""Inventory of an `opgraph-packed-1` pack from its artifact.json alone (no weights needed).
Usage: python3 -I opgraph_inventory.py <dir with artifact.json>"""
import collections, json, sys
a = json.load(open(sys.argv[1] + "/artifact.json"))
T = a["tensors"]
print("format", a["format"], "blob", a["blob"], a["blob_bytes"], "tensors", len(T), "aliases", a["aliases"])
dt = collections.Counter(); by = collections.Counter()
for n, t in T.items():
    dt[t["dtype"]] += 1; by[t["dtype"]] += t["nbytes"]
print("dtypes:", dict(dt)); print("bytes by dtype:", {k: f"{v/1e6:.1f}MB" for k, v in by.items()})
print("tensor record keys:", sorted({k for t in T.values() for k in t}))
kinds = collections.Counter(); gk = collections.Counter(); shapes = collections.Counter(); ngroups = collections.Counter()
extra = set(); rows_by_bits = collections.Counter(); rowcounts = collections.Counter()
def groups(meta, where):
    extra.update(set(meta) - {"kind", "shape", "signs", "groups"})
    ngroups[(where, len(meta["groups"]))] += 1
    for g in meta["groups"]:
        extra.update("g." + k for k in set(g) - {"key", "kind", "bits", "rows", "columns", "padded_columns", "state_bits", "start_state"})
        gk[(where, g["kind"], g["bits"], g.get("state_bits"), g.get("start_state"), g["columns"] == g["padded_columns"],
            tuple(T[g["key"] + ".table"]["shape"]), T[g["key"] + ".scales"]["dtype"], T[g["key"] + ".table"]["dtype"], T[g["key"] + ".codes"]["dtype"])] += 1
        rows_by_bits[(where, g["bits"])] += g["rows"] * g["columns"]
        rowcounts[(where, g["rows"] % 32 == 0)] += 1
for n, m in a["matrices"].items():
    kinds[m["kind"]] += 1
    if m["kind"] == "grouped":
        shapes[(n.split(".")[-2] if "layers" in n else n, tuple(m["shape"]))] += 1
        groups(m, "linear")
    else:
        print("table", n, m["shape"], "buckets", len(m["buckets"]))
        for i, b in enumerate(m["buckets"]):
            extra.update("b." + k for k in set(b) - {"rows", "matrix", "dense"})
            if "matrix" in b:
                mm = b["matrix"]; groups(mm, "embed")
                print("  bucket", i, "rows", T[b["rows"]]["shape"], mm["shape"], [(g["kind"], g["bits"], g["rows"]) for g in mm["groups"]])
            else:
                print("  bucket", i, "rows", T[b["rows"]]["shape"], "dense", T[b["dense"]]["dtype"], T[b["dense"]]["shape"])
print("matrix kinds:", dict(kinds)); print("unknown metadata keys:", sorted(extra))
for k, v in sorted(shapes.items()): print("  linear", k, v)
for k, v in sorted(ngroups.items()): print("  groups per matrix", k, v)
print("group variants (where, kind, bits, state_bits, start, cols==padded, table shape, scale/table/codes dtype): count")
for k, v in sorted(gk.items(), key=str): print("  ", k, v)
tot = collections.Counter()
for (w, b), v in rows_by_bits.items(): tot[w] += v
for (w, b), v in sorted(rows_by_bits.items()): print(f"  weights at {b} bits in {w}: {v/tot[w]*100:.1f}%")
print("group row counts multiple of 32:", dict(rowcounts))
dd = collections.Counter()
for n in a["dense"]:
    t = T[n]; key = n.split(".")
    key = ".".join(k for k in key if not k.isdigit())
    dd[(key, t["dtype"], tuple(t["shape"]))] += 1
print("dense tensors:")
for k, v in sorted(dd.items()): print("  ", k, v)
used = set(a["dense"])
for m in a["matrices"].values():
    for mm in ([m] if m["kind"] == "grouped" else [b["matrix"] for b in m["buckets"] if "matrix" in b]):
        used.add(mm["signs"])
        for g in mm["groups"]: used.update(g["key"] + s for s in (".rows", ".codes", ".scales", ".table"))
    if m["kind"] == "table":
        for b in m["buckets"]: used.add(b["rows"]); used.add(b.get("dense", b["rows"]))
print("tensors not referenced:", sorted(set(T) - used)[:10], "missing:", sorted(used - set(T))[:10])
offs = sorted((t["offset"], t["nbytes"]) for t in T.values())
print("blob extent:", offs[0][0], max(o + n for o, n in offs), "distinct offsets", len({o for o, _ in offs}), "of", len(offs))
