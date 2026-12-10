#!/usr/bin/env python3
"""Streaming checks of a real LAMQ Qwen4 pack against its index GGUF (PLAN.md, M7).

  verify_pack.py ranges PACK INDEX.gguf
      every byte range the index refers to (tensors, cold records) lies inside its file, read from the GGUF with
      gguf-py, independent of the loader
  verify_pack.py rows PACK INDEX.gguf --tool test-lamq-rows --work DIR [--layers 0,1,3,20,39] [--rows 64]
      sampled rows of every linear of the layers and of 4 resident and 4 cold experts per side: LAMQ's NumPy
      decoders (decode_trellis_np, unpack_lm_codes_np; LAMQ's E2M1 and E4M3 tables for nvfp4r) on the pack's own files, found by name, against the port's
      CPU dequant op on the bytes the index points at (test-lamq-rows). Passes with 0 differing float32 values.
  verify_pack.py embd-golden PACK DIR [--n 256]
      token embedding rows decoded as LAMQ does, in NumPy float32, for test-lamq-ple: embd.txt, embd.ids.i32,
      embd.ref.f32 in DIR
  verify_pack.py ple-strata PACK DIR [--per-bucket 8]
      adds rows of every PLE bucket (PLETableReader.lookup_rows) to the 256 random rows that lamq_ref.py ple-golden
      wrote to DIR: random rows only reach the large buckets

The pack is data: JSON and raw arrays only, read through memory maps (the peak RSS is printed; limit 3 GB).
The LAMQ repo is imported read-only from its checkout, as in lamq_ref.py.
"""
import argparse
import json
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np

LAMQ = Path(os.environ.get("LAMQ_REPO", Path.home() / "src/lookatmyquant"))
sys.path.insert(0, str(LAMQ))
RSS_LIMIT_KB = 3 * 1024 * 1024

ST_DTYPES = {"F32": np.float32, "F16": np.float16, "I32": np.int32, "I8": np.int8, "U8": np.uint8, "I64": np.int64,
             "BF16": np.uint16, "U16": np.uint16, "I16": np.int16}


class Safetensors:
    """the members of a safetensors file as memory maps (nothing is read until it is indexed)"""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n > 100 << 20:
                raise ValueError(f"{path}: header of {n} bytes")
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n

    def __contains__(self, name):
        return name in self.header

    def dtype(self, name):
        return self.header[name]["dtype"]

    def get(self, name):
        h = self.header[name]
        a, b = h["data_offsets"]
        dt = np.dtype(ST_DTYPES[h["dtype"]])
        if b - a != dt.itemsize * int(np.prod(h["shape"], dtype=np.int64)):
            raise ValueError(f"{self.path}: {name}: size and shape disagree")
        return np.memmap(self.path, dtype=dt, mode="r", offset=self.base + a, shape=tuple(h["shape"]))

    def floats(self, name):
        a = np.asarray(self.get(name))
        if self.dtype(name) == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def peak_rss():
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return own, kids


def finish(ok, what):
    own, kids = peak_rss()
    rss_ok = max(own, kids) <= RSS_LIMIT_KB
    print(f"peak RSS: verifier {own / 1024:.0f} MiB, largest child {kids / 1024:.0f} MiB (limit {RSS_LIMIT_KB // 1024} MiB): {'ok' if rss_ok else 'TOO LARGE'}")
    print(f"verify_pack {what}: {'PASS' if ok and rss_ok else 'FAIL'}")
    sys.exit(0 if ok and rss_ok else 1)


def read_index(path):
    try:
        import gguf
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py"))
        import gguf
    r = gguf.GGUFReader(str(path))

    def get(key, default=None):
        f = r.get_field(key)
        return default if f is None else f.contents()

    idx = {k: get("lamq." + k) for k in (
        "format", "files", "file_sizes", "inline", "tensor.names", "tensor.file", "tensor.offset", "tensor.type", "tensor.dims",
        "tensor.flags", "weight.names", "weight.kind", "weight.part_count", "part.format", "part.codes", "part.scales",
        "part.table", "part.signs_in", "part.signs_out", "part.cold_file", "part.cold_count", "cold.expert", "cold.offset")}
    idx["size"] = os.path.getsize(path)
    return idx


# bytes of an element of a ggml type: F32, F16, I8, I32, BF16
GGML_SIZE = {0: 4, 1: 2, 24: 1, 26: 4, 30: 2}


def cmd_ranges(args):
    idx = read_index(args.index)
    pack = Path(args.pack)
    files, sizes = idx["files"], idx["file_sizes"]
    bad = 0
    real = []
    for f, s in zip(files, sizes):
        p = pack / f
        real.append(p.stat().st_size if p.is_file() else -1)
        if real[-1] != s:
            print(f"BAD: {f}: {real[-1]} bytes on disk, the index says {s}")
            bad += 1
    n_inline = len(idx["inline"] or [])
    tf, to, tt, tfl = (np.asarray(idx["tensor." + k], dtype=np.int64) for k in ("file", "offset", "type", "flags"))
    dims = np.asarray(idx["tensor.dims"], dtype=np.int64).reshape(-1, 4)
    nt = len(idx["tensor.names"])
    assert len(tf) == len(to) == len(tt) == len(tfl) == len(dims) == nt
    nel = dims.prod(axis=1)
    nbytes = np.empty(nt, dtype=np.int64)
    for i in range(nt):
        if int(tt[i]) not in GGML_SIZE:
            print(f"BAD: {idx['tensor.names'][i]}: unknown type {tt[i]}")
            bad += 1
            nbytes[i] = 0
            continue
        nbytes[i] = nel[i] // 8 if tfl[i] & 1 else nel[i] * GGML_SIZE[int(tt[i])]
        if tf[i] == -1:
            ok = 0 <= to[i] and to[i] + nel[i] <= n_inline
        else:
            ok = 0 <= tf[i] < len(files) and 0 <= to[i] and to[i] + nbytes[i] <= real[tf[i]] and (dims[i] > 0).all()
        if not ok:
            print(f"BAD: {idx['tensor.names'][i]}: {nbytes[i]} bytes at {to[i]} of file {tf[i]}")
            bad += 1
    by_file = np.zeros(len(files), dtype=np.int64)
    for i in range(nt):
        if tf[i] >= 0:
            by_file[tf[i]] += nbytes[i]

    # cold records: one slot of the part's tensors at each offset
    n_cold = 0
    cold_bytes = 0
    if idx["part.cold_count"] is not None:
        cexp = np.asarray(idx["cold.expert"], dtype=np.int64)
        coff = np.asarray(idx["cold.offset"], dtype=np.int64).reshape(-1, 5)
        fmt = np.asarray(idx["part.format"], dtype=np.int64).reshape(-1, 4)
        refs = [np.asarray(idx["part." + k], dtype=np.int64) for k in ("codes", "scales", "table", "signs_in", "signs_out")]
        at = 0
        for ip, (cf, cc) in enumerate(zip(idx["part.cold_file"], idx["part.cold_count"])):
            if cc == 0:
                continue
            slots = dims[refs[0][ip]][2]
            for ic in range(at, at + cc):
                for k in range(5):
                    ref = refs[k][ip]
                    has = ref >= 0 and (k != 2 or fmt[ip][0] == 4)
                    if has != (coff[ic][k] >= 0):
                        print(f"BAD: part {ip}: cold expert {cexp[ic]}: tensor {k} and its offset do not come together")
                        bad += 1
                    elif has:
                        nb = nbytes[ref] // slots
                        if not (0 <= cf < len(files) and coff[ic][k] + nb <= real[cf]):
                            print(f"BAD: part {ip}: cold expert {cexp[ic]}: {nb} bytes at {coff[ic][k]} of {files[cf]}")
                            bad += 1
                        n_cold += 1
                        cold_bytes += nb
            at += cc
        if at != len(cexp):
            print(f"BAD: {len(cexp)} cold entries, the parts have {at}")
            bad += 1
    print(f"index GGUF: {idx['size']} bytes, format {idx['format']}, {len(idx['weight.names'])} weights, {nt} tensors, {len(files)} files of {sum(real)} bytes")
    print(f"ranges: {nt} tensors ({int(by_file.sum())} bytes in files), {n_cold} cold ranges ({cold_bytes} bytes): {bad} outside their file or inconsistent")
    size_ok = idx["size"] <= 500_000_000
    print(f"index size {idx['size']} bytes: {'ok' if size_ok else 'over 0.5 GB'}")
    finish(bad == 0 and size_ok, "ranges")


def lm_bits(fmt):
    return int(fmt[2:])


def decode_rows(fmt, codes, scales, lut, n):
    """rows of one format as LAMQ decodes them, float32, in the rotated basis"""
    from runtime_cuda.qwen4.codec import decode_trellis_np, unpack_lm_codes_np
    codes = np.ascontiguousarray(codes)
    scales = np.ascontiguousarray(scales)
    if fmt.startswith("rtr"):
        return decode_trellis_np(codes.view(np.int32), scales, lut, n, fmt).astype(np.float32, copy=False)
    idx = unpack_lm_codes_np(codes, n, lm_bits(fmt))
    q = np.asarray(lut, dtype=np.float32)[idx] * scales.astype(np.float32)[:, None]
    assert q.dtype == np.float32
    return q


def decode_nvfp4r(codes, block_scales, outer, n):
    """nvfp4r rows from LAMQ's tables: two E2M1 nibbles a byte (the low one first), an E4M3 scale per 16 weights and
    the matrix's outer scale; float32, before the block rotation"""
    from runtime_cuda.format_metadata import E2M1, e4m3_table_np
    codes = np.asarray(codes).astype(np.uint8)
    bs = np.asarray(block_scales).astype(np.uint8)
    assert codes.shape[1] * 2 == n and bs.shape[1] * 16 == n and np.asarray(outer).size == 1
    e2m1 = np.array(E2M1, dtype=np.float32)
    vals = np.stack([e2m1[codes & 0xF], e2m1[codes >> 4]], axis=-1).reshape(len(codes), n)
    scale = np.repeat(e4m3_table_np().astype(np.float32)[bs], 16, axis=1)
    out = (vals * scale) * np.float32(np.asarray(outer).reshape(-1)[0])
    assert out.dtype == np.float32
    return out


def cmd_rows(args):
    pack = Path(args.pack)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    idx = read_index(args.index)
    luts = Safetensors(pack / "luts.safetensors")
    rng = np.random.default_rng(args.seed)

    # the weight of the index that has a part with these codes
    tnames = idx["tensor.names"]
    part_codes = idx["part.codes"]
    owner = {}
    at = 0
    for w, pc in zip(idx["weight.names"], idx["weight.part_count"]):
        for ip in range(at, at + pc):
            owner[tnames[part_codes[ip]]] = w
        at += pc

    spec, refs, what = [], [], []
    for layer in [int(x) for x in args.layers.split(",")]:
        stem = f"layer_{layer:02d}_packed"
        st = Safetensors(pack / f"{stem}.safetensors")
        meta = json.loads((pack / f"layer_{layer:02d}_meta.json").read_text())

        def lut_of(prefix, fmt):
            return np.asarray(st.get(prefix + "lut") if prefix + "lut" in st else luts.get(fmt), dtype=np.float32)

        for sub, info in meta["linears"].items():
            fmt = info["fmt"]
            m, n = (int(d) for d in info["shape"])
            prefix = f"lin.{sub}."
            rows = np.sort(rng.choice(m, size=min(args.rows, m), replace=False))
            if fmt == "nvfp4r":
                refs.append(decode_nvfp4r(st.get(prefix + "codes")[rows], st.get(prefix + "block_scales")[rows], st.get(prefix + "outer"), n))
            else:
                codes, scales = st.get(prefix + "codes"), st.get(prefix + "scales")
                assert codes.shape[0] == m and scales.shape == (m,), (sub, codes.shape, scales.shape)
                refs.append(decode_rows(fmt, codes[rows], scales[rows], lut_of(prefix, fmt), n))
            spec.append(f"{owner[f'{stem}.{prefix}codes']} -1 " + " ".join(map(str, rows)))
            what.append(f"layer {layer} {sub} ({fmt})")

        em = meta["experts"]
        hidden, inter, n_expert = int(em["hidden_size"]), int(em["intermediate_size"]), int(em["num_experts"])
        cold_index = em.get("cold_index") or {}
        cold_file = np.memmap(pack / em["cold_file"], dtype=np.uint8, mode="r") if cold_index else None
        for side, m, n in (("gu", 2 * inter, hidden), ("dn", hidden, inter)):
            wname = {w for t, w in owner.items() if re.match(rf"layer_{layer:02d}_(packed|cold)\.exp\.{side}\.", t)}
            assert len(wname) == 1, (layer, side, wname)
            wname = wname.pop()
            # resident experts: (expert, format, slot); cold experts from the layer's cold index
            hot = []
            for fmt in em[f"{side}_formats"]:
                if f"exp.{side}.{fmt}.eids" in st:
                    hot += [(int(e), fmt, j) for j, e in enumerate(np.asarray(st.get(f"exp.{side}.{fmt}.eids")))]
            cold = sorted(int(e) for e in cold_index)
            assert len(hot) + len(cold) == n_expert and not {h[0] for h in hot} & set(cold), (layer, side, len(hot), len(cold))
            for e, fmt, j in [hot[i] for i in np.sort(rng.choice(len(hot), size=min(args.experts, len(hot)), replace=False))]:
                rows = np.sort(rng.choice(m, size=min(args.rows, m), replace=False))
                prefix = f"exp.{side}.{fmt}."
                codes, scales = st.get(prefix + "codes"), st.get(prefix + "scales")
                assert codes.shape[:2] == (scales.shape[0], m) and scales.shape[1] == m
                refs.append(decode_rows(fmt, codes[j][rows], scales[j][rows], lut_of(prefix, fmt), n))
                spec.append(f"{wname} {e} " + " ".join(map(str, rows)))
                what.append(f"layer {layer} {side} expert {e} resident ({fmt})")
            for e in [cold[i] for i in np.sort(rng.choice(len(cold), size=min(args.experts, len(cold)), replace=False))]:
                rec = cold_index[str(e)]
                fmt = rec[f"{side}_fmt"]
                pos = int(rec["offset"])
                got = {}
                for c in rec["parts"]:
                    if c["side"] == side and c["name"] in ("codes", "scales"):
                        dt = np.dtype(c["dtype"])
                        assert int(c["nbytes"]) == dt.itemsize * int(np.prod(c["shape"]))
                        got[c["name"]] = cold_file[pos:pos + int(c["nbytes"])].view(dt).reshape(c["shape"])
                    pos += int(c["nbytes"])
                assert pos - int(rec["offset"]) == int(rec["nbytes"]), (layer, e)
                rows = np.sort(rng.choice(m, size=min(args.rows, m), replace=False))
                assert got["codes"].shape[0] == m and got["scales"].shape == (m,)
                refs.append(decode_rows(fmt, got["codes"][rows], got["scales"][rows], lut_of(f"exp.{side}.{fmt}.", fmt), n))
                spec.append(f"{wname} {e} " + " ".join(map(str, rows)))
                what.append(f"layer {layer} {side} expert {e} cold ({fmt})")

    if args.negative:
        # negative control: ask the tool for another first row in one linear, one resident and one cold expert
        for kind in ("(", "resident", "cold"):
            k = next(i for i, w in enumerate(what) if kind in w and (kind != "(" or "expert" not in w))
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
    for line in (res.stdout + res.stderr).strip().splitlines()[-6:]:
        print("  tool: " + line)
    if res.returncode != 0:
        finish(False, "rows")
    got = np.memmap(out, dtype=np.float32, mode="r")
    total = sum(r.size for r in refs)
    if got.size != total:
        print(f"the tool wrote {got.size} values, expected {total}")
        finish(False, "rows")
    at = 0
    n_diff = n_bits = n_rows = n_zero = 0
    per_kind = {}
    for r, w in zip(refs, what):
        g = np.asarray(got[at:at + r.size]).reshape(r.shape)
        at += r.size
        d = int((g != r).sum()) + int((~np.isfinite(g)).sum())
        b = int((g.view(np.uint32) != r.view(np.uint32)).sum())
        z = int((np.abs(r).max(axis=1) == 0).sum())
        n_diff += d
        n_bits += b
        n_rows += r.shape[0]
        n_zero += z
        kind = re.sub(r"layer \d+ ", "", re.sub(r"expert \d+ ", "expert ", w))
        k = per_kind.setdefault(kind, [0, 0, 0])
        k[0] += 1
        k[1] += r.shape[0]
        k[2] += d
        if d or args.verbose:
            print(f"  {'DIFF' if d else 'ok  '} {w}: {r.shape[0]} rows of {r.shape[1]}, {d} values differ, max |ref| {np.abs(r).max():.4g}")
    for kind, (c, rws, d) in sorted(per_kind.items()):
        print(f"  {kind}: {c} samples, {rws} rows, {d} values differ")
    print(f"rows: {len(refs)} samples, {n_rows} rows, {total} float32 values: {n_diff} differ ({n_bits} differ in their bits), {n_zero} all-zero reference rows")
    finish(n_diff == 0 and n_rows > 0 and n_zero == 0, "rows")


def cmd_embd_golden(args):
    from runtime_cuda.qwen4.codec import fwht_pow2_np
    pack = Path(args.pack)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((pack / "embed_meta.json").read_text())
    n_vocab, dim = (int(d) for d in meta["shape"])
    st = Safetensors(pack / "embed_packed.safetensors")
    luts = Safetensors(pack / "luts.safetensors")
    row_to_bucket = np.asarray(st.get("row_to_bucket")).astype(np.int64)
    row_to_local = np.asarray(st.get("row_to_local")).astype(np.int64)
    assert row_to_bucket.shape == (n_vocab,) and row_to_local.shape == (n_vocab,)
    rng = np.random.default_rng(args.seed)
    # a few tokens of every bucket, the others at random
    ids = []
    for bm in meta["buckets"]:
        members = np.flatnonzero(row_to_bucket == int(bm["bucket"]))
        assert len(members) == int(bm["rows"]), bm
        ids += rng.choice(members, size=min(8, len(members)), replace=False).tolist()
    ids = np.array(ids + rng.integers(0, n_vocab, max(args.n - len(ids), 0)).tolist(), dtype=np.int64)[:args.n]
    ref = np.empty((len(ids), dim), dtype=np.float32)
    counts = []
    for bm in meta["buckets"]:
        kb, fmt = int(bm["bucket"]), bm["fmt"]
        pos = np.flatnonzero(row_to_bucket[ids] == kb)
        counts.append(len(pos))
        if not len(pos):
            continue
        order = np.argsort(row_to_local[ids[pos]])
        pos = pos[order]
        loc = row_to_local[ids[pos]]
        if fmt == "fp16":
            name = f"b{kb}.dense"
            a = np.asarray(st.get(name)[loc])
            ref[pos] = (a.astype(np.uint32) << 16).view(np.float32) if st.dtype(name) == "BF16" else a.astype(np.float32)
            continue
        lut = np.asarray(st.get(f"b{kb}.lut") if f"b{kb}.lut" in st else luts.get(fmt), dtype=np.float32)
        q = decode_rows(fmt, st.get(f"b{kb}.codes")[loc], st.get(f"b{kb}.scales")[loc], lut, dim)
        ref[pos] = fwht_pow2_np(q) * np.asarray(st.get(f"b{kb}.s_in")).astype(np.float32)[None, :]
    assert np.isfinite(ref).all()
    ids.astype(np.int32).tofile(out / "embd.ids.i32")
    ref.tofile(out / "embd.ref.f32")
    (out / "embd.txt").write_text(f"{len(ids)} {dim}\n")
    print(f"embd-golden: {len(ids)} of {n_vocab} rows of {dim}, rows per bucket {counts}")
    finish(True, "embd-golden")


def cmd_ple_strata(args):
    """lamq_ref.py ple-golden takes 256 rows at random, which are all in the large buckets: add rows of every bucket"""
    from runtime_cuda.qwen4.codec import PLETableReader
    pack = Path(args.pack)
    out = Path(args.out)
    n_old, dim = (int(x) for x in (out / "rows.txt").read_text().split())
    luts_st = Safetensors(pack / "luts.safetensors")
    luts = {k: np.asarray(luts_st.get(k)) for k in luts_st.header}
    reader = PLETableReader(pack, luts, 0.0)
    assert reader.dim == dim
    bucket_ids = np.memmap(pack / "ple_ngram_index.bin", dtype=np.uint8, mode="r", shape=(reader.num_rows,))
    n_buckets = int(json.loads((pack / "ple_ngram_meta.json").read_text())["n_buckets"])
    rng = np.random.default_rng(args.seed)
    found = {b: [] for b in range(n_buckets)}
    chunk = 1 << 22
    for start in rng.permutation(np.arange(0, reader.num_rows, chunk)):
        ids = np.asarray(bucket_ids[start:start + chunk])
        for b in range(n_buckets):
            if len(found[b]) < args.per_bucket:
                hits = np.flatnonzero(ids == b)
                if len(hits):
                    take = rng.choice(hits, size=min(args.per_bucket - len(found[b]), len(hits)), replace=False)
                    found[b] += (start + take).tolist()
        if all(len(v) >= args.per_bucket for v in found.values()):
            break
    ids = np.array([i for b in range(n_buckets) for i in found[b]], dtype=np.int64)
    ref = reader.lookup_rows(ids).astype(np.float32).reshape(len(ids), dim)
    reader.close()
    old_ids = np.fromfile(out / "rows.ids.i32", dtype=np.int32)
    old_ref = np.fromfile(out / "rows.ref.f32", dtype=np.float32)
    assert len(old_ids) == n_old and len(old_ref) == n_old * dim and ids.max() < 2 ** 31
    np.concatenate([old_ids, ids.astype(np.int32)]).tofile(out / "rows.ids.i32")
    np.concatenate([old_ref, ref.reshape(-1)]).tofile(out / "rows.ref.f32")
    (out / "rows.txt").write_text(f"{n_old + len(ids)} {dim}\n")
    empty = [b for b, v in found.items() if not v]
    print(f"ple-strata: {len(ids)} rows added to {n_old}, rows per bucket {[len(found[b]) for b in range(n_buckets)]}, buckets without a row: {empty}")
    finish(True, "ple-strata")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ranges")
    p.add_argument("pack")
    p.add_argument("index")
    p = sub.add_parser("rows")
    p.add_argument("pack")
    p.add_argument("index")
    p.add_argument("--tool", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--layers", default="0,1,3,20,39")
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--negative", action="store_true", help="three samples read another row: the check has to fail on exactly those")
    p = sub.add_parser("embd-golden")
    p.add_argument("pack")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("ple-strata")
    p.add_argument("pack")
    p.add_argument("out")
    p.add_argument("--per-bucket", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    {"ranges": cmd_ranges, "rows": cmd_rows, "embd-golden": cmd_embd_golden, "ple-strata": cmd_ple_strata}[args.cmd](args)


main()
