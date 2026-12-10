#!/usr/bin/env python3
"""Fetch ONLY tensor headers from remote weight files via HTTP range requests (no weight payload).
 - .safetensors: 8-byte length + JSON header
 - .npz: zip central directory, then the ~128-byte .npy header of each member
Writes <out>/<repo>/<file>.header.json.  Usage: python3 -I hf_headers.py <out dir> <repo>:<file> ..."""
import ast, json, struct, sys, urllib.request, zlib
from pathlib import Path
OWNER = "shinmegamiboson"

def rng(url, a, b):
    req = urllib.request.Request(url, headers={"User-Agent": "curl", "Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def size_of(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].split("/")[1])

def st_header(url):
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    if n > 32_000_000: raise ValueError(f"header too large: {n}")
    h = json.loads(rng(url, 8, 8 + n - 1))
    return {k: {"dtype": v["dtype"], "shape": v["shape"], "nbytes": v["data_offsets"][1] - v["data_offsets"][0]}
            for k, v in h.items() if k != "__metadata__"} | ({"__metadata__": h["__metadata__"]} if "__metadata__" in h else {})

def npz_header(url):
    total = size_of(url)
    tail = rng(url, max(0, total - 65536), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    n_ent, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    if cd_off == 0xFFFFFFFF or n_ent == 0xFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x06")
        n_ent, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    for _ in range(n_ent):
        (sig, _vm, _vn, _fl, comp, _t, _d, _crc, csz, usz, nl, el, cl, _dn, _ia, _ea, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nl].decode(); extra = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(extra):  # zip64 extra
            tag, sz = struct.unpack("<HH", extra[q:q + 4]); body = extra[q + 4:q + 4 + sz]; b = 0
            if tag == 1:
                if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", body[b:b + 8])[0]; b += 8
                if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", body[b:b + 8])[0]; b += 8
                if lho == 0xFFFFFFFF: lho = struct.unpack("<Q", body[b:b + 8])[0]; b += 8
            q += 4 + sz
        p += 46 + nl + el + cl
        ent = {"compressed": comp != 0, "nbytes": usz}
        if comp == 0:  # stored: read local header + npy header
            lh = rng(url, lho, lho + 30 + nl + 512 + 400)
            lnl, lel = struct.unpack("<HH", lh[26:30]); d = lh[30 + lnl + lel:]
            if d[:6] == b"\x93NUMPY":
                hl = struct.unpack("<H", d[8:10])[0] if d[6] == 1 else struct.unpack("<I", d[8:12])[0]
                hs = d[10:10 + hl] if d[6] == 1 else d[12:12 + hl]
                meta = ast.literal_eval(hs.decode("latin1"))
                ent.update(dtype=meta["descr"], shape=list(meta["shape"]))
        out[name[:-4] if name.endswith(".npy") else name] = ent
    return out

out_root = Path(sys.argv[1])
for spec in sys.argv[2:]:
    repo, fname = spec.split(":", 1)
    url = f"https://huggingface.co/{OWNER}/{repo}/resolve/main/{fname}"
    dst = out_root / repo / (fname + ".header.json")
    if dst.exists():
        print("have", spec); continue
    try:
        h = st_header(url) if fname.endswith(".safetensors") else npz_header(url)
    except Exception as e:
        print("FAILED", spec, repr(e)); continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(h, indent=1))
    print("ok", spec, len(h), "tensors")
