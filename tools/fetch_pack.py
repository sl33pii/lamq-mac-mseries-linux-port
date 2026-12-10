#!/usr/bin/env python3
"""Download a LAMQ pack from the Hub into a local dir, as data only.

  fetch_pack.py REPO_ID TREE_JSON LOCAL_DIR            download
  fetch_pack.py REPO_ID TREE_JSON LOCAL_DIR --verify   hash check only
  fetch_pack.py REPO_ID TREE_JSON LOCAL_DIR --verify --offline   the same without asking the Hub: the hashes of
                                                       the saved tree listing

The Hub's current file list has to equal the saved tree listing (paths, sizes,
LFS SHA-256) and hold only the expected kinds of file, or nothing is fetched.
--verify streams every file: SHA-256 for LFS files, git blob SHA-1 for the rest.
"""
import hashlib, json, os, sys, time

ALLOWED = {".json", ".safetensors", ".bin", ".md", ".jinja", ".txt", ".gitattributes"}


def want_list(tree_json):
    want = {}
    for e in json.load(open(tree_json)):
        if e["type"] != "file":
            sys.exit(f"unexpected entry type: {e}")
        p = e["path"]
        ext = os.path.splitext(p)[1] or p
        if "/" in p or ext not in ALLOWED:
            sys.exit(f"unexpected file in tree listing: {p}")
        want[p] = (e["size"], e["lfs"]["oid"] if "lfs" in e else None, e["oid"])
    return want


def hub_list(repo):
    from huggingface_hub import HfApi
    info = HfApi(token=False).model_info(repo, files_metadata=True)
    got = {}
    for s in info.siblings:
        got[s.rfilename] = (s.size, s.lfs.sha256 if s.lfs else None, s.blob_id)
    return info.sha, got


def file_hash(path, lfs, size):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    repo, tree_json, local = sys.argv[1:4]
    verify = "--verify" in sys.argv[4:]
    want = want_list(tree_json)
    total = sum(v[0] for v in want.values())
    if "--offline" in sys.argv[4:] and verify:
        print(f"offline: hashes from the saved tree listing, {len(want)} files, {total} bytes", flush=True)
    else:
        sha, got = hub_list(repo)
        print(f"hub revision {sha}: {len(got)} files; tree listing: {len(want)} files", flush=True)
        bad = [p for p in sorted(set(want) | set(got)) if want.get(p) != got.get(p)]
        if bad:
            for p in bad:
                print(f"DIFF {p}: listing {want.get(p)} hub {got.get(p)}")
            sys.exit("hub file list differs from the saved tree listing; stopping")
        print(f"file list equals the tree listing; {total} bytes", flush=True)

    if not verify:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        snapshot_download(repo_id=repo, revision=sha, local_dir=local, max_workers=2, token=False)
        print(f"download done in {time.time() - t0:.0f} s", flush=True)
        return

    nbad = nlfs = 0
    on_disk = {f for f in os.listdir(local) if f != ".cache"}
    for p in sorted(on_disk - set(want)):
        print(f"EXTRA {p}"); nbad += 1
    for p, (size, lfs, oid) in sorted(want.items()):
        path = os.path.join(local, p)
        if not os.path.isfile(path) or os.path.islink(path) or os.path.getsize(path) != size:
            print(f"BAD size/missing {p}"); nbad += 1; continue
        hx = file_hash(path, lfs, size)
        if hx != (lfs or oid):
            print(f"BAD hash {p}: {hx}"); nbad += 1
        nlfs += bool(lfs)
    print(f"verified {len(want)} files ({nlfs} LFS by SHA-256, {len(want) - nlfs} by git blob SHA-1): {nbad} bad")
    sys.exit(1 if nbad else 0)


main()
