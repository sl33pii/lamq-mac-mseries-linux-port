#!/usr/bin/env python3
"""Cut a text file to an exact number of tokens of a model: mk_prompt.py <llama-tokenize> <model.gguf> <text> <n_tokens> <out>

The count includes the BOS token that llama-completion adds, if the model has one."""
import subprocess, sys

tokenize, model, src, want, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
words = list(open(src, encoding="utf-8").read())  # characters

def count(n):
    text = "".join(words[:n]).rstrip()
    open(out, "w", encoding="utf-8").write(text)
    r = subprocess.run([tokenize, "-m", model, "-f", out, "--show-count", "--log-disable"], capture_output=True, text=True, errors="replace", check=True)
    for line in r.stdout.splitlines():
        if line.startswith("Total number of tokens:"):
            return int(line.split(":")[1])
    raise SystemExit("no token count in the output of llama-tokenize")

lo, hi = 1, len(words)
if count(hi) < want:
    raise SystemExit(f"{src} has only {count(hi)} tokens")
while lo < hi:
    mid = (lo + hi) // 2
    if count(mid) < want:
        lo = mid + 1
    else:
        hi = mid
n = count(lo)
print(f"{out}: {lo} characters, {n} tokens")
if n != want:
    raise SystemExit(f"cannot hit {want} tokens exactly (got {n}); change the text")
