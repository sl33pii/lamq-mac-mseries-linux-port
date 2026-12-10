"""Write the first N problems of the GSM8K test split as JSONL (question, answer, target).
gsm8k_first.py <test parquet of openai/gsm8k, config main> <out.jsonl> [N=30]
Run with a Python that has pyarrow, with -I."""
import json
import sys

import pyarrow.parquet as pq

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
rows = pq.read_table(src, columns=["question", "answer"]).slice(0, n).to_pylist()
with open(dst, "w") as f:
    for i, r in enumerate(rows):
        target = r["answer"].split("####")[-1].strip().replace(",", "")
        f.write(json.dumps({"index": i, "question": r["question"], "answer": r["answer"], "target": target}, ensure_ascii=False) + "\n")
print(f"{len(rows)} problems -> {dst}")
