#!/usr/bin/env python3
"""GSM8K task check against a running tools/qwen4-server (OpenAI-compatible API, standard library only).

  gsm8k_eval.py run   <problems.jsonl> <out dir> [--url http://127.0.0.1:8080] [--max-tokens 384]
  gsm8k_eval.py score <out dir>                  re-score the saved answers, print the summary, exit 1 below --gate

Greedy (temperature 0), one user message per problem, thinking as the server is set up (off by default).
Per problem the out dir gets NN.json (question, target, the model's text, the number read from it, correct,
timings); summary.json has the score. The number is read from the text as: the last "#### x", else the last
\\boxed{x}, else the last number in the text."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

INSTRUCTION = ('\n\nSolve this step by step, briefly. Then give the final answer on its own last line as '
               '"#### <number>".')
NUM = r"-?\$?\d[\d,]*(?:\.\d+)?|-?\.\d+"


def to_number(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract(text):
    """The final number of an answer and how it was found."""
    text = text.replace("\u2212", "-")
    m = re.findall(r"####\s*\**\s*(" + NUM + ")", text)
    if m:
        return to_number(m[-1]), "####"
    m = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*\\?\$?\s*(" + NUM + ")", text)
    if m:
        return to_number(m[-1]), "boxed"
    m = re.findall(NUM, text)
    if m:
        return to_number(m[-1]), "last number"
    return None, "none"


def correct(value, target):
    t = to_number(target)
    return value is not None and t is not None and abs(value - t) <= 1e-6 * max(1.0, abs(t))


def hottest():
    try:
        out = subprocess.run(["sensors", "macsmc_hwmon-isa-0000"], capture_output=True, text=True, timeout=5).stdout
        return max(float(x) for x in re.findall(r"Tp0\w+:\s*\+([\d.]+)", out))
    except Exception:
        return 0.0


def summarize(out, gate):
    rows = []
    for name in sorted(os.listdir(out)):
        if re.fullmatch(r"\d+\.json", name):
            r = json.load(open(os.path.join(out, name)))
            r["value"], r["how"] = extract(r["text"])          # always re-scored from the saved text
            r["correct"] = correct(r["value"], r["target"])
            rows.append(r)
    n_ok = sum(r["correct"] for r in rows)
    pred = sum(r["predicted_n"] for r in rows)
    pred_ms = sum(r["predicted_ms"] for r in rows)
    prom = sum(r["prompt_n"] for r in rows)
    prom_ms = sum(r["prompt_ms"] for r in rows)
    s = {
        "problems": len(rows), "correct": n_ok, "gate": gate, "pass": len(rows) >= 30 and n_ok >= gate,
        "decode_tok_s": round(1000.0 * pred / pred_ms, 2) if pred_ms else None,
        "prompt_tok_s": round(1000.0 * prom / prom_ms, 2) if prom_ms else None,
        "predicted_tokens": pred, "prompt_tokens": prom,
        "truncated": [r["index"] for r in rows if r["finish_reason"] == "length"],
        "peak_temp_c": max((r.get("temp_c", 0.0) for r in rows), default=0.0),
        "settings": rows[0].get("settings") if rows else None,
        "results": [{"index": r["index"], "target": r["target"], "value": r["value"], "how": r["how"],
                     "correct": r["correct"], "tokens": r["predicted_n"], "finish": r["finish_reason"]} for r in rows],
    }
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    wrong = ", ".join(f"#{r['index']} (got {r['value']:g}, want {r['target']})" if r["value"] is not None
                      else f"#{r['index']} (no number, want {r['target']})" for r in rows if not r["correct"])
    print(f"GSM8K: {n_ok}/{len(rows)} correct (gate {gate}); decode {s['decode_tok_s']} tok/s, prompt {s['prompt_tok_s']} tok/s; "
          f"truncated at the token limit: {len(s['truncated'])}; wrong: {wrong or 'none'}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--gate", type=int, default=24)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.cmd == "score":
        sys.exit(0 if summarize(a.paths[0], a.gate)["pass"] else 1)
    problems, out = a.paths
    os.makedirs(out, exist_ok=True)
    for line in open(problems):
        p = json.loads(line)
        while hottest() > 88.0:      # keep the machine cool
            time.sleep(20)
        body = {"messages": [{"role": "user", "content": p["question"] + INSTRUCTION}],
                "temperature": 0, "max_tokens": a.max_tokens, "stream": False, "cache_prompt": False}
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        msg = r["choices"][0]["message"]
        t = r.get("timings", {})
        text = msg.get("content") or ""
        value, how = extract(text)
        rec = {"index": p["index"], "question": p["question"], "target": p["target"], "text": text,
               "reasoning": msg.get("reasoning_content") or "", "value": value, "how": how,
               "correct": correct(value, p["target"]), "finish_reason": r["choices"][0].get("finish_reason"),
               "prompt_n": t.get("prompt_n", 0), "prompt_ms": t.get("prompt_ms", 0.0),
               "predicted_n": t.get("predicted_n", 0), "predicted_ms": t.get("predicted_ms", 0.0),
               "temp_c": hottest(), "settings": a.note, "instruction": INSTRUCTION, "max_tokens": a.max_tokens}
        json.dump(rec, open(os.path.join(out, f"{p['index']:02d}.json"), "w"), indent=1, ensure_ascii=False)
        print(f"#{p['index']:02d} {'ok   ' if rec['correct'] else 'WRONG'} got {value} want {p['target']} "
              f"({how}, {rec['predicted_n']} tokens, {rec['finish_reason']}, {rec['temp_c']:.0f} C)", flush=True)
    sys.exit(0 if summarize(out, a.gate)["pass"] else 1)


if __name__ == "__main__":
    main()
