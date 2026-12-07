#!/usr/bin/env python3
"""HumanEval pass@1 against an OpenAI-compatible lane: generate, then score.

    python3 humaneval_score.py gen   --url http://127.0.0.1:18451/v1 --model M \
        --problems HumanEval.jsonl.gz --out he.json
    python3 humaneval_score.py score --problems HumanEval.jsonl.gz he.json

Scoring runs   PROMPT + "pass" + EXTRACTED CODE + TESTS + check(entry_point).

The prompt stays in the program on purpose. Several problems define helpers or
imports there (HumanEval/10 `is_palindrome`, /38 `encode_cyclic`, /115 `math`)
and a model that answers with only the asked function relies on them. MEASURED
2026-12-07 on Dark-Frost (5090): a scorer that ran the extracted code alone
reported 147/164 = 89.6%; with the prompt kept, the same completions score
154/164 = 93.9%. The code the model wrote is defined after the prompt's stub, so
it wins.

Scoring EXECUTES MODEL-WRITTEN CODE. Each problem runs in its own subprocess in a
temporary directory with a timeout, which bounds a hang, not a hostile program:
run it on a box where that is acceptable.
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

SYSTEM = ("Complete the Python function. Reply with the full function in one ```python "
          "code block. Use only ASCII in code.")


def load_problems(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def extract(text):
    """The code block most likely to hold the solution; tolerates a fence cut off by
    the token cap."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=lambda b: ("def " in b, len(b)))
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", text, re.S)
    return m.group(1) if m else text


def program(problem, completion):
    return (problem["prompt"] + "\n    pass\n\n" + extract(completion) + "\n\n"
            + problem["test"] + "\ncheck(%s)\n" % problem["entry_point"])


def run_one(src, timeout=15):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        last = (r.stderr.strip().splitlines() or [""])[-1]
        return r.returncode == 0, last[:160]


def gen(a):
    out = []
    for i, p in enumerate(load_problems(a.problems)):
        body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": p["prompt"]}]}
        req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        msg = d["choices"][0]["message"]
        out.append({"task_id": p["task_id"], "completion": msg.get("content") or "",
                    "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
                    "finish_reason": d["choices"][0].get("finish_reason"),
                    "secs": round(time.time() - t0, 2)})
        if i % 20 == 0:
            print("%d done" % i, flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


def score(a):
    probs = {p["task_id"]: p for p in load_problems(a.problems)}
    rows = json.load(open(a.completions, encoding="utf-8"))
    passed, fails = 0, []
    for r in rows:
        ok, err = run_one(program(probs[r["task_id"]], r["completion"]))
        passed += ok
        if not ok:
            fails.append({"task_id": r["task_id"], "error": err,
                          "capped": r.get("finish_reason") == "length"})
    res = {"test": "humaneval", "cases": len(rows), "passed": passed,
           "score": "%d/%d" % (passed, len(rows)),
           "pass_at_1": round(100.0 * passed / len(rows), 1) if rows else None, "fails": fails}
    print(json.dumps({k: v for k, v in res.items() if k != "fails"}))
    for f in fails:
        print("  %s%s %s" % (f["task_id"], " [token cap]" if f["capped"] else "", f["error"]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--url", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--problems", required=True)
    g.add_argument("--max-tokens", type=int, default=1500)
    g.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy (the published number); >0 samples, so repeat the run")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--problems", required=True)
    s.add_argument("completions")
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else score(a)


if __name__ == "__main__":
    main()
