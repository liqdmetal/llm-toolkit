#!/usr/bin/env python3
"""Issue one copy/generation case against a live endpoint and record the
sampling configuration alongside the response.

Exists because the 2026-12-04 records carry model and checkpoint id but no
sampling settings, which is why a 20-vs-21 phrase difference between vLLM and
llama.cpp cannot be attributed from the stored evidence.

Each run appends one JSON line containing the exact payload sent, the response
text, finish reason, usage, and speculative-decoding counters when the server
reports them.

Usage:
  python spec_probe.py --endpoint http://192.168.1.124:8082/v1 \
      --model q27b-fast --arm vllm-greedy --out records/probe.jsonl [--repeats 3]
"""
import argparse
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent / "results" / "5090-spec-2026-12-04"
CASES = ROOT / "copy_and_generation_cases.json"

SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "seed": 1234,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--case", default="repeated_copy")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    case = cases[args.case]
    prompt = case["prompt"]
    answer = case.get("answer", "")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for i in range(args.repeats):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **SAMPLING,
        }
        req = urllib.request.Request(
            args.endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        rec = {"arm": args.arm, "case": args.case, "endpoint": args.endpoint,
               "model": args.model, "sampling": SAMPLING, "max_tokens": args.max_tokens,
               "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest()}
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.load(resp)
            ch = d["choices"][0]
            content = (ch.get("message") or {}).get("content") or ""
            rec.update({
                "http_status": 200,
                "finish_reason": ch.get("finish_reason"),
                "content": content,
                "exact_match": content.strip() == answer.strip(),
                "phrase_count": content.count("amber cobalt maple 17 blue cedar"),
                "usage": d.get("usage"),
                "speculative_decoding": d.get("speculative_decoding"),
            })
        except Exception as exc:
            rec.update({"http_status": None, "error": str(exc)[:200]})
        rec["elapsed_s"] = round(time.perf_counter() - t0, 4)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{args.repeats}] phrases={rec.get('phrase_count')} "
              f"match={rec.get('exact_match')} finish={rec.get('finish_reason')} "
              f"{rec['elapsed_s']}s")


if __name__ == "__main__":
    main()
