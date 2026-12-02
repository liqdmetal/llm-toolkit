#!/usr/bin/env python3
"""IFEval (first N prompts) + MMLU-Pro (first N, 0-shot) against any OpenAI-compatible endpoint.

lm-eval 0.4.13's own async client dies with `Session is closed` on this stack, but it
vendors Google's IFEval checks, so the grading here is the official code and only the
transport is ours. Identical prompts, decoding, and grading for every arm; the endpoint
is the only thing that changes between models.

Thinking is suppressed per request (`chat_template_kwargs.enable_thinking=false`), which
vLLM honours and llama-server passes through with --jinja. Both arms therefore answer
directly instead of burning the token budget on a reasoning block that the grader would
have to strip.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from datasets import load_dataset
from lm_eval.tasks.ifeval.utils import (
    test_instruction_following_loose,
    test_instruction_following_strict,
)

NO_THINK = {"reasoning_effort": "low"}


def chat(base_url, model, prompt, max_tokens, key, retries=3):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
        "chat_template_kwargs": NO_THINK,
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(base_url, json=body, timeout=1800,
                              headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            d = r.json()
            return d["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001 - retried, then surfaced
            last = exc
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"chat failed: {last!r}")


class Doc:
    """The checks reach for attribute access (inp.prompt, inp.kwargs), not dict keys."""

    def __init__(self, row):
        self.prompt = row["prompt"]
        self.instruction_id_list = row["instruction_id_list"]
        self.kwargs = row["kwargs"]


def clean(text: str) -> str:
    """Drop a leading think marker / block; constraints must apply to the answer only."""
    t = text
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    t = t.replace(" thinking", "").replace(" response", "")
    if "Thinking Process:" in t:
        t = t.split("Thinking Process:", 1)[0]
    return t.strip()


def run_ifeval(args, key):
    ds = load_dataset("google/IFEval", split="train").select(range(args.n_ifeval))
    rows = [dict(d) for d in ds]
    print(f"ifeval: {len(rows)} prompts", flush=True)

    def one(row):
        out = clean(chat(args.base_url, args.model, row["prompt"], 1536, key))
        doc = Doc(row)
        s = test_instruction_following_strict(doc, out)
        lo = test_instruction_following_loose(doc, out)
        return {
            "key": row["key"],
            "strict_follow": bool(s.follow_all_instructions),
            "loose_follow": bool(lo.follow_all_instructions),
            "strict_inst": sum(s.follow_instruction_list) / len(s.follow_instruction_list),
            "loose_inst": sum(lo.follow_instruction_list) / len(lo.follow_instruction_list),
            "n_inst": len(row["instruction_id_list"]),
            "output": out[:400],
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        res = list(ex.map(one, rows))
    wall = time.time() - t0
    n = len(res)
    summary = {
        "task": "ifeval",
        "n": n,
        "prompt_level_strict": sum(r["strict_follow"] for r in res) / n,
        "inst_level_strict": sum(r["strict_inst"] for r in res) / n,
        "prompt_level_loose": sum(r["loose_follow"] for r in res) / n,
        "inst_level_loose": sum(r["loose_inst"] for r in res) / n,
        "wall_seconds": round(wall, 1),
    }
    return summary, res


MMLU_PROMPT = """The following are multiple choice questions (with answers) about {category}.

Question: {question}
Options:
{options}
Answer with the single letter of the correct option, and nothing else."""

LETTER = re.compile(r"\b([A-J])\b")


def extract_letter(text):
    hits = LETTER.findall(text.strip())
    return hits[-1] if hits else None


def run_mmlu(args, key):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test").select(range(args.n_mmlu))
    rows = [dict(d) for d in ds]
    print(f"mmlu_pro: {len(rows)} questions, categories={sorted({r['category'] for r in rows})[:6]}...", flush=True)

    def one(row):
        options = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(row["options"]))
        prompt = MMLU_PROMPT.format(category=row["category"], question=row["question"], options=options)
        out = clean(chat(args.base_url, args.model, prompt, 512, key))
        got = extract_letter(out)
        return {
            "question_id": row["question_id"],
            "category": row["category"],
            "gold": row["answer"],
            "parsed": got,
            "correct": got == row["answer"],
            "output": out[:300],
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        res = list(ex.map(one, rows))
    wall = time.time() - t0
    n = len(res)
    summary = {
        "task": "mmlu_pro",
        "n": n,
        "acc": sum(r["correct"] for r in res) / n,
        "parsed_rate": sum(r["parsed"] is not None for r in res) / n,
        "wall_seconds": round(wall, 1),
    }
    return summary, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="q27b-int4")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ifeval", type=int, default=200)
    ap.add_argument("--n-mmlu", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--key-file", default="/etc/llama-5090.keys")
    ap.add_argument("--only", choices=("ifeval", "mmlu_pro"), default=None)
    args = ap.parse_args()
    key = open(args.key_file).readline().strip()

    out = {"tag": args.tag, "model": args.model, "base_url": "(redacted)", "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.only in (None, "ifeval"):
        s, rows = run_ifeval(args, key)
        out["ifeval"] = s
        with open(f"{args.out}/ifeval-{args.tag}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps(s), flush=True)
    if args.only in (None, "mmlu_pro"):
        s, rows = run_mmlu(args, key)
        out["mmlu_pro"] = s
        with open(f"{args.out}/mmlu_pro-{args.tag}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps(s), flush=True)
    with open(f"{args.out}/summary-{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", f"{args.out}/summary-{args.tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
