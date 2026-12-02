#!/usr/bin/env python
"""lane_batch.py — dispatch a list of prompts across a local vLLM lane.

WHY THIS EXISTS. MEASURED 2026-12-09 on the 3090's vLLM lane (`q27b-fast`,
128 max_tokens, 2 reps per arm):

    c=1  49.7 agg tok/s   drift 0.8%
    c=2  90.5 agg tok/s   drift 1.4%
    c=4 169.4 agg tok/s   drift 0.2%
    c=8 169.8 agg tok/s   drift 0.0%

Every effect is 4-17x its own drift, so this is a real measurement and not
noise. Four-wide work is worth ~3.4x the single-stream rate, and it SATURATES
at four: c=4 and c=8 differ by 0.2%, while the per-request rate falls from 42.4
to 31.3 tok/s. Pushing past four buys no throughput and only adds latency, so
the default here is 4 and raising it is a decision someone makes on purpose.

Bulk work on this fleet — summarising, classifying, reviewing — went out one
prompt at a time and therefore ran at roughly a third of what the card can do.
That is what this module fixes.

RULES THIS KEEPS
  * The key comes from the environment and is never written to a receipt.
  * Results come back in INPUT ORDER. Threads finish in whatever order the
    server schedules them, and a caller zipping prompts to answers would
    silently pair the wrong text with the wrong prompt.
  * A failed request keeps its slot. Returning a shorter list would shift every
    later answer onto an earlier prompt — and dropping it entirely would let a
    batch report "all answered" while an item was never sent. A failure is a
    failure in position, not an absence.

MEASURED AGAIN 2026-12-02 on the 5090 lane (`q27b-int4`, 262,144, CUDA graphs,
nvfp4 KV), 40 distinct mixed jobs per arm - JSON extraction, arithmetic, 4k-token
context recall and a tool call - with one synthetic streaming chat probe running
throughout so the interactive latency was measured under load:

    width  valid jobs/min  p95 bulk  p95 probe TTFT  decode s/token
      4          140.9       4.88 s      0.81 s          0.0258
      8          301.0       2.90 s      0.93 s          0.0353
     16          341.6       5.79 s      1.98 s          0.1704

Four is the wrong default on this hardware: 4 -> 8 doubles throughput AND halves
p95 latency. 8 -> 16 buys only +13.5% throughput while doubling both p95 latency
and probe TTFT, and per-stream decode collapses from 0.035 to 0.170 s/token. Eight
is the knee, so that is the default. Receipts: comms-lane/receipts/
mixed-client-5090-q27b-int4-{raw,summary}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request

#: Measured saturation point. See the module docstring for the numbers.
DEFAULT_CONCURRENCY = 8

LANE_URL_ENV_PREFIX = "BENCH_LANE_URL_"
LANE_KEY_ENV_PREFIX = "BENCH_LANE_KEY_"


def lane_env_name(lane_name, prefix):
    """`l3090-vllm` -> `BENCH_LANE_URL_L3090_VLLM`."""
    return prefix + lane_name.upper().replace("-", "_")


def _post(url, payload, api_key=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def one(base, model, prompt, api_key=None, max_tokens=512, timeout=300):
    """One completion, with absent counts kept absent rather than zeroed."""
    d = _post(base.rstrip("/") + "/v1/chat/completions",
              {"model": model,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0},
              api_key=api_key, timeout=timeout)
    usage = d.get("usage") or {}
    choice = (d.get("choices") or [{}])[0] or {}
    msg = choice.get("message") or {}
    content = msg.get("content")
    return {
        # None, never 0: a server that reports no count did not generate zero.
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "content": content if isinstance(content, str) else None,
        "finish_reason": choice.get("finish_reason"),
        "reasoning_chars": (len(msg["reasoning_content"])
                            if isinstance(msg.get("reasoning_content"), str)
                            else None),
    }


def dispatch(prompts, base, model, api_key=None,
             concurrency=DEFAULT_CONCURRENCY, max_tokens=512, timeout=300):
    """Run `prompts` `concurrency` at a time. Results align 1:1 with inputs."""
    slots = [None] * len(prompts)
    gate = threading.Semaphore(concurrency)

    def worker(i, prompt):
        with gate:
            try:
                slots[i] = one(base, model, prompt, api_key=api_key,
                               max_tokens=max_tokens, timeout=timeout)
            except urllib.error.HTTPError as exc:
                slots[i] = {"error": f"HTTP {exc.code}",
                            "body": exc.read().decode("utf-8", "replace")[:200]}
            except Exception as exc:                   # noqa: BLE001
                slots[i] = {"error": f"{type(exc).__name__}: {exc}"}

    started = time.time()
    threads = [threading.Thread(target=worker, args=(i, p))
               for i, p in enumerate(prompts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - started

    ok = [s for s in slots if s and not s.get("error")]
    counted = [s for s in ok if s.get("completion_tokens") is not None]
    total = sum(s["completion_tokens"] for s in counted)
    answered = sum(1 for s in ok if s.get("content"))
    return {
        "results": slots,
        "concurrency": concurrency,
        "requests": len(prompts),
        "wall_s": wall,
        "ok": len(ok),
        "failed": len(prompts) - len(ok),
        # Requests the server answered without reporting a token count: real
        # successes whose tokens cannot be summed, so a total that ignored this
        # would understate the work done.
        "uncounted": len(ok) - len(counted),
        "answered": answered,
        # A rate is only a rate over requests that reported counts.
        "agg_tok_s": (total / wall) if (wall and counted) else None,
        "total_tokens": total if counted else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", default="l3090-vllm")
    ap.add_argument("--base", default="")
    ap.add_argument("--model", default="q27b-fast")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prompts", help="file with one prompt per line")
    ap.add_argument("--out")
    args = ap.parse_args()

    base = (args.base or os.environ.get(
        lane_env_name(args.lane, LANE_URL_ENV_PREFIX)) or "").rstrip("/")
    if not base:
        ap.error("no --base and no %s set"
                 % lane_env_name(args.lane, LANE_URL_ENV_PREFIX))
    api_key = (os.environ.get(
        lane_env_name(args.lane, LANE_KEY_ENV_PREFIX)) or "").strip() or None
    with open(args.prompts, encoding="utf-8") as fh:
        prompts = [ln.strip() for ln in fh if ln.strip()]

    out = dispatch(prompts, base, args.model, api_key=api_key,
                   concurrency=args.concurrency, max_tokens=args.max_tokens)
    summary = {k: v for k, v in out.items() if k != "results"}
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("wrote " + args.out)


if __name__ == "__main__":
    main()
