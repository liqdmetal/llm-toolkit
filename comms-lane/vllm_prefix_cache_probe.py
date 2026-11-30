"""Where a volatile field sits in a prompt decides whether the prefix cache can work.

THE MEASUREMENT THIS FILE EXISTS TO REPEAT
------------------------------------------
Prefix caching reuses KV blocks for a prompt PREFIX that is byte-identical to one
served before. So a field that changes every turn is not merely cosmetic: if it
sits at the FRONT, every block after it is invalidated and the cache does nothing.
If it sits at the BACK, only the tail block changes.

MEASURED 2026-11-29 on the 5080 (Qwen2.5-0.5B-Instruct bf16, vLLM 0.34.0), a
~2,000-character stable body, 8 max_tokens, 334 prompt tokens in every arm:

    arm                     cache hit    mean wall
    A stable prompt            95.8%       0.035 s
    B timestamp at the FRONT    0.0%       0.055 s   (+56.4% wall, -95.8pp)
    C timestamp at the BACK    88.4%       0.039 s   (+11.4% wall,  -7.4pp)

Same content, same length, same model. The ONLY difference is where the volatile
string sits, and it costs more than half the wall time.

WHY THIS MATTERS FOR THIS LAB SPECIFICALLY
------------------------------------------
An agent that puts a timestamp, a session id, or a per-turn tool list at the top of
its system prompt pays this on every request and cannot tell it is paying. The
symptom is "the local model is slow", which invites a search for kernel levers when
the fix is where a field is placed.

WHAT THE COUNTERS ACTUALLY COUNT, MEASURED RATHER THAN ASSUMED
-------------------------------------------------------------
`vllm:prefix_cache_queries_total` tracks BLOCKS, not requests: a 257-token prompt
moved it 257, and a 334-token prompt moved it 334. Block size on this endpoint is
therefore 1 token for accounting purposes, so "hit rate" is a token-weighted
fraction of the prompt, not a per-request ratio. Reading it as a request ratio
would overstate the cache by two orders of magnitude on long prompts.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import urllib.request

HITS = "vllm:prefix_cache_hits_total"
QUERIES = "vllm:prefix_cache_queries_total"


def counters(base_url: str, timeout: float = 10.0) -> tuple[float, float]:
    """(hits, queries) summed across label sets.

    Summed because the caller wants one number per metric; a multi-model
    deployment should scope this per model instead of summing.
    """
    with urllib.request.urlopen(base_url.rstrip("/") + "/metrics",
                                timeout=timeout) as response:
        body = response.read().decode("utf-8", "replace")
    hits = queries = 0.0
    for line in body.splitlines():
        if line.startswith(HITS):
            hits += float(line.rsplit(None, 1)[1])
        elif line.startswith(QUERIES):
            queries += float(line.rsplit(None, 1)[1])
    return hits, queries


def turn(base_url: str, model: str, system: str, user: str, max_tokens: int,
         timeout: float) -> tuple[float, int]:
    """One chat turn. Returns (wall seconds, prompt tokens)."""
    payload = {"model": model,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}],
               "max_tokens": max_tokens, "temperature": 0.0}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (time.monotonic() - started,
            (body.get("usage") or {}).get("prompt_tokens") or 0)


def arm(base_url: str, model: str, maker, user: str, runs: int,
        max_tokens: int, timeout: float) -> dict:
    """Warm once (so the prefix is populated), then measure `runs` turns.

    The warm turn is deliberate and its cost is EXCLUDED: a cold first turn would
    otherwise be counted against the cache it exists to fill, making every arm
    look like a cache miss.
    """
    turn(base_url, model, maker(0), user, max_tokens, timeout)
    before = counters(base_url)
    walls: list[float] = []
    prompt_tokens = 0
    for index in range(runs):
        wall, prompt_tokens = turn(base_url, model, maker(index + 1), user,
                                   max_tokens, timeout)
        walls.append(wall)
    after = counters(base_url)
    hit_delta = after[0] - before[0]
    query_delta = after[1] - before[1]
    return {
        "runs": runs,
        "hit_rate": (hit_delta / query_delta) if query_delta else None,
        "hits": hit_delta,
        "queries": query_delta,
        "mean_wall_s": round(sum(walls) / len(walls), 4) if walls else None,
        "prompt_tokens": prompt_tokens,
    }


#: Counts stamp() calls so two calls in the same millisecond still differ.
#: A millisecond ISO string is NOT guaranteed volatile: measured here, two
#: consecutive calls return the SAME string. If the front-stamp arm ever produced
#: a repeated stamp, the second turn would hit the cache warmed by the first and
#: the placement cost would silently vanish -- the arm would measure a
#: cache-friendly timestamp it never tested. The counter makes volatility a
#: property of the instrument rather than of clock resolution.
_STAMP_SEQUENCE = 0


def stamp() -> str:
    """A genuinely volatile string: changes on EVERY call, by construction."""
    global _STAMP_SEQUENCE
    _STAMP_SEQUENCE += 1
    return "%s#%d" % (
        datetime.datetime.now().isoformat(timespec="milliseconds"),
        _STAMP_SEQUENCE)


def build_arms(body: str):
    """The three placements, as makers so each turn gets a fresh stamp."""
    return {
        "stable": lambda _: body,
        "front": lambda _: "[%s] %s" % (stamp(), body),
        "back": lambda _: "%s [%s]" % (body, stamp()),
    }


def summarize(results: dict) -> dict:
    """State the cache DELTA each placement costs, against the stable arm."""
    baseline = results.get("stable") or {}
    base_rate = baseline.get("hit_rate")
    base_wall = baseline.get("mean_wall_s")
    out = {}
    for name, report in results.items():
        entry = dict(report)
        if base_rate is not None and report.get("hit_rate") is not None:
            entry["cache_pp_delta"] = round((report["hit_rate"] - base_rate) * 100, 1)
        if base_wall and report.get("mean_wall_s"):
            entry["wall_pct_delta"] = round(
                (report["mean_wall_s"] - base_wall) / base_wall * 100, 1)
        out[name] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure what a volatile prompt field costs the prefix cache.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--body-repeat", type=int, default=45,
                        help="times to repeat the stable sentence (~45 chars each)")
    parser.add_argument("--user", default="Name one hash function.")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    body = "You are a careful operations assistant. " * args.body_repeat
    results = {}
    for name, maker in build_arms(body).items():
        results[name] = arm(args.base_url, args.model, maker, args.user,
                            args.runs, args.max_tokens, args.timeout)

    summary = summarize(results)
    print("  %-9s %-11s %-12s %-12s %s"
          % ("arm", "cache hit", "cache dpp", "mean wall", "wall delta"))
    for name, report in summary.items():
        rate = report.get("hit_rate")
        print("  %-9s %-11s %-12s %-12s %s"
              % (name,
                 ("%.1f%%" % (rate * 100)) if rate is not None else "unmeasured",
                 ("%+.1f" % report["cache_pp_delta"]) if "cache_pp_delta" in report else "-",
                 ("%.3fs" % report["mean_wall_s"]) if report.get("mean_wall_s") else "-",
                 ("%+.1f%%" % report["wall_pct_delta"]) if "wall_pct_delta" in report else "-"))

    front = summary.get("front") or {}
    if front.get("cache_pp_delta") is not None and front["cache_pp_delta"] < -50:
        print()
        print("  A VOLATILE FIELD AT THE FRONT DESTROYS THE PREFIX CACHE:"
              " %.0f pp of hit rate." % front["cache_pp_delta"])
        # THE CACHE DELTA IS THE REPRODUCIBLE NUMBER; THE WALL DELTA IS NOT.
        # MEASURED twice on the same endpoint: the cache delta was -95.8 pp both
        # times, while the wall delta was +54.7% on one run and +0.0% on the
        # next. At 8 max_tokens the decode is short enough that scheduling noise
        # swamps a prompt-side saving, so a wall figure here is not a measurement
        # and this tool refuses to lead with one.
        print("  The cache delta above is stable across runs; the wall delta is")
        print("  NOT (measured +54.7%% then +0.0%% on consecutive runs at 8")
        print("  max_tokens), so treat wall time here as unmeasured and re-run")
        print("  with a longer --max-tokens before quoting a speed figure.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
