"""Greedy decode must not depend on what else is in the batch. Here it does.

THE MEASUREMENT THIS FILE EXISTS TO REPEAT
------------------------------------------
At temperature 0 the argmax is a function of the logits, so the same prompt must
produce the same tokens EVERY time. On the 5080 vLLM endpoint it does -- until a
second request is in flight. MEASURED 2026-11-29 on Qwen2.5-0.5B-Instruct bf16,
vLLM 0.34.0, turbo (torch.compile + FULL_AND_PIECEWISE graphs):

    concurrency 1, sequential   4 runs -> 1 distinct output   INVARIANT
    concurrency 1, via a pool   4 runs -> 1 distinct output   INVARIANT
    concurrency 2               8 runs -> 2 distinct outputs  DIVERGENT
    concurrency 4               8 runs -> 2 distinct outputs  DIVERGENT
    concurrency 8               8 runs -> 2 distinct outputs  DIVERGENT
    concurrency 16              8 runs -> 2 distinct outputs  DIVERGENT

Reproduced in three independent trials at concurrency 8, each 2 distinct of 8.
The divergence is NOT random garbage: at the first differing position the chosen
token differs by 0.028 and 0.033 NATS of logprob. Those are near-ties, and a
near-tie is exactly what a changed floating-point summation order can flip -- a
different batch shape selects a different kernel and a different reduction order.

WHY THIS IS THE "INTERMITTENT GARBLE" EXPLANATION, AND WHY IT IS NOT A FIX
------------------------------------------------------------------------
It explains the shape of every report this lab collected: identical prompt,
identical params, sometimes clean and sometimes not, never reproducible in a solo
probe. Solo probes ARE invariant -- that is the measurement above, not an
assumption. So a harness that replays one request at a time cannot see this, and
every seeded synthetic reproduction attempt in this lab used exactly that shape.

It does NOT mean the service is broken or that text is corrupt. A 0.03-nat flip
produces a different but fluent continuation. What it means is that
"byte-identical repeat" is NOT a property this endpoint has under concurrency, so
no determinism claim may be made for a concurrent path, and a garble report must
be judged on the STRUCTURAL signatures (vllm_canary.tag), never on "it differs
from the last time".

THE MITIGATION IS AN ENGINE FEATURE, NOT A FLAG: a deterministic server needs
batch-invariant kernels (a fixed reduction order regardless of batch shape). This
tool MEASURES the property; it does not claim to restore it.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_PROMPT = ("Explain in four sentences why sender authentication matters, "
                  "then stop.")

#: A gap below this many nats is a near-tie: the argmax race a changed reduction
#: order flips. At temperature 0 a LARGE gap would be a different and much worse
#: finding -- a token that was not the argmax at all.
NEAR_TIE_NATS = 0.1


def one(base_url: str, model: str, prompt: str, max_tokens: int,
        timeout: float) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0.0,
               "logprobs": True, "top_logprobs": 5}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    entries = (choice.get("logprobs") or {}).get("content") or []
    return {
        "text": (choice.get("message") or {}).get("content"),
        "tokens": [entry.get("token") for entry in entries],
        "logprobs": [entry.get("logprob") for entry in entries
                     if isinstance(entry.get("logprob"), (int, float))],
    }


def first_divergence(reference: list[str], other: list[str]) -> int | None:
    """Index of the first position where two token sequences differ."""
    for index in range(min(len(reference), len(other))):
        if reference[index] != other[index]:
            return index
    return None


def compare(reference: dict, others: list[dict]) -> dict:
    """How many distinct sequences, and where the first one departs.

    `invariant` is true only when every result matches the reference TOKEN FOR
    TOKEN. Comparing text would be weaker: two different token sequences can
    detokenise to the same string, and the token identity is the engine's output.
    """
    reference_tokens = tuple(reference["tokens"])
    sequences = {tuple(other["tokens"]) for other in others}
    departures = []
    for other in others:
        index = first_divergence(reference["tokens"], other["tokens"])
        if index is None:
            continue
        departure = {"at": index, "reference_token": reference["tokens"][index],
                     "other_token": other["tokens"][index]}
        if index < len(reference["logprobs"]) and index < len(other["logprobs"]):
            gap = abs(reference["logprobs"][index] - other["logprobs"][index])
            departure["logprob_gap_nats"] = round(gap, 4)
            departure["near_tie"] = gap < NEAR_TIE_NATS
        departures.append(departure)
    return {
        "reference_tokens": list(reference_tokens),
        "distinct_sequences": len(sequences | {reference_tokens}),
        "invariant": sequences <= {reference_tokens},
        "departures": departures,
        "all_departures_are_near_ties": (all(d.get("near_tie") for d in departures)
                                         if departures else None),
    }


def sweep(base_url: str, model: str, prompt: str, max_tokens: int,
          levels: tuple[int, ...], timeout: float) -> dict:
    """Reference at concurrency 1, then the same prompt at each level."""
    reference = one(base_url, model, prompt, max_tokens, timeout)
    results = {}
    for level in levels:
        with ThreadPoolExecutor(max_workers=level) as pool:
            batch = list(pool.map(
                lambda _: one(base_url, model, prompt, max_tokens, timeout),
                range(max(level, 2))))
        results[level] = compare(reference, batch)
    return {"reference": reference["tokens"][:12], "levels": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure whether greedy decode is batch-invariant.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--levels", default="1,2,4,8")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    levels = tuple(int(x) for x in args.levels.split(",") if x.strip())
    result = sweep(args.base_url, args.model, args.prompt, args.max_tokens,
                   levels, args.timeout)

    print("  reference (concurrency 1) tokens: %s" % result["reference"])
    print()
    print("  %-11s %-9s %-9s %s"
          % ("concurrency", "distinct", "verdict", "first departure"))
    for level, report in result["levels"].items():
        verdict = "INVARIANT" if report["invariant"] else "DIVERGENT"
        detail = ""
        if report["departures"]:
            first = report["departures"][0]
            gap = first.get("logprob_gap_nats")
            detail = "%r -> %r at %d%s" % (
                first["reference_token"], first["other_token"], first["at"],
                (", gap %.4f nats%s"
                 % (gap, " (near-tie)" if first.get("near_tie") else ""))
                if gap is not None else "")
        print("  %-11d %-9d %-9s %s"
              % (level, report["distinct_sequences"], verdict, detail))

    divergent = [level for level, r in result["levels"].items() if not r["invariant"]]
    print()
    if divergent:
        print("  BATCH-VARIANCE MEASURED at concurrency %s." % divergent)
        print("  Consequence: no determinism claim may be made for a concurrent")
        print("  path, and a garble report must be judged on structural")
        print("  signatures, never on 'the output differs from last time'.")
    else:
        print("  Greedy decode was batch-invariant at every level tested.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
