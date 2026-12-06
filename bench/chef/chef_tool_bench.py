"""Compare baseline and suffix serving of one checkpoint on frozen Chef tool calls.

run captures original non-streaming OpenAI responses without executing tools.
report replays the scorer offline. Pass two URLs to run for alternating pairs,
or capture each receipt separately when the same GPU must be reconfigured.

One GPU, two preconfigured launches (use the same verified weight digest):
  python chef_tool_bench.py run --baseline-url http://localhost:8801/v1 --checkpoint-id WEIGHT_DIGEST --out off.jsonl
  python chef_tool_bench.py run --suffix-url http://localhost:8801/v1 --checkpoint-id WEIGHT_DIGEST --out on.jsonl
  python chef_tool_bench.py report off.jsonl on.jsonl
For two already staged endpoints, pass both URL flags to a single run.
Bearer tokens come from CHEF_BASELINE_API_KEY / CHEF_SUFFIX_API_KEY, each
falling back to OPENAI_API_KEY. Receipts retain successful raw response bodies.
The arm names and weight digest are operator declarations. Server startup
configuration controls speculation. Wall time spans HTTP request through body
read, including errors; local grading and receipt serialization are excluded.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


FIXTURE = Path(__file__).with_name("chef_tool_cases.json")
ARMS = ("baseline", "suffix")
SYSTEM = ("You are a concise tool assistant. Use the available tools when appropriate "
          "and follow the user's requested answer format.")
SETTINGS = {
    "temperature": 0, "seed": 1234, "max_tokens": 384, "stream": False,
    "tool_choice": "auto",
    "chat_template_kwargs": {"enable_thinking": False},
}


def strict_json(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def reject(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(raw, parse_float=Decimal, object_pairs_hook=unique, parse_constant=reject)


def exact(actual, expected):
    if isinstance(expected, (int, Decimal)) and not isinstance(expected, bool):
        return type(actual) in (int, Decimal) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(exact(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


def grade(row, expected, model):
    if row["error"]:
        return row["error"]
    if row["http_status"] != 200:
        return "unexpected_http_status"
    if not isinstance(row["body"], str):
        return "response_parse_error"
    try:
        response = strict_json(row["body"])
    except ValueError:
        return "response_parse_error"
    if not isinstance(response, dict) or response.get("model") != model:
        return "wrong_or_missing_model"
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return "malformed_response"
    choice = choices[0]
    msg = choice.get("message")
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        return "malformed_message"
    targets = expected["tool_calls"]
    calls = msg.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list) or msg.get("function_call") is not None:
        return "malformed_tool_calls"
    parsed = []
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or call.get("type") != "function" or not isinstance(fn.get("name"), str):
            return "malformed_tool_call"
        if not isinstance(fn.get("arguments"), str):
            return "argument_parse_error"
        try:
            arguments = strict_json(fn["arguments"])
        except ValueError:
            return "argument_parse_error"
        if not isinstance(arguments, dict):
            return "arguments_not_object"
        parsed.append({"name": fn["name"], "arguments": arguments})
    if choice.get("finish_reason") == "length":
        return "truncated"
    if len(calls) != len(targets):
        return "unexpected_call_count"
    if targets:
        if choice.get("finish_reason") != "tool_calls":
            return "wrong_finish_reason"
        return "correct" if exact(parsed, targets) else "wrong_tool_or_arguments"
    if choice.get("finish_reason") != "stop":
        return "wrong_finish_reason"
    content = msg.get("content")
    return "correct" if isinstance(content, str) and content.strip() == expected["stripped_content"] else "wrong_text"


def draft_counts(row):
    """vLLM's optional request-scoped counters. Missing metrics stay missing."""
    if row["http_status"] != 200 or not isinstance(row["body"], str):
        return None
    try:
        metrics = strict_json(row["body"])["metrics"]["speculative_decoding"]
        counts = {k: metrics[k] for k in ("num_draft_tokens", "num_accepted_draft_tokens", "num_spec_steps")}
    except (ValueError, TypeError, KeyError):
        return None
    if not all(type(v) is int and v >= 0 for v in counts.values()):
        return None
    return counts


def plan(cases, blocks):
    for block in range(blocks):
        indices = range(len(cases)) if block % 2 == 0 else reversed(range(len(cases)))
        for i in indices:
            arms = ARMS if (i + block) % 2 == 0 else reversed(ARMS)
            for arm in arms:
                yield block + 1, cases[i], arm


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def capture(base, payload, key, timeout, opener):
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(base + "/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    start = time.perf_counter()
    status, body, error = None, None, None
    try:
        with opener.open(request, timeout=timeout) as res:
            status = res.status
            body = res.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        status, error = exc.code, f"http_{exc.code}"
        exc.close()
    except UnicodeDecodeError:
        error = "response_encoding_error"
    except (OSError, http.client.HTTPException) as exc:
        error = type(exc).__name__
    return {"elapsed_s": time.perf_counter() - start, "http_status": status, "body": body, "error": error}


def document(fixture):
    raw = fixture.read_bytes()
    doc = json.loads(raw)
    keys = [c["id"] for c in doc["cases"]]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("fixture requires unique case IDs")
    return doc, hashlib.sha256(raw).hexdigest()


def run(args):
    doc, digest = document(args.fixture)
    urls = {k: v.rstrip("/") for k in ARMS if (v := getattr(args, k + "_url"))}
    if not urls:
        raise ValueError("supply --baseline-url, --suffix-url, or both")
    for base in urls.values():
        url = urllib.parse.urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
                or url.query or url.fragment or not url.path.endswith("/v1")):
            raise ValueError("each URL must be an HTTP(S) API base ending in /v1 without credentials or a query")
    if len(set(urls.values())) < len(urls):
        raise ValueError("use distinct URLs for interleaving or capture each configuration separately")
    if args.blocks < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("blocks and timeout must be positive")
    config = {"version": 1, "fixture_sha256": digest, "model": args.model,
              "checkpoint_id": args.checkpoint_id, "settings": SETTINGS, "system": SYSTEM,
              "blocks": args.blocks, "timeout": args.timeout}
    opener = urllib.request.build_opener(NoRedirect)
    keys = {k: os.getenv(f"CHEF_{k.upper()}_API_KEY") or os.getenv("OPENAI_API_KEY") for k in urls}
    with args.out.open("x", encoding="utf-8") as out:
        def write(rec):
            out.write(json.dumps(rec, ensure_ascii=True, allow_nan=False) + "\n")
            out.flush()

        write({"kind": "header", "config": config, "arms": list(urls),
               "started_utc": datetime.now(timezone.utc).isoformat()})
        for block, case, arm in plan(doc["cases"], args.blocks):
            if arm in urls:
                payload = dict(SETTINGS, model=args.model, tools=doc["tools"],
                               messages=[{"role": "system", "content": SYSTEM}, *case["messages"]])
                row = capture(urls[arm], payload, keys[arm], args.timeout, opener)
                write(dict(row, kind="attempt", arm=arm, block=block, case=case["id"]))
        write({"kind": "complete"})


def report(paths, fixture):
    doc, digest = document(fixture)
    cases = {c["id"]: c["expected"] for c in strict_json(fixture.read_bytes())["cases"]}
    canonical, attempts, seen, modes = None, [], set(), []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            header = json.loads(next(f, "{}"))
            if header.get("kind") != "header":
                raise ValueError(f"{path.name}: missing receipt header")
            config = header["config"]
            if config["version"] != 1 or config["fixture_sha256"] != digest:
                raise ValueError(f"{path.name}: fixture or format mismatch")
            if canonical is not None and config != canonical:
                raise ValueError("receipts use different models, checkpoint identifiers, fixtures or request settings")
            canonical = config
            arms = header["arms"]
            if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
                raise ValueError("invalid receipt arm list")
            modes.append("interleaved" if len(arms) == 2 else "sequential")
            complete = False
            for line in f:
                row = json.loads(line)
                if complete:
                    raise ValueError("data after receipt footer")
                if row["kind"] == "complete":
                    complete = True
                    continue
                k = (row["block"], row["case"], row["arm"])
                if row["kind"] != "attempt" or k in seen or k[1] not in cases or k[2] not in arms:
                    raise ValueError("invalid or duplicate measured attempt")
                elapsed = row["elapsed_s"]
                if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("attempt has no valid elapsed time")
                verdict = grade(row, cases[k[1]], config["model"])
                attempts.append({"block": k[0], "case": k[1], "arm": k[2], "elapsed_s": elapsed,
                                 "verdict": verdict, "draft_counts": draft_counts(row)})
                seen.add(k)
            if not complete:
                raise ValueError(f"{path.name}: incomplete receipt")
    planned = {(b, c["id"], a) for b, c, a in plan(doc["cases"], canonical["blocks"])}
    if seen != planned:
        raise ValueError("comparison requires a completed attempt for both arms in every case and block")
    summaries = {}
    for arm in ARMS:
        rows = [r for r in attempts if r["arm"] == arm]
        counts = Counter(r["verdict"] for r in rows)
        elapsed = sum(r["elapsed_s"] for r in rows)
        measured = [r["draft_counts"] for r in rows if r["draft_counts"] is not None]
        totals = {k: sum(m[k] for m in measured) for k in measured[0]} if measured else None
        summaries[arm] = {"attempts": len(rows), "correct": counts["correct"],
                          "request_wall_s": elapsed, "correct_per_min": 60 * counts["correct"] / elapsed,
                          "verdict_counts": dict(counts), "requests_with_draft_counts": len(measured),
                          "observed_draft_totals": totals}
    return {"model": canonical["model"], "declared_checkpoint_id": canonical["checkpoint_id"],
            "pairing": modes[0], "summary": summaries, "attempts": attempts}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", required=True)
    live = actions.add_parser("run", help="capture one arm or interleave two endpoints")
    for arm in ARMS:
        live.add_argument("--" + arm + "-url", help=f"{arm} API URL ending in /v1")
    live.add_argument("--model", default="q27b-ultra-q6", help="same served model ID for both arms")
    live.add_argument("--checkpoint-id", required=True, help="operator-verified weight revision or digest, same for both arms")
    live.add_argument("--blocks", type=int, default=2)
    live.add_argument("--timeout", type=float, default=90, help="socket timeout per request, in seconds")
    live.add_argument("--out", type=Path, required=True, help="new JSONL receipt")
    offline = actions.add_parser("report", help="score complete paired receipts offline")
    offline.add_argument("receipts", type=Path, nargs="+")
    for sub in (live, offline):
        sub.add_argument("--fixture", type=Path, default=FIXTURE)
    args = p.parse_args()
    try:
        if args.action == "run":
            run(args)
        else:
            print(json.dumps(report(args.receipts, args.fixture), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, f"{p.prog}: {exc}\n")


if __name__ == "__main__":
    main()
