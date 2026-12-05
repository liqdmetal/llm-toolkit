"""Regrade the portable 5090 response records with Python 3 and no dependencies.

C1 sums individual request durations. C4 sums the outer client wall time of
each concurrent block. Copy scores strip surrounding whitespace. Server counters
span the warmup, serial Chef calls and repeated copy. They exclude C4 and the
natural/numbered generation supplement. A dash means that data was unavailable.
"""
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def strict_json(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_float=Decimal,
                      parse_constant=invalid)


def same_value(actual, expected):
    if type(expected) in (int, Decimal):
        return type(actual) in (int, Decimal) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_value(actual[key], expected[key]) for key in expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_value(a, b) for a, b in zip(actual, expected))
    return actual == expected


def correct_chef(row, expected, model):
    if row["error"] or row["http_status"] != 200 or row["model"] != model:
        return False
    choices = row["choices"]
    if len(choices) != 1:
        return False
    choice = choices[0]
    message = choice["message"]
    if message["role"] != "assistant" or message.get("function_call") is not None:
        return False
    calls = message.get("tool_calls")
    calls = [] if calls is None else calls
    targets = expected["tool_calls"]
    if not isinstance(calls, list) or len(calls) != len(targets):
        return False
    if not targets:
        return (choice["finish_reason"] == "stop" and isinstance(message["content"], str)
                and message["content"].strip() == expected["stripped_content"])
    if choice["finish_reason"] != "tool_calls":
        return False
    try:
        for call, target in zip(calls, targets):
            function = call["function"]
            if (call["type"] != "function" or function["name"] != target["name"]
                    or not same_value(strict_json(function["arguments"]), target["arguments"])):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def chef_score(blocks, targets, model):
    if not blocks:
        return "-"
    wall = 0.0
    correct = total = 0
    for block in blocks:
        rows = block["rows"]
        if Counter(row["case"] for row in rows) != Counter(targets.keys()):
            raise ValueError("incomplete or duplicate Chef case in block")
        wall += (block["outer_wall_s"] if "outer_wall_s" in block
                 else sum(row["elapsed_s"] for row in rows))
        correct += sum(correct_chef(row, targets[row["case"]], model) for row in rows)
        total += len(rows)
    return f"{correct}/{total} ({60 * correct / wall:.2f}/min)"


def copy_score(rows, answer, model):
    if not rows:
        return "-"
    count = sum(row.get("model") == model and row.get("finish_reason") == "stop"
                and isinstance(row.get("content"), str) and row["content"].strip() == answer
                for row in rows)
    return f"{count}/{len(rows)}"


def main():
    fixture = (ROOT / "chef_tool_cases.json").read_bytes()
    digest = hashlib.sha256(fixture).hexdigest()
    targets = {item["id"]: item["expected"] for item in strict_json(fixture)["cases"]}
    text_cases = json.loads((ROOT / "copy_and_generation_cases.json").read_text(encoding="utf-8"))
    print("Run | Chef c1 | Chef c4 | 20-phrase exact | Numbered exact | Accepted/drafted (control window)")
    for path in sorted((ROOT / "records").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["config"]["fixture_sha256"] != digest:
            raise ValueError(f"fixture fingerprint differs for {path.name}")
        model = run["config"]["model"]
        serial = chef_score(run["chef_c1"], targets, model)
        parallel = chef_score(run["chef_c4"], targets, model)
        repeated = copy_score(run["repeated_copy"], text_cases["repeated_copy"]["answer"], model)
        numbered_rows = [r for r in run["generation_c1"] if r["case"] == "numbered_copy"]
        numbered = copy_score(numbered_rows, text_cases["numbered_copy"]["answer"], model)
        snapshots = run["draft_counter_snapshots"]
        before, after = snapshots["before"], snapshots["after"]
        fields = ("spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total")
        counts = "/".join(str(after[k] - before[k]) for k in fields) if all(
            k in before and k in after for k in fields) else "-"
        print(f"{path.stem} | {serial} | {parallel} | {repeated} | {numbered} | {counts}")


if __name__ == "__main__":
    main()
