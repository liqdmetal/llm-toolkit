"""Score raw replies with EvalPlus. Runs inside the container; see Dockerfile.

    score.py gold DIR     reference solutions must pass (checks the scorer itself)
    score.py export DIR   write problems.jsonl for code_eval.py
    score.py score DIR    score every DIR/<arm>.raw.jsonl, write DIR/<arm>.scored.json
"""
import json
import sys
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.evaluate import evaluate
from evalplus.sanitize import sanitize

SETS = {"humaneval": get_human_eval_plus, "mbpp": get_mbpp_plus}


def run(ds, problems, solutions, path):
    """EvalPlus insists on every task, so unattempted ones get an empty solution."""
    path.write_text("".join(json.dumps({"task_id": t, "solution": solutions.get(t, "")}) + "\n"
                            for t in problems), encoding="utf-8")
    result = Path(str(path).replace(".jsonl", "_eval_results.json"))
    result.unlink(missing_ok=True)
    evaluate(dataset=ds, samples=str(path), parallel=4)
    ev = json.loads(result.read_text())["eval"]
    return {t: ev[t][0]["base_status"] == ev[t][0]["plus_status"] == "pass" for t in solutions}


def main(mode, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = {ds: get() for ds, get in SETS.items()}
    if mode == "export":
        with open(out / "problems.jsonl", "w", encoding="utf-8") as fh:
            for ds, probs in data.items():
                for t, p in probs.items():
                    fh.write(json.dumps({"set": ds, "task_id": t, "prompt": p["prompt"]}) + "\n")
        return 0
    if mode == "gold":
        bad = 0
        for ds, probs in data.items():
            ok = run(ds, probs, {t: p["prompt"] + p["canonical_solution"] for t, p in probs.items()},
                     out / f"gold-{ds}.jsonl")
            fails = [t for t, v in ok.items() if not v]
            print(f"GOLD {ds}: {len(ok) - len(fails)}/{len(ok)} pass; failing: {fails}")
            bad += len(fails)
        return 1 if bad > 5 else 0
    for raw in sorted(out.glob("*.raw.jsonl")):
        arm = raw.name[: -len(".raw.jsonl")]
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
        passed = {}
        for ds, probs in data.items():
            sols = {r["task_id"]: sanitize(r["content"], probs[r["task_id"]]["entry_point"])
                    for r in rows if r["set"] == ds}
            if sols:
                passed.update(run(ds, probs, sols, out / f"{arm}.{ds}.jsonl"))
        summary = {}
        for ds in SETS:
            mine = [r for r in rows if r["set"] == ds]
            if mine:
                summary[ds] = {"tasks": len(mine), "passed": sum(passed[r["task_id"]] for r in mine),
                               "hit_token_limit": sum(r["finish_reason"] == "length" for r in mine),
                               "empty": sum(not r["content"].strip() for r in mine)}
        (out / f"{arm}.scored.json").write_text(json.dumps({"arm": arm, "summary": summary, "passed": passed}, indent=1))
        print("SCORE", arm, json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
