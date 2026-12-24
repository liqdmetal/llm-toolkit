"""Paired comparison of scored arms.  python compare.py DIR --control q5_k_m

Tasks whose own reference solution fails the scorer are dropped for every arm.
Interval: paired bootstrap over tasks, resampled within each benchmark.
"""
import argparse
import json
import random
from pathlib import Path

BROKEN = {"HumanEval/32", "Mbpp/255"}  # EvalPlus 0.3.1 in our container, 2026-12-24


def compare(ctl, arm, draws=10000):
    if set(ctl) != set(arm):
        raise SystemExit("arms were not scored on the same tasks")
    tasks = sorted(set(ctl) - BROKEN)
    diff = [int(arm[t]) - int(ctl[t]) for t in tasks]
    groups = [[d for t, d in zip(tasks, diff) if t.startswith(p)] for p in ("HumanEval/", "Mbpp/")]
    rng = random.Random(0)
    boot = sorted(sum(sum(rng.choices(g, k=len(g))) for g in groups if g) / len(tasks) * 100 for _ in range(draws))
    return {"tasks": len(tasks), "control": 100 * sum(ctl[t] for t in tasks) / len(tasks),
            "arm": 100 * sum(arm[t] for t in tasks) / len(tasks), "delta": 100 * sum(diff) / len(tasks),
            "ci95": [boot[int(draws * .025)], boot[int(draws * .975)]],
            "arm_only": diff.count(1), "control_only": diff.count(-1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--control", required=True)
    a = ap.parse_args()
    arms = {p.name[: -len(".scored.json")]: json.loads(p.read_text())["passed"]
            for p in sorted(Path(a.dir).glob("*.scored.json"))}
    for name, passed in arms.items():
        per = []
        for pre in ("HumanEval/", "Mbpp/"):
            ts = [t for t in passed if t.startswith(pre) and t not in BROKEN]
            per.append(f"{pre[:-1]}+ {sum(passed[t] for t in ts)}/{len(ts)}")
        r = compare(arms[a.control], passed)
        print(f"{name}: {', '.join(per)}, pooled {r['arm']:.1f}% | vs {a.control} {r['delta']:+.1f} "
              f"(95% CI {r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f}), "
              f"arm-only {r['arm_only']}, control-only {r['control_only']}")


if __name__ == "__main__":
    main()
