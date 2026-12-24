"""The prune harness must pair arms on the same tasks and sample tasks evenly."""
import importlib.util
from pathlib import Path

import pytest

D = Path(__file__).resolve().parent.parent / "bench" / "prune"


def load(name):
    spec = importlib.util.spec_from_file_location(name, D / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_identical_arms_have_no_difference():
    a = {f"HumanEval/{i}": i % 3 == 0 for i in range(40)}
    r = load("compare").compare(a, dict(a), draws=200)
    assert r["delta"] == 0 and r["ci95"] == [0, 0]


def test_broken_reference_tasks_are_dropped_and_wins_counted():
    ctl = {"HumanEval/32": True, "HumanEval/1": True, "Mbpp/2": False, "Mbpp/3": True}
    arm = {"HumanEval/32": False, "HumanEval/1": True, "Mbpp/2": True, "Mbpp/3": False}
    r = load("compare").compare(ctl, arm, draws=200)
    assert (r["tasks"], r["arm_only"], r["control_only"], r["delta"]) == (3, 1, 1, 0)


def test_unequal_task_sets_are_refused():
    with pytest.raises(SystemExit):
        load("compare").compare({"Mbpp/2": True}, {"Mbpp/3": True})


def test_sample_is_spread_over_each_set():
    probs = [{"set": s, "task_id": f"{s}/{i}"} for s in ("humaneval", "mbpp") for i in range(100)]
    got = [p["task_id"] for p in load("code_eval").pick(probs, 4)]
    assert got == [f"{s}/{i}" for s in ("humaneval", "mbpp") for i in (0, 25, 50, 75)]
    assert load("code_eval").pick(probs, 0) == probs
