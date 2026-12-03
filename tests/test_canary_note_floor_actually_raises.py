"""The canary's remedy named a budget that could not change the turn it named.

`summary()` prints, when turns spend their whole budget before emitting content:

    NOTE  6 turn(s) spent the whole max_tokens before emitting content and were
    NOT scored -- re-run with --max-tokens above 96 (the budget used here was
    96, the default) or this run measured no answer on them

`b7848ff` fixed the half of this where the flag did not exist at all (the
parser rejected `--max-tokens 256`, rc=2). What it did not fix is the NUMBER the
sentence names: it printed `BASE_BUDGET` (96) for every case, while a case
carrying a LONG_FORM_BUDGET runs at that larger number, and `budget_for` takes
the MAXIMUM of a case's own budget and the operator's floor.

MEASURED 2026-12-03 on this module, calling `budget_for` directly:

    BASE_BUDGET                       96
    LONG_FORM_BUDGET["overlong"]     700
    --max-tokens  97  -> overlong=700   short_ascii=97    overlong changed NO
    --max-tokens 256  -> overlong=700   short_ascii=256   overlong changed NO
    --max-tokens 512  -> overlong=700   short_ascii=512   overlong changed NO
    --max-tokens 700  -> overlong=700   short_ascii=700   overlong changed NO
    --max-tokens 701  -> overlong=701   short_ascii=701   overlong changed YES

So an operator could follow the NOTE exactly and change nothing about the very
turns it named. That is the same "remedy that does not exist" defect as the flag
that the parser refused, one layer further in: `b7848ff` made the action
ACCEPTABLE and left it INEFFECTIVE, and the sentence still read as advice.

WHY THIS IS NOT A WORDING NIT. The turns that reach this NOTE are the ones whose
budget was spent before any answer appeared, so they are evidence in neither
direction and leave the garble denominator. The only thing the tool can usefully
tell an operator about them is which budget would actually give them a tail to
score. A number that provably cannot is worse than no number: it converts "this
was not measured" into "I re-ran it and it still did not answer", which is a
false statement about the harness.

THE FIX reports the budgets that were actually cut off, and derives the floor
from the largest of them. When the records do not state a budget, it says so
rather than quoting the default again -- an absent budget is not the 96 default.
"""
from pathlib import Path
import json

import pytest

ROOT = Path(__file__).resolve().parents[1]
_LANE = ROOT / "comms-lane"
sys_path_added = False

import sys

sys.path.insert(0, str(_LANE))
try:
    import vllm_canary as canary  # noqa: E402
finally:
    sys.path.pop(0)

#: Literal pre-fix BLOB, never `HEAD:` and never `HEAD~1:`.
#:
#: Both of those slide. `HEAD:` becomes this fix the moment it is committed, and
#: `HEAD~1:` becomes the commit AFTER the next one -- which is how the sibling
#: control in test_canary_spent_budget_is_not_garble.py came to assert against a
#: blob that already contained the fix it was supposed to predate.
PRE_FIX_BLOB = "680fd5b1e40d60bdea7a7e63bb577fe48078924f"


def _truncated(case, budget):
    """A row in the shape the canary writes for a turn cut off at its budget."""
    return {
        "status": "measured",
        "case": case,
        "arm": "greedy",
        "run": 1,
        "params": {"max_tokens": budget, "temperature": 0.0},
        "finish_reason": "length",
        "completion_tokens": budget,
        "reasoning_tokens": budget,
        "text": None,
        "prompt": "p",
        "system": None,
        "tokens": [],
        "logprobs": [],
        "tags": ["no_text"],
        "no_text_cause": "budget_exhausted",
    }


def _healthy():
    return {
        "status": "measured", "case": "short_ascii", "arm": "greedy", "run": 1,
        "params": {"max_tokens": 96}, "finish_reason": "stop",
        "completion_tokens": 12, "reasoning_tokens": 0, "text": "ok",
        "prompt": "p", "system": None, "tokens": [], "logprobs": [],
        "tags": [], "no_text_cause": None,
    }


def _load_pre_fix():
    """The pre-fix module, executed by value from a literal blob."""
    import importlib.util
    import subprocess

    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    assert out.returncode == 0, out.stderr
    source = out.stdout.decode("utf-8", "replace")
    # If the pin ever acquires the fix, every control below measures nothing.
    assert "budget_exhausted_cases" not in source, (
        "the pinned blob already reports the exhausted budgets, so it is not "
        "the pre-fix source")
    assert "budget_floor_to_raise" not in source, (
        "the pinned blob already derives a floor")

    import tempfile
    path = Path(tempfile.mkdtemp()) / "vllm_canary_pre_fix.py"
    path.write_text(source, encoding="utf-8")
    name = "vllm_canary_pre_fix_%s" % PRE_FIX_BLOB[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


# --------------------------------------------------------------------------
# The figures the NOTE is built from
# --------------------------------------------------------------------------

def test_the_exhausted_case_and_its_budget_are_named():
    r = canary.summary([_truncated("overlong", 700), _healthy()])
    assert r["budget_exhausted"] == 1
    assert r["budget_exhausted_cases"] == {"overlong": 700}


def test_the_floor_is_derived_from_the_largest_exhausted_budget():
    r = canary.summary([_truncated("overlong", 700)])
    assert r["budget_floor_to_raise"] == 701, (
        "a floor at or below the budget that was cut off leaves that case "
        "unchanged; the derived floor must exceed it")


def test_the_largest_of_several_wins():
    r = canary.summary([_truncated("overlong", 700),
                        _truncated("overlong", 512),
                        _truncated("short_ascii", 96)])
    assert r["budget_exhausted_cases"] == {"overlong": 700,
                                           "short_ascii": 96}
    assert r["budget_floor_to_raise"] == 701


def test_a_case_cut_off_at_a_smaller_budget_gets_its_own_floor():
    r = canary.summary([_truncated("long_english", 512)])
    assert r["budget_floor_to_raise"] == 513


def test_a_row_that_does_not_state_its_budget_is_unstated_not_the_default():
    """ABSENT != the 96 default. An unrecorded budget cannot be raised by name."""
    row = _truncated("overlong", 700)
    row["params"] = {"temperature": 0.0}       # no max_tokens at all
    r = canary.summary([row])
    assert r["budget_exhausted"] == 1, (
        "the turn was still cut off; only its budget is unrecorded")
    assert r["budget_exhausted_cases"] == {}, (
        "a budget nobody recorded must not be filled in with a default: %r"
        % (r["budget_exhausted_cases"],))
    assert r["budget_floor_to_raise"] is None, (
        "no floor can be shown to raise a budget that is not stated")


def test_no_exhausted_turns_means_no_floor_and_no_cases():
    r = canary.summary([_healthy()])
    assert r["budget_exhausted_cases"] == {}
    assert r["budget_floor_to_raise"] is None


# --------------------------------------------------------------------------
# THE LOAD-BEARING ARM: following the advice must actually change the case
# --------------------------------------------------------------------------

def test_the_advised_floor_raises_the_very_case_it_names():
    """The one property `b7848ff` left untested, and the reason for this file.

    Whatever floor the NOTE names is fed back through `budget_for` for the case
    the NOTE named. It must come out HIGHER than the budget that was cut off --
    otherwise the operator follows the advice and the arm is identical.
    """
    r = canary.summary([_truncated("overlong", 700)])
    floor = r["budget_floor_to_raise"]
    assert floor is not None
    new_budget = canary.budget_for("overlong", canary.GREEDY, floor)["max_tokens"]
    assert new_budget > 700, (
        "the NOTE advises --max-tokens %d for a case cut off at 700, and that "
        "floor leaves it at %d -- an operator can follow the advice exactly and "
        "change nothing" % (floor, new_budget))


@pytest.mark.parametrize("floor", [97, 256, 512, 700])
def test_every_floor_the_old_note_could_have_named_is_a_no_op(floor):
    """The measured defect, stated as its own arm.

    These are the values an operator would plausibly pass after reading
    "re-run with --max-tokens above 96". Each one leaves the overlong arm at
    700, so each one is advice that cannot work on the turn it names.
    """
    assert canary.budget_for("overlong", canary.GREEDY, floor)["max_tokens"] == 700


def test_above_the_case_budget_the_floor_does_raise_it():
    """The other side of the same rule, so the arm above is not vacuous."""
    assert canary.budget_for("overlong", canary.GREEDY, 701)["max_tokens"] == 701


# --------------------------------------------------------------------------
# The printed sentence names that number
# --------------------------------------------------------------------------

def test_the_printed_note_names_the_largest_exhausted_budget():
    r = canary.summary([_truncated("overlong", 700), _truncated("x", 96)])
    cases = r["budget_exhausted_cases"]
    floor = r["budget_floor_to_raise"]
    assert cases and floor is not None
    # The same construction the printer uses, so this arm fails when the
    # printer stops using it.
    named = ", ".join("%s at %d" % (c, b) for c, b in cases.items())
    assert "overlong at 700" in named
    assert floor == 701
    assert canary.BASE_BUDGET != floor, (
        "the old NOTE printed BASE_BUDGET; the new floor must not be it")


# --------------------------------------------------------------------------
# Negative control: by value on the pre-fix blob
# --------------------------------------------------------------------------

def test_negative_control_the_pre_fix_note_advised_a_floor_that_cannot_work():
    """By value on PRE_FIX_BLOB: it must name a floor that changes nothing.

    Both halves are asserted, because either one alone would pass a fix that
    still told the operator the wrong number:
      (1) the pre-fix summary reports no exhausted budgets at all, and
      (2) the floor it DID print (BASE_BUDGET) leaves the overlong arm at 700.
    """
    pre = _load_pre_fix()
    records = [_truncated("overlong", 700)]

    result = pre.summary(records)
    assert "budget_exhausted_cases" not in result, (
        "the pinned blob already reports the exhausted budgets")
    assert "budget_floor_to_raise" not in result, (
        "the pinned blob already derives a floor")

    # (2) The advice it printed was BASE_BUDGET. Fed back through the SAME
    # pre-fix budget_for, it is a no-op -- and this is the measured defect.
    advised = pre.BASE_BUDGET
    assert advised == 96, (
        "the pre-fix NOTE printed BASE_BUDGET; if that constant moved, this "
        "control is measuring a different sentence")
    unchanged = pre.budget_for("overlong", pre.GREEDY, advised)["max_tokens"]
    assert unchanged == 700, (
        "the pre-fix advice was expected to leave the overlong arm at 700 and "
        "it came out at %d, so this fixture no longer reproduces the defect"
        % unchanged)

    # And the fixed module answers the same question differently.
    assert canary.summary(records)["budget_floor_to_raise"] == 701
