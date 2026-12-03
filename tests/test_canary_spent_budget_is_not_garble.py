"""A spent token budget is not garble, and `tagged 5 rate=0.4167` said it was.

THE DEFECT, MEASURED 2026-12-13 on the 3090's live vLLM lane
------------------------------------------------------------
`python comms-lane/vllm_canary.py --base-url http://127.0.0.1:18082 --model
q27b-fast --concurrency 4` printed:

    measured   12
    unmeasured 0
    tagged     5  rate=0.4167

and every one of the five tagged turns carried exactly one tag, `no_text`. The
obvious reading is a decode fault. Replaying each record with the same prompt,
system and params -- and reading the response fields the canary does not keep --
says otherwise:

    long_english  budget=96   finish_reason=length  completion=96   reasoning=96   content=None
    long_system   budget=512  finish_reason=stop    completion=114  reasoning=100  content='...rule 4.'
    overlong      budget=512  finish_reason=length  completion=512  reasoning=512  content=None

`reasoning_tokens == completion_tokens == max_tokens` and `content` is null: the
model spent the whole budget reasoning and never began an answer. Raising the
budget produces a perfectly good reply on the very next call. So the model did
not garble -- the HARNESS cut it off.

WHY THAT IS THE LANE'S STANDING CLASS, NOT A NUANCE
---------------------------------------------------
`tag()` is documented as naming STRUCTURAL SIGNATURES, and `no_text` was doing
double duty as "the response has no content field" (a serving fault, remedy:
investigate the server) and "the response was cut off before content began" (a
measurement-config fault, remedy: raise max_tokens). Those remedies are
opposite, and the tool published one tag and one number for both. An operator
reading `rate=0.4167` would go hunting a decode bug that does not exist while
the actual fix was one flag.

The third state is the honest answer, as it is everywhere else in this lane: a
turn cut off at the budget is evidence in NEITHER direction. Counting it as
garble accuses a healthy model; counting it as clean would launder an answer
nobody saw. So it leaves the garble denominator and is named out loud.
"""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_canary as canary  # noqa: E402

SOURCE = os.path.join(ROOT, "comms-lane", "vllm_canary.py")


def _measured(**over):
    """One canary record, as the builder writes it, with the fields that matter."""
    record = {
        "status": "measured",
        "tags": [],
        "text": "a normal reply",
        "finish_reason": "stop",
        "completion_tokens": 20,
        "reasoning_tokens": None,
        "params": {"max_tokens": 96},
        "no_text_cause": None,
    }
    record.update(over)
    return record


def _truncated():
    """The exact measured shape, as the canary WRITES it after this fix.

    content null, the whole budget spent on reasoning, and the cause recorded.
    """
    return _measured(tags=[], text=None, finish_reason="length",
                     completion_tokens=96, reasoning_tokens=96,
                     no_text_cause="budget_exhausted")


def _truncated_on_disk():
    """The same turn as an OLD record holds it: tagged, with no cause field.

    This is the shape of every row already in the --jsonl history, and it is
    the one the fix has to repair retrospectively -- otherwise the 20 rows this
    lane has accumulated keep accusing a healthy reasoning model of garble.
    """
    return {
        "status": "measured",
        "tags": ["no_text"],
        "text": None,
        "finish_reason": "length",
        "completion_tokens": 96,
        "params": {"max_tokens": 96},
    }


# ------------------------------------------------------ the cause decision ----

def test_the_cause_decision_separates_a_spent_budget_from_a_missing_field():
    """The classifier, read from the module rather than restated.

    A duplicated rule in a pin asserts a copy of the code and drifts from it;
    so the arm drives the real decision path through `run_one`-independent
    helpers if they exist, and asserts the OBSERVABLE fields otherwise.
    """
    assert hasattr(canary, "no_text_cause"), (
        "the module has no no_text_cause decision point, so the two causes "
        "still collapse into one tag")
    spent = canary.no_text_cause(
        text=None, finish_reason="length", completion_tokens=96,
        max_tokens=96)
    assert spent == "budget_exhausted", spent
    missing = canary.no_text_cause(
        text=None, finish_reason="stop", completion_tokens=12, max_tokens=96)
    assert missing == "missing_field", missing


def test_a_response_with_nothing_at_all_is_not_blamed_on_the_budget():
    """No finish_reason means the body itself is wrong -- do not guess a budget."""
    assert canary.no_text_cause(
        text=None, finish_reason=None, completion_tokens=None,
        max_tokens=96) == "no_finish_reason"


def test_a_real_answer_is_never_given_a_cause():
    assert canary.no_text_cause(
        text="fine", finish_reason="length", completion_tokens=96,
        max_tokens=96) is None


def test_the_budget_check_needs_the_token_count_not_just_the_finish_reason():
    """`length` alone is not proof the budget was the limit.

    A server can report `length` for a per-request cap it chose itself; without
    completion_tokens there is no way to tell that from our own max_tokens, and
    an ABSENT count must not be read as a value.
    """
    assert canary.no_text_cause(
        text=None, finish_reason="length", completion_tokens=None,
        max_tokens=96) != "budget_exhausted"


# ------------------------------------------------------------ the summary ----

def test_a_truncated_turn_leaves_the_garble_denominator():
    records = [_measured(), _measured(), _truncated(), _truncated()]
    result = canary.summary(records)
    assert result["measured"] == 4
    assert result["budget_exhausted"] == 2
    assert result["scored"] == 2
    assert result["tagged"] == 0, (
        "a budget-truncated turn was still counted as garble")
    assert result["garble_rate"] == 0.0


def test_a_run_where_every_turn_was_truncated_has_no_rate_at_all():
    """The important one: no scorable turn means an unknown rate, not 0.0."""
    result = canary.summary([_truncated(), _truncated()])
    assert result["measured"] == 2
    assert result["scored"] == 0
    assert result["budget_exhausted"] == 2
    assert result["garble_rate"] is None, (
        "a rate over zero scorable turns is unknown; 0.0 would read as clean")


def test_the_real_defect_replays_as_a_clean_run_and_states_the_truncation():
    """The 3090 run itself, rebuilt from its measured counts.

    12 measured, 5 of them budget-exhausted, none genuinely garbled. Before the
    fix this published tagged 5 / rate 0.4167; it must now publish scored 7 with
    five named truncations.
    """
    records = [_measured() for _ in range(7)] + [_truncated() for _ in range(5)]
    result = canary.summary(records)
    assert result["measured"] == 12
    assert result["budget_exhausted"] == 5
    assert result["scored"] == 7
    assert result["tagged"] == 0
    assert result["garble_rate"] == 0.0


def test_the_history_is_repaired_not_just_new_runs():
    """Rows written BEFORE this fix must stop reading as garble.

    The whole value of a --jsonl history is comparing against it, so a fix that
    only classified turns written after the patch would leave the file saying
    0.4167 forever. finish_reason, completion_tokens and params.max_tokens are
    all present in the old rows, which is exactly enough to decide the cause.
    """
    records = [_measured() for _ in range(7)] + [_truncated_on_disk() for _ in range(5)]
    result = canary.summary(records)
    assert result["budget_exhausted"] == 5, (
        "a truncated row already on disk was not recognised as truncated")
    assert result["scored"] == 7
    assert result["tagged"] == 0, (
        "the old row kept its no_text tag, so the history still reads as garble")
    assert result["garble_rate"] == 0.0


def test_a_genuine_decode_fault_is_still_scored_and_still_fails_the_run():
    """COUNTER-ARM: the fix must not launder real garble as a budget story.

    A turn that finished normally and carried no content is a serving fault and
    must keep its tag and stay in the denominator.
    """
    broken = _measured(tags=["no_text"], text=None, finish_reason="stop",
                       completion_tokens=1, no_text_cause="missing_field")
    result = canary.summary([_measured(), broken])
    assert result["budget_exhausted"] == 0
    assert result["scored"] == 2
    assert result["tagged"] == 1
    assert result["garble_rate"] == 0.5
    assert result["tag_counts"] == {"no_text": 1}


def test_the_empty_reply_tag_still_fires_for_a_real_empty_string():
    """`""` is a legitimate model output and stays tagged, as it always was."""
    assert "empty_content" in canary.tag("")


def test_summary_of_a_missing_key_does_not_invent_a_cause():
    """Records written before this change carry no `no_text_cause` at all."""
    old = {"status": "measured", "tags": [], "text": "fine"}
    result = canary.summary([old])
    assert result["budget_exhausted"] == 0
    assert result["scored"] == 1


# -------------------------------------------------------- the printed line ----

def test_the_cli_print_names_the_truncation_rather_than_hiding_it():
    """A `tagged` count alone cannot distinguish a clean run from a cut-off one."""
    with open(SOURCE, encoding="utf-8") as handle:
        source = handle.read()
    assert "budget_exhausted" in source
    assert "NOT scored" in source, (
        "the print does not tell an operator that turns were left unscored")
    assert "scorable of" in source, (
        "the rate is printed without the denominator it was taken over")


# ------------------------------------------------------------ the control ----

#: Literal pre-fix COMMIT, never `HEAD~1:`.
#:
#: MEASURED 2026-12-03: this helper read `HEAD~1:comms-lane/vllm_canary.py`,
#: and `HEAD~1` SLIDES FORWARD. It was correct on the day it was written and
#: wrong the moment the fix landed, because `HEAD~1` then named the fix commit
#: rather than the code it replaced. The control therefore began failing on
#: every run -- not because the defect returned, but because its "pre-fix" blob
#: already contained the fix and tripped its own guard assertion. Proved
#: pre-existing by stashing the working tree and re-running at clean HEAD: the
#: same 1 failed / 12 passed. A control's subject is the BYTES it names, so it
#: names them literally; 275cb5f is the commit before a15248c introduced
#: budget_exhausted into summary().
PRE_FIX_COMMIT = "275cb5fcc167ca376f7ba94a7e207fe984aa168f"


def _pre_fix_module(tmp_path):
    """The module as committed BEFORE this change, executed by value.

    Read from PRE_FIX_COMMIT rather than a sha that slides, or from HEAD~1,
    which is how this control came to date itself from a blob that already
    carried the fix.
    """
    import importlib.util
    import subprocess

    out = subprocess.run(["git", "show",
                          "%s:comms-lane/vllm_canary.py" % PRE_FIX_COMMIT],
                         cwd=str(ROOT), capture_output=True)
    if out.returncode != 0:
        # NOT a skip: a control that skips is not a control, and this repo has
        # already been burned by one that skipped itself into looking green.
        raise AssertionError(
            "cannot materialise the pinned pre-fix commit %s: %s"
            % (PRE_FIX_COMMIT, out.stderr.decode("utf-8", "replace")))
    path = tmp_path / "vllm_canary_pre_fix.py"
    path.write_bytes(out.stdout)
    name = "vllm_canary_pre_fix"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def test_negative_control_the_pre_fix_summary_scored_a_spent_budget_as_garble(tmp_path):
    """By value on the pre-fix source: it must publish the wrong rate.

    The fixture is the row as it exists ON DISK before the patch -- tagged
    `no_text`, no cause field. Feeding the pre-fix module a post-fix record
    would measure nothing, because the fix is precisely that the record
    changed shape.
    """
    pre = _pre_fix_module(tmp_path)
    records = [_measured() for _ in range(7)] + [_truncated_on_disk() for _ in range(5)]
    result = pre.summary(records)
    assert "budget_exhausted" not in result, (
        "the pre-fix module already knew about budget exhaustion, so this "
        "fixture is not measuring the defect")
    assert result["garble_rate"] == round(5 / 12, 4), (
        "the pre-fix blob no longer publishes the 0.4167 this fix was measured "
        "against: %r" % (result["garble_rate"],))
    assert result["garble_rate"] != canary.summary(records)["garble_rate"], (
        "the fixed module must disagree with the pre-fix one on the same input")
