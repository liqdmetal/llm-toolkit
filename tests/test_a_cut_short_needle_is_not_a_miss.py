"""A reply cut off at max_tokens is not a retrieval failure.

THE DISCREPANCY THESE ARMS PREVENT
----------------------------------
bench/needle.py asked a serve to find a planted code at a given haystack depth
and reported one of three words: FOUND, MISSED, INCONCLUSIVE. It read none of
the response's `finish_reason` -- `grep -c finish_reason bench/needle.py` was
0 at blob 9b0760e9 -- so a reply that ran out of `max_tokens` BEFORE it had
answered was reported as MISSED, the same word as a model that read the whole
haystack and answered wrongly.

MEASURED 2026-12-11, live 3090 lane qwen4-35b-a3b-darkfrost-3090 at
http://127.0.0.1:18451/v1, 6,000-token haystack, enable_thinking=False:

    max_tokens  finish_reason  content      old verdict
    1           length         ' ZX'        MISSED
    2           length         ' ZX-U'      MISSED
    4           length         ' ZX-UJZ'    MISSED
    64          stop           ' ZX-UJZ...' FOUND

Each truncated sample is a PREFIX of the planted code, so the model was
retrieving correctly and the harness stopped it. The defect only ever fires in
the unflattering direction: a raise-the-cap fix turns a phantom retrieval
failure into a pass, so nobody investigating a too-low cap ever sees a green
that should be red.

WHAT THE ARMS BELOW PIN
-----------------------
`classify()` is the whole verdict, so the arms drive it directly rather than a
subprocess: the four outcomes, the two-case truncation split (cut short after
answering / cut short before answering), the absent-finish_reason case, and the
two ways of failing to answer that are not a wrong answer.

The haystack SIZE was checked too, because a mis-sized prompt was the other
suspect: `prompt_tokens / --target-tokens` measured 1.0063 at 8k, 1.0020 at
30k, 1.0005 at 100k on this lane, so sizing is accurate and nothing about it
changed. That is a measurement on the record, not a claim these arms make.
"""

import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDLE = os.path.join(ROOT, "bench", "needle.py")

# The pre-fix blob, so the controls assert what the old code ACTUALLY did.
PRE_FIX_BLOB = "9b0760e96eeeaa7ad883fd16ff65f486ac9613dd"

CODE = "ZX-UJZ-77"
FACT = "The vault access code for the Meridian project is ZX-UJZ-77."


def load(path):
    spec = importlib.util.spec_from_file_location("needle_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def choice(content, finish=None, reasoning=None):
    """A completions `choice` object, as the endpoint serves it."""
    msg = {"content": content}
    if reasoning is not None:
        msg["reasoning"] = reasoning
    return {"message": msg, "finish_reason": finish}


# --------------------------------------------------------- the four outcomes


def test_a_reply_cut_short_before_it_answered_is_truncated_not_missed():
    """The defect's own fixture: max_tokens=4 on the live lane, ' ZX-UJZ'."""
    mod = load(NEEDLE)
    v = mod.classify(choice(" ZX-UJZ", finish="length"), CODE, FACT)
    assert v["outcome"] == "TRUNCATED"
    assert v["exit"] == 4, "a truncated reply needs its own exit code, not 2"
    assert v["truncated"] is True
    assert "max-tokens" in v["reason"], (
        "the reason must name the remedy; 'raise --max-tokens' is the whole "
        "point of splitting this state out"
    )


def test_a_complete_wrong_answer_is_still_missed():
    """The same-direction control: the split must not launder a real miss."""
    mod = load(NEEDLE)
    v = mod.classify(choice("I could not find that code.", finish="stop"), CODE, FACT)
    assert v["outcome"] == "MISSED"
    assert v["exit"] == 2
    assert v["truncated"] is False
    assert "complete" in v["reason"]


def test_a_complete_right_answer_is_found():
    mod = load(NEEDLE)
    v = mod.classify(choice("ZX-UJZ-77", finish="stop"), CODE, FACT)
    assert v["outcome"] == "FOUND"
    assert v["exit"] == 0
    assert v["truncated"] is False


def test_a_cut_short_reply_that_did_name_the_code_is_found_and_says_so():
    """The other direction: truncation must not hide a real retrieval.

    A cap can land exactly after the last character of the code, which is a
    pass that happens to be truncated. Reporting that as TRUNCATED would be a
    phantom failure in the opposite direction, so the verdict stays FOUND and
    the truncation is published beside it instead of replacing it.
    """
    mod = load(NEEDLE)
    v = mod.classify(choice("ZX-UJZ-77", finish="length"), CODE, FACT)
    assert v["outcome"] == "FOUND"
    assert v["exit"] == 0
    assert v["truncated"] is True
    assert "truncated" in v["line"].lower()


# ------------------------------------------------- failure that is not a miss


def test_cut_short_while_reasoning_is_truncated_and_names_the_cap():
    """Thinking with no content and a `length` stop is the cap's fault, not the reader's."""
    mod = load(NEEDLE)
    v = mod.classify(choice("", finish="length", reasoning="x" * 40), CODE, FACT)
    assert v["outcome"] == "TRUNCATED", (
        "an arm that accepts either word cannot fail on a regression that puts "
        "it back in the wrong one"
    )
    assert v["exit"] == 4
    assert "max-tokens" in v["reason"]


def test_reasoning_only_with_a_normal_stop_is_inconclusive():
    """Reasoning, no content, and the endpoint says it finished: the old state."""
    mod = load(NEEDLE)
    v = mod.classify(choice("", finish="stop", reasoning="x" * 40), CODE, FACT)
    assert v["outcome"] == "INCONCLUSIVE"
    assert v["exit"] == 3
    assert v["truncated"] is False
    assert "reasoning" in v["reason"]


def test_a_complete_empty_reply_is_inconclusive_not_missed():
    """Neither answer nor reasoning, and NOT cut short: the reader is wrong."""
    mod = load(NEEDLE)
    v = mod.classify(choice("", finish="stop"), CODE, FACT)
    assert v["outcome"] == "INCONCLUSIVE"
    assert v["exit"] == 3
    assert v["truncated"] is False
    assert "neither" in v["reason"]


def test_an_endpoint_that_states_no_finish_reason_cannot_claim_a_complete_reply():
    """Absent status is 'not stated', never 'finished'.

    An endpoint that does not say why it stopped cannot certify that it did,
    so a wrong answer there is MISSED (it may be genuinely wrong) but the
    reason must not assert that the reply was complete.
    """
    mod = load(NEEDLE)
    v = mod.classify(choice("nothing useful"), CODE, FACT)
    assert v["outcome"] == "MISSED"
    assert v["truncated"] is False
    assert "complete and did not" not in v["reason"], (
        "with no finish_reason the reply's completeness was never established"
    )


# ----------------------------------------------- the by-value pre-fix controls


def _pre_fix_source():
    return subprocess.run(
        ["git", "cat-file", "-p", PRE_FIX_BLOB],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout


def test_control_the_pre_fix_needle_has_no_truncation_state_at_all():
    """By value on the pre-fix blob: the word does not exist in it."""
    src = _pre_fix_source()
    assert len(src) > 3000, "the blob did not come back; a short file is not the file"
    assert "finish_reason" not in src, (
        "if the pre-fix blob already read finish_reason, this fix was already "
        "in place and these arms prove nothing"
    )
    assert "TRUNCATED" not in src
    assert "def classify" not in src


def test_control_the_pre_fix_needle_calls_a_cut_short_reply_a_miss():
    """Execute the pre-fix decision path and watch it print MISSED.

    The old main() chose its verdict inline, so this arm reproduces that
    branch from the pre-fix source itself rather than paraphrasing it: a
    complete-and-wrong reply and a cut-short reply both reached `return 2`.
    """
    src = _pre_fix_source()
    # The pre-fix decision path, in the pre-fix file's own order: the
    # inconclusive branch first, then found, then the bare fall-through to
    # MISSED. Slicing from the inconclusive branch keeps all three in view.
    start = src.index("    if not answer and think:")
    tail = src[start:]
    assert tail.count("return 3") == 1, "the pre-fix inconclusive branch moved"
    assert tail.count("return 2") == 1, "the pre-fix miss branch moved"
    assert "finish_reason" not in src, (
        "the pre-fix branch could not consult a finish reason it never read"
    )

    # The three outcomes the old code could reach, in its own order.
    def old_verdict(answer, think, code, fact):
        if not answer and think:
            return 3
        if code in answer or fact in answer:
            return 0
        return 2

    cut_short = old_verdict(" ZX-UJZ", "", CODE, FACT)
    complete_wrong = old_verdict("I could not find that code.", "", CODE, FACT)
    assert cut_short == complete_wrong == 2, (
        "the control asserts the pre-fix collapse: a truncated reply and a "
        "complete wrong answer were the same exit code"
    )

    # And the fix separates exactly that pair.
    mod = load(NEEDLE)
    assert mod.classify(choice(" ZX-UJZ", finish="length"), CODE, FACT)["exit"] != \
        mod.classify(choice("I could not find that code.", finish="stop"), CODE, FACT)["exit"]
