"""A reply that generated tokens but carried no answer text is not a success.

Standing defect class in this stack: **absent is not zero, and a figure that
reads as a measurement when nothing was measured is a lie with a number
attached.** ``bench_local.py`` names the ANSWER axis for the OpenAI-shaped lane
(``answered`` / ``budget_spent_thinking`` / ``empty`` / ``unreported``), and
``shape.py`` states the same rule for its usage dict. This client -- the one
``reference/gateway.py`` routes through -- had none.

MEASURED 2026-12-10 against the 3090's ollama lane (192.168.1.124:11434,
qwen3.5:27b, temperature 0, prompt "Reply with exactly: STACK OK"):

    num_predict   response     thinking   eval_count   done_reason
    32            ""           112 ch     32           length
    256           "STACK OK"   748 ch     211          stop
    1024          "STACK OK"   748 ch     211          stop

At 32 tokens every generated token went to ``thinking`` and ``response`` came
back empty. ``local_chat`` reported that as a SUCCESS:

    {"ok": true, "content": "", "provider": "local", "model": "qwen3.5:27b",
     "tokens": {"prompt": 16, "completion": 32, "basis": "measured"}}

and ``chat()`` handed the same empty string to the caller as the model's
answer. Every axis that had a number was healthy -- 32 measured completion
tokens, a real decode count, an honest basis -- and the one axis the caller
actually spends is whether there is text to use. That is the expensive
fall-through shape this stack exists to prevent: a healthy-looking receipt
sends the work to a lane that cannot do it.

THE CAUSE IS NAMED, NOT JUST THE SYMPTOM. ``thinking`` is populated and
``response`` is empty: the budget went to reasoning. Suppressing it is a
measured lever (the same body with ``think: false`` returned "STACK OK" in 3
tokens), but it is deliberately NOT applied here -- turning reasoning off by
default is a behaviour change for every caller on this lane, not an honesty
fix. What this pin holds is narrower: the client must not call an answerless
reply an answer, and it must say WHICH kind of answerless it was.

The four states, and why absent is not one of them
--------------------------------------------------
``answered``               ``response`` carries non-empty text.
``budget_spent_thinking``  ``response`` empty, ``thinking`` non-empty: the
                           budget went to reasoning and produced no answer.
``empty``                  ``response`` present and empty, no thinking: the
                           server said there is nothing to use.
``unreported``             no ``response`` key at all: the server never said.
                           NOT ``empty`` -- inventing an empty answer here
                           would repeat the defect one layer over, and it is
                           exactly what ``get("response", "")`` did.

The load branch is left alone. ``done_reason == "load"`` already returns
``ok=False`` with no tokens and names its own cause; that behaviour is pinned
by ``test_control_a_model_still_loading_still_fails_through`` in the sibling
file and is asserted unchanged here.

The control half
----------------
A pin that only asserts the new state names would pass on the pre-fix tree by
absence (``r.get("answer_state")`` is ``None`` there, and ``None`` is not the
string it wants) only if the assertion were written as an inequality. So every
control arm here drives the PRE-FIX module, loaded from the pinned blob, and
asserts the CONFLATION by value: on that tree the answerless reply and the
answered reply are indistinguishable on the answer axis, and both report
``ok=True``.

``PREFIX_SHA`` is a literal blob id for ``llm_client.py`` at the commit before
this fix, read with ``git cat-file blob`` (``git show <blob>:<path>`` dies
"bad object" when the sha already names a blob). The test refuses to run if
the blob no longer contains the pre-fix sentinel, so a pin that quietly
acquired the fix cannot report green.
"""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "llm_client.py"

#: A BLOB id, never HEAD: -- a pre-fix pin loaded from HEAD: becomes the fix
#: it is supposed to control, and then both arms agree for the wrong reason.
PREFIX_SHA = "6a94ee0b393f7eb366ff26614ecf68f6ee54adad"

#: What the pre-fix source actually did. Asserted present before the control
#: runs, so the pin cannot silently grade a tree that already carries the fix.
PREFIX_SENTINEL = 'content = resp.get("response", "")'


# --------------------------------------------------------------- the fixtures
#: MEASURED, not invented: the 32-token body above, trimmed to the fields the
#: client reads. `eval_count` 32 with an empty `response` is the whole defect.
BODY_BUDGET_SPENT_THINKING = {
    "model": "qwen3.5:27b",
    "response": "",
    "thinking": "Thinking Process:\n\n1.  **Analyze the Request:**\n    *   In"
                "put: \"Reply with exactly: STACK OK\"\n    *   Constraint",
    "done": True,
    "done_reason": "length",
    "prompt_eval_count": 16,
    "eval_count": 32,
}

#: MEASURED at num_predict=256 on the same lane: the answer arrives once the
#: budget covers the thinking.
BODY_ANSWERED = {
    "model": "qwen3.5:27b",
    "response": "STACK OK",
    "thinking": "",
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 16,
    "eval_count": 211,
}


class _FakeResp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _load_from(src_path, tag):
    """Import a copy of the client against a THROWAWAY HERMES_HOME.

    Same isolation as ``test_llm_client_tokens.py``: the operator's real
    ``auth.json`` is never read, so these arms depend on nothing stored on the
    box.
    """
    home = tempfile.mkdtemp(prefix="llmtk-answer-")
    with open(os.path.join(home, "auth.json"), "w", encoding="utf-8") as fh:
        json.dump({"credential_pool": {"openrouter": []}}, fh)
    saved = {k: os.environ.get(k) for k in ("HERMES_HOME",)}
    os.environ["HERMES_HOME"] = home
    try:
        name = "llm_client_answer_%s_%d" % (tag, id(src_path) % 100000)
        spec = importlib.util.spec_from_file_location(name, str(src_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _patched(mod):
    """The fixed module as it sits in the tree."""
    return _load_from(SRC, "head")


def _prefix(tmp_path):
    """The module as it was at PREFIX_SHA, executed from the pinned blob."""
    if PREFIX_SHA.startswith("HEAD"):
        pytest.fail("PREFIX_SHA must be a blob id, never %r -- a blob pin "
                    "loaded from HEAD: loads the fix" % PREFIX_SHA)
    src = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_SHA],
        capture_output=True, text=True)
    if src.returncode != 0:
        pytest.skip("cannot read blob %s: %s" % (PREFIX_SHA,
                                                 src.stderr.strip()[:200]))
    if PREFIX_SENTINEL not in src.stdout:
        pytest.fail(
            "the pinned blob %s no longer carries the pre-fix sentinel %r -- "
            "the control's premise is gone, so this control measures nothing"
            % (PREFIX_SHA, PREFIX_SENTINEL))
    dst = tmp_path / "llm_client_prefix.py"
    dst.write_text(src.stdout, encoding="utf-8", newline="")
    return _load_from(dst, "prefix")


def _answer(mod, body):
    """Drive local_chat over a canned response body. No network, no model."""
    original = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = lambda req, timeout=None: _FakeResp(
        json.dumps(body).encode())
    try:
        return mod.local_chat([{"role": "user", "content": "hi"}])
    finally:
        mod.urllib.request.urlopen = original


# ------------------------------------------------------------------- the guard
def test_guard_a_budget_spent_thinking_reply_is_not_a_success():
    """GUARD. Pre-fix this is ok=True with content "" -- the whole defect."""
    r = _answer(_patched(SRC), BODY_BUDGET_SPENT_THINKING)
    assert r["ok"] is False, (
        "a reply carrying 32 generated tokens and no answer text was reported "
        "as a successful answer: %r" % (r.get("content"),))
    assert "content" not in r or not r.get("content")


def test_guard_the_failure_names_the_reason_there_is_no_answer():
    """GUARD. Three answerless causes must not collapse into one error.

    A caller reading ``error`` needs to know whether the budget went to
    reasoning (raise max_tokens, or suppress thinking) or the server genuinely
    returned nothing (do not retry here).
    """
    r = _answer(_patched(SRC), BODY_BUDGET_SPENT_THINKING)
    assert r.get("answer_state") == "budget_spent_thinking"
    assert "budget_spent_thinking" in (r.get("error") or "")


def test_guard_an_empty_answer_with_no_thinking_is_its_own_state():
    """GUARD. `empty` is not `budget_spent_thinking`: nothing was reasoning."""
    body = dict(BODY_BUDGET_SPENT_THINKING, thinking="", eval_count=2)
    r = _answer(_patched(SRC), body)
    assert r["ok"] is False
    assert r.get("answer_state") == "empty"


def test_guard_a_body_with_no_response_key_is_unreported_not_empty():
    """GUARD. ABSENT is not EMPTY. Pre-fix `get("response", "")` collapsed
    them, so a server that never answered the question and a server that
    answered with nothing were the same object."""
    body = {k: v for k, v in BODY_BUDGET_SPENT_THINKING.items()
            if k != "response"}
    r = _answer(_patched(SRC), body)
    assert r["ok"] is False
    assert r.get("answer_state") == "unreported"
    assert r.get("answer_state") != "empty"


def test_guard_the_tokens_a_refused_reply_spent_are_still_reported():
    """GUARD. The refusal must not hide the cost it already paid.

    The 32 tokens were really generated; a caller deciding whether to retry at
    a larger budget needs to see them, and dropping the usage would make the
    lane look free.
    """
    r = _answer(_patched(SRC), BODY_BUDGET_SPENT_THINKING)
    assert r["ok"] is False
    assert r["tokens"]["completion"] == 32
    assert r["tokens"]["basis"] == "measured"


# ---------------------------------------------------------- not a quiet rewrite
def test_control_a_real_answer_is_unchanged_and_says_so():
    """CONTROL -- a lane that answers keeps answering, byte-identically.

    The fix must not turn a working lane into a refusal. `content` is the exact
    server string and `answer_state` names what was read.
    """
    r = _answer(_patched(SRC), BODY_ANSWERED)
    assert r["ok"] is True
    assert r["content"] == "STACK OK"
    assert r.get("answer_state") == "answered"


def test_control_the_load_branch_still_fails_through_with_no_tokens():
    """CONTROL -- the pre-existing load path is untouched.

    ``done_reason == "load"`` names its own cause and reports no tokens; the
    new refusal sits BELOW it so that behaviour cannot drift.
    """
    body = {"response": "", "done": True, "done_reason": "load",
            "prompt_eval_count": 16, "eval_count": 0}
    r = _answer(_patched(SRC), body)
    assert r["ok"] is False
    assert "tokens" not in r
    assert "loading" in (r.get("error") or "")


def test_control_whitespace_only_text_is_not_an_answer():
    """CONTROL -- "  \\n" is not text a caller can use, and pre-fix it counted
    as a success. The bar is stripped-non-empty, not non-empty."""
    body = dict(BODY_ANSWERED, response="  \n\t ")
    r = _answer(_patched(SRC), body)
    assert r["ok"] is False
    assert r.get("answer_state") in ("empty", "budget_spent_thinking")


# ----------------------------------------------------- the by-value control
def test_control_the_pre_fix_client_called_an_answerless_reply_a_success(
        tmp_path):
    """CONTROL BY VALUE on the pre-fix blob -- this arm is the reason the guard
    above means anything.

    Asserted of the OLD code, not of the fix's story: on ``PREFIX_SHA`` the
    answerless reply and the answered reply are indistinguishable on the answer
    axis. Both say ``ok=True``; the answerless one hands back an empty string;
    and there is no state field to tell a caller which it received.
    """
    mod = _prefix(tmp_path)
    empty = _answer(mod, BODY_BUDGET_SPENT_THINKING)
    real = _answer(mod, BODY_ANSWERED)

    assert empty["ok"] is True, (
        "the pre-fix blob already refused an answerless reply -- the pin is "
        "measuring nothing")
    assert empty["content"] == ""
    assert real["ok"] is True and real["content"] == "STACK OK"

    # The conflation, stated as one comparison: the only thing separating a
    # usable answer from no answer on this axis is the string itself, and
    # `ok` -- the field a router actually reads -- is identical.
    assert empty["ok"] == real["ok"]
    # Written as an ABSENCE assertion on purpose: a pin that asserted
    # `empty.get("answer_state") != "answered"` would pass on the pre-fix tree
    # by absence, which is the defect class this file is about.
    assert "answer_state" not in empty, (
        "the pinned blob already publishes answer_state -- the control's "
        "premise is gone, so this control measures nothing")
    assert "answer_state" not in real


def test_control_the_pre_fix_client_reported_cost_for_the_empty_answer(
        tmp_path):
    """CONTROL BY VALUE -- the receipt looked HEALTHY, which is why it was not
    caught by the counters.

    32 measured completion tokens with an honest ``measured`` basis, exactly
    like a real answer. The cost axis was never the problem; the answer axis
    was absent.
    """
    r = _answer(_prefix(tmp_path), BODY_BUDGET_SPENT_THINKING)
    assert r["tokens"]["completion"] == 32
    assert r["tokens"]["basis"] == "measured"
    assert r["content"] == ""
