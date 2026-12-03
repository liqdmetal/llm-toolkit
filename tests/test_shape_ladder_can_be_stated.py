"""The shaping ladder was the only surface with fallback, and it could not be stated.

WHY THIS EXISTS
---------------
`shape.py` offers exactly two ways to configure the shaping lane:

  the PAIR   `SHAPE_OLLAMA` + `SHAPE_MODEL` -- one host, one model.
  the LADDER `SHAPE_LADDER`                 -- ordered rungs, fallback, and the
                                               warm-first ranking that picks a
                                               resident model before a cold one.

MEASURED 2026-12-15 on this box, and both were broken in opposite directions:

  * The PAIR worked (verified against the live 3090) but has NO FALLBACK: a
    stated-but-dead pair raises ShaperUnavailable and the ladder is never
    consulted, so one host going down takes shaping with it.
  * The LADDER was a hardcoded literal with no environment surface at all --
    `grep -c FLEET_LANE_URL comms-lane/shape.py` = 0, and `SHAPE_LADDER` appeared
    only as the declaration and its readers. Its two rungs are a TEST-NET
    documentation address and a dead loopback, so `resolve_lane()` with no
    override raised ShaperUnavailable on EVERY default call while the 3090 sat
    IDLE with `qwen3.5:27b` listed:

        5080 vLLM :8000            -> 000 (DOWN)
        3090 192.168.1.124:11434   -> 200, lists qwen3.5:27b, /api/ps EMPTY
        resolve_lane()             -> ShaperUnavailable

    So the fleet had an idle local model and the shaper could not reach it, while
    work that could have been shaped locally was going to billed lanes. That is
    the INCREASE-USAGE and DECREASE-TOKENS defect at once.

The fix keeps the redaction (this file is published, so a real host does not
belong in a commit) and adds the place a real host DOES belong: an environment
variable read at import.

WHAT IS ASSERTED
----------------
  1. A stated ladder is used, in order, and the default path resolves on it.
  2. A malformed value is REFUSED with a named cause -- never silently replaced
     by the built-in ladder, because an operator who thinks they re-pointed the
     ladder and did not is in the same trap as one who thinks a dead lane is idle.
  3. `SHAPE_LADDER_SOURCE` distinguishes a stated ladder from the built-in one:
     "your rungs are wrong" and "nobody configured this box" have opposite
     remedies and used to share one sentence.
  4. The no-resolve advice names the ladder as the remedy and states the pair's
     missing fallback, instead of recommending the pair unconditionally.

WHAT IS NOT ASSERTED: that a stated ladder makes a dead host work. It does not,
and an arm pins that exhausting a stated ladder still raises.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / "comms-lane" / "shape.py"
PRE_FIX_COMMIT = "a42cf11"   # literal sha, never HEAD or HEAD~1

FLEET = {"http://192.168.1.124:11434": {"qwen3.5:27b"}}
LIVE = "http://192.168.1.124:11434"


def _load(path, name="shape_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _prober(fleet):
    def probe(where, _timeout):
        return fleet.get(where)
    return probe


# ------------------------------------------------------------ the ladder ---

def test_a_stated_ladder_is_read_in_order(monkeypatch):
    """The operator's own rungs, in the order they wrote them."""
    monkeypatch.setenv(
        "SHAPE_LADDER",
        json.dumps([[LIVE, "qwen3.5:27b"], ["http://127.0.0.1:11434", "other"]]))
    mod = _load(MODULE)
    assert mod.SHAPE_LADDER_SOURCE == "env", mod.SHAPE_LADDER_SOURCE
    assert mod.SHAPE_LADDER_PROBLEM is None, mod.SHAPE_LADDER_PROBLEM
    assert mod.SHAPE_LADDER == ((LIVE, "qwen3.5:27b"),
                                ("http://127.0.0.1:11434", "other")), mod.SHAPE_LADDER


def test_the_default_path_resolves_on_a_stated_ladder(monkeypatch):
    """THE ARM THAT BITES. With no SHAPE_OLLAMA/SHAPE_MODEL and no caller args,
    the default path must reach a lane through the stated ladder -- which is the
    exact call that raised ShaperUnavailable before the fix while the 3090 was
    idle."""
    monkeypatch.delenv("SHAPE_OLLAMA", raising=False)
    monkeypatch.delenv("SHAPE_MODEL", raising=False)
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([[LIVE, "qwen3.5:27b"]]))
    mod = _load(MODULE)
    got = mod.resolve_lane(prober=_prober(FLEET),
                           loaded_prober=lambda _w, _t: None)
    assert got == (LIVE, "qwen3.5:27b"), got


def test_an_unstated_ladder_still_ships_the_redacted_builtin(monkeypatch):
    """CONTROL, other direction: with nothing stated, the module must not
    suddenly need configuration. The redacted built-in ladder stays, and the
    source says so -- otherwise every pre-existing caller breaks."""
    monkeypatch.delenv("SHAPE_LADDER", raising=False)
    mod = _load(MODULE)
    assert mod.SHAPE_LADDER_SOURCE == "builtin", mod.SHAPE_LADDER_SOURCE
    assert mod.SHAPE_LADDER == mod.BUILTIN_SHAPE_LADDER


def test_a_stated_ladder_that_is_exhausted_still_raises(monkeypatch):
    """NOT A CLAIM THE FIX MAKES: a ladder makes fallback possible, not a dead
    host alive. Exhausting a stated ladder must still refuse."""
    monkeypatch.delenv("SHAPE_OLLAMA", raising=False)
    monkeypatch.delenv("SHAPE_MODEL", raising=False)
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([[LIVE, "absent-model"]]))
    mod = _load(MODULE)
    try:
        mod.resolve_lane(prober=_prober(FLEET),
                         loaded_prober=lambda _w, _t: None)
    except mod.ShaperUnavailable as exc:
        assert "192.168.1.124" in str(exc), str(exc)
    else:
        raise AssertionError("an exhausted stated ladder resolved anyway")


# ------------------------------------------------------- refusal, not ignore ---

def test_malformed_ladder_is_refused_with_a_named_cause(monkeypatch):
    """An operator who thinks they re-pointed the ladder and did not is in the
    same expensive trap as one who thinks a dead lane is idle."""
    monkeypatch.setenv("SHAPE_LADDER", "not json at all")
    mod = _load(MODULE)
    assert mod.SHAPE_LADDER_PROBLEM is not None, "a malformed ladder was accepted"
    assert "not valid JSON" in mod.SHAPE_LADDER_PROBLEM
    assert mod.SHAPE_LADDER_SOURCE == "env", (
        "a refused ladder reported itself as builtin, which would send an "
        "operator to configure a box that was already configured")


def test_a_non_pair_rung_is_refused(monkeypatch):
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([["http://h:1"]]))
    mod = _load(MODULE)
    assert mod.SHAPE_LADDER_PROBLEM is not None
    assert "rung 1" in mod.SHAPE_LADDER_PROBLEM


def test_a_non_http_host_is_refused(monkeypatch):
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([["192.168.1.124:11434", "m"]]))
    mod = _load(MODULE)
    assert mod.SHAPE_LADDER_PROBLEM is not None
    assert "http(s)" in mod.SHAPE_LADDER_PROBLEM


def test_a_refused_ladder_does_not_silently_fall_back(monkeypatch):
    """The refusal must be VISIBLE at the point of use, not just stored. A silent
    fallback to the built-in rungs would report the operator's own hosts as
    'never dialled documentation addresses', naming the wrong cause entirely."""
    monkeypatch.delenv("SHAPE_OLLAMA", raising=False)
    monkeypatch.delenv("SHAPE_MODEL", raising=False)
    monkeypatch.setenv("SHAPE_LADDER", "[[oops")
    mod = _load(MODULE)
    try:
        mod.resolve_lane(prober=_prober(FLEET),
                         loaded_prober=lambda _w, _t: None)
    except mod.ShaperUnavailable as exc:
        msg = str(exc)
        assert "not valid JSON" in msg, (
            "the refusal never reached the failure text: %r" % (msg[-300:],))
    else:
        raise AssertionError("a malformed ladder resolved a lane")


# ---------------------------------------------------------------- advice ---

def test_the_advice_names_the_ladder_when_none_was_stated(monkeypatch):
    """The old text recommended SHAPE_OLLAMA/SHAPE_MODEL unconditionally, which
    is a trap: the pair has no fallback, so following that advice trades a dead
    ladder for a single dead host."""
    monkeypatch.delenv("SHAPE_LADDER", raising=False)
    monkeypatch.delenv("SHAPE_OLLAMA", raising=False)
    monkeypatch.delenv("SHAPE_MODEL", raising=False)
    mod = _load(MODULE)
    advice = mod._ladder_advice()
    assert "SHAPE_LADDER" in advice, advice
    assert "pair with no fallback" in advice, (
        "the advice recommends the pair without stating its missing fallback: %r"
        % (advice,))


def test_the_advice_blames_the_operators_own_rungs_when_stated(monkeypatch):
    """Opposite remedy, opposite sentence: a stated ladder that resolved nothing
    is the operator's rungs, not a missing configuration."""
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([[LIVE, "qwen3.5:27b"]]))
    mod = _load(MODULE)
    advice = mod._ladder_advice()
    assert "came from SHAPE_LADDER" in advice, advice
    assert "no ladder was stated" not in advice.lower(), (
        "a stated ladder was blamed as unstated: %r" % (advice,))


# -------------------------------------------------------- by-value control ---

def test_control_the_pre_fix_module_could_not_be_configured():
    """NEGATIVE CONTROL, BY VALUE. At a42cf11 the ladder was a hardcoded literal
    with no environment surface, so an operator with an idle local model could
    not route shaping to it. Both harms asserted, plus the absent vocabulary."""
    raw = subprocess.run(
        ["git", "-C", str(ROOT), "show",
         "%s:comms-lane/shape.py" % PRE_FIX_COMMIT],
        capture_output=True)
    if raw.returncode != 0:
        # FAIL, never skip -- a skipped control measures nothing.
        raise AssertionError(
            "pinned pre-fix blob %s:comms-lane/shape.py unavailable (%s), so this "
            "control cannot run and the guard is unproven"
            % (PRE_FIX_COMMIT, raw.stderr.decode("utf-8", "replace")[:200]))
    body = raw.stdout.decode("utf-8")
    assert "SHAPE_LADDER_ENV" not in body, "the pinned pre-fix source already has the fix"
    assert "_ladder_from_env" not in body, "the pinned pre-fix source already reads env"

    # Harm 1: the human-readable evidence -- no environment variable name.
    assert 'SHAPE_LADDER"' not in body.replace("SHAPE_LADDER =", ""), (
        "the pre-fix source mentions a SHAPE_LADDER env variable")

    # Harm 2: drive it. The pre-fix module must IGNORE SHAPE_LADDER entirely and
    # keep its redacted built-in rungs.
    target = pathlib.Path(os.environ.get("TEMP", ".")) / "prefix_shape_control.py"
    target.write_text(body, encoding="utf-8")
    os.environ["SHAPE_LADDER"] = json.dumps([[LIVE, "qwen3.5:27b"]])
    try:
        pre = _load(target, "shape_prefix_by_value")
        assert not hasattr(pre, "SHAPE_LADDER_ENV"), (
            "the pre-fix module has the env surface, so this control bounds nothing")
        assert not hasattr(pre, "SHAPE_LADDER_SOURCE"), (
            "the pre-fix module can report which ladder answered; it could not")
        assert pre.SHAPE_LADDER == (("http://203.0.113.11:11434", "qwen3.5:27b"),
                                    ("http://127.0.0.1:11434", "qwen2.5:0.5b")), (
            "the pre-fix ladder changed with the environment, so it was "
            "configurable after all: %r" % (pre.SHAPE_LADDER,))
        # The default path on a real fleet resolves on neither rung.
        try:
            pre.resolve_lane(prober=_prober(FLEET),
                             loaded_prober=lambda _w, _t: None)
        except pre.ShaperUnavailable:
            pass
        else:
            raise AssertionError(
                "the pre-fix default path resolved on this fleet, so the defect "
                "this file pins would not have existed")
        advice = pre.__dict__.get("_ladder_advice")
        assert advice is None, "the pre-fix module already had the advice helper"
    finally:
        os.environ.pop("SHAPE_LADDER", None)
