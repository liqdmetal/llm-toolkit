"""The no-ladder advice named a SHAPE to set and no way to FIND a pair.

WHY THIS EXISTS
---------------
`shape._ladder_advice()` is the only sentence a caller gets when the shaping
ladder resolves nothing. ROUTING.md rule 1 turns that refusal into "use the
caller's own prompt", so this sentence is the whole of what an operator learns
when the token lever is OFF.

MEASURED 2026-12-16 on DESKTOP-V52NF2O with the fleet in its current shape:

    5080 vLLM 127.0.0.1:8000          -> 000 (owner's own stop, not a fault)
    resolve_lane()                    -> ShaperUnavailable
    3090 192.168.1.124:11434          -> 200, /api/tags lists qwen3.5:27b
    shape_with_usage(...) on it       -> ShaperUnavailable:
                                         "listed on ... but could not be loaded
                                         (HTTP 500); out of memory"

The advice printed for that state said, in full:

    Set SHAPE_LADDER to a JSON array of [host, model] pairs -- e.g.
    '["http://HOST:11434","MODEL"]' -- to keep fallback and warm-first ranking.
    (SHAPE_OLLAMA + SHAPE_MODEL also work, as one pair with no fallback.)

It named the VARIABLE and the SHAPE and never named a way to learn a HOST or a
MODEL. On a published file that is unavoidable in the text itself (a real host
does not belong in a commit) -- but the box already ships a tool that answers
exactly that question, and the advice did not mention it.

TWO STEPS THE OLD TEXT OMITTED, both measured rather than assumed:

  1. The discovery tool exists and its own roster is redacted the same way, so
     a BARE run cannot answer either. MEASURED this run: `fleet_probe.py
     --json` with no override printed the 3090 as `NOT DIALLED` with
     `models None` while that card answered /api/tags 200 listing
     qwen3.5:27b; the same probe with FLEET_LANE_URL_3090=http://HOST:11434
     reported `reachable True, models ['qwen3.5:27b'], address_source
     FLEET_LANE_URL_3090`. An advice that named the tool without this caveat
     would send an operator to a command that reports their live fleet as
     absent -- the ABSENT-AS-NOT-DIALLED confusion this repo keeps removing.
  2. A resolved pair is not a loadable one. The 3090 above resolves and then
     answers HTTP 500 out of memory because another server holds that card.
     `shape_with_usage` names that rather than blocking, and the advice now
     says so, because an operator who fixes the ladder and still gets a
     refusal needs to know the next cause is the CARD and not the config.

WHAT IS ASSERTED
  1. The builtin-ladder branch names the discovery tool AND its override caveat
     AND the load caveat.
  2. The refusal an operator actually receives carries the clause -- the advice
     function is wired into the message, not merely present beside it.
  3. The other two branches are UNCHANGED and still say their own opposite
     remedies: a stated-but-dead ladder must not be told "no ladder was
     stated", and a malformed value must keep its own refusal.

WHAT IS NOT ASSERTED: that any host is routable, that the roster ships a real
address, or that a resolved lane can load its model. None of those moved.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / "comms-lane" / "shape.py"

#: A BLOB id, read with `git cat-file blob`. `git show <blob>:path` is a TREE
#: lookup and dies "bad object". Never a revision expression like HEAD~1 --
#: that slides forward and the control silently stops measuring the defect.
PRE_FIX_BLOB = "1401b3200814e43355169233fee7755b7750c979"

LIVE = "http://192.168.1.124:11434"


def _load(path, name="shape_advice_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _nothing_prober(_where, _timeout):
    """Every rung resolves nothing, so resolve_lane() must raise."""
    return None


def _unstated(monkeypatch):
    """The builtin-ladder population: nothing configured at all."""
    for name in ("SHAPE_LADDER", "SHAPE_OLLAMA", "SHAPE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return _load(MODULE, "shape_advice_builtin")


# --------------------------------------------------------------- the guards
def test_the_builtin_advice_names_a_way_to_find_a_pair(monkeypatch):
    """GUARD. The sentence must name the discovery tool, not just the shape.

    Naming only the variable leaves an operator who does not already know a
    host and a model with nothing to run -- which on this box was a live state,
    not a hypothetical.
    """
    mod = _unstated(monkeypatch)
    advice = mod._ladder_advice()

    assert "fleet_probe" in advice, (
        "the advice names SHAPE_LADDER but no tool that reports a routable "
        "host and its listed models: %r" % advice)
    assert "--json" in advice, (
        "the advice names the probe but not the machine-readable call: %r"
        % advice)


def test_the_advice_warns_that_a_bare_probe_cannot_answer(monkeypatch):
    """GUARD for the trap I measured: the probe's own roster is redacted too.

    Without this clause the advice sends an operator to a command whose default
    output reports their live fleet as NOT DIALLED -- a fix that reports the
    thing it was meant to find as absent.
    """
    mod = _unstated(monkeypatch)
    advice = mod._ladder_advice()

    assert "FLEET_LANE_URL" in advice, (
        "the advice does not name the per-lane override, so a bare probe "
        "reports placeholders as absent with no stated next step: %r" % advice)
    assert "NOT DIALLED" in advice or "not dialled" in advice.lower(), (
        "the advice does not say what a bare probe prints for a LAN box: %r"
        % advice)


def test_the_advice_warns_that_a_resolved_pair_may_not_load(monkeypatch):
    """GUARD. The measured second failure: resolves, then HTTP 500 out of memory.

    An operator who fixes the ladder and still gets ShaperUnavailable needs the
    next cause named, or they go on fixing the config.
    """
    mod = _unstated(monkeypatch)
    advice = mod._ladder_advice()

    assert "500" in advice or "out of memory" in advice, (
        "the advice stops at 'a pair exists' and never says a listed model "
        "can still fail to load: %r" % advice)


def test_the_refusal_an_operator_receives_carries_the_clause(monkeypatch):
    """THE ARM THAT BITES. A helper nobody calls is decoration, not a fix.

    Drives the real `resolve_lane()` into its refusal and requires the raised
    message -- what a caller actually sees under ROUTING.md rule 1 -- to carry
    the discovery clause.
    """
    mod = _unstated(monkeypatch)
    with pytest.raises(mod.ShaperUnavailable) as caught:
        mod.resolve_lane(prober=_nothing_prober,
                         loaded_prober=lambda _w, _t: None)

    message = str(caught.value)
    assert "fleet_probe" in message, (
        "the raised refusal does not carry the discovery clause, so the fix "
        "lives in a function no caller reads: %r" % message)
    assert "FLEET_LANE_URL" in message, message


def test_a_stated_but_dead_ladder_is_still_blamed_on_the_rungs(monkeypatch):
    """CONTROL, other population. Opposite remedy must keep opposite words."""
    monkeypatch.delenv("SHAPE_OLLAMA", raising=False)
    monkeypatch.delenv("SHAPE_MODEL", raising=False)
    monkeypatch.setenv("SHAPE_LADDER", json.dumps([[LIVE, "qwen3.5:27b"]]))
    mod = _load(MODULE, "shape_advice_stated")

    advice = mod._ladder_advice()

    assert "came from SHAPE_LADDER" in advice, advice
    assert "no ladder was stated" not in advice.lower(), (
        "a stated ladder was blamed as unstated: %r" % advice)
    # The discovery clause belongs to the UNCONFIGURED case; an operator who
    # stated rungs already knows where they point.
    assert "fleet_probe" not in advice, (
        "the discovery clause leaked into the population that already stated "
        "a ladder: %r" % advice)


def test_a_malformed_value_keeps_its_own_refusal(monkeypatch):
    """CONTROL. A refused value is not an unconfigured one."""
    monkeypatch.setenv("SHAPE_LADDER", "not-json")
    mod = _load(MODULE, "shape_advice_malformed")

    advice = mod._ladder_advice()

    assert mod.SHAPE_LADDER_PROBLEM, "a malformed value was accepted"
    assert "not valid JSON" in advice, advice
    assert "fleet_probe" not in advice, (
        "a malformed value was answered with the discovery clause instead of "
        "its own refusal: %r" % advice)


# ------------------------------------------------------- the negative control
def _pre_fix_module():
    """The pinned pre-fix blob as a real module, in-process.

    Materialised in the TEMP dir, never inside the repo tree -- a by-value
    control must not leave an untracked file beside the code it measures.
    """
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True)
    if proc.returncode != 0:
        # FAIL, never skip -- a skipped control measures nothing.
        raise AssertionError(
            "pinned pre-fix blob %s unavailable (%s), so this control cannot "
            "run and the guard is unproven"
            % (PRE_FIX_BLOB, proc.stderr.decode("utf-8", "replace")[:200]))
    source = proc.stdout.decode("utf-8")

    # Pin the ARTIFACT, not the topic. `fleet_probe` appears in the pre-fix
    # source for an unrelated reason (a docstring says this module is imported
    # BY fleet_probe), so a whole-file grep for the word asserts the topic and
    # not the advice text -- my first draft did exactly that and was red for a
    # reason that had nothing to do with the defect. The artifact THIS control
    # measures is the returned advice string, and the behavioural arms below do
    # the measuring.
    assert "_ladder_advice" in source, (
        "the pinned blob has no advice helper, so it is the wrong pin")
    assert "TO FIND A PAIR AT ALL" not in source, (
        "the pinned blob already carries the discovery clause; wrong artifact")

    target = pathlib.Path(os.environ.get("TEMP", ".")) / (
        "prefix_shape_advice_%s.py" % PRE_FIX_BLOB[:12])
    target.write_bytes(proc.stdout)
    try:
        return _load(target, "shape_advice_prefix_by_value")
    finally:
        target.unlink(missing_ok=True)


def test_the_pre_fix_advice_could_not_point_at_a_pair(monkeypatch):
    """NEGATIVE CONTROL, by value.

    It must fail for the DEFECT'S reasons: the pre-fix advice names the
    variable and never a way to discover a routable host or model. A control
    that dies of an import error, a syntax error or a decode error has measured
    nothing, so those are separate failures.
    """
    for name in ("SHAPE_LADDER", "SHAPE_OLLAMA", "SHAPE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    pre = _pre_fix_module()

    advice = pre._ladder_advice()

    # It DID name the variable, so the control is measuring the omission and
    # not a module that failed to load.
    assert pre.SHAPE_LADDER_ENV in advice, (
        "the pre-fix advice does not even name the variable, so this control "
        "is measuring the wrong thing: %r" % advice)
    assert "fleet_probe" not in advice, (
        "the pre-fix advice already pointed at a discovery tool (returned %r), "
        "so this control is not measuring the defect" % advice)
    assert "FLEET_LANE_URL" not in advice, (
        "the pre-fix advice already named the per-lane override: %r" % advice)
