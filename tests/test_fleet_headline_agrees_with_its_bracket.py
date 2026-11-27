"""The spare-capacity headline claimed "every slot free" in the same breath as
its own bracket reported a slot holding an assigned task.

MEASURED 2026-12-05 by running `fleet_probe.py` against the live fleet. The
summary line read, in full:

    [1] loaded local server(s) with every slot free (MEASURED spare capacity:
        3090-defiant 0/4, n_ctx 4096 [slot 3 holds task 158 -- not counted
        busy, not counted free])

The parenthetical was written on 2026-12-04 to REFUSE the choice: `/slots`
cannot decide whether a clear busy flag with a held task means reserved work
about to prefill or state left behind by a finished one, so the note says the
slot is neither busy nor free. Then the headline, twelve lines of code earlier,
announced EVERY SLOT FREE -- the one answer the bracket exists to withhold.

A qualifier that contradicts the claim it qualifies is decoration. Worse, this
is the reading a router acts on: the sentence is what a human or a script
scans, and it says the lane is entirely available while the lane is holding an
assigned task. That is this repo's standing defect class in its sharpest form
yet -- not a zero standing in for an absence, but a MAXIMUM ("every") standing
in for an unmeasured slot.

The 12-04 fix even documented the gap and stopped there: "the word 'every slot
free' was still an overstatement, because a slot holding an assigned task is
not evidence of freedom." The comment was right; the sentence it sat above was
still wrong.

WHAT THE FIX DOES
-----------------
The claim the busy flags actually support is that no slot was COUNTED busy, so
that is what the headline says wherever a spare lane carries a parked slot:

    [1] loaded local server(s) with no slot counted busy (MEASURED spare
        capacity: 3090-defiant 0/4, n_ctx 4096 [slot 3 holds task 158 -- not
        counted busy, not counted free])

"every slot free" is kept for the fleet where it is literally true. A lane with
no parked slot renders BYTE-IDENTICALLY to before -- that is the counter-arm,
not a nicety, because a hedge that appears everywhere says nothing and would
make the honest sentence useless.

HOW THE ARMS ARE SPLIT
----------------------
  TestGuard          the headline must not claim what the bracket withholds.
                     Fails pre-fix BY VALUE: the pre-fix tree prints "every
                     slot free" for the same row.
  TestCounterArms    must stay GREEN on BOTH trees: clean lane keeps the old
                     headline verbatim, an unread parked state is not a held
                     task, the bracket still prints, and the busy count is a
                     different fact that does not move.
  test_negative_control_*  materialises `fleet_probe` from the PINNED pre-fix
                     sha into its own directory and shows the contradiction on
                     the same hand-built row.
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import fleet_probe  # noqa: E402

PREFIX_FILE = "comms-lane/fleet_probe.py"

#: The last commit BEFORE this fix, pinned by sha and never read as HEAD:
#: committing the fix moves HEAD onto the fixed tree, which would leave the
#: control nothing to fail on and turn it red for the wrong reason.
PREFIX_SHA = "c2d0af2208613b63420a7557b3294426f8f44a48"

PARKED = [{"slot": 3, "id_task": 158, "prompt_tokens": 19, "processed": 0}]


def _row(slots=(4, 0), parked=None, lane="3090-defiant", serving=True):
    return {
        "lane": lane, "url": "http://example.invalid", "kind": "llamacpp",
        "reachable": True, "models": ["m"], "model_count": 1,
        "resident": ["m"], "resident_count": 1, "serving": serving,
        "resident_error": None, "slots": slots, "slots_error": None,
        "slots_cause": None, "slot_ctx": 4096, "slot_ctx_slots": 4,
        "parked": parked, "key_source": None, "latency_ms": 1, "error": None,
    }


def _render(monkeypatch, module, row):
    """Render the summary for one hand-built row.

    Both trees receive the SAME dict, so the only difference in the output is
    the sentence each one chooses -- which is what makes this a control over
    the wording rather than over a probe or a network.
    """
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: [row])
    out = []
    monkeypatch.setattr(
        "builtins.print",
        lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    module.main([])
    return "\n".join(out)


# --------------------------------------------------------------------------
# THE GUARD.
# --------------------------------------------------------------------------
class TestGuard:
    def test_a_held_task_is_not_announced_as_every_slot_free(self, monkeypatch):
        """THE GUARD. The headline must not make the choice its bracket refuses."""
        out = _render(monkeypatch, fleet_probe, _row(parked=PARKED))
        assert "spare capacity" in out, (
            "this arm is about the spare-capacity headline; it was not printed:"
            "\n" + out)
        assert "every slot free" not in out, (
            "the headline announced EVERY SLOT FREE while the lane was holding "
            "an assigned task, which is the one answer the bracket exists to "
            "withhold:\n" + out)
        assert "no slot counted busy" in out, (
            "the headline must state the claim the busy flags actually support "
            "-- that no slot was COUNTED busy:\n" + out)

    def test_the_headline_does_not_contradict_the_bracket(self, monkeypatch):
        """The two claims travel together or the qualifier is decoration."""
        out = _render(monkeypatch, fleet_probe, _row(parked=PARKED))
        assert "holds task 158" in out, (
            "the bracket stopped naming the held task, so this arm no longer "
            "measures the contradiction:\n" + out)
        assert "not counted busy, not counted free" in out, (
            "the note must keep refusing to call the slot either busy or "
            "free:\n" + out)
        assert not ("every slot free" in out and "holds task" in out), (
            "the headline and its own bracket disagree:\n" + out)


# --------------------------------------------------------------------------
# COUNTER-ARMS: must stay GREEN on BOTH trees.
# --------------------------------------------------------------------------
class TestCounterArms:
    def test_a_clean_lane_keeps_the_original_headline(self, monkeypatch):
        """The hedge must not spread: with no held task the old wording stays."""
        out = _render(monkeypatch, fleet_probe, _row(parked=[]))
        assert "every slot free" in out, (
            "a lane with no parked slot changed wording, so the qualifier now "
            "appears everywhere and says nothing:\n" + out)
        assert "no slot counted busy" not in out, out
        assert "0/4" in out, out

    def test_an_unread_parked_state_is_not_a_held_task(self, monkeypatch):
        """None means the read never happened, which is not a held task."""
        out = _render(monkeypatch, fleet_probe, _row(parked=None))
        assert "every slot free" in out, (
            "an unread parked state was treated as a held task:\n" + out)
        assert "holds task" not in out, out

    def test_the_busy_count_is_a_different_fact_and_does_not_move(
            self, monkeypatch):
        out = _render(monkeypatch, fleet_probe, _row(slots=(4, 1),
                                                     parked=PARKED))
        assert "1/4 slots busy" in out, (
            "the lane row's busy count moved; it is not this fix's subject:\n"
            + out)

    def test_a_saturated_server_is_never_called_spare_capacity(
            self, monkeypatch):
        out = _render(monkeypatch, fleet_probe, _row(slots=(4, 4),
                                                     parked=PARKED))
        assert "spare capacity" not in out, (
            "a fully busy server rendered as spare capacity:\n" + out)


# --------------------------------------------------------------------------
# NEGATIVE CONTROL: the pinned pre-fix tree.
# --------------------------------------------------------------------------
def _prefix_module():
    """Materialise `fleet_probe` from the PRE-FIX sha into its own directory.

    Outside the repo so sys.path cannot fall back to the fixed module, which
    would make the control measure the fixed tree twice.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix="fleet-headline-prefix-"))
    src = subprocess.run(
        ["git", "-C", str(ROOT), "show", PREFIX_SHA + ":" + PREFIX_FILE],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "any_parked" not in src, (
        "PREFIX_SHA %s already carries the fix, so it is not the pre-fix tree "
        "and this control bounds nothing" % PREFIX_SHA[:12])
    (d / "fleet_probe.py").write_text(src, encoding="utf-8", newline="")
    spec = importlib.util.spec_from_file_location(
        "fleet_probe_headline_prefix", d / "fleet_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_negative_control_prefix_headline_contradicts_its_own_bracket(
        monkeypatch):
    """Red on the pre-fix tree, green here -- by VALUE, not by absence.

    The pre-fix tree is shown to print the spare line WITH the parked bracket
    and WITH "every slot free" in the same sentence. That combination is the
    defect itself, so this control measures the wording and not a missing
    renderer: the old tree had both facts and stated a claim the second one
    contradicts.
    """
    pre = _prefix_module()
    row = _row(parked=PARKED)

    old = _render(monkeypatch, pre, row)
    assert "spare capacity" in old, (
        "the pre-fix tree did not print the spare line at all, so this control "
        "measures a renderer gap and not the contradiction:\n" + old)
    assert "every slot free" in old, (
        "the pre-fix tree did not claim every slot free, so there was no "
        "defect to fix:\n" + old)
    assert "holds task 158" in old, (
        "the pre-fix tree did not carry the bracket either, so the two claims "
        "never appeared together and this control proves nothing:\n" + old)

    monkeypatch.undo()
    new = _render(monkeypatch, fleet_probe, row)
    assert "every slot free" not in new, (
        "the fixed tree still claims every slot free over a held task:\n" + new)
    assert "no slot counted busy" in new, (
        "the fixed tree did not state the supported claim:\n" + new)
    assert "holds task 158" in new, (
        "the fixed tree dropped the bracket:\n" + new)
