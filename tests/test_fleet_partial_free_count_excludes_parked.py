"""The partial-capacity line counted a PARKED slot as a FREE one.

MEASURED 2026-12-05 by running the real ``main()`` over a synthetic llama.cpp
server: 4 slots, slot 0 busy, slot 1 holding ``id_task 158`` with its busy flag
CLEAR, slots 2-3 free. The summary printed

    [1] loaded local server(s) with free slots (MEASURED partial capacity:
        part 3/4 free)

3/4 free, from ``total - busy``. It never asked whether any of the remainder
were parked. The spare-capacity line twelve lines above it was taught on
2026-12-04 that "a slot holding an assigned task is not evidence of freedom",
and this line kept the arithmetic that says it is: same figure, same fleet,
same single /slots read.

WHY IT COSTS MONEY IN THIS DIRECTION
------------------------------------
3/4 free invites a dispatch. The honest 2/4 free -- with the third slot named as
parked -- is a different routing decision. This is the repo's standing class
again, one layer down from the 12-05 headline fix: a real number reported
without the fact that decides whether it can be used, and a qualifier that only
one of two adjacent sentences was allowed to consult.

THE SCOPING THAT CAUSED IT
--------------------------
``_park_note`` was written as a CLOSURE inside the spare-capacity branch, so the
partial branch three lines below it could not call it. It is now a module-level
function plus ``_free_slots``, the single place the free figure is computed, so
the arithmetic cannot drift away from the qualifier again.

WHAT IS NOT WEAKENED
--------------------
The predicate is unchanged on purpose (``total - busy > 0`` and ``busy > 0``).
Narrowing it to the honest free count would drop a lane whose remaining slots
are ALL parked out of the summary entirely -- manufacturing a new silence while
fixing a false figure. Such a lane now prints ``0/N free`` with its parked slots
named, which is the true statement (arm 3).

A lane with no parked slot renders BYTE-IDENTICALLY to before (arm 4). A gate
that changes every line it touches cannot be trusted to have changed only the
wrong one.

HOW THE ARMS ARE SPLIT
----------------------
  TestGuard          fails pre-fix BY VALUE: the pre-fix module prints 3/4 free
                     for the same row.
  TestCounterArms    green on BOTH trees: clean lane unchanged, saturated server
                     still silent, unread /slots still neither, all-parked lane
                     prints 0/N rather than vanishing.
  TestNegativeControl  materialises ``fleet_probe`` from the PINNED pre-fix sha
                     into its own directory and shows the 3/4 on the same row.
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
PREFIX_SHA = "d2de5542cf550cb0da6d2f8380012610bf96c591"

PARKED = [{"slot": 1, "id_task": 158, "prompt_tokens": 19, "processed": 0}]


def _row(slots=(4, 1), parked=None, lane="part", serving=True,
         model_count=1, slots_error=None, slots_cause=None):
    """One row shaped exactly as ``probe()`` emits.

    ``resident`` is a list, not None, for a llama.cpp lane: the ``local``
    predicate in the report drops a hosted-shaped row, and a control built on a
    row the report ignores measures nothing.
    """
    return {
        "lane": lane, "url": "http://example.invalid", "kind": "llamacpp",
        "reachable": True, "models": ["m"], "model_count": model_count,
        "resident": ["m"], "resident_count": 1, "serving": serving,
        "resident_error": None, "slots": slots, "slots_error": slots_error,
        "slots_cause": slots_cause, "slot_ctx": 4096, "slot_ctx_slots": 4,
        "parked": parked, "key_source": None, "latency_ms": 1, "error": None,
    }


def _render(monkeypatch, module, row):
    """Render the summary for one hand-built row.

    Both trees receive the SAME dict, so the only difference in the output is
    the figure each one chooses -- which is what makes this a control over the
    arithmetic rather than over a probe or a network.
    """
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: [row])
    out = []
    monkeypatch.setattr(
        "builtins.print",
        lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    module.main([])
    return "\n".join(out)


def _partial_line(out):
    return [ln for ln in out.splitlines() if "partial capacity" in ln]


# --------------------------------------------------------------------------
# THE GUARD.
# --------------------------------------------------------------------------
class TestGuard:
    def test_a_parked_slot_is_not_counted_as_free(self, monkeypatch):
        """THE GUARD. 4 slots, 1 busy, 1 parked -> 2 free, not 3."""
        out = _render(monkeypatch, fleet_probe, _row(parked=PARKED))
        assert "partial capacity" in out, (
            "this arm is about the partial-capacity line; it was not "
            "printed:\n" + out)
        assert "2/4 free" in out, (
            "a slot holding an assigned task was counted as free, so the "
            "line invites a dispatch onto a slot that is not evidence of "
            "freedom:\n" + out)
        assert "3/4 free" not in out, (
            "the pre-fix arithmetic (total - busy) is still in the output:\n"
            + out)

    def test_the_free_figure_carries_the_parked_note(self, monkeypatch):
        """The number and the fact that qualifies it travel together."""
        out = _render(monkeypatch, fleet_probe, _row(parked=PARKED))
        assert "holds task 158" in out, (
            "the line dropped the parked slot entirely instead of naming "
            "it:\n" + out)
        assert "not counted busy, not counted free" in out, (
            "the note must keep refusing to call the slot either busy or "
            "free:\n" + out)

    def test_the_note_names_every_parked_slot(self, monkeypatch):
        """Two parked slots are two facts, not one representative fact."""
        out = _render(monkeypatch, fleet_probe, _row(
            slots=(4, 1),
            parked=[{"slot": 1, "id_task": 158},
                    {"slot": 2, "id_task": 159}]))
        assert "1/4 free" in out, (
            "4 slots, 1 busy, 2 parked -> exactly 1 free:\n" + out)
        assert "holds task 158" in out and "holds task 159" in out, (
            "a parked slot was silently omitted from the note:\n" + out)


# --------------------------------------------------------------------------
# COUNTER-ARMS: must stay GREEN on BOTH trees.
# --------------------------------------------------------------------------
class TestCounterArms:
    def test_clean_lane_renders_byte_identically(self, monkeypatch):
        """No parked slot -> the line is exactly what it always was."""
        out = _render(monkeypatch, fleet_probe, _row(parked=[]))
        assert "part 3/4 free" in out, (
            "a lane with no parked slot changed, which means the fix moved a "
            "line that was not wrong:\n" + out)
        assert "holds task" not in out, out

    def test_saturated_server_is_never_partial(self, monkeypatch):
        """Every slot busy: no free-slot claim of either kind."""
        out = _render(monkeypatch, fleet_probe,
                      _row(slots=(4, 4), parked=[]))
        assert "partial capacity" not in out, (
            "a saturated server was announced as partial capacity:\n" + out)

    def test_unread_slots_are_not_partial_capacity(self, monkeypatch):
        """A 401 is 'could not ask', never 'some slots free'."""
        out = _render(monkeypatch, fleet_probe, _row(
            slots=None, parked=None, slots_error="HTTP 401",
            slots_cause=fleet_probe.SLOTS_CAUSE_AUTH, serving=True))
        assert "partial capacity" not in out, (
            "a lane whose /slots was never read was given a free-slot "
            "figure:\n" + out)

    def test_all_remaining_parked_still_prints_rather_than_vanishing(
            self, monkeypatch):
        """THE SILENCE ARM. 2 slots busy, 2 parked -> 0 free, and that is stated.

        Narrowing the predicate to the honest free count would have dropped
        this lane out of the summary entirely. A lane that disappears while you
        fix a false figure about it has been fixed into invisibility.
        """
        out = _render(monkeypatch, fleet_probe, _row(
            slots=(4, 2),
            parked=[{"slot": 2, "id_task": 158},
                    {"slot": 3, "id_task": 159}]))
        assert "partial capacity" in out, (
            "a lane with no genuinely free slot vanished from the summary "
            "instead of reporting 0 free:\n" + out)
        assert "0/4 free" in out, (
            "the honest count for this lane is 0 free:\n" + out)
        assert "holds task 158" in out, out

    def test_spare_line_is_untouched_by_this_change(self, monkeypatch):
        """The all-free branch has its own note and must not double-apply it."""
        out = _render(monkeypatch, fleet_probe, _row(
            slots=(4, 0), parked=PARKED))
        assert "spare capacity" in out, out
        assert "partial capacity" not in out, (
            "an all-free lane leaked into the partial line:\n" + out)
        assert "0/4" in out, out


# --------------------------------------------------------------------------
# THE NEGATIVE CONTROL: the pinned pre-fix module, run on the same row.
# --------------------------------------------------------------------------
def _load_prefix_module(tmpdir):
    """Materialise ``fleet_probe`` from PREFIX_SHA into its own directory.

    Read with ``git show`` (the blob, not the working tree) so the control is
    immune to whatever the fix left behind.
    """
    src = subprocess.run(
        ["git", "-C", str(ROOT), "show", "%s:%s" % (PREFIX_SHA, PREFIX_FILE)],
        capture_output=True, check=True).stdout
    path = pathlib.Path(tmpdir) / "fleet_probe_prefix.py"
    path.write_bytes(src)
    return path


class TestNegativeControl:
    def test_the_pin_still_carries_the_defect(self):
        """A pin that quietly acquired the fix must fail loudly, not skip."""
        src = subprocess.run(
            ["git", "-C", str(ROOT), "show",
             "%s:%s" % (PREFIX_SHA, PREFIX_FILE)],
            capture_output=True, check=True).stdout.decode("utf-8")
        assert 'r["slots"][0] - r["slots"][1]' in src, (
            "the pinned pre-fix source no longer contains the arithmetic this "
            "control exists to demonstrate -- the pin has moved onto a fixed "
            "tree and the control is vacuous")
        assert "_free_slots" not in src, (
            "the pinned source already has the fix, so it cannot fail")

    def test_prefix_tree_counts_the_parked_slot_as_free(self, monkeypatch):
        """THE CONTROL: the same row renders 3/4 free on the pre-fix tree."""
        with tempfile.TemporaryDirectory() as td:
            path = _load_prefix_module(td)
            spec = importlib.util.spec_from_file_location(
                "fleet_probe_prefix_mod", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            out = _render(monkeypatch, mod, _row(parked=PARKED))
            assert "3/4 free" in out, (
                "the pre-fix tree did NOT reproduce the defect, so the guard "
                "above is not proven load-bearing:\n" + out)
            assert "2/4 free" not in out, (
                "the pre-fix tree already printed the honest count:\n" + out)
            assert "holds task" not in out, (
                "the pre-fix tree already printed the parked note on this "
                "line, so the 3/4 above may have come from a different "
                "defect:" + out)

    def test_prefix_tree_leaves_a_clean_lane_alone(self, monkeypatch):
        """The control's own counter-arm: the defect is specific, not global."""
        with tempfile.TemporaryDirectory() as td:
            path = _load_prefix_module(td)
            spec = importlib.util.spec_from_file_location(
                "fleet_probe_prefix_mod2", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            out = _render(monkeypatch, mod, _row(parked=[]))
            assert "part 3/4 free" in out, (
                "the pre-fix tree differs on a clean lane too, so the 3/4 "
                "above is not evidence of the parked-slot defect:\n" + out)
