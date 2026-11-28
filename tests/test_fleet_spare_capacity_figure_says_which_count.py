"""The spare-capacity line printed a bare `0/4` under the label "spare capacity",
which reads as "none of four slots are spare" for a lane where all four ARE.

MEASURED 2026-12-07 by rendering one hand-built row through `main()`:

    --- 4/4 free       [1] loaded local server(s) with every slot free
                           (MEASURED spare capacity: 3090-defiant 0/4, n_ctx 4096)
    --- all 4 held     [1] loaded local server(s) with no slot counted busy
                           (MEASURED spare capacity: 3090-defiant 0/4, n_ctx 4096
                            [slot 0 holds task 100, ... not counted busy, not
                            counted free])
    --- 1 held         [1] loaded local server(s) with no slot counted busy
                           (MEASURED spare capacity: 3090-defiant 0/4, n_ctx 4096
                            [slot 3 holds task 158 -- not counted busy, not
                            counted free])

The first and the second are the SAME string `3090-defiant 0/4` for opposite
facts: four slots spare and zero slots spare. The `0` is a literal in the format
string and `4` is `slots[0]`, the TOTAL -- so the figure is the BUSY count with
no word saying so. Three lines below, the partial-capacity line prints
`%d/%d free` from `_free_slots`, so this report uses one `N/M` shape to mean
busy in one sentence and free in the next.

The label makes it worse than ambiguous: "spare capacity: X 0/4" invites a
reader to conclude the lane has no spare capacity, when a lane on this line has
BY CONSTRUCTION zero busy slots. A router that trusts the sentence skips the
only lane whose capacity is measured and falls through to a billed frontier
lane -- the exact outcome `fleet_probe` exists to prevent, arrived at through
the probe's own certificate. Same class as the 12-05 headline fix: a real
number reported without the fact that decides whether it can be used.

WHAT THE FIX DOES
-----------------
One word, on the figure that needed it:

    (MEASURED spare capacity: 3090-defiant 0/4 busy, n_ctx 4096)

The partial line already says "free", the lane row says "0/4 slots busy", and
the number itself is untouched -- what the busy flags measured is unchanged,
and `_free_slots` remains the one place free is computed.

HOW THE ARMS ARE SPLIT
----------------------
  TestGuard           the spare figure must name its count, and the two capacity
                      lines must not use one shape for opposite facts.
  TestCounterArms     must stay GREEN on BOTH trees: the total, the n_ctx
                      suffix and the partial line's own "free" wording are
                      different facts and do not move.
  test_negative_control_*  materialises `fleet_probe` from the PINNED pre-fix
                      blob and shows the unlabelled figure on the same row, so
                      the pair fails BY VALUE if the word is ever dropped.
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

#: The blob BEFORE this fix, pinned by sha and never read as HEAD: committing
#: the fix moves HEAD onto the fixed tree, which would leave the control
#: nothing to fail on and turn it red for the wrong reason.
PREFIX_SHA = "e494549200026a45643f49118edd0ad9e0639925"

PARKED_ONE = [{"slot": 3, "id_task": 158, "prompt_tokens": 19, "processed": 0}]
PARKED_ALL = [{"slot": i, "id_task": 100 + i, "prompt_tokens": 19,
               "processed": 0} for i in range(4)]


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


def _capacity_line(out):
    """Just the spare/partial capacity sentence, whitespace-normalised."""
    for line in out.splitlines():
        if "capacity" in line:
            return " ".join(line.split())
    return ""


def _load_prefix():
    """Materialise the pinned pre-fix module in its own directory.

    Copied beside the live package so the module's own imports resolve, then
    loaded under a distinct name so it cannot shadow the fixed one.
    """
    blob = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_SHA],
        capture_output=True, check=True).stdout
    tmp = tempfile.mkdtemp(prefix="fleet-probe-prefix-")
    path = pathlib.Path(tmp) / "fleet_probe_prefix.py"
    path.write_bytes(blob)
    spec = importlib.util.spec_from_file_location("fleet_probe_prefix", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fleet_probe_prefix"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# THE GUARD.
# --------------------------------------------------------------------------
class TestGuard:
    def test_the_spare_figure_names_the_count_it_reports(self, monkeypatch):
        """THE GUARD. `0/4` under "spare capacity" must say what `0` is."""
        out = _render(monkeypatch, fleet_probe, _row(parked=[]))
        line = _capacity_line(out)
        assert "spare capacity" in line, (
            "this arm is about the spare-capacity line; it was not printed:\n"
            + out)
        assert "3090-defiant 0/4 busy" in line, (
            "the spare figure does not name its count, so `0/4` reads as "
            "'none of four spare' on a lane where all four are:\n" + line)

    def test_the_two_capacity_lines_do_not_use_one_shape_for_opposite_facts(
            self, monkeypatch):
        """Spare says busy, partial says free -- and both say which."""
        spare = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(parked=[])))
        partial = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(slots=(4, 1), parked=[])))
        assert "0/4 busy" in spare, (
            "the spare line's figure is unlabelled, so it collides with the "
            "partial line's:\n" + spare)
        assert "3/4 free" in partial, (
            "the partial line stopped saying 'free', so the two figures are "
            "indistinguishable again:\n" + partial)

    def test_a_fully_held_lane_is_not_rendered_like_a_fully_free_one(
            self, monkeypatch):
        """The collision in the DEFECT statement: same string, opposite facts.

        SUPERSEDED IN MECHANISM, KEPT IN INTENT (2026-12-07). This arm was
        written when both lanes shared one line and only the figure's label
        separated them. The zero-free fix moved the held lane to its own
        line, which breaks the collision harder than the label did -- so the
        label assertion no longer applies to the held arm and asserting it
        would freeze the weaker fix. What must stay true is what this arm was
        FOR: the two facts must never render alike, and the held lane must
        never be offered as capacity.
        """
        free = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(parked=[])))
        held = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(parked=PARKED_ALL)))
        assert "0/4 busy" in free, (
            "the free lane must still state its measured busy count, "
            "labelled:\n%s" % free)
        assert "spare capacity" not in held, (
            "the fully held lane is being offered as capacity again:\n"
            "%s" % held)
        assert free != held, (
            "a fully free lane and a fully held lane render identically, so "
            "the report cannot be read for the routing decision it exists "
            "to support")


# --------------------------------------------------------------------------
# COUNTER-ARMS: must stay GREEN on BOTH trees.
# --------------------------------------------------------------------------
class TestCounterArms:
    def test_the_total_slot_count_is_unchanged(self, monkeypatch):
        """The denominator is not this fix's subject."""
        line = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(parked=[])))
        assert "/4" in line, (
            "the total slot count moved:\n" + line)

    def test_the_context_suffix_survives_the_label(self, monkeypatch):
        """`n_ctx` and its coverage note are a different fact."""
        line = _capacity_line(
            _render(monkeypatch, fleet_probe, _row(parked=[])))
        assert "n_ctx 4096" in line, (
            "the measured context suffix was displaced by the label:\n" + line)

    def test_the_clean_headline_is_untouched(self, monkeypatch):
        """The headline wording was pinned on 12-05 and must not drift."""
        out = _render(monkeypatch, fleet_probe, _row(parked=[]))
        assert "every slot free" in out, (
            "the 12-05 headline fix regressed while labelling the figure:\n"
            + out)

    def test_a_saturated_server_still_renders_no_capacity_line(
            self, monkeypatch):
        out = _render(monkeypatch, fleet_probe, _row(slots=(4, 4), parked=[]))
        assert "spare capacity" not in out, (
            "a fully busy server rendered as spare capacity:\n" + out)


# --------------------------------------------------------------------------
# NEGATIVE CONTROL: the pinned pre-fix tree.
# --------------------------------------------------------------------------
def test_negative_control_the_prefix_figure_carries_no_label(monkeypatch):
    """Fails BY VALUE if the label is dropped again.

    The pinned tree prints the identical `0/4` for a fully free lane and never
    says what the `0` counts; the fixed tree says `0/4 busy` on the same row.
    """
    prefix = _load_prefix()
    out = _render(monkeypatch, prefix, _row(parked=[]))
    line = _capacity_line(out)
    assert "spare capacity" in line, (
        "the pinned tree did not print the spare line, so this control is "
        "measuring nothing:\n" + out)
    assert "3090-defiant 0/4" in line, (
        "the pinned tree no longer renders the unlabelled figure this fix "
        "addresses:\n" + line)
    assert "busy" not in line, (
        "the pinned pre-fix tree already names the count, so the fix is not "
        "load-bearing and this control is vacuous:\n" + line)


def test_negative_control_both_trees_disagree_by_value(monkeypatch):
    """The pair, stated once: same row, different sentence.

    Two separate renders, each patching and then restoring `builtins.print`,
    so neither tree's output leaks into the other's.
    """
    prefix_line = _capacity_line(
        _render(monkeypatch, _load_prefix(), _row(parked=[])))
    monkeypatch.undo()
    fixed_line = _capacity_line(
        _render(monkeypatch, fleet_probe, _row(parked=[])))
    assert prefix_line != fixed_line, (
        "both trees render the same sentence, so no control exists:\n%s"
        % prefix_line)
    assert "0/4 busy" in fixed_line and "0/4 busy" not in prefix_line, (
        "pre-fix=%r fixed=%r -- the difference is not the label"
        % (prefix_line, fixed_line))
