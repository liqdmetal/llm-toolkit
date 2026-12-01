"""A lane with no free slot must not be filed under "spare capacity".

THE DEFECT, MEASURED 2026-12-07 against the live fleet
-----------------------------------------------------
`3090-defiant` answered `/slots` with 4 slots, `0` counted busy, and ALL FOUR
slots holding assigned task ids (979, 1005, 1012, 1235). Its honest free count
is therefore 4 - 0 - 4 = 0. The report still printed

    [1] loaded local server(s) with no slot counted busy
        (MEASURED spare capacity: 3090-defiant 0/4 busy, n_ctx 4096
         [slot 0 holds task 979 -- not counted busy, not counted free], ...)

Every term of that sentence invites the dispatch this tool exists to prevent:
the line is filed under SPARE CAPACITY, the figure reads `0/4` with "busy" as
its only noun, and the head count says one loaded server is spare. A router
reading it sends work to a card with no free slot.

An earlier fix in this branch (c2d0af2) taught the HEADLINE to stop claiming
"every slot free" when a lane carried a parked slot. It left the request line
still called spare capacity, which is the same defect one step further from the
words: the qualifier got honest and the claim it qualified did not.

WHAT THE FIX DOES
-----------------
The spare predicate is left alone -- narrowing it would drop such a lane out of
the summary entirely and manufacture a new silence. The EMISSION splits:

  * at least one genuinely free slot -> the spare-capacity line exactly as
    before, byte-identically for a clean lane;
  * no free slot -> its own line saying the capacity was NOT established, with
    `N/M free` (a measured zero, because /slots answered) and the parked slots
    still named.

Neither lane is dropped, and the claim each line makes is the one its evidence
supports.

HOW THE ARMS ARE SPLIT
----------------------
  TestGuard          a zero-free lane must leave the spare-capacity line.
  TestCounterArms    must stay GREEN on BOTH trees: clean lane byte-identical,
                     a lane with one parked slot and three free still spare,
                     partial capacity unchanged, saturated never spare, and an
                     unread parked state is not a held task.
  test_negative_control_*  materialises fleet_probe from the PINNED pre-fix
                     BLOB and shows the spare-capacity sentence on the same
                     hand-built row.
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

#: The pre-fix tree, pinned by BLOB sha -- never read as HEAD. Committing the
#: fix moves HEAD onto the fixed tree, which would leave the control nothing to
#: fail on. `git cat-file -t` answers "blob" for this id, so the loader uses
#: `cat-file blob`; appending ":<path>" to a blob id dies "bad object".
PREFIX_BLOB = "2f5c8d2ac028aeea4b3ee09bd6bfe3b80e60ed01"

#: The live shape: four slots holding tasks with their busy flags clear.
FOUR_PARKED = [
    {"slot": 0, "id_task": 979, "prompt_tokens": 19, "processed": 0},
    {"slot": 1, "id_task": 1005, "prompt_tokens": 19, "processed": 0},
    {"slot": 2, "id_task": 1012, "prompt_tokens": 19, "processed": 0},
    {"slot": 3, "id_task": 1235, "prompt_tokens": 19, "processed": 0},
]

ONE_PARKED = [{"slot": 3, "id_task": 158, "prompt_tokens": 19, "processed": 0}]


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
    def test_a_lane_with_no_free_slot_is_not_spare_capacity(self, monkeypatch):
        """THE GUARD. The request line must not promise a slot that is taken."""
        out = _render(monkeypatch, fleet_probe, _row(parked=FOUR_PARKED))
        assert "spare capacity" not in out, (
            "a lane whose every slot holds an assigned task was filed under "
            "spare capacity, which is the dispatch this tool exists to "
            "prevent:\n" + out)
        assert "NO free slot despite no busy flag" in out, (
            "the zero-free lane did not get its own line, so the capacity "
            "claim was removed by silence rather than by a true "
            "statement:\n" + out)
        assert "capacity NOT established" in out, (
            "the line must state that capacity was not established, not leave "
            "the reader to infer it:\n" + out)

    def test_the_zero_free_line_still_names_the_held_tasks(self, monkeypatch):
        """The evidence travels with the verdict, as it did before the split."""
        out = _render(monkeypatch, fleet_probe, _row(parked=FOUR_PARKED))
        assert "holds task 979" in out and "holds task 1235" in out, (
            "the parked slots stopped being named, so the reader cannot check "
            "the verdict:\n" + out)
        assert "0/4 free" in out, (
            "the zero-free line must report the MEASURED free count -- /slots "
            "answered, so 0 is a measurement here and not an unread "
            "field:\n" + out)


# --------------------------------------------------------------------------
# COUNTER-ARMS: must stay GREEN on BOTH trees.
# --------------------------------------------------------------------------
class TestCounterArms:
    def test_a_clean_lane_keeps_the_original_sentence(self, monkeypatch):
        """A lane with every slot genuinely free must not change at all."""
        out = _render(monkeypatch, fleet_probe, _row(parked=[]))
        assert "every slot free" in out, (
            "a lane with no parked slot changed wording, so the hedge now "
            "appears everywhere and says nothing:\n" + out)
        assert "spare capacity" in out, out
        assert "0/4 busy" in out, (
            "the clean lane's figure moved; it is not this fix's subject:\n"
            + out)
        assert "NO free slot" not in out, out

    def test_one_parked_slot_among_free_ones_is_still_spare(self, monkeypatch):
        """Splitting on the free count must not exile a usable lane."""
        out = _render(monkeypatch, fleet_probe, _row(parked=ONE_PARKED))
        assert "spare capacity" in out, (
            "a lane with three free slots and one held task is spare capacity "
            "and must stay on that line:\n" + out)
        assert "no slot counted busy" in out, (
            "the parked qualifier was lost:\n" + out)
        assert "NO free slot" not in out, out

    def test_partial_capacity_is_unchanged(self, monkeypatch):
        out = _render(monkeypatch, fleet_probe, _row(slots=(4, 2), parked=[]))
        assert "partial capacity" in out, out
        assert "2/4 free" in out, out
        assert "NO free slot" not in out, out

    def test_a_saturated_lane_is_still_not_spare(self, monkeypatch):
        out = _render(monkeypatch, fleet_probe, _row(slots=(4, 4),
                                                    parked=FOUR_PARKED))
        assert "spare capacity" not in out, out

    def test_an_unread_parked_state_is_not_a_held_task(self, monkeypatch):
        """None means the read never happened, which is not a held task."""
        out = _render(monkeypatch, fleet_probe, _row(parked=None))
        assert "every slot free" in out, (
            "an unread parked state was treated as a held task:\n" + out)
        assert "NO free slot" not in out, out


# --------------------------------------------------------------------------
# NEGATIVE CONTROL: the pinned pre-fix tree.
# --------------------------------------------------------------------------
def _prefix_module():
    """Materialise fleet_probe from the PRE-FIX blob into its own directory.

    Outside the repo so sys.path cannot fall back to the fixed module, which
    would make the control measure the fixed tree twice.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix="fleet-zero-free-prefix-"))
    src = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_BLOB],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "zero_free" not in src, (
        "PREFIX_BLOB %s already carries the fix, so it is not the pre-fix tree "
        "and this control bounds nothing" % PREFIX_BLOB[:12])
    (d / "fleet_probe.py").write_text(src, encoding="utf-8", newline="")
    spec = importlib.util.spec_from_file_location(
        "fleet_probe_zero_free_prefix", d / "fleet_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_negative_control_prefix_files_no_free_slot_as_spare_capacity(
        monkeypatch):
    """Red on the pre-fix tree, green here -- by VALUE, not by absence.

    The pre-fix tree is shown to print the spare-capacity line WITH the parked
    bracket in the same sentence. That combination is the defect itself, so
    this control measures the wording and not a missing renderer: the old tree
    had both facts and made a request it had already disqualified.
    """
    pre = _prefix_module()
    row = _row(parked=FOUR_PARKED)

    old = _render(monkeypatch, pre, row)
    assert "spare capacity" in old, (
        "the pre-fix tree did not print the spare line at all, so this control "
        "measures a renderer gap and not the false claim:\n" + old)
    assert "holds task 979" in old, (
        "the pre-fix tree did not carry the parked bracket either, so the two "
        "claims never appeared together and this control proves nothing:\n"
        + old)
    assert "NO free slot despite no busy flag" not in old, (
        "the pre-fix tree already distinguished a zero-free lane, so this "
        "control bounds nothing:\n" + old)

    monkeypatch.undo()
    new = _render(monkeypatch, fleet_probe, row)
    assert "spare capacity" not in new, (
        "the fixed tree still files a zero-free lane under spare "
        "capacity:\n" + new)
    assert "holds task 979" in new, (
        "the fixed tree dropped the bracket:\n" + new)
