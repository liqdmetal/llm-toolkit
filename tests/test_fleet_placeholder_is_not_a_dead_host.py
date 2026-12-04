"""A documentation address was reported as a host that dialled and timed out.

THE CONTRADICTION, MEASURED 2026-12-14 at 19f119f2
--------------------------------------------------
`probe()` classifies a row whose configured address is an RFC 5737 / RFC 2606
placeholder and says so in three fields:

    address_is_placeholder        True
    address_placeholder_reason    documentation address in 203.0.113.0/24
    unreachable_cause             placeholder_address

and the human report prints section `[3]` for exactly those rows: "configured
address is a placeholder, so no real machine was dialled".

`_pair_verdict()` then read `reachable` FIRST, so for the same host it emitted

    shaping host http://203.0.113.11:11434 (3090) did not answer --
    URLError: <urlopen error timed out>

ONE report, TWO OPPOSITE ACCOUNTS of one event: "never dialled" in section [3],
"dialled and timed out" in the [shaper] line. The second is the one an operator
acts on -- it says the 3090 is slow or wedged -- and it is false: nothing was
ever sent to 203.0.113.11, because that address is not the 3090. It is reserved
documentation space that shape.py's ladder rung 1 happens to name.

So the remedy the false sentence points at (chase a slow host) is not the remedy
the real cause needs (repoint the ladder). Standing defect class of this lane, on
the axis of CAUSE rather than of value.

FIX: a placeholder is its own cause, tested before `reachable`, and says "was
NEVER DIALLED" with the reason the row already carries. A placeholder is not a
dead host, exactly as "never probed" is not "probed and found empty".
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMS = os.path.join(ROOT, "comms-lane")
if COMMS not in sys.path:
    sys.path.insert(0, COMMS)

import fleet_probe  # noqa: E402

#: The COMMIT that still carries the defect, never a blob sha and never HEAD.
#: A blob sha only works as `git show <blob>` -- `git show <blob>:<path>` exits
#: 128, and the three control arms below silently SKIPPED until this was fixed.
#: A skipped control is not a control: measured, 6 passed / 3 skipped on the
#: first run. HEAD is equally wrong, because committing this fix moves HEAD onto
#: the fixed tree and leaves every control nothing to fail on.
PREFIX_COMMIT = "a15248c"
PREFIX_FILE = "comms-lane/fleet_probe.py"

PLACEHOLDER = "http://203.0.113.11:11434"


def _placeholder_row():
    """A row as `probe()` actually builds one for a TEST-NET address.

    Built through the real classifier rather than by hand, so the fixture cannot
    drift from the fields the fix reads.
    """
    return fleet_probe.probe("3090", PLACEHOLDER, "ollama", timeout=0.2)


def _dead_row(url="http://127.0.0.1:9"):
    """A REAL address that nothing answers on -- the state this fix must keep."""
    return fleet_probe.probe("dead", url, "ollama", timeout=0.2)


def _prefix_source():
    """The pinned pre-fix source, decoded deliberately.

    MEASURED 2026-12-04: this read was `subprocess.run(..., text=True)` with no
    `encoding=`, so the bytes were decoded with the LOCALE codec -- cp1252 on
    this box (`locale.getpreferredencoding(False)` -> cp1252, `sys.flags.utf8_mode`
    -> 0). The pinned blob at a15248c is 82,695 B of VALID UTF-8 that is NOT
    valid cp1252: byte 0x9d sits at offset 36,250 and is undefined in cp1252, so
    the reader thread died with `UnicodeDecodeError: 'charmap' codec can't decode
    byte 0x9d in position 36250` and `blob.stdout` came back None.

    The damage was three RED control arms, all reporting the wrong thing:

        test_control_the_pre_fix_module_calls_it_a_timeout
        test_control_the_pre_fix_module_has_no_placeholder_branch
        test_control_the_two_verdicts_disagree
            TypeError: write() argument must be str, not None
            TypeError: argument of type 'NoneType' is not iterable

    A decode failure wearing the costume of "the pre-fix module did not do the
    thing", which is precisely the reading that would have made this guard look
    load-bearing when it was measuring nothing. Read BYTES and decode in
    process, so the codec is stated rather than inherited from the machine.
    """
    blob = subprocess.run(
        ["git", "show", "%s:%s" % (PREFIX_COMMIT, PREFIX_FILE)],
        capture_output=True, cwd=ROOT)
    if blob.returncode != 0:
        pytest.skip("pre-fix commit %s unavailable" % PREFIX_COMMIT)
    if blob.stdout is None:
        raise AssertionError(
            "git show produced no stdout at all (rc=%r, stderr=%r) -- the pinned "
            "pre-fix blob was never read, so this control cannot measure it"
            % (blob.returncode, (blob.stderr or b"")[:200]))
    try:
        return blob.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AssertionError(
            "the pinned pre-fix blob at %s is not valid UTF-8 (%s); this control "
            "needs an encoding it can actually decode before it can measure "
            "anything" % (PREFIX_COMMIT, exc))


def _load_prefix():
    source = _prefix_source()
    path = os.path.join(COMMS, "_prefix_placeholder_fleet_probe.py")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(source)
    try:
        spec = importlib.util.spec_from_file_location("_prefix_placeholder_fp", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# THE FIX, on rows the real classifier produced
# ---------------------------------------------------------------------------

def test_placeholder_row_is_actually_marked_as_one():
    """The premise. If probe() stopped flagging it, every arm below is vacuous."""
    row = _placeholder_row()
    assert row["address_is_placeholder"] is True, row
    assert row["unreachable_cause"] == "placeholder_address", row


def test_placeholder_is_reported_as_never_dialled():
    verdict, detail, listed, lane = fleet_probe._pair_verdict(
        [_placeholder_row()], PLACEHOLDER, "qwen3.5:27b")
    assert verdict is None, "a placeholder must not produce a verdict: %r" % detail
    assert "NEVER DIALLED" in detail, detail
    assert "RFC 5737" in detail, "the reason the row carries is dropped: " + detail


def test_placeholder_never_claims_a_timeout():
    """The exact false sentence. This is the defect, stated as an assertion."""
    _v, detail, _l, _ln = fleet_probe._pair_verdict(
        [_placeholder_row()], PLACEHOLDER, "qwen3.5:27b")
    assert "timed out" not in detail.lower(), (
        "a documentation address was reported as a host that answered nothing "
        "in time -- nothing was ever sent to it: " + detail)


def test_a_real_dead_host_still_reports_a_timeout():
    """The other direction: the fix must not swallow the genuine case.

    A placeholder and a dead real host both yield `None`, and they must still be
    told apart -- otherwise this fix traded one collapse for another.
    """
    row = _dead_row()
    assert row["address_is_placeholder"] is False, row
    verdict, detail, _l, _ln = fleet_probe._pair_verdict(
        [row], row["url"], "qwen3.5:27b")
    assert verdict is None
    assert "did not answer" in detail, detail
    assert "NEVER DIALLED" not in detail, (
        "a real address that refused was reported as never dialled: " + detail)


def test_the_two_causes_are_not_the_same_sentence():
    _v1, phased, _l, _ln = fleet_probe._pair_verdict(
        [_placeholder_row()], PLACEHOLDER, "qwen3.5:27b")
    dead = _dead_row()
    _v2, ddetail, _l, _ln = fleet_probe._pair_verdict([dead], dead["url"], "q")
    assert phased != ddetail


def test_ladder_reason_names_never_dialled_for_its_placeholder_rung():
    """End to end on the real ladder: shape.py's rung 1 is the placeholder."""
    import shape
    rung1_host = shape.SHAPE_LADDER[0][0]
    assert fleet_probe.placeholder_address_reason(rung1_host), (
        "rung 1 of the real ladder is no longer a placeholder, so this arm no "
        "longer exercises the defect")
    rows = [_placeholder_row()]
    out = fleet_probe.shaper_capacity(rows)
    assert out["carried"] is None, out
    assert "NEVER DIALLED" in out["reason"], out["reason"]


# ---------------------------------------------------------------------------
# NEGATIVE CONTROL -- by value, on the real pre-fix source
# ---------------------------------------------------------------------------

def test_control_the_pre_fix_module_calls_it_a_timeout():
    pre = _load_prefix()
    row = pre.probe("3090", PLACEHOLDER, "ollama", timeout=0.2)
    verdict, detail, _l, _ln = pre._pair_verdict([row], PLACEHOLDER, "qwen3.5:27b")
    assert verdict is None
    assert "did not answer" in detail, (
        "the pinned blob no longer produces the defect, so this control "
        "measures nothing: " + detail)
    assert "NEVER DIALLED" not in detail


def test_control_the_pre_fix_module_has_no_placeholder_branch():
    source = _prefix_source()
    assert "NEVER DIALLED" not in source, (
        "the pinned commit already carries this fix, so it is not the pre-fix "
        "source")
    assert "address_is_placeholder" in source, (
        "the pinned commit does not even classify placeholders, so the control "
        "would fail for an unrelated reason")


def test_control_the_two_verdicts_disagree():
    """The control and the fix must produce DIFFERENT sentences for one host."""
    pre = _load_prefix()
    row = pre.probe("3090", PLACEHOLDER, "ollama", timeout=0.2)
    _v, old, _l, _ln = pre._pair_verdict([row], PLACEHOLDER, "qwen3.5:27b")
    _v, new, _l, _ln = fleet_probe._pair_verdict(
        [_placeholder_row()], PLACEHOLDER, "qwen3.5:27b")
    assert old != new, "the fix changed nothing about this sentence"
