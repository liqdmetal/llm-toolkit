"""Three opposite remedies wore one phrase, and one report gave a lane two accounts.

THE DEFECT -- `residency unread` was computed from `resident is None` alone.
That one predicate is true in three situations whose fixes are mutually
exclusive:

    the configured address was never a real machine   -> name a real address
    the address was dialled and the daemon is dead    -> start the daemon
    the daemon answered but /api/ps failed            -> fix the /api/ps read

MEASURED 2026-12-03 at a1117d0, against the live run's own row shapes. The
rendered capacity line was:

    [1/3] local lanes SERVING (idle: none; residency unread: 3090, 3090-defiant)

and the SAME report, a few lines above it, gave those two lanes the opposite
account:

    3090         NOT DIALLED  documentation address in 203.0.113.0/24 (RFC 5737)
    3090-defiant DOWN        URLError [WinError 10061] actively refused

So one report held two accounts of one lane, and the loud one was the wrong one.
A reader told "residency unread" goes looking at an /api/ps read on a card that
was never dialled, and restarts nothing on a daemon that is genuinely dead --
which is the remedy that would have worked.

The bucket is KEPT. It is what stops these lanes entering the SERVING numerator,
and dropping them would shrink the fleet -- the failure direction this file has
already been burnt by. What changes is that each cause inside it is named, and a
cause nobody recognises stays `unclassified` rather than being folded into one of
the three.

WHAT IS ASSERTED
    The RENDERED LINE through main(), with probe_all stubbed -- the contract
    every test in this directory uses. Asserting a helper's return value would
    bound nothing, because the helper did not exist before the fix.

CONTROLS
    1. BY VALUE: pre-fix blob 42a855bf materialised and run must render ONE
       phrase for all three causes and never mention any of the three remedies.
       A literal commit is used, never `HEAD~1`: a revision expression
       re-resolves as commits land, which silently turns the control into a
       measurement of the fix.
    2. A placeholder lane and a refused lane must not render identically.
    3. A reachable lane whose /api/ps failed must not be described as dead.
    4. An unrecognised cause is `unclassified`, never silently one of the three.
    5. The bucket count is unchanged: the denominator still includes every lane
       it included before, so the fleet is not shrunk by the fix.
"""

import io
import os
import subprocess
import sys
import types
from contextlib import redirect_stdout

import pytest

#: Import the lane module ONCE and put ``sys.path`` back afterwards.
#:
#: OWN ERROR, measured 2026-12-12: this file first did a bare module-scope
#: ``sys.path.insert(0, .../comms-lane)`` and never undid it. Collection happens
#: once, before any other test runs, so the entry survived the whole session and
#: every later test resolved imports through it -- the same residue the sibling
#: file had already been fixed for. A file whose whole subject is a lane report
#: must not change the process for every later test.
_saved_path = list(sys.path)
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comms-lane"))
    import fleet_probe  # noqa: E402
finally:
    sys.path[:] = _saved_path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE_FIX_REV = "a1117d0"
PRE_FIX_PATH = "comms-lane/fleet_probe.py"

PLACEHOLDER = "http://203.0.113.11:11434"   # RFC 5737 TEST-NET
REFUSED = "http://192.168.1.124:11434"      # dialled, actively refused
PSFAIL = "http://192.168.1.124:11435"       # reachable, /api/ps failed
SERVING = "http://192.168.1.124:18082"


def _row(lane, url, *, reachable=True, resident_error=None, serving=False,
         placeholder=False, resident=1):
    """One probe row in the shape probe() returns."""
    if resident_error is not None or not reachable:
        resident = None
    return {
        "lane": lane, "url": url, "kind": "local", "reachable": reachable,
        "models": ["m"] if reachable else None, "model_count": 1,
        "resident": resident, "resident_count": 1 if resident else 0,
        "serving": serving, "resident_error": resident_error,
        "unreachable_cause": "placeholder_address" if placeholder else None,
        "address_placeholder_reason": (
            "documentation address in 203.0.113.0/24 (RFC 5737 TEST-NET)"
            if placeholder else None),
        "slots": None, "slots_error": None, "not_lane": None,
        "latency_ms": 1, "error": None,
    }


def _run(rows, monkeypatch, module=fleet_probe):
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = module.main([])
    assert rc == 0, "a dead lane is data; main() must still exit 0"
    return buf.getvalue()


def _capacity_line(out):
    for line in out.splitlines():
        if "local lanes SERVING" in line:
            return line
    return None


THREE_CAUSES = [
    _row("3090", PLACEHOLDER, reachable=False, placeholder=True),
    _row("3090-defiant", REFUSED, reachable=False,
         resident_error="URLError [WinError 10061] actively refused"),
    _row("3090-psfail", PSFAIL, resident_error="HTTPError 500"),
    _row("3090-inkling", SERVING, resident=1, serving=True),
]


# --------------------------------------------------------------- the guard ---

def test_each_unread_cause_is_named_separately(monkeypatch):
    """THE GUARD. Three causes, three phrases, each with its own remedy."""
    line = _capacity_line(_run(THREE_CAUSES, monkeypatch))
    assert line is not None, "no capacity line was printed"
    low = line.lower()
    assert "never dialled" in low, (
        "a lane whose configured address is a placeholder was not named as "
        "never dialled -- the reader is sent to a daemon that was never "
        "addressed: %r" % (line,))
    assert "daemon dead" in low, (
        "a lane that was dialled and refused was not named as dead: %r"
        % (line,))
    assert "/api/ps failed" in low, (
        "a reachable lane whose residency read failed was not named: %r"
        % (line,))


def test_the_two_accounts_are_gone(monkeypatch):
    """The lane section [3] calls NOT DIALLED must not render as an unread
    daemon, and the one its own table row calls DOWN must not either."""
    line = _capacity_line(_run(THREE_CAUSES, monkeypatch))
    low = line.lower()
    # The placeholder lane is under the never-dialled phrase, not the dead one.
    never = low.split("never dialled", 1)[1].split(";", 1)[0]
    assert "3090" in never, "the placeholder lane is not under its cause: %r" % (line,)
    assert "3090-defiant" not in never, (
        "a dead daemon was filed under 'never dialled': %r" % (line,))


def test_a_reachable_lane_whose_read_failed_is_not_called_dead(monkeypatch):
    line = _capacity_line(_run(THREE_CAUSES, monkeypatch))
    low = line.lower()
    # Segment on the phrase itself, not on the remainder of the line: the loose
    # split I wrote first put the /api/ps clause inside the "dead" segment and
    # reported a correct line as a defect.
    dead = low.split("daemon dead", 1)[1].split(";", 1)[0]
    assert "3090-psfail" not in dead, (
        "a reachable lane was described as a dead daemon: %r" % (line,))
    psfail = low.split("/api/ps failed", 1)[1].split(";", 1)[0]
    assert "3090-psfail" in psfail, (
        "the reachable-but-unreadable lane is not under its own cause: %r"
        % (line,))


def test_the_bucket_is_not_shrunk_by_the_fix(monkeypatch):
    """The denominator must still count every lane it counted before."""
    line = _capacity_line(_run(THREE_CAUSES, monkeypatch))
    assert "[1/4]" in line, (
        "the fix changed how many lanes the capacity line accounts for: %r"
        % (line,))
    assert "residency unread" in line


def test_the_unclassified_branch_is_unreachable_by_construction(monkeypatch):
    """`unclassified` is a defensive branch, and this records WHY it is never
    rendered: a local row with `resident is None`, `reachable` True and
    `resident_error is None` fails the `local` predicate itself, so it is not
    counted at all. The branch stays because a future edit to that predicate
    could admit one, and it must then be named rather than folded into a cause
    that carries a remedy. Asserting the current truth keeps the branch from
    being quietly deleted as dead code.
    """
    rows = [_row("weird", "http://192.168.1.124:19999", resident=None,
                 resident_error=None, reachable=True, serving=False)]
    out = _run(rows, monkeypatch)
    assert _capacity_line(out) is None, (
        "a row with no residency answer and no error entered the local "
        "capacity count: %r" % (out,))
    assert "unclassified" not in out, (
        "the defensive cause leaked into a report it does not describe")


def test_a_healthy_fleet_says_nothing_about_unread(monkeypatch):
    """The note must not fire where there is nothing unread, or it becomes noise
    and the arms above stop being read."""
    rows = [_row("3090-inkling", SERVING, resident=1, serving=True)]
    line = _capacity_line(_run(rows, monkeypatch))
    assert line is not None
    assert "residency unread" not in line, line


# ------------------------------------------------------- control, by value ---

class TestTheControlRunsThePreFixSource(object):
    """NEGATIVE CONTROL by value on a PINNED commit."""

    @classmethod
    def setup_class(cls):
        src = subprocess.run(
            ["git", "show", "%s:%s" % (PRE_FIX_REV, PRE_FIX_PATH)],
            cwd=REPO, capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        assert src.returncode == 0, (
            "cannot materialise %s:%s, so this control measures nothing: %s"
            % (PRE_FIX_REV, PRE_FIX_PATH, src.stderr.strip()))
        cls.source = src.stdout

    def _module(self):
        mod = types.ModuleType("fleet_probe_prefix")
        mod.__file__ = os.path.join(REPO, PRE_FIX_PATH)
        exec(compile(self.source, mod.__file__, "exec"), mod.__dict__)
        return mod

    def test_the_pinned_blob_is_really_pre_fix(self):
        # "never dialled" ALONE is not the check: the pre-fix source already
        # carried an unrelated sentence contrasting "never dialled" with
        # "dialled and timed out" in a different context. The fix's own marker
        # is the helper that classifies the causes.
        assert "_unread_cause" not in self.source, (
            "the pinned blob already carries the fix, so this control measures "
            "nothing")
        assert 'unread = [r for r in local if r["resident"] is None]' in self.source

    def test_the_prefix_renders_one_phrase_for_three_causes(self, monkeypatch):
        prefix = self._module()
        line = _capacity_line(_run(THREE_CAUSES, monkeypatch, module=prefix))
        assert line is not None
        low = line.lower()
        assert "never dialled" not in low, (
            "the pre-fix source named the causes after all: %r" % (line,))
        assert "daemon dead" not in low
        assert "/api/ps failed" not in low
        # and all three lanes are still in the one bucket, which is the defect
        for lane in ("3090", "3090-defiant", "3090-psfail"):
            assert lane in line, (
                "the control lost a lane, so it is not measuring the collapse: "
                "%r" % (line,))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
