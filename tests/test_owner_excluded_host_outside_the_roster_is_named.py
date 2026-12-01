"""AN EXCLUSION NOBODY PRINTS IS INDISTINGUISHABLE FROM ONE NOBODY RECORDED.

THE DEFECT, MEASURED 2026-12-09
-------------------------------
`shape.SHAPE_NOT_LANES` records hosts the owner has declared out of scope for
automatic dispatch, each with the owner's own reason. `fleet_probe` reads it
through `not_lane_reason(url)`, which is called with a ROSTER ROW's own
`base_url`.

So a table entry matching no roster row is read by NO code path at all: the
fact is stored and nothing consults it. Measured against the live module:

    LANES urls                     6 rows
    SHAPE_NOT_LANES keys           3
    keys matching NO roster row    ['http://127.0.0.1:8000']

That key is the 5080's vLLM, which the owner stopped on purpose so the card
could serve miner benching -- "clear off the 5080 for testing and don't let
vllm auto come back". It is deliberately NOT in LANES, because the probe never
dials a host the owner has taken out of service.

WHY IT MATTERS
--------------
The outcome is this repo's standing class in a new place. With the reason
unreachable, a stopped-on-purpose endpoint and a crashed daemon are
indistinguishable from outside, and their remedies are OPPOSITE:

    stopped on purpose  ->  leave it alone; the card is doing something else
    crashed             ->  restart it

A later run reading :8000 -> 000 would report the owner's own instruction as a
fault, and an operator would be sent to restart a server that was killed on
purpose mid-bench. The table's docstring records reasons precisely so a router
can read them; a reason that no surface prints is the same thing as no reason.

WHAT IS PINNED
--------------
`owner_excluded_hosts_no_row_can_report()` returns every table entry that no
roster row can carry, and `main()` prints them by name with their reasons. The
helper returns None -- never [] -- when shape.py is unreadable, because "no
unreportable exclusions" is the fabricated-clean direction and this module
refuses to invent it.

THE GUARD MUST FAIL WHEN THE DEFECT IS PRESENT, so the control below executes
the PRE-FIX `fleet_probe.py` blob by value: it has no such helper, and the
table entry is invisible there. A pin that only asserted the new helper exists
would pass just as well against code that never calls it.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMMS = os.path.join(ROOT, "comms-lane")

# The 5080's vLLM: excluded by the owner, deliberately absent from LANES.
OWNER_STOPPED_5080 = "http://127.0.0.1:8000"

# The pre-fix blob, executed by value. `git cat-file` at import time would make
# a deleted object read as a skipped test, so the sha is pinned here and the
# control fails loudly if the blob cannot be read.
PRE_FIX_FLEET_PROBE = "c47f55f080f006b0fbce86bf3ff548fa93cb000a"


def _fresh(name, path):
    """Load a module from an explicit path under a unique name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _current():
    if COMMS not in sys.path:
        sys.path.insert(0, COMMS)
    return _fresh("fleet_probe_unreportable_current",
                  os.path.join(COMMS, "fleet_probe.py"))


def _shape():
    if COMMS not in sys.path:
        sys.path.insert(0, COMMS)
    return _fresh("shape_unreportable_current", os.path.join(COMMS, "shape.py"))


def test_the_owner_stopped_5080_is_in_the_table():
    """The premise: the fact IS recorded. Without this the arms below are moot."""
    shape = _shape()
    assert OWNER_STOPPED_5080 in shape.SHAPE_NOT_LANES
    reason = shape.SHAPE_NOT_LANES[OWNER_STOPPED_5080]
    assert "owner" in reason.lower()
    # The reason must say what an operator should DO, not just what happened.
    assert "not be auto-restarted" in reason or "auto-restarted" in reason


def test_it_is_deliberately_absent_from_the_roster():
    """It is excluded FROM dispatch, so the probe must not dial it as a lane.

    Pinned because the cheap "fix" -- adding it to LANES so a row carries the
    reason -- would make the probe dial an endpoint the owner took out of
    service, and would change the [N/N] denominator and its 6-row pin.
    """
    module = _current()
    urls = {(row[1] or "").rstrip("/") for row in module.LANES}
    assert OWNER_STOPPED_5080.rstrip("/") not in urls


def test_the_helper_names_it():
    """The consumer exists and finds the entry."""
    module = _current()
    found = {host.rstrip("/") for host, _ in
             module.owner_excluded_hosts_no_row_can_report()}
    assert OWNER_STOPPED_5080.rstrip("/") in found, (
        "the owner-stopped 5080 is in SHAPE_NOT_LANES but no roster row can "
        "carry it, so the report cannot say the endpoint was stopped on purpose")


def test_the_reason_travels_with_the_host():
    """Naming the host without the reason is the same gap one step over."""
    module = _current()
    table = dict(module.owner_excluded_hosts_no_row_can_report())
    assert table[OWNER_STOPPED_5080].startswith("the 5080's vLLM is STOPPED")


def test_a_host_inside_the_roster_is_not_listed():
    """The complement: this reports UNREPORTABLE hosts, not the whole table.

    A helper that returned every excluded host would pass the arm above while
    duplicating what the rows already carry -- and would claim the roster
    cannot report a host it demonstrably does.
    """
    module = _current()
    urls = {(row[1] or "").rstrip("/") for row in module.LANES}
    listed = {host.rstrip("/") for host, _ in
              module.owner_excluded_hosts_no_row_can_report()}
    assert not (urls & listed), (
        "a roster host was reported as unreportable, so this is listing the "
        "whole exclusion table instead of the entries no row can carry")


def test_adding_a_roster_row_closes_the_gap():
    """The guard follows the roster rather than hardcoding one host.

    If the owner ever puts the 5080 back in service as a lane, this entry stops
    being unreportable and must stop being printed -- with no second edit.
    """
    module = _current()
    with_row = list(module.LANES) + [("5080", OWNER_STOPPED_5080, "openai")]
    assert module.owner_excluded_hosts_no_row_can_report(with_row) == []


def test_an_unreadable_table_is_none_not_empty(monkeypatch):
    """ABSENT != ZERO on the exclusion axis.

    The helper imports shape.py lazily. If that import fails, the question was
    not answered: returning [] would render as "no exclusions outside the
    roster", which is the fabricated-clean direction this module refuses
    everywhere else (`not_lane_reason` returns None for the same failure).

    MY FIRST VERSION OF THIS ARM BROKE THE SUITE, and the way it broke is the
    lesson. I hand-patched `__builtins__.__import__` and restored it in a
    `finally` block that read `__builtins__.__import__ == real_import` -- a
    comparison, not an assignment. So `__import__` stayed poisoned for the rest
    of the pytest process and any later test importing `shape` got ImportError.
    That surfaced as two failures in `test_shape_skip_names_the_host.py`, i.e. a
    pin about an unreadable table made OTHER tests unable to read the table.

    A sentinel in `sys.modules` is the narrow way to simulate "this import
    fails": `import shape` raises ImportError on a None entry, and pytest's
    monkeypatch restores it. No global builtins surgery, nothing to forget.
    """
    module = _current()
    monkeypatch.setitem(sys.modules, "shape", None)
    assert module.owner_excluded_hosts_no_row_can_report() is None, (
        "an unreadable exclusion table reported an EMPTY list, which "
        "reads as 'nothing is excluded outside the roster'")


def test_main_prints_the_host_and_its_reason(capsys):
    """The line actually reaches the report -- a helper nothing prints is inert."""
    module = _current()
    module.probe_all = lambda lanes=None, timeout=None: [_up_row()]
    module.main([])
    out = capsys.readouterr().out
    assert "OUTSIDE the roster" in out
    assert OWNER_STOPPED_5080 in out
    assert "STOPPED BY THE OWNER" in out


def _up_row():
    return {
        "lane": "nous", "url": "http://127.0.0.1:8099", "kind": "openai",
        "reachable": True, "model_count": 410, "resident": None,
        "serving": False, "latency_ms": 7, "resident_error": None,
        "slots": None, "slots_error": None,
        "address_is_placeholder": False, "address_placeholder_reason": None,
        "unreachable_cause": None, "not_lane": None,
    }


def test_control_the_pre_fix_blob_hides_the_entry(capsys):
    """NEGATIVE CONTROL: the pre-fix code must FAIL this guard by value.

    Executed from `git cat-file blob`, so the defect is measured on the bytes
    that actually shipped rather than on a story about them.

    MY FIRST VERSION OF THIS CONTROL WAS WRONG, and the failure is worth
    keeping because it is the same class the pin is about. I asserted that the
    pre-fix `not_lane_reason(OWNER_STOPPED_5080)` returned None. It does NOT --
    it returns the reason happily, because it imports the CURRENT shape.py. So
    that assertion measured nothing about the old report and would have passed
    for the wrong reason had shape.py been absent.

    The real defect is not that the reader cannot FIND the reason; it is that
    no caller ever ASKS with that URL, because `not_lane_reason()` is only
    called with a roster row's own base_url and the roster holds no row for a
    host the owner took out of service. So the control renders the pre-fix
    report and proves the entry is INVISIBLE in it.
    """
    try:
        blob = subprocess.run(
            ["git", "-C", ROOT, "cat-file", "blob", PRE_FIX_FLEET_PROBE],
            capture_output=True, check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        pytest.fail("cannot read the pre-fix blob %s: %s"
                    % (PRE_FIX_FLEET_PROBE[:12], exc))

    scratch = os.path.join(ROOT, "tests", "_prefix_fleet_probe_unreportable.py")
    with open(scratch, "wb") as fh:
        fh.write(blob)
    try:
        old = _fresh("fleet_probe_unreportable_prefix", scratch)
    finally:
        os.unlink(scratch)

    assert not hasattr(old, "owner_excluded_hosts_no_row_can_report"), (
        "the pre-fix blob already has the consumer, so this control is "
        "measuring nothing and the pin may be vacuous")

    # And the roster cannot carry it: no row is built for the excluded host.
    old_urls = {(row[1] or "").rstrip("/") for row in old.LANES}
    assert OWNER_STOPPED_5080.rstrip("/") not in old_urls

    # THE MEASUREMENT: render the OLD report and show the fact is absent from
    # it. This is what "stored and never consulted" looks like from outside.
    old.probe_all = lambda lanes=None, timeout=None: [_up_row()]
    old.main([])
    before = capsys.readouterr().out
    assert OWNER_STOPPED_5080 not in before, (
        "the pre-fix report already named the owner-stopped host, so there is "
        "no defect to fix and this pin is decoration")
    assert "OUTSIDE the roster" not in before

    # The fixed code, on the same stub, DOES name it -- so the difference is
    # this change and not the stub.
    module = _current()
    module.probe_all = lambda lanes=None, timeout=None: [_up_row()]
    module.main([])
    after = capsys.readouterr().out
    assert OWNER_STOPPED_5080 in after
