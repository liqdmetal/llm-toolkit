"""A HEADLINE THAT COUNTS NEVER-DIALLED LANES AS DEAD READS AS A HALF-DEAD FLEET.

THE DEFECT, MEASURED 2026-12-20 ON DESKTOP-V52NF2O
--------------------------------------------------
`fleet_probe.main()` built its first number from every roster row::

    up = sum(1 for r in rows if r["reachable"])
    print("[%d/%d] lanes reachable" % (up, len(rows)))

`reachable` is False for two unrelated conditions that must not be confused:

    a lane that was dialled and did not answer      -> start the daemon
    a lane on an RFC 5737 placeholder address       -> name a real address

The roster carries TEST-NET addresses on purpose (the file is published, so a
real host does not belong in a commit), and `unreachable_cause` already names the
second condition. The headline did not consult it.

One live run over the real roster::

    [3/6] lanes reachable
    [3] lane(s) NOT MEASURED -- configured address is a placeholder, so no real
        machine was dialled: 5090, q38, 3090

Three lanes were dialled and all three answered. The headline reported three of
SIX, and the three it counted against the fleet were addresses no real machine
owns -- which the same report's own section [3] says in words, a few lines later.

That is the expensive direction for this tool: an operator reading the first line
sees half a fleet down and falls through to a billed lane, when the entire local
fleet answered. It is also the class this module already fixes one layer down --
a placeholder address is not a dead host, exactly as "never probed" is not
"probed and found empty".
""" 

import io
import os
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comms-lane"))

import fleet_probe  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")

# The pre-fix blob of comms-lane/fleet_probe.py, pinned as a LITERAL. Never
# `HEAD:` -- the file under test is the thing being pinned. By VALUE
# (git cat-file blob), because `git show <blob>:path` is wrong for a blob.
PRE_FIX_BLOB = "7e5ac45d26d8da5e31a97408ef1e1f46ecb86702"


def _row(lane, *, reachable=True, placeholder=False, hosted=False,
         resident=("m",), model_count=1):
    """One probe row in the shape probe() returns, plus the cause key.

    `resident=None` means the residency question was never answered, which is
    exactly what a never-dialled lane looks like -- so it must NOT be routed
    through `list()`, which is what crashed the first draft of this fixture.
    """
    if hosted or resident is None:
        resident_list, resident_count, serving = None, None, None
    else:
        resident_list = list(resident)
        resident_count = len(resident_list)
        serving = bool(resident_list)
    row = {
        "lane": lane, "url": "http://x", "reachable": reachable,
        "models": ["m"] * model_count, "model_count": model_count,
        "resident": resident_list, "resident_count": resident_count,
        "serving": serving, "resident_error": None,
        "latency_ms": 1, "error": None,
    }
    if placeholder:
        row["unreachable_cause"] = "placeholder_address"
        row["address_is_placeholder"] = True
        row["address_placeholder_reason"] = "documentation address"
        row["error"] = "URLError: <urlopen error timed out>"
    return row


def _report(rows, monkeypatch, module=fleet_probe):
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = module.main([])
    assert rc == 0, "a down lane is data; main() must still exit 0"
    return buf.getvalue()


def _reachable_line(out):
    for line in out.splitlines():
        if "lanes reachable" in line:
            return line
    return None


def test_the_headline_denominator_excludes_never_dialled_lanes(monkeypatch):
    """THE GUARD. Three dialled lanes that all answered must not read as 3 of 6."""
    rows = [
        _row("nous", hosted=True),
        _row("5090", reachable=False, placeholder=True, resident=None),
        _row("q38", reachable=False, placeholder=True, resident=None),
        _row("3090", reachable=False, placeholder=True, resident=None),
        _row("3090-inkling"),
        _row("3090-defiant"),
    ]
    line = _reachable_line(_report(rows, monkeypatch))
    assert line is not None, "the report printed no reachable line at all"
    assert line.startswith("[3/3] lanes reachable"), (
        "three lanes were dialled and all three answered, but the headline "
        "read: %r" % (line,))
    for lane in ("5090", "q38", "3090"):
        assert lane in line, (
            "the never-dialled lane %r is not named beside the number: %r"
            % (lane, line))


def test_a_placeholder_lane_is_never_counted_as_a_failure(monkeypatch):
    """A dead lane and a never-dialled lane must not move the same number."""
    only_dead = [
        _row("nous", hosted=True),
        _row("5090", reachable=False, resident=None),
        _row("3090-inkling"),
    ]
    dead_line = _reachable_line(_report(only_dead, monkeypatch))
    assert dead_line.startswith("[2/3] lanes reachable"), (
        "a genuinely dead lane must still count against the measured lanes: %r"
        % (dead_line,))

    with_placeholder = only_dead + [
        _row("q38", reachable=False, placeholder=True, resident=None)]
    mixed_line = _reachable_line(_report(with_placeholder, monkeypatch))
    assert mixed_line.startswith("[2/3] lanes reachable"), (
        "adding a never-dialled lane changed the measured denominator: %r"
        % (mixed_line,))


def test_a_roster_with_no_placeholder_keeps_the_exact_old_sentence(monkeypatch):
    """CONTROL: every existing pin's `[N/N] lanes reachable` must still match.

    Three rows, three reachable -- so `[3/3]` with no parenthetical. A fleet
    with no placeholder must print the unadorned sentence, because three
    existing suites grep for it.
    """
    rows = [_row("nous", hosted=True), _row("3090-inkling"), _row("3090-defiant")]
    line = _reachable_line(_report(rows, monkeypatch))
    assert line == "[3/3] lanes reachable", (
        "a fleet with no placeholder row changed its headline wording, which "
        "breaks every pin that greps for it: %r" % (line,))


def _pre_fix_module(tmp_path):
    """The pinned pre-fix module, loaded from a file so its own imports resolve."""
    blob = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB], cwd=os.path.abspath(ROOT),
        capture_output=True, text=True, encoding="utf-8", check=False)
    assert blob.returncode == 0, (
        "git cat-file failed, so the control could not be loaded: %r"
        % (blob.stderr[-400:],))
    source = blob.stdout
    assert "lanes reachable (%d never dialled" not in source, (
        "the pinned 'pre-fix' blob already prints the never-dialled "
        "parenthetical, so this control would compare the fix against itself")
    assert 'up = sum(1 for r in rows if r["reachable"])' in source, (
        "the pinned blob is not the pre-fix headline construction this pin is "
        "about")
    path = tmp_path / "prefix_fleet_probe.py"
    path.write_text(source, encoding="utf-8")
    import importlib.util

    spec = importlib.util.spec_from_file_location("prefix_fleet_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_control_the_pre_fix_headline_counted_placeholders_as_unreachable(
        tmp_path, monkeypatch):
    """NEGATIVE CONTROL BY VALUE on pre-fix blob 7e5ac45d.

    The pre-fix report must put three never-dialled lanes in the denominator, so
    the headline reads `[3/6]` over a fleet where every dialled lane answered.
    If it reads `[3/3]`, this pin bounds nothing.
    """
    module = _pre_fix_module(tmp_path)
    rows = [
        _row("nous", hosted=True),
        _row("5090", reachable=False, placeholder=True, resident=None),
        _row("q38", reachable=False, placeholder=True, resident=None),
        _row("3090", reachable=False, placeholder=True, resident=None),
        _row("3090-inkling"),
        _row("3090-defiant"),
    ]
    line = _reachable_line(_report(rows, monkeypatch, module=module))
    assert line is not None, "the pre-fix report printed no reachable line"
    assert line == "[3/6] lanes reachable", (
        "the pre-fix headline did not count the never-dialled lanes as "
        "unreachable, so it does not reproduce the defect: %r" % (line,))
