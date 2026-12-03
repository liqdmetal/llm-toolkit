"""One report gave two opposite accounts of one event, and the loud one was wrong.

WHY THIS EXISTS
---------------
``placeholder_address_reason`` already separates "the lane was never pointed at
a real machine" from "the machine is not answering". ``main()`` already prints
the second section:

    [3] lane(s) NOT MEASURED -- configured address is a placeholder, so no real
        machine was dialled: 5090, q38, 3090

But the TABLE at the top of the same report never read the row's own
``unreachable_cause``, so it printed, in the same run, one screen above:

    3090    DOWN  URLError: <urlopen error timed out>

MEASURED 2026-12-03 on this box: both lines in one ``main([])``.

The two readings have OPPOSITE remedies and an operator reads the table first:

  * DOWN              -> restart that daemon, check the network
  * NOT MEASURED      -> the lane was never pointed at a real address

So the first line sent a reader to restart a daemon that no packet had been
sent to, and the correction sat at the bottom under a heading about something
else. This is the same class fixed one render site over at 87bc5d4 (where a
documentation address was reported as a host that timed out); that fix taught
the SECTION, and left the TABLE printing the verdict.

WHY THE EXISTING PIN DID NOT CATCH IT
-------------------------------------
``test_fleet_placeholder_address_is_not_down.py`` asserts ``"NOT MEASURED" in
text``. That is TRUE with the defect present, because section [3] is the line
being tested and the contradictory ``DOWN`` line is elsewhere in the same
string. A pin that asserts the presence of the RIGHT sentence cannot see the
presence of a WRONG one -- so the arm that must fail here is the one that reads
the TABLE line, and it has to name the row.

WHAT THIS DOES NOT CHANGE
-------------------------
A REAL dead address still prints DOWN. ``192.168.1.124:11434`` refusing is a
measurement of a machine, its remedy is "start the daemon", and calling it
NOT DIALLED would hide a genuinely dead local lane -- the expensive direction
for a report whose job is to keep work off billed lanes. An arm holds that.

The ``error`` string survives on the placeholder row: a dial WAS attempted (at
an address that cannot answer), and suppressing the failure would be the
fabricated-quiet direction. Only the verdict word changes.
"""

import io
import pathlib
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMS = ROOT / "comms-lane"
sys.path.insert(0, str(COMMS))

import fleet_probe  # noqa: E402

PREFIX_FILE = "comms-lane/fleet_probe.py"

#: The pre-fix COMMIT, not a blob sha: ``git show <blob>:<path>`` exits 128, so a
#: blob pin leaves the control SKIPPED and a control that skips measures
#: nothing. ``b7848ff`` is HEAD before this fix.
PRE_FIX_COMMIT = "b7848ff"

_BASE_KEYS = {
    "url": "http://203.0.113.11:11434",
    "kind": "ollama",
    "models": None,
    "model_count": None,
    "resident": None,
    "resident_count": None,
    "serving": None,
    "resident_error": None,
    "slots": None,
    "slots_error": None,
    "slots_cause": None,
    "slot_ctx": None,
    "slot_ctx_slots": None,
    "parked": None,
    "key_source": None,
    "latency_ms": 12,
    "not_lane": None,
    "address_source": "roster",
    "address_refusal": None,
}


def _row(lane, *, placeholder_reason=None, error="URLError: <urlopen error "
                                               "timed out>"):
    row = dict(_BASE_KEYS)
    row.update({
        "lane": lane,
        "reachable": False,
        "error": error,
        "address_is_placeholder": placeholder_reason is not None,
        "address_placeholder_reason": placeholder_reason,
        "unreachable_cause": ("placeholder_address" if placeholder_reason
                              else "connect_failed"),
    })
    return row


TESTNET = "documentation address in 203.0.113.0/24 (RFC 5737 TEST-NET)"


def _render(monkeypatch, rows):
    monkeypatch.setattr(fleet_probe, "probe_all", lambda: rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        fleet_probe.main([])
    return buf.getvalue()


def _table_line(text, lane):
    """The first line of the table that names this lane."""
    for line in text.splitlines():
        if line.strip().startswith(lane + " ") or line.strip() == lane:
            return line
    return ""


def _load_pre_fix():
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "show",
             "%s:%s" % (PRE_FIX_COMMIT, PREFIX_FILE)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    source = out.stdout
    import importlib.util
    spec = importlib.util.spec_from_loader("_fleet_prefix", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(COMMS / "fleet_probe.py")
    module.__package__ = "comms_lane_prefix"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------
# The defect: the table line for a never-dialled lane.
# ---------------------------------------------------------------------------
def test_a_never_dialled_lane_does_not_print_DOWN(monkeypatch):
    text = _render(monkeypatch, [_row("3090", placeholder_reason=TESTNET)])
    line = _table_line(text, "3090")
    assert line, text
    assert "DOWN" not in line, (
        "the table still calls a placeholder lane DOWN while section [3] says "
        "no real machine was dialled: %r" % line)
    assert "NOT DIALLED" in line, line


def test_the_table_line_names_the_placeholder_reason(monkeypatch):
    text = _render(monkeypatch, [_row("3090", placeholder_reason=TESTNET)])
    line = _table_line(text, "3090")
    assert "TEST-NET" in line, (
        "the row must say WHY it was not dialled, not merely that it was not: "
        "%r" % line)


def test_the_dial_failure_is_not_suppressed(monkeypatch):
    """Hiding the error would claim nothing was attempted. A dial WAS attempted
    -- at an address that cannot answer -- and the string records it."""
    text = _render(monkeypatch, [_row("3090", placeholder_reason=TESTNET)])
    line = _table_line(text, "3090")
    assert "URLError" in line or "timed out" in line, line


# ---------------------------------------------------------------------------
# The direction that must NOT change: a real dead address is DOWN.
# ---------------------------------------------------------------------------
def test_a_real_dead_address_still_prints_DOWN(monkeypatch):
    dying = _row("3090-defiant", error="URLError: <urlopen error [WinError "
                                       "10061] No connection could be made>")
    text = _render(monkeypatch, [dying])
    line = _table_line(text, "3090-defiant")
    assert "DOWN" in line, (
        "a real address that refused is a measurement of a machine whose "
        "remedy is start-the-daemon; calling it NOT DIALLED hides a dead lane: "
        "%r" % line)
    assert "NOT DIALLED" not in line, line


def test_a_private_address_refusal_is_not_treated_as_a_placeholder(monkeypatch):
    """The remedy for 192.168.x refusing is to start the daemon, so the row
    must keep the DOWN verdict even though the address is not routable-public."""
    row = _row("3090", error="URLError: refused")
    row["url"] = "http://192.168.1.124:11434"
    assert fleet_probe.placeholder_address_reason(row["url"]) is None
    text = _render(monkeypatch, [row])
    assert "DOWN" in _table_line(text, "3090"), text


# ---------------------------------------------------------------------------
# The two accounts must agree, in one report, for a mixed fleet.
# ---------------------------------------------------------------------------
def test_the_table_and_the_summary_section_agree(monkeypatch):
    rows = [
        _row("3090", placeholder_reason=TESTNET),
        _row("5090", placeholder_reason=TESTNET),
        _row("3090-defiant", error="URLError: refused"),
    ]
    text = _render(monkeypatch, rows)
    for lane in ("3090", "5090"):
        line = _table_line(text, lane)
        assert "NOT DIALLED" in line and "DOWN" not in line, (lane, line)
    assert "NOT MEASURED" in text, text
    assert "DOWN  URLError: refused" in _table_line(text, "3090-defiant")


def test_a_row_predating_the_cause_key_is_not_called_a_placeholder(monkeypatch):
    """Absent is not placeholder. Every test that stubs probe_all may build a
    row without the key, and defaulting that to NOT DIALLED would relabel real
    outages as redaction."""
    row = _row("3090", error="URLError: refused")
    del row["unreachable_cause"]
    text = _render(monkeypatch, [row])
    assert "DOWN" in _table_line(text, "3090"), (
        "a row that never stated its cause must keep the plain verdict")


# ---------------------------------------------------------------------------
# By-value negative control on the pre-fix source.
# ---------------------------------------------------------------------------
def test_control_pre_fix_table_calls_a_placeholder_lane_DOWN(monkeypatch):
    pre = _load_pre_fix()
    if pre is None:
        pytest.skip("pre-fix commit %s not readable here" % PRE_FIX_COMMIT)
    rows = [_row("3090", placeholder_reason=TESTNET)]
    monkeypatch.setattr(pre, "probe_all", lambda: rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        pre.main([])
    text = buf.getvalue()
    line = _table_line(text, "3090")
    assert "DOWN" in line, (
        "the control must reproduce the defect by value; got %r" % line)
    assert "NOT DIALLED" not in text, text


def test_control_pre_fix_source_has_no_not_dialled_verdict():
    pre_source = subprocess.run(
        ["git", "-C", str(ROOT), "show",
         "%s:%s" % (PRE_FIX_COMMIT, PREFIX_FILE)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60)
    if pre_source.returncode != 0:
        pytest.skip("pre-fix commit not readable here")
    assert "NOT DIALLED" not in pre_source.stdout
    fixed = io.open(COMMS / "fleet_probe.py", encoding="utf-8",
                    errors="replace").read()
    assert "NOT DIALLED" in fixed
