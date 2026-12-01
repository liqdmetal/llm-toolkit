"""THE INSTRUMENT DISAGREED WITH THE ROUTER ABOUT WHICH HOSTS ARE IN SCOPE.

THE DEFECT, MEASURED 2026-12-08
-------------------------------
llm-toolkit 4031532 taught `comms-lane/shape.py` that two hosts on 203.0.113.10
are NOT opportunistic lanes, with the owner's own words attached:

    http://203.0.113.10:11434   the 5090's ollama is stopped and disabled by the
                                 owner; starting it would compete with production
                                 vllm-q3tensor-5090.service for VRAM
    http://203.0.113.10:8081    production 40B vLLM (q40b-q3k, 65k ctx); the
                                 owner requires coordination before any
                                 interruption or added load, and it speaks the
                                 OpenAI API rather than /api/generate

`fleet_probe.py` never read that table (`grep -c SHAPE_NOT_LANES` = 0) and still
declared the second one a llama.cpp lane:

    ("q38", "http://203.0.113.10:8081", "llamacpp")

Measured live against the real server, one call each:

    server header   : server: uvicorn          (vLLM -- NOT llama.cpp)
    /slots          : HTTP 404                 (BECAUSE it is not llama.cpp)
    /metrics        : HTTP 200
    /v1/models      : HTTP 401 -> {"error":"Unauthorized"}

and the report rendered, word for word:

    q38  UP  ? installed, serving 1, slots UNKNOWN
    [2] ... busy count could not be read ... q38, 3090-inkling -- no API key
        configured; set FLEET_LANE_API_KEY_Q38 (or one shared ...)

TWO DEFECTS IN ONE ROW. The lane was described by the wrong KIND, so a 404 that
means "this port does not speak /slots at all" was read as "the busy count could
not be read" -- an unread MEASUREMENT standing in for a query that does not
apply, which is this repo's standing class in a new place. And the hint sent an
operator to set an API key for a host whose real state is "the owner requires
coordination before any added load": an action that cannot help, the same
auth-vs-404 conflation this line already fixed once for a different cause.

WHY IT MATTERS BEYOND WORDING
-----------------------------
The `[%d/%d] local lanes SERVING` denominator is the number this tool exists for
("a reachable-but-idle lane is the expensive default, because the router falls
through to a billed one"). Counting the production 40B service in that
denominator says the fleet has spare capacity on a card the owner forbids adding
load to -- the expensive direction, and one the routing stack had already
excluded at 4031532. Two surfaces answering "may a router dispatch here?" must
not disagree.

WHAT IS PINNED
--------------
1. A host in SHAPE_NOT_LANES is excluded from the capacity count.
2. It is NAMED in its own line, with the owner's reason -- not silently dropped.
   A computed exclusion nobody prints is the defect it excludes: the fleet would
   read as smaller and the reader would never learn why.
3. The reason is READ FROM THE TABLE, proven by replacing the table with a
   sentinel and requiring the sentinel in the output.
4. The control runs the pinned PRE-FIX source on the same rows and requires it to
   count the host as local capacity and print no exclusion line -- the two
   directions are distinguishable, so this cannot be satisfied by wording alone.

The pre-fix pin is a declared sha, never `HEAD:` (which becomes the fix on
commit) and never a computed blob id (which moves when the file is touched).
"""
from __future__ import annotations

import io
import importlib.util
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LANE_DIR = REPO_ROOT / "comms-lane"
MODULE_PATH = LANE_DIR / "fleet_probe.py"

#: comms-lane/fleet_probe.py as it stood at 5425578, before this fix.
PRE_FIX_BLOB = "69fa809e5f21a4625ce084c871168c26db870be8"

PRODUCTION_URL = "http://203.0.113.10:8081"
STOPPED_OLLAMA_URL = "http://203.0.113.10:11434"
REASON_SENTINEL = "SENTINEL-REASON-FROM-THE-TABLE"


def _load(name, source=None):
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if source is None:
        spec.loader.exec_module(module)
    else:
        exec(compile(source, f"<prefix {PRE_FIX_BLOB}>", "exec"), module.__dict__)
    return module


def _current():
    return _load("fleet_probe_notlane_current")


def _row(lane, url, *, resident=("<loaded>",), resident_error=None,
         reachable=True, slots_error=None, not_lane=None, kind="llamacpp"):
    """One probe row in exactly the shape probe() returns."""
    if resident_error is not None:
        res, res_n, serving = None, None, None
    else:
        res = list(resident)
        res_n = len(res)
        serving = bool(res)
    return {
        "lane": lane, "url": url, "kind": kind, "reachable": reachable,
        "models": ["m"], "model_count": 1,
        "resident": res, "resident_count": res_n, "serving": serving,
        "resident_error": resident_error,
        "slots": None, "slots_error": slots_error,
        "slots_cause": None, "slot_ctx": None, "slot_ctx_slots": None,
        "parked": None, "key_source": None, "latency_ms": 1, "error": None,
        "not_lane": not_lane,
    }


def _fleet():
    """A real-shaped fleet: the production host beside two genuine local lanes."""
    return [
        _row("q38", PRODUCTION_URL,
             slots_error="HTTPError: HTTP Error 404: Not Found",
             not_lane="production 40B vLLM; owner requires coordination"),
        _row("3090", "http://203.0.113.11:11434", kind="ollama"),
        _row("3090-defiant", "http://127.0.0.1:8090"),
    ]


def _report(module, rows, monkeypatch):
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = module.main([])
    assert rc == 0, "a down or excluded lane is data; main() must still exit 0"
    return buf.getvalue()


def _capacity_line(text):
    for line in text.splitlines():
        if "local lanes SERVING" in line:
            return line
    raise AssertionError("no capacity line in the report:\n" + text)


def _denominator(text):
    """The M in '[N/M] local lanes SERVING'."""
    line = _capacity_line(text)
    inside = line[line.index("[") + 1:line.index("]")]
    return int(inside.split("/")[1])


def _exclusion_lines(text):
    return [ln for ln in text.splitlines() if "EXCLUDED from capacity" in ln]


# ------------------------------------------------------------------- the guard


def test_an_owner_excluded_host_is_not_counted_as_local_capacity(monkeypatch):
    """The production 40B service must not appear in the capacity denominator."""
    report = _report(_current(), _fleet(), monkeypatch)

    # Two genuine local lanes remain (3090 ollama, 3090-defiant).
    assert _denominator(report) == 2, (
        "the capacity denominator counted the owner-excluded production host, so "
        "the fleet advertises spare capacity on a card it may not dispatch to: %r"
        % _capacity_line(report))
    assert "q38" not in _capacity_line(report), (
        "the excluded lane still appears in the capacity line: %r"
        % _capacity_line(report))


def test_the_exclusion_is_named_with_the_owners_reason(monkeypatch):
    """A computed exclusion nobody prints is the defect it excludes."""
    report = _report(_current(), _fleet(), monkeypatch)

    lines = _exclusion_lines(report)
    assert lines, (
        "the host vanished from the count without a word; a fleet that simply "
        "omits a serving host reads as a smaller fleet:\n" + report)
    joined = "\n".join(lines)
    assert "q38" in joined and PRODUCTION_URL in joined, (
        "the exclusion line must name the lane AND its url: %r" % joined)
    assert "coordination" in joined, (
        "the line must carry the owner's reason, not just the fact: %r" % joined)


def test_the_reason_is_read_from_the_table_not_retyped(monkeypatch):
    """Replace the table and the HELPER must follow -- a copied string would not.

    MY FIRST VERSION OF THIS ARM WAS WRONG, and the failure is worth keeping. It
    patched SHAPE_NOT_LANES and then rendered a fleet whose rows had already been
    built with their reason baked in, so it could never observe the table: the
    reason is read ONCE, at probe time, by `not_lane_reason()`, and the row then
    carries it. Asserting a table change flows through a pre-built row was
    asserting a property the design deliberately does not have -- the row is the
    transport, the table is the source.

    So the read-at-source is measured where it happens, and the row-transport is
    measured separately below. Both halves, instead of one arm that conflated them.
    """
    module = _current()
    import shape as _shape

    original = dict(_shape.SHAPE_NOT_LANES)
    try:
        _shape.SHAPE_NOT_LANES = {PRODUCTION_URL: REASON_SENTINEL}
        assert module.not_lane_reason(PRODUCTION_URL) == REASON_SENTINEL, (
            "the helper did not follow a changed SHAPE_NOT_LANES, so the reason is "
            "duplicated here instead of read from the routing stack's table")
    finally:
        _shape.SHAPE_NOT_LANES = original

    # ...and with the real table restored, the real owner's reason comes back.
    assert "coordination" in (module.not_lane_reason(PRODUCTION_URL) or ""), (
        "the real table's reason for the production host is gone")


def test_the_printed_line_carries_the_rows_reason(monkeypatch):
    """The row is the transport: whatever reason it carries is what gets printed."""
    module = _current()
    rows = _fleet()
    rows[0]["not_lane"] = REASON_SENTINEL
    report = _report(module, rows, monkeypatch)

    assert REASON_SENTINEL in report, (
        "the printed exclusion line did not carry the reason the row held, so the "
        "reason is being re-derived at print time from something else:\n"
        + report)


def test_a_lane_the_table_does_not_name_is_still_counted(monkeypatch):
    """Counter-arm: the exclusion must not leak into ordinary lanes."""
    module = _current()
    rows = [
        _row("3090", "http://203.0.113.11:11434", kind="ollama"),
        _row("3090-defiant", "http://127.0.0.1:8090"),
    ]
    report = _report(module, rows, monkeypatch)

    assert _denominator(report) == 2
    assert _exclusion_lines(report) == [], (
        "an ordinary fleet grew an exclusion line:\n" + report)


def test_the_live_table_excludes_the_two_measured_hosts():
    """The helper reads the real table, so this pins the PORTS as well as the code.

    Swapping a port cannot smuggle the production service back in: the exclusion
    is keyed on the url the routing stack named.
    """
    module = _current()
    assert module.not_lane_reason(PRODUCTION_URL), (
        "the production 40B vLLM host is no longer excluded by the real table")
    assert module.not_lane_reason(STOPPED_OLLAMA_URL), (
        "the owner-stopped 5090 ollama is no longer excluded by the real table")
    assert module.not_lane_reason("http://203.0.113.11:11434") is None, (
        "the 3090, a real lane, was excluded")
    assert module.not_lane_reason("http://127.0.0.1:8090") is None, (
        "3090-defiant, a real lane, was excluded")


# ---------------------------------------------------------------- the control


def _pre_fix():
    import subprocess

    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True,
    )
    source = out.stdout.decode("utf-8")
    assert "not_lane_reason" not in source, (
        "the pre-fix pin already carries the fix; the control measures nothing")
    return _load("fleet_probe_notlane_prefix", source=source)


def test_control_the_pre_fix_report_counts_the_production_host(monkeypatch):
    """On the same rows, the pre-fix tree counts it and says nothing.

    This is the defect in one assertion pair, and it uses rows with `not_lane`
    already set -- which the pre-fix code simply does not consult, so the control
    fails BY VALUE rather than by a compile error.
    """
    pre = _pre_fix()
    report = _report(pre, _fleet(), monkeypatch)

    assert _denominator(report) == 3, (
        "the pre-fix tree did not count the production host as local capacity, "
        "so this control is not measuring the defect it was written for: %r"
        % _capacity_line(report))
    assert _exclusion_lines(report) == [], (
        "the pre-fix tree already named the exclusion:\n" + report)


def test_control_both_trees_agree_on_a_fleet_without_an_excluded_host(monkeypatch):
    """Counter-control: on an ordinary fleet the fix changes nothing.

    Without this, a fix that printed an exclusion line unconditionally would
    satisfy every arm above.
    """
    rows = [
        _row("3090", "http://203.0.113.11:11434", kind="ollama"),
        _row("3090-defiant", "http://127.0.0.1:8090"),
    ]
    now = _report(_current(), rows, monkeypatch)
    pre = _report(_pre_fix(), rows, monkeypatch)

    assert _denominator(now) == _denominator(pre) == 2
    assert _exclusion_lines(now) == _exclusion_lines(pre) == []
