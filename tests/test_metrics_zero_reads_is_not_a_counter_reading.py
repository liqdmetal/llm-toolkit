"""A counter summed over ZERO successful reads was published as a measurement.

THE DEFECT, MEASURED 2026-12-12
-------------------------------
The 5080 endpoint was down (connection refused, nothing bound to :8000). The
sampler reported HONESTLY at the run level -- `rc=1`, and every attempt recorded
`status: unreachable` -- and then published this summary:

    sampled 0, unreachable 2, counter_resets 0 over 7s
    preemptions in window 0, requests 0, per-request None

`counter_resets 0` is the single field this tool exists to publish: a restart
between samples is the most important event in a window, and it is the reason
the tool records history at all. Over zero successful reads it does not mean
"no restart". It means "never looked". The two have opposite remedies -- re-verify
the lane versus diagnose an exporter -- and the sentence around the zero is not
what a consumer reads: anything testing `counter_resets == 0` for health is told
the lane is clean by a window that looked at nothing.

`preemptions_in_window` and `requests_in_window` are sums over an empty set, so
they were `0` for the same reason. `preemptions_per_request` was already `None`,
which is what made the inconsistency visible: one field in that structure
admitted it had no ratio to report, and its two operands claimed to be zero.

WHY THIS IS NOT `summarize()` BEING WRONG
-----------------------------------------
Every value it published was arithmetically true. This is the ABSENT-vs-ZERO
class on the counter axis: the total of nothing IS zero, and zero is not a
reading of the endpoint. The fix is to say which case a window is in, in the
value itself, because a key is what a consumer reads.

`readings` states it without the reader cross-referencing `sampled`, and becomes
`unmeasured_no_reads` exactly when no sample read the endpoint.

WHAT IS DELIBERATELY UNCHANGED
------------------------------
A window that read once and then lost the endpoint KEEPS numeric counters: it
did measure, and its summary already carries the `sampled`/`unreachable` split.
`counter_resets` stays a number there even if the resets were observed before
the outage. Only a window with no successful read at all publishes `None`.

PINNED HERE AGAINST LITERAL BLOBS, never `HEAD:` -- HEAD becomes the fix the
moment this commit lands and every control would go vacuous.
"""

import json
import os
import subprocess
import sys
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_metrics_history as hist  # noqa: E402

#: `git rev-parse HEAD:comms-lane/vllm_metrics_history.py` at the commit BEFORE
#: this fix. A blob id, so it must be read with `cat-file blob`.
PRE_FIX_BLOB = "2bbda190f0a484e4841a46e99e58f023a4100092"


def _pre_fix_summarize():
    """Import the pre-fix module from its blob and return `summarize`.

    Read out of git rather than re-typed, so the control cannot drift from what
    the shipped file actually was. `git show <blob>:<path>` exits 128 for a blob
    id, so `cat-file blob` is the only form that works.
    """
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(ROOT),
                          capture_output=True, text=True, check=True).stdout.strip()
    kind = subprocess.run(["git", "cat-file", "-t", PRE_FIX_BLOB], cwd=root,
                          capture_output=True, text=True, check=True).stdout.strip()
    assert kind == "blob", "PRE_FIX_BLOB resolved to a %s, not a blob" % kind
    src = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    assert src, "git returned an empty blob for the recorded pre-fix sha"
    assert '"readings"' not in src, (
        "the pre-fix blob already carries a `readings` key, so this control no "
        "longer measures the defect it was written for")

    namespace = {"__name__": "pre_fix_hist"}
    exec(compile(src, "<pre-fix vllm_metrics_history>", "exec"), namespace)
    return namespace["summarize"]


UNREACHABLE_WINDOW = [
    {"t": 1.0, "elapsed_s": 1.0, "i": 1, "status": "unreachable",
     "reason": "URLError"},
    {"t": 11.0, "elapsed_s": 11.0, "i": 2, "status": "unreachable",
     "reason": "URLError"},
]


# ------------------------------------------------------------- the shipped fix
def test_a_window_with_no_read_publishes_no_counter_reading():
    """The headline: zero successful reads must not yield 0 for a counter."""
    summary = hist.summarize(UNREACHABLE_WINDOW)

    assert summary["sampled"] == 0 and summary["unreachable"] == 2, (
        "this fixture must hold an outage; if it holds readings, the arm below "
        "is measuring something else")
    assert summary["counter_resets"] is None, (
        "counter_resets is 0 over zero successful reads, which reads as 'no "
        "restart happened' when the truth is 'the endpoint was never read'")
    assert summary["preemptions_in_window"] is None
    assert summary["requests_in_window"] is None
    assert summary["counter_series_disappeared"] is None


def test_the_summary_names_which_case_it_is_in():
    """A consumer reads a key, so the case is stated in one."""
    assert hist.summarize(UNREACHABLE_WINDOW)["readings"] == "unmeasured_no_reads"
    measured = hist.summarize([
        {"t": 1.0, "status": "sampled", "counters": {}, "gauges": {}},
    ])
    assert measured["readings"] == "measured"


def test_one_successful_read_keeps_every_counter_numeric():
    """A partial window DID measure, and its split is already published."""
    summary = hist.summarize([
        {"t": 1.0, "status": "sampled",
         "counters": {"vllm:request_success_total": 4.0}, "gauges": {}},
        {"t": 11.0, "status": "unreachable", "reason": "URLError"},
    ])
    assert summary["sampled"] == 1 and summary["unreachable"] == 1
    assert summary["counter_resets"] == 0, (
        "a window that read the endpoint once must keep a numeric reset count; "
        "only a window with NO read is unmeasured")
    assert summary["requests_in_window"] == 4.0
    assert summary["readings"] == "measured"


def test_a_real_restart_on_a_measured_window_is_still_reported():
    """The fix must not blunt the one event this tool exists to catch."""
    summary = hist.summarize([
        {"t": 1.0, "status": "sampled", "counters": {}, "gauges": {}},
        {"t": 11.0, "status": "sampled", "counters": {}, "gauges": {},
         "counter_reset": True},
    ])
    assert summary["counter_resets"] == 1


# ------------------------------------------------------------- the CLI wording
def test_the_live_summary_says_unmeasured_rather_than_zero(tmp_path):
    """Rendered, not assumed: `%g`/`%d` would print None as a crash or a zero."""
    out = tmp_path / "run.jsonl"
    rc = hist.main(["--metrics-url", "http://127.0.0.1:1/metrics",
                    "--out", str(out), "--interval", "1", "--samples", "2"])
    assert rc == 1, "a run that read nothing must not exit 0"
    summaries = [json.loads(line)["summary"]
                 for line in out.read_text().splitlines()
                 if line.strip() and "summary" in json.loads(line)]
    assert len(summaries) == 1
    assert summaries[0]["counter_resets"] is None
    assert summaries[0]["readings"] == "unmeasured_no_reads"


# --------------------------------------------------------------- the control --
def test_the_control_pre_fix_publishes_zero_over_zero_reads():
    """By value: the defect must still be present in the blob being compared."""
    pre = _pre_fix_summarize()
    summary = pre(UNREACHABLE_WINDOW)

    assert summary["sampled"] == 0, (
        "the pre-fix module must see the same outage, or this control is "
        "measuring a different fixture")
    assert summary["counter_resets"] == 0, (
        "the pre-fix module does NOT publish 0 over zero reads, so this control "
        "no longer bites and the fix above is unproven")
    assert "readings" not in summary, (
        "the pre-fix module already names the case; the control is vacuous")


def test_the_control_is_not_vacuous():
    """Two distinct functions, not one object inspected twice."""
    pre = _pre_fix_summarize()
    assert pre is not hist.summarize
    assert pre(UNREACHABLE_WINDOW)["counter_resets"] == 0
    assert hist.summarize(UNREACHABLE_WINDOW)["counter_resets"] is None
