"""Guard: a counter that stopped being exported is not a counter that went down.

THE MEASURED DEFECT
-------------------
`vllm_metrics_history.diff` decides "the server restarted between samples" from a
single comparison:

    reset = any(current.get(name, 0.0) < value
                for name, value in previous.items() if classify(name) == "counter")

The `.get(name, 0.0)` is the defect. A cumulative counter that is ABSENT from the
current scrape was read as a reading of ZERO, which is by definition lower than
any previous value, so every scrape that returned fewer counters than the one
before it was published as a restart.

MEASURED 2026-12-01 at HEAD 09d65c6, two scrapes differing only in whether a
series is still exported:

    previous: {vllm:request_success_total: 100.0, vllm:num_preemptions_total: 4.0}
    current:  {vllm:request_success_total: 150.0}          <- preemptions vanished

      before the fix ->  counter_reset=True, counters={}
      after the fix  ->  counter_reset=False, counters={request_success_total: 50.0},
                         counters_vanished=['vllm:num_preemptions_total']

Those are opposite diagnoses with opposite remedies. A RESTART means the whole
window is invalid and every figure must be discarded. A VANISHED series means one
metric has no reading while the rest of the window still counts -- and the
preemptions figure is exactly the one that then silently reads as 0 for the rest
of the window, which is the "0 preemptions under load" claim this module already
goes out of its way to avoid elsewhere (`preemptions_per_request` is None rather
than 0.0 when nothing was served).

WHAT THE FIX DOES, AND WHAT IT DELIBERATELY DOES NOT
----------------------------------------------------
A counter present in both scrapes and lower is STILL a reset -- that is the arm
the tool exists for, and a fix that stopped reporting real restarts would be
worse than the bug. Only absence is carved out: vanished names are collected in
`counters_vanished` and `counter_reset` now requires the series to be present.

A metric that APPEARS mid-run is unchanged: no baseline, so no delta, and it is
not reported as vanished either.

NOT CLAIMED HERE: `parse()` sums across label sets, so losing one label set of a
multi-model deployment lowers that metric's total and still reads as a decrease.
That is a real decrease in the summed value, it is the documented aggregation
limit of a per-total reader, and it is left alone -- this fix is about a metric
name disappearing entirely, not about label-set accounting.

THE CONTROL
-----------
The pre-fix source is pinned as a LITERAL blob sha and materialised by value,
because a stash-and-rerun control cannot answer here: reverting the source leaves
the module importable and `counters_vanished` simply absent, so the arms would
fail only if it stayed reverted. The control has to run the OLD module and show
it reports the vanished fixture as a restart.
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO / "comms-lane" / "vllm_metrics_history.py"

#: The pre-fix source, pinned as a LITERAL blob sha -- never `HEAD:`, which
#: becomes the fix the moment this commit lands. Verified present before use;
#: contains 0 occurrences of "counters_vanished".
PRE_FIX_BLOB = "90207ba9d04685b1d6f4351a4c3701d37904c9dd"

#: A scrape where preemptions is still exported, and one where it is not.
STILL_EXPORTED = {
    "vllm:request_success_total": 100.0,
    "vllm:num_preemptions_total": 4.0,
}
GONE = {"vllm:request_success_total": 150.0}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hist():
    assert MODULE_PATH.is_file(), f"module missing: {MODULE_PATH}"
    return _load(MODULE_PATH, "metrics_vanished_under_test")


@pytest.fixture(scope="module")
def pre_fix():
    """The pre-fix module, materialised BY VALUE from a pinned blob."""
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(REPO), capture_output=True, text=True)
    if root.returncode != 0:
        pytest.skip("not a git checkout; the by-value control needs the object store")

    blob = subprocess.run(
        ["git", "cat-file", "-p", PRE_FIX_BLOB],
        cwd=str(REPO), capture_output=True, text=True)
    if blob.returncode != 0:
        pytest.fail(f"pre-fix blob {PRE_FIX_BLOB} not present in the object store")
    assert "counters_vanished" not in blob.stdout, (
        "the pinned blob already carries the fix, so it is not a valid control")

    with tempfile.TemporaryDirectory() as td:
        old = Path(td) / "metrics_pre_fix.py"
        old.write_text(blob.stdout, encoding="utf-8")
        yield _load(old, "metrics_vanished_pre_fix")


# ------------------------------------------------------------------ the guards


def test_a_vanished_counter_is_named_not_reported_as_a_restart(hist):
    """THE GUARD: absence is not a reading of zero."""
    result = hist.diff(STILL_EXPORTED, GONE)
    assert result["counter_reset"] is False, (
        "a series that stopped being exported was reported as a restart")
    assert result["counters_vanished"] == ["vllm:num_preemptions_total"]


def test_a_real_restart_is_still_reported_as_a_reset(hist):
    """Counter-arm: the fix must not stop reporting actual restarts."""
    before = {"vllm:request_success_total": 100.0,
              "vllm:num_preemptions_total": 4.0}
    after = {"vllm:request_success_total": 3.0,
             "vllm:num_preemptions_total": 0.0}
    result = hist.diff(before, after)
    assert result["counter_reset"] is True
    assert result["counters"] == {}, (
        "no delta may be emitted across a real reset")
    assert result["counters_vanished"] == [], (
        "both series were present, so neither vanished")


def test_a_vanished_counter_does_not_discard_the_rest_of_the_window(hist):
    """The useful consequence: the surviving counters still yield their deltas.

    On the pre-fix code a vanished preemptions series zeroed the WHOLE sample's
    deltas, because the false reset suppressed every one of them.
    """
    result = hist.diff(STILL_EXPORTED, GONE)
    assert result["counters"]["vllm:request_success_total"] == 50.0


def test_a_vanished_gauge_is_not_reported_as_a_vanished_counter(hist):
    """Only cumulative metrics make the claim; gauges are read, not differenced."""
    result = hist.diff(
        {"vllm:request_success_total": 10.0, "vllm:num_requests_running": 8.0},
        {"vllm:request_success_total": 20.0})
    assert result["counters_vanished"] == []
    assert result["counter_reset"] is False


def test_a_metric_appearing_mid_run_is_neither_a_reset_nor_vanished(hist):
    """The opposite direction, which the pre-fix code already handled."""
    result = hist.diff({"vllm:a_total": 1.0},
                       {"vllm:a_total": 5.0, "vllm:new_total": 9.0})
    assert result["counter_reset"] is False
    assert result["counters_vanished"] == []
    assert result["counters"]["vllm:a_total"] == 4.0
    assert "vllm:new_total" not in result["counters"]


def test_a_first_sample_reports_no_vanished_series(hist):
    """No baseline means nothing can have vanished from it."""
    result = hist.diff(None, {"vllm:request_success_total": 72.0})
    assert result["counter_reset"] is False
    assert result["counters_vanished"] == []


def test_the_summary_counts_vanished_series_separately_from_resets(hist):
    """A window with one vanished series and one real restart reports 1 and 1."""
    records = [
        {"t": 1, "status": "sampled", "counter_reset": False,
         "counters_vanished": ["vllm:num_preemptions_total"],
         "counters": {"vllm:request_success_total": 5.0}, "gauges": {}},
        {"t": 2, "status": "sampled", "counter_reset": True,
         "counters_vanished": [], "counters": {}, "gauges": {}},
    ]
    result = hist.summarize(records)
    assert result["counter_resets"] == 1
    assert result["counter_series_disappeared"] == 1


# ------------------------------------------------------- the by-value control


def test_the_pre_fix_module_published_a_vanished_series_as_a_restart(pre_fix):
    """CONTROL: the pinned pre-fix source must reproduce the defect.

    If it does, the arms above assert on behaviour the old code could not
    produce, which is what makes them load-bearing rather than decorative.
    """
    result = pre_fix.diff(STILL_EXPORTED, GONE)
    assert "counters_vanished" not in result, (
        "the pre-fix blob already reports counters_vanished, so it is not a "
        "valid control")
    assert result["counter_reset"] is True, (
        "the pre-fix code must read the vanished series as a decrease to zero; "
        "if it did not, the defect was never there")
    assert result["counters"] == {}, (
        "the pre-fix false reset also discarded every surviving delta")


def test_the_two_modules_disagree_on_the_vanished_fixture_by_value(hist, pre_fix):
    """The fixed module and the pre-fix module must reach opposite verdicts."""
    new = hist.diff(STILL_EXPORTED, GONE)
    old = pre_fix.diff(STILL_EXPORTED, GONE)
    assert new["counter_reset"] is False and old["counter_reset"] is True
    assert set(new) - set(old) == {"counters_vanished"}, (
        "the fix must add exactly the counters_vanished key and nothing else")
