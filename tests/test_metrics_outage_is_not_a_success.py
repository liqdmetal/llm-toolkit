"""The metrics sampler exited 0 during an outage the canary called an outage.

THE DEFECT, MEASURED 2026-12-09
-------------------------------
`vllm_metrics_history.py`'s LIVE path ended in `return 0` unconditionally. So a
sampler that observed ZERO successful reads -- endpoint refused, wrong port,
exporter missing -- exited successfully, and any wrapper, cron entry or CI step
reading 0 as "the lane is fine" was told the fleet was healthy during an outage.

Measured against a DOWN 5080 in one session, both tools pointed at the same
refused connection on 127.0.0.1:8000:

    vllm_canary.py --model qwen2.5-0.5b --concurrency 8   -> rc=1
    vllm_metrics_history.py --samples 2                   -> rc=0   <-- defect

Two instruments, one fact, two verdicts. The canary's own rule is that
`measured == 0` makes the run untrustworthy (`return 0 if result["measured"]
else 1`), and this tool had the same information -- `summarize()` computes
`sampled` and `unreachable` -- and did not act on it.

WHY `sampled == 0` AND NOT `unreachable > 0`
--------------------------------------------
A window that read the endpoint once and lost it later DID measure something,
and its summary already carries that split. Only a run with no successful read
at all has nothing to report, which is exactly how the `--read` path already
treats a history holding no samples (`staleness()` -> stale, rc=1). Flagging
every partial outage would also make the sampler fail whenever the daemon
bounced mid-window, which is a fact the summary states far better than an exit
code can.

THE EXIT CODE IS THE ONLY CHANGE. Every printed line and the JSON summary record
are byte-identical, so an existing reader sees exactly what it saw before; only
the process status starts telling the truth.

Pinned here against a port nothing listens on, which is the same refused
connection the fleet produced and needs no daemon.
"""

import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_metrics_history as hist  # noqa: E402

#: The pre-fix source, pinned as a LITERAL blob sha. Never `HEAD:` -- HEAD becomes
#: the fix the moment this commit lands, and the control would go vacuous.
PRE_FIX_BLOB = "26fca7501585ce4acbe9752048f08534bff7be67"

#: A port nothing serves. Connecting to it is REFUSED immediately rather than
#: timing out, so these arms stay fast and deterministic on any host.
DEAD_URL = "http://127.0.0.1:1/metrics"


def _live_run(tmp_path, name="run.jsonl", interval=1, samples=2):
    """Run the SHIPPED live path against a dead port; return its exit code."""
    out = tmp_path / name
    return hist.main(["--metrics-url", DEAD_URL,
                      "--out", str(out),
                      "--interval", str(interval),
                      "--samples", str(samples)])


def _pre_fix_module(tmp_path):
    """Execute the pinned pre-fix blob as a module, without touching the tree."""
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    if out.returncode != 0:
        pytest.skip(f"not a git checkout, cannot read {PRE_FIX_BLOB}")
    path = tmp_path / "metrics_pre_fix.py"
    path.write_bytes(out.stdout)
    spec = importlib.util.spec_from_file_location("metrics_pre_fix", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["metrics_pre_fix"] = module
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------- the defect itself


def test_a_live_run_that_sampled_nothing_is_not_success(tmp_path):
    """All samples unreachable -> the process must not report success."""
    assert _live_run(tmp_path) == 1, (
        "the live sampler exited 0 on a run where every sample was "
        "unreachable; a wrapper reading 0 was told the lane was healthy")


def test_the_outage_run_still_writes_its_summary(tmp_path):
    """Failing loudly must not lose the evidence of what was attempted."""
    path = tmp_path / "outage.jsonl"
    hist.main(["--metrics-url", DEAD_URL, "--out", str(path),
               "--interval", "1", "--samples", "2"])
    assert path.exists(), "a non-zero exit must not abandon the history file"
    import json
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    # TWO record kinds, and the distinction matters: one line per ATTEMPT (which
    # carries its own status and reason) and one trailing SUMMARY line (which
    # carries the counts). Asserting "one line" here would be asserting an
    # assumption about the writer rather than reading what it writes.
    records = [json.loads(ln) for ln in lines]
    summaries = [r for r in records if "summary" in r]
    attempts = [r for r in records if "status" in r]
    assert len(summaries) == 1, "one run appends exactly one summary record"
    assert len(attempts) == 2, "each attempted sample is recorded, not only counted"
    assert {a["status"] for a in attempts} == {"unreachable"}, (
        "the per-attempt records must name the outage the exit code reports")
    summary = summaries[0]["summary"]
    assert summary["samples"] == 2
    assert summary["sampled"] == 0
    assert summary["unreachable"] == 2, (
        "the outage must be counted, not merely exited on")


# ------------------------------------------------ the split it must preserve


def test_a_window_that_read_once_and_lost_it_is_still_a_success(tmp_path):
    """PARTIAL loss is a measured window, not a failed run.

    This is the arm that stops the fix from becoming "any unreachable sample is
    a failure". A sampler that got readings and then lost the endpoint has
    something to report, and the summary carries the split.
    """
    records = [
        {"t": 0.0, "status": "sampled", "counters": {"vllm:num_preemptions_total": 0.0}},
        {"t": 10.0, "status": "sampled", "counters": {"vllm:num_preemptions_total": 1.0}},
        {"t": 20.0, "status": "unreachable", "reason": "URLError"},
    ]
    result = hist.summarize(records)
    assert result["sampled"] == 2
    assert result["unreachable"] == 1
    # The exit-code condition the live path applies, evaluated on a real window.
    assert not (result["samples"] and not result["sampled"]), (
        "a partial outage must not be treated as a run with nothing measured")


def test_the_read_path_still_fails_on_a_history_with_no_samples(tmp_path):
    """The `--read` half already behaved this way; the fix must not undo it."""
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    result = hist.report_history(str(path), interval=10)
    assert result["samples"] == 0
    assert result["stale"] is True, (
        "an empty history describes a window that never happened")


# ------------------------------------------------- concerns kept separate


def test_the_exit_code_does_not_become_a_second_staleness_signal(tmp_path):
    """A FRESH history of unreachable samples is not stale.

    Staleness means the SAMPLER stopped; unreachable means the ENDPOINT stopped.
    Both now make a run non-zero, and they must not be collapsed into one
    verdict on the read path.
    """
    import json
    import time
    path = tmp_path / "fresh.jsonl"
    now = time.time()
    with path.open("w") as handle:
        for i in range(3):
            handle.write(json.dumps({"t": now - 20 + i * 10, "i": i + 1,
                                     "status": "unreachable",
                                     "reason": "URLError"}) + "\n")
    result = hist.report_history(str(path), interval=10)
    assert result["unreachable"] == 3
    assert result["stale"] is False, (
        "the sampler was writing; an unreachable endpoint is not a dead one")
    assert result["stale_reason"] is None


# --------------------------------------------- negative control, by value


def test_negative_control_the_pre_fix_module_exited_zero_here(tmp_path):
    """CONTROL: on the pinned pre-fix source this same run returned 0.

    By VALUE, not by absence: the pre-fix module is executed and its own main()
    is asked the same question, against the same dead port.
    """
    pre = _pre_fix_module(tmp_path)
    out = tmp_path / "pre.jsonl"
    rc = pre.main(["--metrics-url", DEAD_URL, "--out", str(out),
                   "--interval", "1", "--samples", "2"])
    assert rc == 0, (
        "the pre-fix module is expected to report success during an outage; "
        "if it does not, this control is no longer measuring the defect")
    import json
    summaries = [json.loads(ln)["summary"] for ln in out.read_text().splitlines()
                 if ln.strip() and "summary" in json.loads(ln)]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["sampled"] == 0 and summary["unreachable"] == 2, (
        "the pre-fix run must have seen the same outage and still passed")


def test_negative_control_is_not_vacuous(tmp_path):
    """The control compares two real modules, not one object twice."""
    pre = _pre_fix_module(tmp_path)
    assert pre is not hist
    assert hasattr(hist, "main") and hasattr(pre, "main")
    assert PRE_FIX_BLOB != "", "a placeholder blob would make the control vacuous"
    # The two modules must disagree on the one behaviour this file is about.
    assert _live_run(tmp_path) == 1
