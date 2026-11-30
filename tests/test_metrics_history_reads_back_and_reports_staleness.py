"""A dead sampler and a quiet endpoint write the same thing: nothing new.

THE DEFECT THIS CLOSES, MEASURED
--------------------------------
`vllm_metrics_history.py` could only SAMPLE LIVE. It wrote a jsonl history and
appended a summary line, but nothing could read that history back: `summarize()`
was reachable only with records already in memory from the run that had just
finished. Answering "what happened overnight" needed a fresh throwaway script
each time, which is how measurements get lost.

And `summarize()` had no notion of freshness at all. MEASURED 2026-12-08 on this
box: the overnight recorder stopped at sample 181 and its file sat untouched for
102 minutes while

    summarize(...) -> counter_resets=0, unreachable=0, preemptions_in_window=0

-- a clean-looking report of a window that had ENDED. Nothing in it was false and
nothing in it was about the present. This is the tool's own rule 2 ("a missed
sample is not a quiet window") applied to the reader: the sampler missing is the
same event as a sample missing, one level up.

WHY THE TWO FAILURES ARE NOT THE SAME THING
-------------------------------------------
    unreachable samples > 0   -> the endpoint was ASKED and refused. Measured.
    a stale file              -> nothing was ASKED. The sampler is gone.

Reporting only the counters in the second case describes a dead recorder as a
calm period, and the remedy differs: restart the sampler, not the server.
"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_metrics_history as hist  # noqa: E402

#: The pre-fix source, pinned as a LITERAL blob sha (never `HEAD:`, which becomes
#: the fix the moment this commit lands).
PRE_FIX_BLOB = "6a9bb88da907314b2f5ea006755edab82627f261"


def _write(tmp_path, lines, name="history.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _sample(t, **extra):
    record = {"t": t, "status": "sampled", "counters": {}, "gauges": {}}
    record.update(extra)
    return json.dumps(record)


# --------------------------------------------------------------- the finding


def test_a_dead_sampler_is_reported_as_stale_not_as_a_quiet_window(tmp_path):
    """THE GUARD. 181 samples ending 102 minutes ago must not read as 'fine'."""
    now = 1_000_000.0
    path = _write(tmp_path, [_sample(now - 2 * 3600 + i * 10) for i in range(5)])
    result = hist.report_history(str(path), now=now, interval=10.0)
    assert result["stale"] is True
    assert result["last_sample_age_s"] > 3600
    assert "SAMPLER stopped" in result["stale_reason"], (
        "the reason must name the sampler, because restarting the SERVER is the "
        "wrong remedy")
    assert result["unreachable"] == 0, (
        "nothing was unreachable -- the counters are not wrong, they are about "
        "an ended window")


def test_a_fresh_history_is_not_flagged(tmp_path):
    """Counter-arm: staleness must not fire on a healthy file."""
    now = 1_000_000.0
    path = _write(tmp_path, [_sample(now - 20 + i * 10) for i in range(3)])
    result = hist.report_history(str(path), now=now, interval=10.0)
    assert result["stale"] is False
    assert result["stale_reason"] is None
    assert result["last_sample_age_s"] <= 10


def test_the_threshold_is_generous_enough_for_a_scheduling_hiccup(tmp_path):
    """One missed interval is a hiccup; three is a stopped sampler."""
    now = 1_000_000.0
    just_over = _write(tmp_path, [_sample(now - 5.0)], "a.jsonl")
    well_over = _write(tmp_path, [_sample(now - 40.0)], "b.jsonl")
    assert hist.report_history(str(just_over), now=now, interval=10)["stale"] is False
    assert hist.report_history(str(well_over), now=now, interval=10)["stale"] is True


def test_an_empty_history_is_stale_rather_than_absent(tmp_path):
    """No samples at all is not 'nothing to report'; it is 'nothing measured'."""
    path = _write(tmp_path, [""])
    result = hist.report_history(str(path), now=0.0)
    assert result["stale"] is True
    assert result["samples"] == 0
    assert "no samples" in result["stale_reason"]


# ------------------------------------------------------- the read-back itself


def test_a_history_read_back_summarises_the_same_as_the_live_run(tmp_path):
    """The reader must not be a second implementation of the same maths."""
    records = [
        {"t": 0.0, "status": "sampled", "counters": {"vllm:num_preemptions_total": 0.0}},
        {"t": 10.0, "status": "sampled", "counters": {"vllm:num_preemptions_total": 2.0}},
        {"t": 20.0, "status": "unreachable", "reason": "timeout"},
    ]
    path = _write(tmp_path, [json.dumps(r) for r in records])
    loaded, problems = hist.load_history(str(path))
    assert problems == []
    assert hist.summarize(loaded) == hist.summarize(records)


def test_summary_lines_are_excluded_from_the_timeline(tmp_path):
    """main() appends a summary record; it has no timestamp and is not a sample."""
    path = _write(tmp_path, [
        _sample(100.0),
        json.dumps({"summary": {"samples": 1}}),
        _sample(110.0),
    ])
    loaded, problems = hist.load_history(str(path))
    assert len(loaded) == 2, "the summary line must not count as a sample"
    assert problems == [], "a summary line is expected, not a problem"


# --------------------------------------------------- malformed input is loud


def test_a_half_written_tail_is_reported_not_silently_dropped(tmp_path):
    """The absent-vs-zero defect on the READER side: a truncated file must not
    summarise as a shorter clean history."""
    path = _write(tmp_path, [_sample(100.0), '{"t": 110, "status": "samp'])
    loaded, problems = hist.load_history(str(path))
    assert len(loaded) == 1
    assert any("not JSON" in p for p in problems), (
        "a parse failure must be named, or the history silently shortens")


def test_a_sample_without_a_timestamp_is_a_problem_not_a_record(tmp_path):
    path = _write(tmp_path, [json.dumps({"status": "sampled"})])
    loaded, problems = hist.load_history(str(path))
    assert loaded == []
    assert any("no timestamp" in p for p in problems)


def test_a_missing_file_is_reported_rather_than_read_as_empty(tmp_path):
    loaded, problems = hist.load_history(str(tmp_path / "nope.jsonl"))
    assert loaded == []
    assert any("no such history" in p for p in problems), (
        "'I could not open it' and 'it held nothing' are different facts")


# ------------------------------------------- negative control, by value


def _pre_fix_module(tmp_path):
    import importlib.util
    import subprocess

    out = subprocess.run(["git", "cat-file", "-p", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    if out.returncode != 0:
        pytest.skip(f"not a git checkout, cannot read {PRE_FIX_BLOB}")
    path = tmp_path / "metrics_pre_fix.py"
    path.write_bytes(out.stdout)
    spec = importlib.util.spec_from_file_location("metrics_pre_fix", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_negative_control_the_pre_fix_module_could_not_do_this(tmp_path):
    """CONTROL: on the pinned pre-fix source neither capability exists.

    Not merely "behaves differently" -- the names are ABSENT, which is the honest
    statement of the defect: there was no way to ask the question at all.
    """
    pre = _pre_fix_module(tmp_path)
    assert not hasattr(pre, "load_history")
    assert not hasattr(pre, "staleness")
    assert not hasattr(pre, "report_history")
    assert "stale" not in pre.summarize([{"t": 0.0, "status": "sampled"}])


def test_negative_control_is_not_vacuous(tmp_path):
    """The control must compare two real modules, not one object twice."""
    pre = _pre_fix_module(tmp_path)
    assert pre is not hist
    assert hasattr(hist, "report_history")
    assert PRE_FIX_BLOB != "", "a placeholder blob would make the control vacuous"
