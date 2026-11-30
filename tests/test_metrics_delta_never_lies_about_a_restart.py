"""A cumulative counter is not evidence without a second reading, and a restart is not a zero.

WHY THIS FILE EXISTS
--------------------
vllm_metrics_history.py exists because the lab lost a window: `num_preemptions_total`
was one number with no timestamp, the metrics endpoint had never been read twice,
and the log is overwritten on the next launch. Three ways to lose the same window.

The dangerous failure of such a sampler is not "it recorded nothing". It is "it
recorded a plausible zero": a restart that silently produced a negative or clamped
delta would read exactly like a quiet period, and a restarted engine is the single
most important event a sampler can catch -- it wipes the KV cache and the log.

So the arms below are mostly about the two ways a delta can lie.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_metrics_history as hist  # noqa: E402


# ------------------------------------------------------------------- parsing


def test_parse_sums_label_sets_and_keeps_vllm_series_only():
    text = (
        '# HELP vllm:request_success_total ok\n'
        'vllm:request_success_total{finished_reason="stop",model_name="m"} 5.0\n'
        'vllm:request_success_total{finished_reason="length",model_name="m"} 2.0\n'
        'vllm:num_requests_running{model_name="m"} 1.0\n'
        'other_metric_total 99.0\n'
    )
    values = hist.parse(text)
    assert values["vllm:request_success_total"] == 7.0
    assert values["vllm:num_requests_running"] == 1.0
    assert "other_metric_total" not in values, (
        "a non-vllm series must not be counted as endpoint evidence")


def test_parse_skips_histogram_buckets():
    text = (
        'vllm:request_prompt_tokens_bucket{le="50.0"} 15.0\n'
        'vllm:request_prompt_tokens_sum 900.0\n'
        'vllm:request_prompt_tokens_count 21.0\n'
    )
    values = hist.parse(text)
    assert not any(name.endswith("_bucket") for name in values), (
        "cumulative buckets re-encode thresholds; the sum/count pair is the "
        "useful summary and both are kept")
    assert values["vllm:request_prompt_tokens_sum"] == 900.0


def test_parse_refuses_a_non_finite_value():
    assert hist.parse("vllm:x_total nan\n") == {}
    assert hist.parse("vllm:x_total inf\n") == {}


# ------------------------------------------------------- the two lying deltas


def test_a_restart_is_reported_as_a_reset_and_emits_no_negative_delta():
    """THE ARM THAT MATTERS. A restart looks like a decrease; a clamped delta
    would report a quiet zero instead, which is the exact confusion this tool
    exists to prevent."""
    before = {"vllm:request_success_total": 100.0, "vllm:num_preemptions_total": 4.0}
    after = {"vllm:request_success_total": 3.0, "vllm:num_preemptions_total": 0.0}
    result = hist.diff(before, after)
    assert result["counter_reset"] is True
    assert result["counters"] == {}, (
        "no delta may be emitted across a reset: max(0, cur-prev) would report "
        "the restart as a quiet window, and a restart is the event")
    assert all(value is None or value >= 0 for value in result["gauges"].values())


def test_a_first_sample_has_no_deltas_because_there_is_no_baseline():
    result = hist.diff(None, {"vllm:request_success_total": 72.0,
                              "vllm:num_requests_running": 0.0})
    assert result["counters"] == {}
    assert result["counter_reset"] is False
    assert result["gauges"]["vllm:num_requests_running"] == 0.0


def test_a_metric_appearing_mid_run_gets_no_delta():
    result = hist.diff({"vllm:a_total": 1.0},
                       {"vllm:a_total": 5.0, "vllm:new_total": 9.0})
    assert result["counters"]["vllm:a_total"] == 4.0
    assert "vllm:new_total" not in result["counters"], (
        "a series with no previous reading has no delta; inventing one from "
        "zero would report the whole lifetime as this sample's traffic")


def test_gauges_are_read_not_differenced():
    result = hist.diff({"vllm:num_requests_running": 8.0},
                       {"vllm:num_requests_running": 1.0})
    assert result["gauges"]["vllm:num_requests_running"] == 1.0
    assert "vllm:num_requests_running" not in result["counters"]


def test_classify_separates_counter_from_gauge():
    assert hist.classify("vllm:request_success_total") == "counter"
    assert hist.classify("vllm:generation_tokens_total") == "counter"
    assert hist.classify("vllm:num_requests_running") == "gauge"
    assert hist.classify("vllm:kv_cache_usage_perc") == "gauge"


# ------------------------------------------------------- absent is not zero


def test_an_unreachable_endpoint_is_a_named_failure_not_an_empty_parse():
    values, why = hist.sample_once("http://127.0.0.1:1/metrics", 1.0)
    assert values is None
    assert why, "a failure must name itself, or the caller cannot tell it from quiet"


def test_a_response_with_no_vllm_series_is_not_a_quiet_endpoint():
    """A 200 with no vllm: metric is the WRONG endpoint, not a idle server."""
    class FakeResponse:
        def read(self):
            return b"# no metrics here\nother_total 1\n"
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    import urllib.request
    original = urllib.request.urlopen
    urllib.request.urlopen = lambda url, timeout=None: FakeResponse()
    try:
        values, why = hist.sample_once("http://127.0.0.1:8000/metrics", 1.0)
    finally:
        urllib.request.urlopen = original
    assert values is None
    assert why == "no_vllm_series"


# ------------------------------------------------------------------ summary


def test_summary_states_preemptions_against_the_traffic_that_caused_them():
    """Zero preemptions in a window where nothing was served is not
    'no preemptions under load', and the summary must not allow that reading."""
    records = [
        {"status": "sampled", "t": 0.0, "counter_reset": False,
         "counters": {}, "gauges": {}},
        {"status": "sampled", "t": 10.0, "counter_reset": False,
         "counters": {"vllm:request_success_total": 6.0,
                      "vllm:num_preemptions_total": 3.0}, "gauges": {}},
    ]
    result = hist.summarize(records)
    assert result["preemptions_in_window"] == 3.0
    assert result["requests_in_window"] == 6.0
    assert result["preemptions_per_request"] == 0.5


def test_summary_reports_an_unknown_rate_when_nothing_was_served():
    records = [{"status": "sampled", "t": 0.0, "counter_reset": False,
                "counters": {}, "gauges": {}}]
    result = hist.summarize(records)
    assert result["preemptions_per_request"] is None, (
        "a per-request rate over zero requests is unknown, not 0.0")


def test_summary_counts_unreachable_samples_and_resets_separately():
    records = [
        {"status": "sampled", "t": 0.0, "counter_reset": False, "counters": {}, "gauges": {}},
        {"status": "unreachable", "t": 10.0},
        {"status": "sampled", "t": 20.0, "counter_reset": True, "counters": {}, "gauges": {}},
    ]
    result = hist.summarize(records)
    assert result["sampled"] == 2
    assert result["unreachable"] == 1
    assert result["counter_resets"] == 1
    assert result["window_seconds"] == 20.0
