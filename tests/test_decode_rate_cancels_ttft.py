"""A decode rate measured over the whole request is not a decode rate.

THE DISCREPANCY THESE ARMS PREVENT
----------------------------------
Two figures for "single-stream speed" on one endpoint disagreed by 40%: 476.3
tok/s after the served-dtype fix, 285.7 tok/s measured later on the same model,
card and temperature. Both were COMPLETION TOKENS / TOTAL WALL, so both included
the wait before the first token existed.

MEASURED 2026-11-29 (Qwen2.5-0.5B-Instruct bf16, vLLM 0.34.0, turbo):

    max_tokens   wall      tokens   tokens/wall
    32           0.086 s   32       372.1
    256          0.484 s   256      528.4
    -------------------------------------------------
    delta        0.398 s   224      562.1  <- decode, TTFT cancelled
    TTFT intercept                  0.029 s

The naive ratio MOVES WITH RUN LENGTH (372 at 32 tokens, 528 at 256) because a
fixed setup cost is spread over a varying denominator. Two honest people measuring
different lengths will disagree and neither is wrong in its own terms -- which is
exactly how a 40% gap survives in a record.

The arms below guard the arithmetic that cancels it, and the two cases where the
arithmetic MUST refuse rather than return a number.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_decode_rate as dr  # noqa: E402


# ------------------------------------------------------- the delta arithmetic


def test_the_decode_rate_is_the_slope_between_two_lengths():
    """Fixture from the live measurement: 32 tok in 0.086 s, 256 in 0.484 s."""
    result = dr.decode_rate((0.086, 32), (0.484, 256))
    # Exact arithmetic, not my rounded recollection: 224 / 0.398 = 562.81.
    assert result["decode_tok_s"] == 562.8
    assert result["delta_tokens"] == 224
    assert result["delta_wall_s"] == 0.398


def test_the_ttft_intercept_is_the_fixed_cost_not_the_short_wall():
    """TTFT is what the short run spent beyond the decode it actually did.

    Reporting the short run's whole wall as TTFT would overstate it by the amount
    of decoding that had already happened.
    """
    result = dr.decode_rate((0.086, 32), (0.484, 256))
    assert result["ttft_s"] == 0.029, (
        "0.086 s wall minus 32/562.1 s of decode is the fixed cost")
    assert result["ttft_s"] < 0.086


def test_the_naive_ratios_are_reported_beside_the_decode_rate():
    """Both figures that caused the 40% argument, kept visible."""
    result = dr.decode_rate((0.086, 32), (0.484, 256))
    assert result["naive_short"] == 372.1
    assert result["naive_long"] == 528.9   # 256/0.484 = 528.93, not 528.4


def test_the_naive_ratio_still_moves_with_length_while_decode_does_not():
    """The property that makes the delta method right.

    Doubling the shorter run's length leaves the decode slope unchanged but moves
    the naive ratio, so a report keyed on the naive number is keyed on a
    measurement-configuration artefact.
    """
    a = dr.decode_rate((0.086, 32), (0.484, 256))
    # Same slope, longer short-run: 64 tokens at the same decode rate plus TTFT.
    short_wall = 0.029 + 64 / a["decode_tok_s"]
    b = dr.decode_rate((round(short_wall, 4), 64), (0.484, 256))
    assert abs((b["decode_tok_s"] or 0) - a["decode_tok_s"]) < 1.0, (
        "the decode slope must not depend on which short length was chosen")
    assert b["naive_short"] > a["naive_short"], (
        "the naive ratio does move with length, which is why it is not the rate")


# ------------------------------------------ the cases that must REFUSE


def test_equal_token_counts_refuse_rather_than_return_a_number():
    """A zero denominator is a misconfigured measurement, not a fast endpoint."""
    result = dr.decode_rate((0.1, 64), (0.2, 64))
    assert result["decode_tok_s"] is None
    assert result["ttft_s"] is None
    assert "same token count" in result["reason"]


def test_a_longer_run_that_was_not_slower_refuses():
    """A clock or scheduling fault must not be reported as infinite speed."""
    result = dr.decode_rate((0.5, 32), (0.4, 256))
    assert result["decode_tok_s"] is None
    assert "not slower" in result["reason"]


def test_a_failing_measurement_says_why_rather_than_returning_zero():
    """Zero would be indistinguishable from a real, catastrophically slow run."""
    result = dr.decode_rate((0.1, 64), (0.2, 64))
    assert result["decode_tok_s"] != 0
    assert result["reason"], "a refusal must name its cause"


# --------------------------------------------------- the measurement layer


def test_measure_returns_a_median_wall_and_a_token_count():
    """Median, not mean: one scheduling stall must not move the reported speed.

    The mock scripts a clock so each request appears to take a different wall
    time. Three runs take 0.10 s and one takes 0.30 s, so the median is 0.10 and
    a mean would be 0.15 -- a reader who saw 0.15 would blame the endpoint for
    one stall.
    """
    import json
    import urllib.request

    scripted_walls = [0.30, 0.10, 0.10, 0.10]

    class FakeResponse:
        def read(self):
            return json.dumps({"usage": {"completion_tokens": 100}}).encode()
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    # A clock that advances to the scripted wall on each request's END call.
    state = {"request": -1, "start": 0.0}

    class Clock:
        def __init__(self):
            self.calls = 0
        def monotonic(self):
            self.calls += 1
            if self.calls % 2 == 1:          # start of request
                state["request"] += 1
                state["start"] = 1000.0 * state["request"]
                return state["start"]
            wall = scripted_walls[min(state["request"], len(scripted_walls) - 1)]
            return state["start"] + wall

    real_urlopen = urllib.request.urlopen
    real_monotonic = dr.time.monotonic
    urllib.request.urlopen = lambda *a, **k: FakeResponse()
    dr.time.monotonic = Clock().monotonic
    try:
        wall, tokens = dr.measure("http://x", "m", "p", 8, 4, 1.0)
    finally:
        urllib.request.urlopen = real_urlopen
        dr.time.monotonic = real_monotonic
    assert tokens == 100
    assert abs(wall - 0.10) < 1e-9, (
        "the median of [0.30, 0.10, 0.10, 0.10] is 0.10; a mean would report "
        "0.15 and blame the endpoint for one stall")
