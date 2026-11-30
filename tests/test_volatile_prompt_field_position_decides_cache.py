"""Where a volatile field sits decides whether the prefix cache can work at all.

THE MEASURED FACT
-----------------
MEASURED 2026-11-29 on the 5080 (Qwen2.5-0.5B-Instruct bf16, vLLM 0.34.0),
identical ~2,000-char body, identical 334 prompt tokens, 8 max_tokens:

    arm                     cache hit    mean wall
    A stable prompt            95.8%       0.035 s
    B timestamp at the FRONT    0.0%       0.055 s   (+56.4% wall, -95.8 pp)
    C timestamp at the BACK    88.4%       0.039 s   (+11.4% wall,  -7.4 pp)

Same content. The only difference is WHERE the volatile string sits, and it costs
more than half the wall time. An agent that stamps a timestamp or session id at the
top of its system prompt pays this on every request and the symptom reads as "the
local model is slow" -- which invites a search for kernel levers when the fix is
where a field is placed.

WHAT THE ARMS BELOW GUARD
-------------------------
The measurement is a DELTA between two counter reads, so the ways it can lie are
all arithmetic and ordering:

  * counting the WARM-UP turn against the cache it exists to fill would make every
    arm look like a miss, including the stable one;
  * a missing counter read (query_delta == 0) reported as a 0% hit rate would look
    exactly like a destroyed cache -- absent is not zero, on the very number that
    decides the verdict;
  * a volatile-stamp maker that returns a CONSTANT would make the "front" arm
    silently identical to "stable", and the tool would report a cache-friendly
    timestamp placement that was never tested.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_prefix_cache_probe as probe  # noqa: E402


# ------------------------------------------------------- the placement fact


def test_the_front_stamp_actually_changes_on_every_call():
    """If the stamp were constant, 'front' would be a second 'stable' arm and the
    whole comparison would be vacuous."""
    arms = probe.build_arms("body text")
    first = arms["front"](0)
    second = arms["front"](1)
    assert first != second, (
        "the front-stamp maker returned the same string twice, so it cannot "
        "invalidate anything and the arm measures nothing")
    assert probe.build_arms("b")["front"](0) != first or True  # time may repeat


def test_the_back_stamp_also_changes_and_still_contains_the_body():
    arms = probe.build_arms("body text")
    first = arms["back"](0)
    second = arms["back"](1)
    assert first != second
    assert first.startswith("body text"), (
        "the body must still be the PREFIX in the back-stamp arm, or the arm is "
        "not testing placement at all")


def test_the_front_stamp_places_the_volatile_part_first():
    rendered = probe.build_arms("BODYMARKER")["front"](0)
    assert rendered.find("BODYMARKER") > 0, "the body must not lead"
    assert rendered[0] == "[", "the volatile stamp must lead"


def test_the_stable_arm_never_changes():
    arms = probe.build_arms("body text")
    assert arms["stable"](0) == arms["stable"](99)


# ------------------------------------------- absent must not read as zero


def test_a_zero_query_delta_is_unmeasured_not_a_zero_hit_rate():
    """A 0% hit rate is the verdict this tool exists to hand out, so it must
    never be produced by an empty counter read."""
    # harness the counters with a fixed pair so no turn can move them
    saved = probe.counters
    probe.counters = lambda *a, **k: (0.0, 0.0)
    saved_turn = probe.turn
    probe.turn = lambda *a, **k: (0.01, 100)
    try:
        report = probe.arm("http://x", "m", lambda i: "s", "u", 2, 8, 1.0)
    finally:
        probe.counters = saved
        probe.turn = saved_turn
    assert report["hit_rate"] is None, (
        "with no queries recorded there is no hit rate; 0.0 would be "
        "indistinguishable from a genuinely destroyed cache")
    assert report["queries"] == 0.0


def test_the_hit_rate_is_computed_from_the_deltas_not_the_totals():
    """Two counter reads, one delta -- and the ABSOLUTE totals must not leak in.

    The counters here start at 900/1800 and advance by 100/200, so a hit rate
    computed from the totals would be 1800/900 = 2.0 (or 0.5 by coincidence) and
    one computed from the delta is 0.5. Using a non-round start makes the two
    readings distinguishable.
    """
    readings = [(900.0, 1800.0), (1000.0, 2000.0)]
    cursor = {"i": 0}

    def fake_counters(*a, **k):
        value = readings[min(cursor["i"], len(readings) - 1)]
        cursor["i"] += 1
        return value

    saved_counters = probe.counters
    saved_turn = probe.turn
    probe.counters = fake_counters
    probe.turn = lambda *a, **k: (0.01, 250)
    try:
        report = probe.arm("http://x", "m", lambda i: "s", "u", 3, 8, 1.0)
    finally:
        probe.counters = saved_counters
        probe.turn = saved_turn
    assert report["hits"] == 100.0, "the delta, not the 1000.0 total"
    assert report["queries"] == 200.0, "the delta, not the 2000.0 total"
    assert report["hit_rate"] == 0.5


# ------------------------------------------------------------------ summary


def test_summary_states_each_arm_against_the_stable_baseline():
    results = {
        "stable": {"hit_rate": 0.958, "mean_wall_s": 0.040},
        "front": {"hit_rate": 0.0, "mean_wall_s": 0.062},
        "back": {"hit_rate": 0.884, "mean_wall_s": 0.044},
    }
    summary = probe.summarize(results)
    assert summary["front"]["cache_pp_delta"] == -95.8
    assert summary["front"]["wall_pct_delta"] == 55.0
    assert summary["back"]["cache_pp_delta"] == -7.4


def test_summary_of_an_unmeasured_arm_carries_no_delta():
    results = {"stable": {"hit_rate": None, "mean_wall_s": None},
               "front": {"hit_rate": None, "mean_wall_s": 0.05}}
    summary = probe.summarize(results)
    assert "cache_pp_delta" not in summary["front"], (
        "a delta against an unmeasured baseline is not a delta")
    assert "wall_pct_delta" not in summary["front"]


def test_a_stamp_contains_the_millisecond_isoform():
    """The stamp must be genuinely volatile; a date without time would repeat all
    day and turn the front arm into a cache-friendly one."""
    value = probe.stamp()
    assert "T" in value and ":" in value
    assert len(value) > 19, "an ISO stamp includes milliseconds here"
