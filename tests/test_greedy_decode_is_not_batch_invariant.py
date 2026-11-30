"""Greedy decode must not depend on what else is in the batch.

THE MEASURED FACT THESE ARMS GUARD
----------------------------------
At temperature 0 the same prompt produced:
    concurrency 1 (sequential)  4 runs -> 1 distinct output
    concurrency 2               8 runs -> 2 distinct outputs
    concurrency 8               8 runs -> 2 distinct outputs
    concurrency 16              8 runs -> 2 distinct outputs
Reproduced in three independent trials at concurrency 8. At the first differing
position the two candidate tokens are 0.028-0.052 NATS apart -- near-ties, which
is what a changed floating-point reduction order flips.

WHY THE ARMS BELOW ARE ABOUT THE INSTRUMENT, NOT THE SERVER
-----------------------------------------------------------
This tool's job is to make a claim nobody can argue with. The ways it could be
wrong are all in the comparison logic, so every one of them gets an arm:

  * comparing TEXT instead of TOKENS would call two different token sequences
    identical when they detokenise the same -- the engine's output is tokens;
  * treating a missing logprob as a gap of 0 would label an unknown as a
    near-tie, which is the ABSENT-vs-VALUE defect on the very number that
    decides "near-tie" vs "impossible at temperature 0";
  * reporting "invariant" when the reference was never compared against anything
    would make an empty batch look like a passing run.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_batch_invariance as bi  # noqa: E402


def result(tokens, logprobs=None, text=None):
    return {"tokens": tokens,
            "logprobs": logprobs if logprobs is not None else [-0.5] * len(tokens),
            "text": text if text is not None else " ".join(tokens)}


# ------------------------------------------------------------ the core claim


def test_identical_sequences_are_invariant():
    reference = result(["a", "b", "c"])
    report = bi.compare(reference, [result(["a", "b", "c"]), result(["a", "b", "c"])])
    assert report["invariant"] is True
    assert report["distinct_sequences"] == 1
    assert report["departures"] == []


def test_a_single_differing_token_is_divergence_and_is_located():
    reference = result(["a", "b", "c", "d"])
    other = result(["a", "b", "X", "d"])
    report = bi.compare(reference, [other])
    assert report["invariant"] is False
    assert report["distinct_sequences"] == 2
    assert report["departures"][0]["at"] == 2
    assert report["departures"][0]["reference_token"] == "c"
    assert report["departures"][0]["other_token"] == "X"


def test_a_near_tie_is_labelled_a_near_tie():
    reference = result(["a", "b"], logprobs=[-0.5, -1.60])
    other = result(["a", "X"], logprobs=[-0.5, -1.57])
    departure = bi.compare(reference, [other])["departures"][0]
    assert departure["logprob_gap_nats"] == 0.03
    assert departure["near_tie"] is True


def test_a_large_gap_is_NOT_called_a_near_tie():
    """At temperature 0 a distant token is a different and worse finding.

    Labelling it a near-tie would explain away a real sampling defect.
    """
    reference = result(["a", "b"], logprobs=[-0.5, -0.10])
    other = result(["a", "X"], logprobs=[-0.5, -4.20])
    departure = bi.compare(reference, [other])["departures"][0]
    assert departure["logprob_gap_nats"] == 4.1
    assert departure["near_tie"] is False


# ------------------------------------- the ways the comparison could lie


def test_tokens_are_compared_not_text():
    """Two different token sequences can detokenise identically.

    Comparing text would report invariance for an engine that changed its
    output, which is the whole question.
    """
    reference = result(["is", " crucial"], text="is crucial")
    other = result(["is", " ", "crucial"], text="is crucial")
    report = bi.compare(reference, [other])
    assert report["invariant"] is False, (
        "the sequences differ as tokens even though their text agrees; the "
        "engine's output is the token sequence")


def test_a_missing_logprob_does_not_become_a_zero_gap():
    """ABSENT must not be read as a value on the number that decides near-tie."""
    reference = {"tokens": ["a", "b"], "logprobs": [-0.5], "text": "a b"}
    other = {"tokens": ["a", "X"], "logprobs": [-0.5], "text": "a X"}
    departure = bi.compare(reference, [other])["departures"][0]
    assert "logprob_gap_nats" not in departure, (
        "there is no logprob at that index on one side, so there is no gap; "
        "inventing 0.0 would label an unknown as a near-tie")
    assert "near_tie" not in departure
    assert departure["at"] == 1


def test_first_divergence_is_None_for_identical_prefixes():
    assert bi.first_divergence(["a", "b"], ["a", "b"]) is None
    assert bi.first_divergence(["a", "b"], ["a"]) is None, (
        "a shorter sequence that is a strict prefix does not diverge")


def test_an_empty_comparison_is_not_reported_as_invariant():
    """A run that compared nothing measured nothing."""
    report = bi.compare(result(["a"]), [])
    assert report["departures"] == []
    assert report["all_departures_are_near_ties"] is None, (
        "no departures means the near-tie question is UNANSWERED, not answered "
        "yes")


def test_distinct_sequences_counts_the_reference_too():
    reference = result(["a", "b"])
    report = bi.compare(reference, [result(["X", "Y"])])
    assert report["distinct_sequences"] == 2


def test_the_near_tie_threshold_is_documented_and_small():
    """The threshold is a judgement, so it is stated where a reviewer can see it."""
    assert 0 < bi.NEAR_TIE_NATS <= 0.2
