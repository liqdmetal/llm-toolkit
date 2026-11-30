"""Every garble tag must fire on its own positive and stay silent on a clean reply.

WHY THIS FILE EXISTS
--------------------
vllm_canary.py reports a RATE, and a rate is only worth quoting if the scoring
behind it is exact in both directions. A tagger that fires on everything makes
every endpoint look broken; one that fires on nothing makes every endpoint look
clean. Both are the same defect -- a verdict that cannot distinguish its cases --
and both are invisible from a single "0 tagged" printout.

So each tag gets a POSITIVE arm (the signature, and nothing but the signature)
and every tag shares a clean-reply control that must produce NO tags at all.

THE ABSENT-vs-ZERO ARM IS THE IMPORTANT ONE
-------------------------------------------
`flat_logprobs` and `nonfinite_logprobs` must return False when logprobs were not
requested. Returning True, or treating "no logprobs" as "all probabilities are
0/1", would manufacture a garble out of a request that simply did not ask. That
is the same class as the fleet_probe defect that counted the owner's production
server as spare capacity: an absent measurement reported as a value.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import vllm_canary as canary  # noqa: E402


# ------------------------------------------------------- every tag, positive


def test_replacement_char_is_the_detokenizer_admitting_failure():
    assert "replacement_char" in canary.tag("the answer is \ufffd\ufffd here")


def test_a_template_token_in_output_is_a_template_fault():
    for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "[INST]"):
        assert "template_token_in_output" in canary.tag(f"ok {token} done"), token


def test_a_mid_word_script_splice_is_tagged():
    # Measured shapes from the one real q38 failure: Latin letters welded to
    # Cyrillic inside a single word. A document legitimately mixing scripts
    # separates them with spaces, which the clean control below proves.
    assert "mixed_script_word" in canary.tag("Eh\u043b\u044f\u0440quoR")
    assert "mixed_script_word" in canary.tag("Mer\u043d")


def test_a_long_repeated_unit_is_degeneration():
    # The unit must clear the tagger's 12-character min_len, so this fixture uses
    # a 14-character token. My first version used "something" (9 chars) and the
    # arm failed -- the FIXTURE was wrong, not the threshold, and lowering
    # min_len to make it pass would have started tagging "ha ha ha ha" as
    # degeneration.
    assert len("understanding") >= 12
    assert "repeated_token_run" in canary.tag(" ".join(["understanding"] * 6))


def test_a_very_long_run_of_short_tokens_is_degeneration():
    assert "repeated_token_run" in canary.tag(" ".join(["the"] * 20))


def test_empty_content_is_tagged_not_silently_clean():
    assert "empty_content" in canary.tag("")
    assert "empty_content" in canary.tag("   \n\t ")


def test_missing_text_is_named_as_missing_not_empty():
    # None is not "". A caller that lost the field must be told so, because ""
    # is a legitimate model output and None is a broken response.
    assert canary.tag(None) == ["no_text"]


# --------------------------------------------------- absent is not a value


def test_flat_logprobs_returns_false_when_none_were_requested():
    assert canary.flat_logprobs(None) is False
    assert canary.flat_logprobs([]) is False


def test_flat_logprobs_fires_only_when_every_token_is_certain():
    assert canary.flat_logprobs([0.0, 0.0, 0.0]) is True
    assert canary.flat_logprobs([0.0, -0.5, 0.0]) is False


def test_nonfinite_logprobs_returns_false_when_none_were_requested():
    assert canary.nonfinite_logprobs(None) is False
    assert canary.nonfinite_logprobs([]) is False


def test_nonfinite_logprobs_fires_on_a_numerically_dead_distribution():
    assert canary.nonfinite_logprobs([0.0]) is False
    assert canary.nonfinite_logprobs([0.0, float("-inf")]) is True
    assert canary.nonfinite_logprobs([float("nan")]) is True


# --------------------------------------------------------------- the control


def test_counter_a_clean_reply_carries_no_tags_at_all():
    """COUNTER-ARM: the tagger must be silent on ordinary, correct output.

    This is the arm that stops every positive above from being satisfied by a
    tagger that simply flags everything.
    """
    clean = (
        "Sender authentication binds the message to a key the recipient has "
        "already pinned, so an on-path attacker cannot substitute their own "
        "text. The cost is one signature verification per delivery."
    )
    assert canary.tag(clean) == []


def test_counter_a_document_legitimately_mixing_scripts_is_clean():
    """Not every mixed-script document is a splice.

    Japanese and Russian in one sentence, separated as real prose separates them,
    must produce no tag -- otherwise the canary would flag every multilingual
    answer and the rate would mean nothing.
    """
    bilingual = "The answer is \u305d\u3046\u3067\u3059, and the Russian is \u0434\u0430."
    assert canary.tag(bilingual) == []


def test_counter_a_laugh_is_not_a_degenerate_run():
    assert canary.tag("ha ha ha ha") == []


# ------------------------------------------------------------- the scoring


def test_summary_never_counts_an_unmeasured_turn_as_clean():
    """A run whose prompts all failed is a BROKEN run, not a 0% garble result."""
    records = [
        {"status": "http_error", "http_status": 500, "detail": "boom"},
        {"status": "unreachable", "detail": "connection refused"},
    ]
    result = canary.summary(records)
    assert result["measured"] == 0
    assert result["unmeasured"] == 2
    assert result["garble_rate"] is None, (
        "a rate over zero measured turns is unknown, not 0.0 -- reporting 0.0 "
        "would let a broken run be quoted as a clean one")


def test_summary_states_the_rate_with_its_denominator():
    records = [
        {"status": "measured", "tags": []},
        {"status": "measured", "tags": []},
        {"status": "measured", "tags": ["replacement_char"]},
        {"status": "measured", "tags": ["replacement_char", "empty_content"]},
        {"status": "unreachable"},
    ]
    result = canary.summary(records)
    assert result["measured"] == 4
    assert result["unmeasured"] == 1
    assert result["tagged"] == 2
    assert result["garble_rate"] == 0.5
    assert result["tag_counts"] == {"empty_content": 1, "replacement_char": 2}


def test_the_golden_corpus_covers_the_pipeline_not_just_english():
    """A corpus of short ASCII prompts cannot reach the detokenizer or the
    chat template, which is where the reported failures actually live."""
    kinds = {name for name, _ in canary.GOLDEN_PROMPTS}
    for needed in ("cjk_emoji", "template_sensitive", "long_english", "long_system"):
        assert needed in kinds, missing_message(needed)


def missing_message(kind):
    return "the golden corpus has no %r class, so the canary cannot see a " \
           "fault that only that class exercises" % kind


def test_the_two_param_arms_are_actually_different():
    """Greedy and sampled must not collapse to the same request: the model's own
    generation_config.json overrides vLLM's defaults, so a request that omits
    temperature is sampled, not greedy."""
    assert canary.GREEDY["temperature"] == 0.0
    assert canary.SAMPLED["temperature"] != 0.0
    assert "top_k" in canary.SAMPLED and "top_k" not in canary.GREEDY
