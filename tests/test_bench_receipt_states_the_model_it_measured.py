"""A bench receipt must name the model the endpoint actually served.

WHY THIS EXISTS
---------------
MEASURED 2026-12-10 against the live 3090 lane at ``http://127.0.0.1:18451/v1``
(roads that answer today: ``:8090`` defiant-vision, ``:8099`` nous proxy,
``:18451`` qwen4-35b-a3b-darkfrost-3090; ``:8081``, ``:8080``, ``:18453`` do not
dial from Windows).  Four requests, one variable, the requested model id::

    qwen4-35b-a3b-darkfrost-3090 -> 200, served "qwen4-35b-a3b-darkfrost-3090"
    qwen4-35b-a3b-darkfrost-1m   -> 200, served "qwen4-35b-a3b-darkfrost-3090"
    qwen4-35b-a3b-1m-q4kxl       -> 200, served "qwen4-35b-a3b-darkfrost-3090"
    totally-made-up-model-xyz    -> 200, served "qwen4-35b-a3b-darkfrost-3090"

The endpoint substitutes what it has loaded and answers 200 either way. It does
not refuse, and it does not echo the request back.

``bench/qwen4_bench_suite.py`` hardcodes three different model ids in tracked
code (``qwen4-35b-a3b-darkfrost-1m`` in ``bench/hard/*`` and
``bench/tuning/ctx_decode.py``, ``qwen4-35b-a3b-1m-q4kxl`` in
``bench/qwen4_bench_suite.py``'s own usage line, plus the 3090 id in
``bench/tuning/contend_probe.py``) while exactly ONE of them is what the live
lane serves.  Before this change ``chat()`` read ``usage`` and
``choices[0].message`` and dropped ``d["model"]`` entirely, and the receipt wrote
``"model": a.model`` -- the id that was ASKED FOR.  So a run against a
substituting endpoint produced a receipt naming a model it never measured, and
nothing in the file said so.  That is the same shape as a rate of 0: a number
that cannot distinguish "measured and equal" from "never established".

WHAT IS PINNED
--------------
``attribution_of()`` returns one of three verdicts and never collapses them:

    reported_match  every response named the requested model
    substituted     the endpoint named a different model -- the receipt's
                    ``model`` line and the run do not describe the same thing
    not_reported    no response carried a ``model`` field; unknown, NOT a pass

and ``chat()`` records ``d["model"]`` into ``SERVED_MODELS`` so ``main()`` can
state it in the receipt beside the requested id.  ``model`` stays the requested
id on purpose: ``bench/scorecard.py`` and every receipt already on disk read it
that way, and rewriting what an old receipt says is not a fix.
"""
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "bench" / "qwen4_bench_suite.py"

# bench/qwen4_bench_suite.py before the served-model change, committed parent.
PRE_FIX_BLOB = "7bd8db4941944a7f7faefcc67eeba58f83c2117d"


def _load():
    spec = importlib.util.spec_from_file_location("qwen4_bench_suite_pinned", SUITE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def suite():
    mod = _load()
    mod.SERVED_MODELS.clear()
    return mod


@pytest.fixture
def clean_served(suite):
    suite.SERVED_MODELS.clear()
    yield suite.SERVED_MODELS
    suite.SERVED_MODELS.clear()


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(payload):
    def _open(req, timeout=None):
        return _FakeResp(json.dumps(payload).encode())
    return _open


def _payload(model_field=True, served="qwen4-35b-a3b-darkfrost-3090"):
    body = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 23, "completion_tokens": 1},
    }
    if model_field:
        body["model"] = served
    return body


def _chat(suite, monkeypatch, payload, model="qwen4-35b-a3b-darkfrost-1m"):
    monkeypatch.setattr(suite.urllib.request, "urlopen", _fake_urlopen(payload))
    return suite.chat("http://127.0.0.1:18451/v1", model,
                      [{"role": "user", "content": "ok"}], max_tokens=1)


# ------------------------------------------------------------- the defect


def test_the_pre_fix_suite_dropped_the_served_model():
    """By value on the pre-fix blob: the field was read by nothing."""
    got = subprocess.run(["git", "cat-file", "-p", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    src = got.stdout
    assert 'd.get("model")' not in src
    assert "served_model" not in src
    assert "SERVED_MODELS" not in src
    # The other half: the receipt named the REQUESTED id, which is the id a
    # substituting endpoint silently ignores.
    assert '"model": a.model' in src


# ------------------------------------------------------- the three verdicts


def test_a_matching_model_is_reported_match(suite):
    got = suite.attribution_of("m", {"m"})
    assert got["verdict"] == "reported_match"
    assert got["served_models"] == ["m"]


def test_a_substituted_model_is_named_not_hidden(suite):
    got = suite.attribution_of("asked-for", {"actually-served"})
    assert got["verdict"] == "substituted"
    assert got["served_models"] == ["actually-served"]
    assert "actually-served" in got["note"], (
        "the note must name what WAS served, or the receipt still hides it")


def test_no_reported_model_is_not_a_pass(suite):
    """The whole point: an unreported model is UNKNOWN, never matching."""
    got = suite.attribution_of("m", set())
    assert got["verdict"] == "not_reported"
    assert got["verdict"] != "reported_match"
    assert got["served_models"] == []
    assert "unknown" in got["note"]


def test_none_and_empty_served_are_the_same_unknown(suite):
    """A None argument must not raise; it is the same absence."""
    assert suite.attribution_of("m", None)["verdict"] == "not_reported"


def test_the_three_verdicts_are_distinct_strings(suite):
    """Control for the states above: collapsing two into one reddens here."""
    verdicts = {
        suite.attribution_of("m", {"m"})["verdict"],
        suite.attribution_of("m", {"other"})["verdict"],
        suite.attribution_of("m", set())["verdict"],
    }
    assert len(verdicts) == 3, verdicts


def test_two_served_models_is_substituted_not_a_match(suite):
    """A match means EVERY response named the requested model."""
    got = suite.attribution_of("m", {"m", "other"})
    assert got["verdict"] == "substituted"


# ------------------------------------------------- the live substitution shape


def test_chat_records_the_model_the_endpoint_says_it_served(suite, monkeypatch,
                                                            clean_served):
    """The exact measured case: asked for 1m, served the 3090 build."""
    r = _chat(suite, monkeypatch, _payload(served="qwen4-35b-a3b-darkfrost-3090"))
    assert "error" not in r, r.get("error")
    assert r["served_model"] == "qwen4-35b-a3b-darkfrost-3090"
    assert clean_served == {"qwen4-35b-a3b-darkfrost-3090"}
    assert suite.attribution_of("qwen4-35b-a3b-darkfrost-1m",
                                clean_served)["verdict"] == "substituted"


def test_chat_records_nothing_when_the_response_states_no_model(suite,
                                                               monkeypatch,
                                                               clean_served):
    """Absent != empty: no field means unknown, and the set stays empty."""
    r = _chat(suite, monkeypatch, _payload(model_field=False))
    assert "error" not in r, r.get("error")
    assert r["served_model"] is None
    assert clean_served == set()
    assert suite.attribution_of("m", clean_served)["verdict"] == "not_reported"


def test_the_error_path_records_no_model(suite, monkeypatch, clean_served):
    """A failed request establishes nothing and must not claim a model."""
    def boom(req, timeout=None):
        raise OSError("refused")
    monkeypatch.setattr(suite.urllib.request, "urlopen", boom)
    r = suite.chat("http://127.0.0.1:1/v1", "m", [{"role": "user", "content": "x"}])
    assert "error" in r
    assert clean_served == set()


# ------------------------------------------------------------- the receipt


def test_the_receipt_writer_states_the_attribution():
    """The verdict reaches the file, not just the function's return value."""
    src = SUITE.read_text(encoding="utf-8")
    assert 'out["served_models"]' in src
    assert 'out["attribution"] = attribution_of(a.model, SERVED_MODELS)' in src
    # The requested id must survive as `model`: scorecard.py reads it.
    assert '"model": a.model' in src
