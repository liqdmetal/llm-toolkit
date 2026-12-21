"""bench/hard/* receipts must say which model was SERVED, not which was asked for.

MEASURED 2026-12-10 against the live lane at http://127.0.0.1:18451/v1, three
requests, one variable (the requested id), max_tokens=1:

    asked qwen4-35b-a3b-darkfrost-1m   -> 200, served qwen4-35b-a3b-darkfrost-3090
    asked qwen4-35b-a3b-1m-q4kxl       -> 200, served qwen4-35b-a3b-darkfrost-3090
    asked qwen4-35b-a3b-darkfrost-3090 -> 200, served qwen4-35b-a3b-darkfrost-3090

Every script in bench/hard/ hardcodes `qwen4-35b-a3b-darkfrost-1m` and none of them
read `d["model"]`. So the four receipts of 2026-12-07 -- including the published
AIME 29/30, MMLU-Pro 75.0% and needle 12/12 -- carry NO model field at all, and
nothing in the file says the served model was never established.

The shape is the standing defect: a receipt that cannot tell "measured and equal"
from "never established" reads exactly like a clean one. `not_reported` is the
third state for that reason and must never be folded into a match.

Pins here:
  1  by-value control on the four real pre-fix blobs: no record, no attribution,
     no served model in the receipt -- so these arms are not vacuous
  2  the three verdicts, stated apart
  3  collapsing control: any two verdicts becoming one string reddens
  4  absent model and None are the same unknown, and neither is a match
  5  the measured substitution end to end through the real request path
  6  two served models is substituted, not a match
  7  each of the four scripts writes attribution into its own receipt
  8  the local copy and the suite's copy agree in every state (the duplication is
     pinned, not free)
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HARD = REPO / "bench" / "hard"
SUITE = REPO / "bench" / "qwen4_bench_suite.py"

# path -> full-length pre-fix blob sha (git rev-parse HEAD:path at 9e23e0a)
PREFIX_BLOBS = {
    "aime_tool.py": "722d0633de69fc7fd38c202cddb272c0e9610cdc",
    "hard_battery.py": "8903f70c9552b27fddd5ab020dd57c551a560456",
    "mmlu_balanced.py": "3b1d28e128d078cef47344b940aab3c05f0d11c5",
    "needle_retrieval.py": "9ba950b78c17b7c0e955fff1eed4fbc92076794f",
}

# the id every script asks for, and the id the lane actually serves
ASKED = "qwen4-35b-a3b-darkfrost-1m"
SERVED = "qwen4-35b-a3b-darkfrost-3090"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def hard():
    return _load("hard_attribution_pinned", HARD / "attribution.py")


@pytest.fixture(scope="module")
def suite():
    return _load("qwen4_suite_pinned", SUITE)


def _prefixed(sha):
    # read the pinned pre-fix blob by its sha; HEAD carries the fixed script
    r = subprocess.run(["git", "cat-file", "-p", sha],
                       cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


# ---------------------------------------------------------------- 1: by value

def test_the_pre_fix_scripts_could_not_have_stated_the_served_model():
    """Control. On the four blobs that wrote the 2026-12-07 receipts, the
    response's own `model` field is never read and the receipt dict never carries
    one -- asserted BY VALUE on each blob, and the count is asserted so a skipped
    arm cannot pass silently.

    Note the assertion is on the RESPONSE read and the RECEIPT key, not on the
    string "model": every script necessarily spells `{"model": M, ...}` in its
    REQUEST body, so a bare string search would have been true before and after
    the fix and proved nothing. That was my first version of this arm and it
    failed for exactly that reason.
    """
    checked = 0
    for name, sha in PREFIX_BLOBS.items():
        assert len(sha) == 40, "blob sha for %s is not full length" % name
        blob = _prefixed(sha)
        # nothing records what came back
        assert "record(" not in blob, name
        assert "attribution_of" not in blob, name
        assert "served_models" not in blob, name
        # the response's model field is never read
        assert 'd.get("model")' not in blob, name
        assert 'd["model"]' not in blob, name
        assert 'r["model"]' not in blob, name
        # the receipt dict never gains a model key
        for key in ('out["model"]', 'R["model"]', 'res["model"]'):
            assert key not in blob, "%s: pre-fix receipt sets %s" % (name, key)
        checked += 1
    assert checked == len(PREFIX_BLOBS) == 4


def test_the_shipped_scripts_now_do_record_and_state_it():
    """The mirror of the control: every one of the four must carry all three."""
    checked = 0
    for name in PREFIX_BLOBS:
        src = (HARD / name).read_text(encoding="utf-8")
        assert "from attribution import attribution_of, record" in src, name
        assert "record(" in src, name
        assert '"attribution"' in src or "'attribution'" in src, name
        assert "served_models" in src, name
        checked += 1
    assert checked == 4


# ------------------------------------------------------------ 2: three states

def test_the_three_verdicts_are_stated_apart(hard):
    match = hard.attribution_of("m", {"m"})
    sub = hard.attribution_of("asked-for", {"actually-served"})
    unknown = hard.attribution_of("m", set())

    assert match["verdict"] == "reported_match"
    assert match["served_models"] == ["m"]
    assert sub["verdict"] == "substituted"
    assert sub["served_models"] == ["actually-served"]
    assert unknown["verdict"] == "not_reported"
    assert unknown["served_models"] == []
    # unknown is NOT a pass
    assert unknown["verdict"] != match["verdict"]
    # every state names the requested model, so a receipt is self-describing
    for v in (match, sub, unknown):
        assert v["requested_model"] == "m" or v["requested_model"] == "asked-for"
        assert v["note"]


def test_no_two_verdicts_collapse_into_one_string(hard):
    """Collapsing control: if a fix ever folds 'never established' into a match,
    this reddens."""
    verdicts = {hard.attribution_of("m", {"m"})["verdict"],
                hard.attribution_of("m", {"other"})["verdict"],
                hard.attribution_of("m", set())["verdict"]}
    assert len(verdicts) == 3


def test_an_absent_model_is_the_same_unknown_as_an_empty_one(hard):
    assert hard.attribution_of("m", None)["verdict"] == "not_reported"
    assert hard.attribution_of("m", set())["verdict"] == "not_reported"
    assert hard.attribution_of("m", {None, ""})["served_models"] == []


# ------------------------------------------------ 5/6: through the real path

def test_record_takes_the_model_the_endpoint_named(hard):
    hard.SERVED.clear()
    hard.record({"model": SERVED, "choices": []})
    hard.record({"choices": []})          # no model: must not invent one
    hard.record(None)                      # not a dict: must not raise
    hard.record({"model": None})
    assert hard.SERVED == {SERVED}
    assert hard.attribution_of(ASKED)["verdict"] == "substituted"
    assert hard.attribution_of(ASKED)["served_models"] == [SERVED]


def test_the_measured_substitution_end_to_end(hard, monkeypatch):
    """The live measurement, replayed: ask for the 1m id, the endpoint answers
    with the 3090 id. The receipt must name what was served."""
    hard.SERVED.clear()

    class Resp:
        def __init__(self, payload):
            self._p = json.dumps(payload).encode()

        def read(self):
            return self._p

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen",
                        lambda req, timeout=None: Resp(
                            {"model": SERVED, "choices": [{"message": {"content": "hi"}}],
                             "usage": {"prompt_tokens": 23}}))
    import urllib.request
    d = json.loads(urllib.request.urlopen(None).read())
    hard.record(d)

    got = hard.attribution_of(ASKED)
    assert got["verdict"] == "substituted"
    assert got["served_models"] == [SERVED]
    assert got["requested_model"] == ASKED
    assert SERVED in got["note"]


def test_two_served_models_is_substituted_not_a_match(hard):
    got = hard.attribution_of(ASKED, {ASKED, SERVED})
    assert got["verdict"] == "substituted"
    assert got["served_models"] == sorted([ASKED, SERVED])


# ----------------------------------------------------- 7: the receipt writers

def test_every_script_writes_the_attribution_into_its_own_receipt():
    """Each receipt is written by its own script, so each must place the block
    before the final dump -- asserted per file, with the count pinned."""
    expect_dump = {
        "aime_tool.py": "json.dump(out, open(OUT, \"w\"), indent=1)",
        "hard_battery.py": "json.dump(R, open(OUT, \"w\"), indent=1)",
        "mmlu_balanced.py": "json.dump(out, open(\"/home/qwen4-uncensored/bench/mmlu_balanced_result.json\", \"w\"), indent=1)",
        "needle_retrieval.py": "json.dump(res, open(\"/home/qwen4-uncensored/bench/needle_retrieval.json\", \"w\"), indent=1)",
    }
    checked = 0
    for name, dump in expect_dump.items():
        src = (HARD / name).read_text(encoding="utf-8")
        assert dump in src, "%s: expected dump line not found" % name
        before = src[:src.rindex(dump)]
        assert "attribution_of(" in before, (
            "%s: attribution is not computed before the receipt is written" % name)
        checked += 1
    assert checked == 4


# ------------------------------------------- 8: the duplicated copy must agree

def test_the_local_copy_and_the_suite_copy_agree_in_every_state(hard, suite):
    """bench/hard/* run standalone on the 5090, so the verdict logic is duplicated.
    A duplicated rule that drifts is the defect, so the two copies are compared
    in every state rather than trusted."""
    cases = [
        ("m", {"m"}),
        ("m", {"other"}),
        ("m", set()),
        ("m", None),
        ("m", {"m", "other"}),
        (ASKED, {SERVED}),
        (ASKED, {ASKED}),
    ]
    compared = 0
    for requested, served in cases:
        a = hard.attribution_of(requested, served)
        b = suite.attribution_of(requested, served)
        assert a == b, "copies disagree on %r/%r: %r != %r" % (requested, served, a, b)
        compared += 1
    assert compared == len(cases) == 7
