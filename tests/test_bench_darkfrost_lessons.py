"""Four ways the 2026-12-07 Dark-Frost evaluation was misreported, each pinned.

  1. Decode prompts at every depth began with the same filler, so the deeper TTFT
     call reused the shallower prompt's cached prefix: prefill 7,444-11,987 tok/s,
     about 3x what the card does cold.
  2. With no Rosetta validator loaded, every envelope "failed" and the run scored
     rosetta 0/3, repair 0/3 -- for well-formed replies nothing had judged.
  3. A HumanEval scorer that dropped the prompt lost the helpers some problems
     define there and under-counted the model by 7 problems (89.6% vs 93.9%).
  4. The model re-called a tool that had just answered "rate limited"; nothing in
     the suite measured it.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import humaneval_score as HE  # noqa: E402
import qwen4_bench_suite as B  # noqa: E402
import scorecard as S  # noqa: E402


# ------------------------------------------------- 1. cold prefill per request

def test_every_decode_prompt_starts_with_its_own_tag(monkeypatch):
    seen = []

    def fake_chat(url, model, messages, max_tokens=256, **kw):
        seen.append(messages[0]["content"])
        return {"text": "x", "content": "x", "reasoning": "", "tool_calls": [],
                "prompt_tokens": 100, "completion_tokens": max_tokens,
                "wall": 0.5 if max_tokens == 1 else 2.0, "tok_s": 1.0}

    monkeypatch.setattr(B, "chat", fake_chat)
    B.t_decode("u", "m", 2048)
    B.t_decode("u", "m", 32768)
    firsts = [p.splitlines()[0] for p in seen]
    assert all(f.startswith("[bench run ") for f in firsts)
    # The two calls of one depth share a tag (the second is meant to hit the cache);
    # different depths must not, or the deeper prefill is not cold.
    assert firsts[0] == firsts[1]
    assert firsts[0] != firsts[2]


# ------------------------------------------------- 2. no validator, no verdict

def test_rosetta_without_a_validator_is_skipped_not_zero():
    for fn in (B.t_rosetta, B.t_rosetta_repair):
        r = fn("u", "m", None)
        assert r["skipped"] and r["score"] is None and "cases" not in r


def test_the_validator_is_found_from_the_environment(tmp_path, monkeypatch):
    mod = tmp_path / "rosetta_envelope_v2.py"
    mod.write_text("def decode_event(raw): return {}\n")
    monkeypatch.setenv("ROSETTA_MODULE", str(mod))
    assert B.find_rosetta_module() == str(mod.resolve())


def _card(tmp_path, results):
    p = tmp_path / "run.json"
    p.write_text(json.dumps({"model": "m", "results": results}))
    return S.score(str(p))


def test_an_old_run_whose_rows_all_say_no_module_shows_no_score(tmp_path):
    rows = [{"kind": "claim", "valid": False, "error": "no module"}] * 3
    row = _card(tmp_path, [{"test": "rosetta", "cases": 3, "valid": 0, "rows": rows},
                           {"test": "rosetta_repair", "cases": 3, "repaired": 0,
                            "rows": [{"error": "no module"}] * 3}])
    assert row["rosetta"] is None and row["repair"] is None


def test_a_judged_rosetta_failure_still_counts(tmp_path):
    rows = [{"kind": "claim", "valid": False, "error": "artifact.sha256 must be hex"}]
    row = _card(tmp_path, [{"test": "rosetta", "cases": 1, "valid": 0, "rows": rows}])
    assert row["rosetta"] == "0/1"


# ------------------------------------------------- 3. HumanEval keeps the prompt

PROBLEM = {
    "task_id": "T/0",
    "prompt": "def helper(s):\n    return s[::-1]\n\n\ndef rev(s):\n    \"\"\"Reverse s.\"\"\"\n",
    "test": "def check(f):\n    assert f('ab') == 'ba'\n",
    "entry_point": "rev",
}


def test_a_completion_that_uses_a_prompt_helper_passes():
    answer = "Here you go:\n```python\ndef rev(s):\n    return helper(s)\n```\n"
    ok, err = HE.run_one(HE.program(PROBLEM, answer))
    assert ok, err


def test_a_wrong_completion_still_fails():
    answer = "```python\ndef rev(s):\n    return s\n```"
    ok, _ = HE.run_one(HE.program(PROBLEM, answer))
    assert not ok


def test_a_fence_cut_off_by_the_token_cap_is_still_read():
    assert "return helper(s)" in HE.extract("```python\ndef rev(s):\n    return helper(s)\n")


# ------------------------------------------------- 4. backoff after rate limit

def _backoff_with(monkeypatch, tool_calls):
    def fake_chat(url, model, messages, **kw):
        assert messages[-1]["role"] == "tool"
        return {"text": "wait", "content": "wait", "reasoning": "", "tool_calls": tool_calls,
                "prompt_tokens": 1, "completion_tokens": 1, "wall": 0.1, "tok_s": 1}
    monkeypatch.setattr(B, "chat", fake_chat)
    return B.t_backoff("u", "m")


def test_waiting_after_a_rate_limit_passes(monkeypatch):
    r = _backoff_with(monkeypatch, [])
    assert r["passed"] == r["cases"] == len(B.BACKOFF_CASES)


def test_recalling_the_limited_tool_fails(monkeypatch):
    again = [{"id": "x", "type": "function",
              "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]
    r = _backoff_with(monkeypatch, again)
    assert r["passed"] == 0
    assert r["rows"][0]["recalled"] == ["get_weather"]


def test_backoff_has_a_scorecard_column(tmp_path):
    row = _card(tmp_path, [{"test": "backoff", "cases": 3, "passed": 2}])
    assert row["backoff"] == "2/3"


# ------------------------------------------------- 5. correct behaviour is not a miss

def _case(prompt):
    return next(c for c in B.TOOL_CASES if c[0] == prompt)


def test_asking_for_a_missing_date_through_native_tools_is_acceptable():
    _, expect, args, alt = _case("Post 1,000 to 6100.")
    strict, ok = B._score_case(expect, args, alt, [], "what date?", native=True)
    assert ok and not strict


def test_both_sides_of_a_transfer_is_acceptable_but_not_strict():
    _, expect, args, alt = _case("Move 500 from 6100 to 6200 on 2026-12-06.")
    calls = [{"name": "post_journal", "arguments": {}}] * 2
    strict, ok = B._score_case(expect, args, alt, calls, "")
    assert ok and not strict


def test_fetching_the_invoice_before_searching_its_vendor_is_acceptable():
    _, expect, args, alt = _case("Find invoice INV-2 and search the docs for its vendor.")
    calls = [{"name": "find_invoice", "arguments": {"invoice_id": "INV-2"}}]
    strict, ok = B._score_case(expect, args, alt, calls, "")
    assert ok and not strict


def test_doc_tokens_hits_target():
    # 1471 blocks measured 42,692 prompt tokens; targets must now land within 2%.
    for target in (2048, 131072, 900000):
        est = len(B.doc_tokens(target)) * B.FILLER_TOKENS
        assert abs(est - target) / target < 0.02
