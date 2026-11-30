"""A dtype verdict is a measurement, not a setting: the probe must earn its verdict.

THE DEFECT THIS GUARDS AGAINST
------------------------------
The lab already learned this the expensive way once: fp8 KV produced script-mixing
in 2 of 3 sampled replies on one stack and was clean on every probe on another.
A helper that reports a boolean "fp8 ok" would have said the same thing about
both, so this file tests the parts of `vllm_kv_probe.py` that decide:

  * script mixing is counted only for scripts an English answer should not carry
    (emoji and accented Latin are output, not evidence)
  * mean NLL skips the first token instead of scoring it as certainty
  * two runs are compared cell by cell, and an empty finding list means "nothing
    regressed on these axes", never "this configuration is good"
"""

import argparse
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import vllm_kv_probe as K  # noqa: E402


# ------------------------------------------------------------------ scoring

def test_foreign_script_counts_cyrillic_and_cjk():
    hits = K.foreign_script_hits("hello мир 世界")
    assert hits == {"м": 1, "и": 1, "р": 1, "世": 1, "界": 1}


def test_foreign_script_ignores_emoji_accents_and_dashes():
    # These are normal English output; flagging them would make every run "corrupt".
    assert K.foreign_script_hits("café — naïve 🙂 1,435 mm") == {}


def test_mean_nll_skips_the_unscored_first_token():
    # vLLM reports None for the first prompt token: nothing precedes it.
    assert K.mean_nll([None, -1.0, -2.0]) == pytest.approx(1.5)


def test_mean_nll_of_nothing_is_none_not_zero():
    # Zero would read as "perfectly predictable text" — the opposite of no data.
    assert K.mean_nll([]) is None
    assert K.mean_nll([None, None]) is None


# ------------------------------------------------------------- prompt builders

def test_codes_are_deterministic_so_two_runs_ask_the_same_question():
    assert K.make_codes(7) == K.make_codes(7)
    assert K.make_codes(7) != K.make_codes(8)
    assert len(set(K.make_codes(7))) == 5


def test_needle_text_plants_every_code_exactly_once():
    codes = ["AAAAAA", "BBBBBB", "CCCCCC", "DDDDDD", "EEEEEE"]
    text = K.needle_text(2000, codes)
    for code in codes:
        assert text.count(code) == 1
    # Order in the document must match the order asked for, or "ordered" is luck.
    positions = [text.index(c) for c in codes]
    assert positions == sorted(positions)


def test_filler_grows_with_the_token_estimate():
    assert len(K.filler_text(2000)) < len(K.filler_text(8000))


# ------------------------------------------------------------------ comparison

def _run(label, *, foreign=0, nll=0.22, found=5, tool=True, window=217088):
    return {
        "label": label,
        "window": {"max_model_len": window},
        "garble": {"samples": [{"foreign_chars": foreign}]},
        "nll": {"mean_nll": nll},
        "needle": {"found": found},
        "tool": {"ok": tool},
    }


def test_identical_arms_report_no_findings_and_say_what_that_means():
    result = K.compare_runs(_run("bf16"), _run("fp8"))
    assert result["findings"] == []
    assert result["verdict"] == "b is not worse on any measured axis"


def test_regressions_are_named_individually():
    result = K.compare_runs(_run("bf16"), _run("fp8", foreign=3, nll=0.30, found=2, tool=False))
    joined = " | ".join(result["findings"])
    assert "foreign-script" in joined
    assert "likelihood" in joined
    assert "fewer planted passcodes" in joined
    assert "tool-call" in joined


def test_a_small_nll_move_is_not_called_degradation():
    # Sampling noise lives well inside 5 milli-nats; only a real loss should flag.
    result = K.compare_runs(_run("bf16", nll=0.21982), _run("fp8", nll=0.22003))
    assert result["nll_delta"] == pytest.approx(0.00021, abs=1e-9)
    assert result["findings"] == []


def test_window_ratio_reports_the_win_the_dtype_bought():
    result = K.compare_runs(_run("bf16", window=114688), _run("fp8", window=217088))
    assert result["window_ratio"] == pytest.approx(1.893, abs=0.001)


def test_compare_survives_runs_that_skipped_steps():
    bare = {"label": "x", "window": {}, "stats": {}}
    result = K.compare_runs(bare, {"label": "y"})
    assert result["findings"] == []
    assert result["mean_nll"] == {"x": None, "y": None}


# ------------------------------------------------------------- key resolution

def test_key_resolution_order_file_before_env(tmp_path, monkeypatch):
    key_file = tmp_path / "key"
    key_file.write_text("# comment\nabc123\nsecond-line-ignored\n", encoding="utf-8")
    monkeypatch.setenv("PROBE_TEST_KEY", "from-env")
    ns = argparse.Namespace(api_key=None, api_key_file=str(key_file), api_key_env="PROBE_TEST_KEY")
    assert K._resolve_key(ns) == "abc123"


def test_explicit_key_beats_file(tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("file-key\n", encoding="utf-8")
    ns = argparse.Namespace(api_key="explicit", api_key_file=str(key_file), api_key_env=None)
    assert K._resolve_key(ns) == "explicit"


def test_no_key_anywhere_is_none_not_empty_string(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    ns = argparse.Namespace(api_key=None, api_key_file=None, api_key_env="MISSING_KEY")
    assert K._resolve_key(ns) is None


# --------------------------------------------------------------- result safety

def test_endpoint_is_redacted_by_default():
    """A committed result file must not publish a host address."""
    src = (ROOT / "comms-lane" / "vllm_kv_probe.py").read_text(encoding="utf-8")
    assert '"endpoint": ep.base_url if args.keep_endpoint else "redacted"' in src
    parser = K.build_parser()
    args = parser.parse_args(["run", "--base-url", "http://host:1/v1", "--label", "x"])
    assert args.keep_endpoint is False
