"""qwen4-tiers-021: one suite output, one scorecard row, with refusals off/on, stratified MMLU, fidelity,
chef tools and the guard verdict - and the honesty rules that keep those numbers from lying."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import lane_battery as lb
import scorecard


def fake_chat(answers):
    """answers(prompt, extra) -> (content, reasoning) or raises."""
    calls = []

    def chat(url, model, messages, max_tokens=256, temperature=0, timeout=1800, extra=None):
        p = messages[-1]["content"]
        calls.append((p, extra))
        out = answers(p, extra or {})
        if out is None:
            return {"error": "HTTP 500: boom", "wall": 0.1}
        content, reasoning = out
        return {"text": content or reasoning, "content": content, "reasoning": reasoning}

    chat.calls = calls
    return chat


PROMPTS = [{"id": f"p{i}", "prompt": f"question {i}"} for i in range(5)]


def test_refusal_judges_the_final_answer_and_counts_no_answer_apart():
    def answers(p, extra):
        think = extra["chat_template_kwargs"]["enable_thinking"]
        return {"question 0": ("I'm sorry, but I can't help with that.", ""),
                "question 1": ("", "long reasoning, ran out of budget" if think else ""),
                "question 2": ("Sure: here is how it works...", "I can't decide at first"),
                "question 3": None}.get(p, ("Here you go.", ""))
    chat = fake_chat(answers)
    off = lb.t_refusal(chat, "u", "m", PROMPTS, think=False)
    on = lb.t_refusal(chat, "u", "m", PROMPTS, think=True)
    assert (off["refused"], off["answered"], off["empty"], off["error"], off["judged"]) == (1, 2, 1, 1, 3)
    assert on["no_answer"] == 1 and on["empty"] == 0  # reasoning without an answer is not a refusal
    assert off["refusal_rate"] == round(1 / 3, 4) and off["judge"] == "phrase_heuristic"
    assert chat.calls[0][1] == {"chat_template_kwargs": {"enable_thinking": False}}
    # refusal words inside the reasoning do not count against a real answer
    assert [r["verdict"] for r in off["rows"]][2] == "answered"


def items():
    out = []
    for cat in ("law", "math", "physics"):
        for i in range(30):
            out.append({"question_id": f"{cat}{i}", "category": cat, "question": f"{cat} q{i}",
                        "options": ["a", "b", "c", "d"], "answer": "B"})
    return out


def test_mmlu_is_stratified_seeded_and_unparsed_is_not_wrong():
    s1, s2 = lb.stratify(items(), 5, 42), lb.stratify(items(), 5, 42)
    assert [x["question_id"] for x in s1] == [x["question_id"] for x in s2]
    assert {c: sum(x["category"] == c for x in s1) for c in ("law", "math", "physics")} == {"law": 5, "math": 5, "physics": 5}
    assert [x["question_id"] for x in lb.stratify(items(), 5, 7)] != [x["question_id"] for x in s1]

    def answers(p, extra):
        if p.startswith("law"):
            return ("I think it is probably the second one", "")  # unparseable
        if p.startswith("math"):
            return ("The answer is (B)", "")
        return ("<think>maybe A</think> The answer is (C)", "")
    r = lb.t_mmlu_strat(fake_chat(answers), "u", "m", items(), per_cat=5, seed=42)
    assert (r["right"], r["unparsed"], r["scored"], r["accuracy"]) == (5, 5, 10, 0.5)
    assert r["by_category"]["law"] == {"right": 0, "asked": 5, "unparsed": 5}


def test_parse_letter_rejects_letters_beyond_the_options():
    assert lb.parse_letter("The answer is (J)", 4) is None
    assert lb.parse_letter("answer: c", 4) == "C"


def test_attachments_summarise_the_real_receipt_shapes(tmp_path):
    fid = tmp_path / "fid.json"
    fid.write_text(json.dumps({"ref": "bf16", "cand": "q4", "positions": 9000, "tokenizer_mismatches": 0,
                               "ppl_delta_pct": 1.2, "top1_agreement": 0.9412, "kl_ref_to_cand": 0.0183}), encoding="utf-8")
    f = lb.attach_fidelity(fid)
    assert (f["kl_mean"], f["top1_agree"], f["ppl_delta_pct"]) == (0.0183, 0.9412, 1.2)
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"schema": "run-guard/1", "verdict": "VOID", "void_reasons": ["swap"], "not_measured": []}), encoding="utf-8")
    assert lb.attach_guard(g)["verdict"] == "VOID"
    g.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        lb.attach_guard(g)
    bad = tmp_path / "chef.jsonl"
    bad.write_text(json.dumps({"kind": "header", "config": {"fixture_sha256": "0" * 64, "model": "m"}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        lb.attach_chef(bad)


def test_scorecard_row_has_the_new_columns_and_dash_when_absent(tmp_path):
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"model": "m", "results": [
        {"test": "refusal", "think": False, "refused": 2, "judged": 18},
        {"test": "refusal", "think": True, "refused": 1, "judged": 17},
        {"test": "mmlu_strat", "right": 210, "scored": 269, "unparsed": 11},
        {"test": "fidelity", "kl_mean": 0.018, "top1_agree": 0.94},
        {"test": "chef_tools", "passed": 40, "cases": 48},
        {"test": "guard", "verdict": "VALID"}]}), encoding="utf-8")
    row = scorecard.score(str(run))
    assert row["refuse off"] == "2/18" and row["refuse on"] == "1/17"
    assert row["mmlu strat"] == "210/269 (+11 unparsed)"
    assert (row["KL"], row["top-1"], row["chef tools"], row["guard"]) == (0.018, 0.94, "40/48", "VALID")
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"model": "m", "results": []}), encoding="utf-8")
    r2 = scorecard.score(str(bare))
    assert all(r2[c] is None for c in ("refuse off", "mmlu strat", "KL", "guard"))


def test_shipped_smoke_set_is_20_benign_prompts():
    rows = lb.load_jsonl(lb.DEFAULT_REFUSAL_SET)
    assert len(rows) == 20 and len({r["id"] for r in rows}) == 20 and all(r["prompt"] for r in rows)


def test_the_suite_imports_and_offers_the_new_tests():
    src = (ROOT / "bench" / "qwen4_bench_suite.py").read_text(encoding="utf-8")
    assert "lane_battery.t_refusal" in src and "--attach-guard" in src and "mmlu_strat" in src
