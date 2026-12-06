"""The screen must refuse to compare incomparable things, and say so.

THE DEFECT THIS GUARDS AGAINST
------------------------------
Perplexity, top-1 agreement and KL are only meaningful across two arms that
tokenize the same text into the same tokens. Two different tokenizers turn one
word into one token on one side and three on the other, and every aggregate
afterwards is arithmetic on misaligned positions: the numbers look plausible and
mean nothing. So the comparison hard-refuses past a 1% mismatch, and the tests
below hold that line.

They also hold the two quieter invariants: KL of a distribution with itself is
zero, and reported KL is a lower bound whenever the top-k leaves probability mass
unobserved — the number ships with the mass it covered, never alone.
"""

import gzip
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import ppl_kl as B  # noqa: E402


# ------------------------------------------------------------- distributions

def test_kld_of_identical_distributions_is_zero():
    d = {"a": 0.5, "b": 0.3, "c": 0.2}
    kl, mass_p, mass_q = B.kl_divergence(d, d)
    assert kl == pytest.approx(0.0, abs=1e-12)
    assert mass_p == pytest.approx(1.0)
    assert mass_q == pytest.approx(1.0)


def test_kld_is_directional_and_positive():
    p = {"a": 0.9, "b": 0.1}
    q = {"a": 0.5, "b": 0.5}
    forward, _, _ = B.kl_divergence(p, q)
    backward, _, _ = B.kl_divergence(q, p)
    assert forward > 0 and backward > 0
    assert forward != pytest.approx(backward)


def test_kld_reports_uncovered_mass_instead_of_hiding_it():
    # A top-2 that holds 0.6 of the mass is a floor, and the caller must see that.
    p = {"a": 0.4, "b": 0.2}
    q = {"a": 0.3, "b": 0.3}
    _, mass_p, mass_q = B.kl_divergence(p, q)
    assert mass_p == pytest.approx(0.6)
    assert mass_q == pytest.approx(0.6)


def test_jsd_is_symmetric_and_bounded_by_ln2():
    p = {"a": 0.9, "b": 0.1}
    q = {"a": 0.1, "b": 0.9}
    assert B.jsd(p, q) == pytest.approx(B.jsd(q, p))
    assert 0 < B.jsd(p, q) < math.log(2)


def test_top1_reads_the_argmax_not_the_first_entry():
    assert B.top1_of({"a": 0.2, "b": 0.7, "c": 0.1}) == "b"


def test_d_from_top_handles_both_wire_shapes():
    # vLLM returns objects for generated tokens, pairs for some servers, and a
    # DICT of {token: logprob} for prompt tokens under echo — all three occur.
    objects = {"top_logprobs": [{"token": "a", "logprob": math.log(0.6)},
                                {"token": "b", "logprob": math.log(0.4)}]}
    pairs = {"top_logprobs": [["a", math.log(0.6)], ["b", math.log(0.4)]]}
    prompt_dict = {"tok": "a", "lp": math.log(0.6),
                   "top": {"a": math.log(0.6), "b": math.log(0.4)}}
    for shape in (objects, pairs, prompt_dict):
        dist = B.d_from_top(shape)
        assert dist["a"] == pytest.approx(0.6, rel=1e-6)
        assert B.top1_of(dist) == "a"


def test_d_from_top_falls_back_to_the_sampled_token_when_no_topk_is_returned():
    # Servers that omit top_logprobs must still yield a usable (if degenerate) dist.
    dist = B.d_from_top({"tok": "x", "lp": math.log(0.25), "top": None})
    assert dist == {"x": pytest.approx(0.25)}


# ------------------------------------------------------------------ alignment

def _write_probe(path, label, toks, lps=None, weights=None):
    lps = lps or [-0.5] * len(toks)
    rows = [{"kind": "header", "label": label, "model": "m", "k": 2}]
    if weights is not None:
        rows[0]["weights"] = weights
    rows.append({"kind": "chunk", "seg": "s1", "seg_kind": "prose", "chunk": 0,
                 "prompt_tokens": len(toks),
                 "positions": [{"tok": t, "lp": lp, "top": [{"token": t, "logprob": lp}]}
                               for t, lp in zip(toks, lps)]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_compare_refuses_arms_that_tokenize_differently(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    _write_probe(a, "a", ["the", " cat", " sat", " down"])
    _write_probe(b, "b", ["the", " cat", "s", "at", " down"])
    rc = B.main(["compare", "--ref", str(a), "--cand", str(b)])
    assert rc == 3
    assert "tokenize differently" in capsys.readouterr().err


def test_compare_accepts_identical_tokenization_and_reports_ppl(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    _write_probe(a, "bf16", ["x", "y"], [-0.1, -0.2])
    _write_probe(b, "q3k", ["x", "y"], [-0.2, -0.3])
    rc = B.main(["compare", "--ref", str(a), "--cand", str(b)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["positions"] == 2
    assert out["mean_nll"]["bf16"] == pytest.approx(0.15)
    assert out["mean_nll"]["q3k"] == pytest.approx(0.25)
    assert out["ppl_delta_pct"] > 0


# ------------------------------------------------------------------- weights

def test_compare_reports_ppl_cost_per_bit_saved(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    _write_probe(a, "q4", ["x", "y"], [-0.1, -0.2],
                 weights={"quant_type": "Q4_K", "bits_per_weight": 4.5})
    _write_probe(b, "q1", ["x", "y"], [-0.2, -0.3],
                 weights={"quant_type": "Q1_0_G128", "bits_per_weight": 1.125})
    assert B.main(["compare", "--ref", str(a), "--cand", str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["quant"] == {"q4": "Q4_K", "q1": "Q1_0_G128"}
    assert out["bpw_saved"] == pytest.approx(3.375)
    assert out["ppl_pct_per_bit_saved"] == pytest.approx(out["ppl_delta_pct"] / 3.375, abs=1e-3)


def test_compare_leaves_weights_none_for_probes_without_them(tmp_path, capsys):
    # Probes written before the header carried `weights` must still compare.
    a, b = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    _write_probe(a, "old", ["x", "y"])
    _write_probe(b, "new", ["x", "y"], weights={"quant_type": "Q4_K", "bits_per_weight": 4.5})
    assert B.main(["compare", "--ref", str(a), "--cand", str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["bpw_saved"] is None and out["ppl_pct_per_bit_saved"] is None
    assert out["quant"]["old"] is None


def test_probe_header_records_the_weight_labels(tmp_path, monkeypatch):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(json.dumps({"id": "s", "kind": "prose", "text": "hi"}) + "\n")
    monkeypatch.setattr(B, "score_chunk", lambda ep, text, k: {
        "prompt_tokens": 1, "secs": 0.0, "positions": [{"tok": "hi", "lp": -0.1, "top": None}]})
    out = tmp_path / "p.jsonl.gz"
    assert B.main(["probe", "--base-url", "http://unused", "--model", "m", "--label", "w4",
                   "--corpus", str(corpus), "--out", str(out), "--api-key-env", "UNSET_ENV_X",
                   "--quant", "W4A16", "--bpw", "4.0"]) == 0
    header, _ = B.load_probe(str(out))
    assert header["weights"] == {"quant_type": "W4A16", "bits_per_weight": 4.0}


# -------------------------------------------------------------------- corpus

def test_chunks_stay_within_budget_and_lose_nothing():
    text = ("paragraph one\n" * 500)
    chunks = B.chunk_text(text, 256)
    assert "".join(chunks) == text
    budget = int(256 * B.CHARS_PER_TOKEN)
    assert all(len(c) <= budget for c in chunks)


def test_corpus_mixes_kinds_so_degradation_cannot_average_away():
    kinds = {s["kind"] for s in B.build_corpus()}
    assert {"prose", "code", "json", "table", "dialogue"} <= kinds


def test_wilson_interval_widens_as_n_shrinks():
    lo10, hi10 = B.wilson_ci(8, 10)
    lo100, hi100 = B.wilson_ci(80, 100)
    assert (hi100 - lo100) < (hi10 - lo10)
    assert lo10 < 0.8 < hi10
