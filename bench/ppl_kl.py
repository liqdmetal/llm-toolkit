"""Perplexity, top-1 agreement and KL divergence between two arms of the same model.

WHAT THIS MEASURES, AND WHAT IT DOES NOT
-----------------------------------------
Three cheap numbers that decide whether a quantization is worth its memory:

  PPL    exp(mean negative log-likelihood) of the model on fixed text. Absolute,
         so it stands on its own, but only comparable across arms that share a
         tokenizer. The report refuses to compare arms whose tokenization differs
         rather than quietly reporting a meaningless delta.

  top-1  the share of positions where both arms put the same token first. A blunt
         instrument: it misses a distribution that is confidently wrong in the
         same direction, and it saturates near 1.0 between neighbouring quants.

  KL     how much probability mass the candidate moves, over the union of both
         arms' top-k. Truncation is the honest weakness: mass outside the top-k
         is invisible, so every KL line carries the mass actually covered, and a
         comparison whose coverage is much below 1.0 is reported as a floor, not
         a value.

The design choice that makes this cheap: an arm is probed ONCE and its per-position
top-k distributions are written to disk. Every pairwise comparison afterwards is
arithmetic over those files, so three arms cost three passes, not nine.

WHAT IT CANNOT TELL YOU
-----------------------
Whether the model is *good*. A quantization that damages reasoning on code and a
quantization that does not can both sit at PPL 4.1 and top-1 0.98. That is what
the agentic suites are for; this file is the screen that decides which arms are
worth spending GPU-days on.

USAGE
-----
    python3 bench/ppl_kl.py build-corpus --out bench/corpus/corpus-v1.jsonl
    python3 bench/ppl_kl.py probe --base-url URL --model NAME --label q3k \
        --api-key-file PATH --corpus bench/corpus/corpus-v1.jsonl \
        --out bench/results/q3k.jsonl.gz [--gguf model.gguf | --quant W4A16 --bpw 4.0]
    python3 bench/ppl_kl.py compare --ref bench/results/iq4xs.jsonl.gz \
        --cand bench/results/q3k.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

K_DEFAULT = 20
CHARS_PER_TOKEN = 4.1  # measured on this family; chunking is in characters, see below


# --------------------------------------------------------------------- corpus

PROSE = [
    "A settlement rail is a promise about ordering. Two parties agree on a transfer, "
    "the rail fixes the order in which it becomes final, and every later reader of "
    "the ledger sees the same history. Everything else, the fee, the confirmation "
    "depth, the wallet software, is an implementation detail on top of that promise.",

    "The distinction between finality and confirmation is where most operational "
    "trouble hides. A transaction that has been confirmed six times is not more "
    "final than one confirmed twelve times if the rail defines finality at inclusion; "
    "what changes is the cost of rewriting the history, not the meaning of the word.",

    "Reconciliation is the discipline of proving that two independent records of the "
    "same events agree. It is not a report, and it is not a control. It is an "
    "assertion, made at a point in time, that every entry on one side has exactly one "
    "counterpart on the other, with a stated tolerance for timing differences.",

    "An operator who cannot state the tolerance has not specified the reconciliation. "
    "A one-day timing window turns a hundred apparent exceptions into three real ones, "
    "and a zero-day window turns the same three into a hundred, most of them noise, "
    "which is why the specification comes before the tooling and not after it.",
]

CODE = [
    "def reconcile(left, right, tolerance_days=1):\n"
    "    matched, exceptions = [], []\n"
    "    pending = {}\n"
    "    for entry in right:\n"
    "        key = (entry.account, entry.amount)\n"
    "        pending.setdefault(key, []).append(entry)\n"
    "    for entry in left:\n"
    "        key = (entry.account, entry.amount)\n"
    "        candidates = pending.get(key) or []\n"
    "        hit = next((c for c in candidates if abs((c.date - entry.date).days) <= tolerance_days), None)\n"
    "        if hit is None:\n"
    "            exceptions.append(('missing_counterpart', entry))\n"
    "        else:\n"
    "            candidates.remove(hit)\n"
    "            matched.append((entry, hit))\n"
    "    for leftover in pending.values():\n"
    "        exceptions.extend(('unmatched', e) for e in leftover)\n"
    "    return matched, exceptions\n",

    "func (r *Rail) Settle(ctx context.Context, tx Tx) (Receipt, error) {\n"
    "    if err := tx.Verify(r.keys); err != nil {\n"
    "        return Receipt{}, fmt.Errorf(\"verify %s: %w\", tx.ID, err)\n"
    "    }\n"
    "    nonce, err := r.nonces.Next(ctx, tx.From)\n"
    "    if err != nil {\n"
    "        return Receipt{}, fmt.Errorf(\"nonce %s: %w\", tx.From, err)\n"
    "    }\n"
    "    if tx.Nonce != nonce {\n"
    "        return Receipt{}, ErrNonceOrder\n"
    "    }\n"
    "    return r.ledger.Append(ctx, tx, nonce)\n"
    "}\n",
]

JSON_BLOCK = (
    '{"epoch":41,"digest":"9f2c1ab7","validators":21,"quorum":14,"status":"final",'
    '"fees":{"base":1200,"priority":80},"reconciled":{"matched":1841,"exceptions":3,'
    '"tolerance_days":1},"treasury":{"revenue":1284905,"margin_pct":61.4,'
    '"deferred_tax":48220}}'
)

TABLE = (
    "Account           | Opening   | Movement   | Closing   | Note\n"
    "1000 Cash         |  184,220  |   +12,905  |  197,125  | bank feed lag 1 day\n"
    "1200 Receivables  |   96,410  |    -8,220  |   88,190  | 2 invoices > 60d\n"
    "1400 Inventory    |   44,900  |    +3,105  |   48,005  | count pending\n"
    "2000 Payables     |  (71,330) |    +4,410  |  (66,920) | 1 unmatched credit\n"
    "3000 Equity       | (254,200) |       0    | (254,200) | no movement\n"
)

RECIPE = (
    "Melt 60 g butter in a heavy pan, whisk in 60 g flour, and cook for four minutes "
    "until the raw taste is gone. Stream in 750 ml whole milk while whisking so the "
    "sauce does not lump, then simmer until it coats the back of a spoon. Season with "
    "salt, white pepper and a grating of nutmeg; hold warm over a water bath."
)

DIALOGUE = (
    "Operator: the nightly reconciliation reported eleven exceptions.\n"
    "Analyst: nine were timing, one was a duplicated feed row, one is real.\n"
    "Operator: which one is real?\n"
    "Analyst: the 8,220 credit with no counterpart. The feed shows the deposit, the "
    "ledger does not, and it is older than the tolerance window.\n"
    "Operator: then it is a missing entry, not an exception. Post it and re-run.\n"
)


def build_corpus() -> list[dict[str, str]]:
    """A fixed, self-contained corpus: no external download, no licence question.

    Deliberately mixed so a quantization that damages code but not prose shows up
    in the per-kind breakdown instead of averaging away. The synthetic segments
    pin down the domains; the repo segments supply real code and real prose at
    length, and are frozen into the file so later repo edits cannot move the
    benchmark under an earlier arm's feet.
    """
    segs: list[dict[str, str]] = []
    for i, text in enumerate(PROSE * 2):
        segs.append({"id": "prose-%02d" % i, "kind": "prose", "text": text})
    for i, text in enumerate(CODE * 3):
        segs.append({"id": "code-%02d" % i, "kind": "code", "text": text})
    for i in range(3):
        segs.append({"id": "json-%02d" % i, "kind": "json", "text": JSON_BLOCK})
    for i in range(2):
        segs.append({"id": "table-%02d" % i, "kind": "table", "text": TABLE})
    for i in range(2):
        segs.append({"id": "proc-%02d" % i, "kind": "prose", "text": RECIPE})
    for i in range(2):
        segs.append({"id": "dialog-%02d" % i, "kind": "dialogue", "text": DIALOGUE})
    segs.extend(_repo_segments())
    return segs


REPO_SOURCES = (
    ("README.md", "prose"),
    ("docs/vllm-baseline.md", "prose"),
    ("docs/vllm-kv-sizing.md", "prose"),
    ("comms-lane/vllm_kv_probe.py", "code"),
    ("comms-lane/vllm_prefix_cache_probe.py", "code"),
)

# For the larger corpus: every doc and module in the repo, capped per file and in
# total so the benchmark stays minutes, not hours.
REPO_GLOBS = ("README.md", "docs/*.md", "comms-lane/*.py", "bench/*.py", "tests/*.py")


def _repo_segments(max_chars: int = 9000) -> list[dict[str, str]]:
    root = Path(__file__).resolve().parents[1]
    out: list[dict[str, str]] = []
    for name, kind in REPO_SOURCES:
        path = root / name
        if not path.exists():
            # a listed source that is gone changes the corpus, so two runs stop
            # being comparable; say so instead of shrinking silently
            print("ppl_kl: corpus source missing, corpus is smaller: %s" % name,
                  file=sys.stderr)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        out.append({"id": "repo-%s" % re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"),
                    "kind": kind, "text": text})
    return out


def _repo_segments_bulk(per_file: int = 12000, total: int = 205000) -> list[dict[str, str]]:
    """The 50k-token corpus: whole files, sorted, capped by total size.

    Sorted globbing and a hard total cap keep the corpus byte-identical across
    rebuilds on the same checkout, which is what lets two arms be compared at all.
    """
    root = Path(__file__).resolve().parents[1]
    paths: list[Path] = []
    for pattern in REPO_GLOBS:
        paths.extend(sorted(root.glob(pattern)))
    seen: set[Path] = set()
    out: list[dict[str, str]] = []
    used = 0
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        if used >= total:
            break
        text = path.read_text(encoding="utf-8", errors="replace")[:per_file]
        if not text.strip():
            continue
        kind = "code" if path.suffix == ".py" else "prose"
        rel = path.relative_to(root).as_posix()
        out.append({"id": "bulk-%s" % re.sub(r"[^a-z0-9]+", "-", rel.lower()).strip("-"),
                    "kind": kind, "text": text})
        used += len(text)
    return out


def chunk_text(text: str, target_tokens: int = 1024) -> list[str]:
    """Split on a character budget, preferring paragraph boundaries.

    Character-based on purpose: two arms with the same tokenizer then see byte
    identical chunks, so position N means the same thing in both files. Exact
    token counts come back from the server and are recorded per chunk.
    """
    budget = int(target_tokens * CHARS_PER_TOKEN)
    if len(text) <= budget:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + budget, len(text))
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start + budget // 2:
                end = cut + 1
        chunks.append(text[start:end])
        start = end
    return chunks


# ---------------------------------------------------------------- distribution


def d_from_top(entry: dict[str, Any]) -> dict[str, float]:
    """Top-k logprobs as a probability map, keyed by token string.

    Three wire shapes are in use and all three appear in practice: a list of
    {"token", "logprob"} objects (OpenAI generated tokens), a list of
    [token, logprob] pairs (some compatible servers), and a dict of
    {token: logprob} — which is what vLLM returns for PROMPT tokens under
    `echo`. The dict shape cost a silent all-null comparison the first time.
    """
    tops = entry.get("top_logprobs") if "top_logprobs" in entry else entry.get("top")
    out: dict[str, float] = {}
    if isinstance(tops, dict):
        for tok, lp in tops.items():
            if tok is not None and lp is not None:
                out[str(tok)] = out.get(str(tok), 0.0) + math.exp(float(lp))
    elif isinstance(tops, list):
        for item in tops:
            if isinstance(item, dict):
                tok, lp = item.get("token"), item.get("logprob")
            else:  # some servers return [token, logprob] pairs
                tok, lp = (item[0], item[1]) if len(item) >= 2 else (None, None)
            if tok is None or lp is None:
                continue
            out[str(tok)] = out.get(str(tok), 0.0) + math.exp(float(lp))
    if not out:
        tok = entry.get("tok") if "tok" in entry else entry.get("token")
        lp = entry.get("lp") if "lp" in entry else entry.get("logprob")
        if tok is not None and lp is not None:
            out[str(tok)] = math.exp(float(lp))
    return out


def top1_of(dist: dict[str, float]) -> str | None:
    return max(dist, key=dist.get) if dist else None


def kl_divergence(p: dict[str, float], q: dict[str, float]) -> tuple[float, float, float]:
    """KL(p||q) over the union of both supports, with the mass each side covers.

    Missing mass is not invented: if p says 0.7 over its top-k, the returned KL is
    a lower bound on the true divergence, and callers are expected to print it.
    """
    keys = set(p) | set(q)
    kl = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        if pk <= 0.0:
            continue
        qk = q.get(k, 1e-12)  # p has mass here; q effectively calls it impossible
        kl += pk * math.log(pk / qk)
    return kl, sum(p.values()), sum(q.values())


def jsd(p: dict[str, float], q: dict[str, float]) -> float:
    """Jensen-Shannon divergence, symmetric and bounded by ln 2."""
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}
    out = 0.0
    for k in keys:
        for dist in (p, q):
            v = dist.get(k, 0.0)
            if v > 0.0 and m[k] > 0.0:
                out += 0.5 * v * math.log(v / m[k])
    return out


def mean(xs: Iterable[float]) -> float | None:
    vals = list(xs)
    return sum(vals) / len(vals) if vals else None


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for an agreement rate — a bare percentage hides n=40."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------------------------------- transport


class Endpoint:
    def __init__(self, base_url: str, model: str, key: str | None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key = key
        self.timeout = timeout

    def post(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode())
        req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", "Bearer " + self.key)
        started = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        return body, time.time() - started


def score_chunk(ep: Endpoint, text: str, k: int) -> dict[str, Any]:
    body, dt = ep.post("/completions", {
        "model": ep.model, "prompt": text, "max_tokens": 1, "temperature": 0.0,
        "echo": True, "logprobs": k,
    })
    choice = (body.get("choices") or [{}])[0]
    lp = choice.get("logprobs") or {}
    toks = lp.get("tokens") or []
    token_lps = lp.get("token_logprobs") or []
    tops = lp.get("top_logprobs") or []
    positions = []
    for i, tok in enumerate(toks):
        positions.append({
            "tok": tok,
            "lp": token_lps[i] if i < len(token_lps) else None,
            "top": tops[i] if i < len(tops) else None,
        })
    return {"prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
            "secs": round(dt, 2), "positions": positions}


# ------------------------------------------------------------------------ main


def cmd_build_corpus(args: argparse.Namespace) -> int:
    segs = build_corpus()
    if getattr(args, "size", "small") == "bulk":
        segs = segs + _repo_segments_bulk()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for seg in segs:
            fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
    chars = sum(len(s["text"]) for s in segs)
    print("wrote %s: %d segments, %d chars (~%d tokens)" % (out, len(segs), chars, chars // 4))
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    key = None
    if args.api_key:
        key = args.api_key
    elif args.api_key_file:
        with open(os.path.expanduser(args.api_key_file), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    key = line
                    break
    elif args.api_key_env:
        key = os.environ.get(args.api_key_env) or None
    ep = Endpoint(args.base_url, args.model, key)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gguf_geometry import weights_info
    weights = weights_info(args.gguf, args.quant, args.bpw)  # before probing: fail fast
    segs = [json.loads(line) for line in Path(args.corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pos = n_chunks = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "header", "label": args.label, "model": ep.model,
                             "base_url": "(redacted)", "k": args.k,
                             "corpus": Path(args.corpus).name, "weights": weights,
                             "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        for seg in segs:
            for ci, chunk in enumerate(chunk_text(seg["text"], args.chunk_tokens)):
                got = score_chunk(ep, chunk, args.k)
                fh.write(json.dumps({"kind": "chunk", "seg": seg["id"], "seg_kind": seg["kind"],
                                     "chunk": ci, "prompt_tokens": got["prompt_tokens"],
                                     "positions": got["positions"]}, ensure_ascii=False) + "\n")
                n_chunks += 1
                n_pos += len(got["positions"])
                print("  %-10s chunk %d: %s tokens, %d positions, %.1fs" % (
                    seg["id"], ci, got["prompt_tokens"], len(got["positions"]), got["secs"]))
    print("probe %s: %d chunks, %d positions -> %s" % (args.label, n_chunks, n_pos, out))
    return 0


def load_probe(path: str) -> tuple[dict[str, Any], dict[tuple[str, int, int], dict[str, Any]]]:
    """Header plus one row per position, keyed so two arms align by construction."""
    header: dict[str, Any] = {}
    pos_rows: dict[tuple[str, int, int], dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "header":
                header = rec
                continue
            for pi, p in enumerate(rec["positions"]):
                pos_rows[(rec["seg"], rec["chunk"], pi)] = p
    return header, pos_rows


def _weights_report(h_ref: dict[str, Any], h_cand: dict[str, Any],
                    ppl_delta_pct: float) -> dict[str, Any]:
    """Quant and bits per weight of each arm, and what each saved bit cost in PPL.

    `ppl_pct_per_bit_saved` is the trade the screen exists to judge: a 1-bit arm
    that saves 3.5 bits per weight against Q4 and loses 7% PPL costs 2% per bit.
    Only reported when both arms carry a bpw and the candidate is smaller; probes
    made before the header had a `weights` block report None, not a guess.
    """
    wr, wc = h_ref.get("weights") or {}, h_cand.get("weights") or {}
    lr, lc = h_ref.get("label"), h_cand.get("label")
    br, bc = wr.get("bits_per_weight"), wc.get("bits_per_weight")
    saved = round(br - bc, 3) if br is not None and bc is not None else None
    return {
        "quant": {lr: wr.get("quant_type"), lc: wc.get("quant_type")},
        "bits_per_weight": {lr: br, lc: bc},
        "bpw_saved": saved,
        "ppl_pct_per_bit_saved": round(ppl_delta_pct / saved, 3) if saved and saved > 0 else None,
    }


def cmd_compare(args: argparse.Namespace) -> int:
    h_ref, ref = load_probe(args.ref)
    h_cand, cand = load_probe(args.cand)
    shared = sorted(set(ref) & set(cand))
    if not shared:
        print("no shared positions — different corpus?", file=sys.stderr)
        return 2

    mismatch = sum(1 for key in shared if ref[key]["tok"] != cand[key]["tok"])
    mismatch_rate = mismatch / len(shared)
    if mismatch_rate > 0.01:
        print("REFUSING: %d/%d positions (%.1f%%) tokenize differently between arms — "
              "PPL, top-1 and KL are not comparable across tokenizers." % (
                  mismatch, len(shared), 100 * mismatch_rate), file=sys.stderr)
        return 3

    nll_ref = [-(p["lp"]) for p in (ref[k] for k in shared) if p.get("lp") is not None]
    nll_cand = [-(p["lp"]) for p in (cand[k] for k in shared) if p.get("lp") is not None]
    ppl_ref = math.exp(mean(nll_ref))
    ppl_cand = math.exp(mean(nll_cand))

    agree = kls = jsds = mass_ref = mass_cand = 0.0
    counted = 0
    worst = []
    for key in shared:
        a, b = ref[key], cand[key]
        da, db = d_from_top(a), d_from_top(b)
        if not da or not db:
            continue
        counted += 1
        if top1_of(da) == top1_of(db):
            agree += 1
        kl_fwd, ma, mb = kl_divergence(da, db)
        kls += kl_fwd
        mass_ref += ma
        mass_cand += mb
        jsds += jsd(da, db)
        worst.append((kl_fwd, key[0], key[2], top1_of(da), top1_of(db), round(ma, 3)))

    lo, hi = wilson_ci(int(agree), counted)
    report = {
        "ref": h_ref.get("label"), "cand": h_cand.get("label"),
        "positions": len(shared), "tokenizer_mismatches": mismatch,
        "ppl": {h_ref.get("label"): round(ppl_ref, 4), h_cand.get("label"): round(ppl_cand, 4)},
        "ppl_delta_pct": round(100 * (ppl_cand / ppl_ref - 1), 2),
        "mean_nll": {h_ref.get("label"): round(mean(nll_ref), 6), h_cand.get("label"): round(mean(nll_cand), 6)},
        "top1_agreement": round(agree / counted, 4) if counted else None,
        "top1_wilson95": [round(lo, 4), round(hi, 4)],
        "kl_ref_to_cand": round(kls / counted, 5) if counted else None,
        "jsd_mean": round(jsds / counted, 5) if counted else None,
        "mass_covered": {h_ref.get("label"): round(mass_ref / counted, 4) if counted else None,
                         h_cand.get("label"): round(mass_cand / counted, 4) if counted else None},
    }
    report.update(_weights_report(h_ref, h_cand, report["ppl_delta_pct"]))
    worst.sort(reverse=True)
    report["top_divergences"] = [
        {"kl": round(kl, 3), "seg": seg, "pos": pos, "ref_top1": a, "cand_top1": b, "ref_mass": m}
        for kl, seg, pos, a, b, m in worst[:10]
    ]
    print(json.dumps(report, indent=1))
    if report["mass_covered"][h_ref.get("label")] and report["mass_covered"][h_ref.get("label")] < 0.9:
        # stderr on purpose: stdout stays parseable JSON for anything downstream.
        print("NOTE: top-k covers only %.1f%% of the reference mass; KL is a lower bound." % (
            100 * report["mass_covered"][h_ref.get("label")]), file=sys.stderr)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote", args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PPL / top-1 / KL screen for model quantizations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-corpus")
    b.add_argument("--out", default="bench/corpus/corpus-v1.jsonl")
    b.add_argument("--size", choices=("small", "bulk"), default="small",
                   help="small = frozen v1 corpus; bulk = v1 plus every repo doc/module (~50k tokens)")

    pr = sub.add_parser("probe")
    pr.add_argument("--base-url", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--label", required=True)
    pr.add_argument("--corpus", default="bench/corpus/corpus-v1.jsonl")
    pr.add_argument("--out", default=None)
    pr.add_argument("--k", type=int, default=K_DEFAULT)
    pr.add_argument("--chunk-tokens", type=int, default=1024)
    pr.add_argument("--api-key", default=None)
    pr.add_argument("--api-key-file", default=None)
    pr.add_argument("--api-key-env", default="VLLM_API_KEY")
    pr.add_argument("--gguf", default=None, help="served .gguf, read for quant type and bpw")
    pr.add_argument("--quant", default=None, help="weight quant label, e.g. Q1_0_G128 or W4A16")
    pr.add_argument("--bpw", type=float, default=None, help="bits per weight, if not read from --gguf")

    cp = sub.add_parser("compare")
    cp.add_argument("--ref", required=True)
    cp.add_argument("--cand", required=True)
    cp.add_argument("--out", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "build-corpus":
        return cmd_build_corpus(args)
    if args.cmd == "probe":
        args.out = args.out or "bench/results/%s.jsonl.gz" % args.label
        return cmd_probe(args)
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
