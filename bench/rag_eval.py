#!/usr/bin/env python3
"""RAG eval for the Strata lane: retrieval accuracy and answer accuracy, measured.

WHY THIS EXISTS. A 1M window makes stuffing possible, not free: prefill measured 3.9 s at
42.7k, 29.5 s at 293k, 139 s at 943k. Retrieval has to earn its place against that, and
"chunk 512 looks better" is taste until a fixed item set says otherwise.

WHAT IT MEASURES
  hit@k      the gold chunk is among the k retrieved (retrieval only)
  answer     the generated reply contains the gold token (normalised)
  wall       seconds for the generation call
  prefill    prompt tokens reported by the server

ARMS
  fullctx    every chunk stuffed into one prompt - the ceiling on accuracy, the floor on speed
  dense      cosine over nomic-embed-text vectors, top-k
  hybrid     dense + BM25 fused by reciprocal rank

BUILD. Items are cloze questions over real documents: a token that occurs EXACTLY ONCE in
the whole corpus is blanked out of its sentence, and the question asks for it. Retrieval
cannot be gamed by topic overlap, and the answer is a string, not a judgement call.

  python rag_eval.py build --docs C:/REPOS/llm-toolkit/docs --out work/rag --items 100
  python rag_eval.py run   --work work/rag --arm dense --k 4 --limit 25
"""
import argparse, json, math, os, re, sys, time, urllib.request
from pathlib import Path

import numpy as np

EMBED_URL = os.environ.get("RAG_EMBED_URL", "http://192.168.1.124:11434/api/embed")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "nomic-embed-text")
GEN_URL = os.environ.get("RAG_GEN_URL", "http://192.168.1.232:18451/v1/chat/completions")
GEN_MODEL = os.environ.get("RAG_GEN_MODEL", "qwen4-35b-a3b-stock-cvec-4kxl")

CHUNK_CHARS = 1000

# tokens distinctive enough that "does this chunk contain it" is a real test
TOKEN_RE = re.compile(r"\b(?:\d+\.\d+%?|\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{3,}%|[0-9a-f]{8,16}|"
                      r"[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+){2,})\b")


def post_json(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def embed(texts, batch=16):
    out = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        r, _ = post_json(EMBED_URL, {"model": EMBED_MODEL, "input": part}, timeout=300)
        v = r.get("embeddings")
        if not v or not v[0]:
            raise SystemExit(f"embedding endpoint returned {type(v)} with no rows: {str(r)[:200]}")
        out.extend(v)
        if i % 160 == 0:
            print(f"  embedded {i + len(part)}/{len(texts)}", flush=True)
    a = np.asarray(out, dtype=np.float32)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def chunk_docs(docs_dir):
    chunks = []
    for p in sorted(Path(docs_dir).glob("*.md")):
        raw = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        # split on blank lines, then pack paragraphs up to CHUNK_CHARS so a chunk is
        # a few paragraphs and never splits a sentence in half
        paras = [q.strip() for q in re.split(r"\n\s*\n", raw) if q.strip()]
        buf = ""
        for para in paras:
            if len(buf) + len(para) + 2 > CHUNK_CHARS and buf:
                chunks.append({"doc": p.name, "text": buf})
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf:
            chunks.append({"doc": p.name, "text": buf})
    return chunks


def build(args):
    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    chunks = chunk_docs(args.docs)
    (work / "chunks.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    print(f"chunks: {len(chunks)} from {args.docs}")

    corpus = "\n\n".join(c["text"] for c in chunks)
    counts = {}
    for t in TOKEN_RE.findall(corpus):
        counts[t] = counts.get(t, 0) + 1

    items, seen = [], set()
    # one item per chunk at most, so the item set is not dominated by one document
    by_chunk = {}
    for ci, c in enumerate(chunks):
        for sent in re.split(r"(?<=[.!?])\s+", c["text"]):
            if len(sent.split()) < 8:
                continue
            for tok in TOKEN_RE.findall(sent):
                if counts.get(tok) != 1 or tok in seen:
                    continue
                seen.add(tok)
                by_chunk.setdefault(ci, []).append((sent, tok))
                break
    order = sorted(by_chunk)
    for ci in order:
        if len(items) >= args.items:
            break
        sent, tok = by_chunk[ci][0]
        masked = sent.replace(tok, "____", 1)
        items.append({"qid": len(items), "gold_chunk": ci, "gold": tok,
                      "doc": chunks[ci]["doc"],
                      "question": ("The following sentence is quoted from a reference set, with one "
                                   f"value replaced by ____:\n\n{masked}\n\nWhat value fills the blank? "
                                   "Answer with the value only, no explanation.")})

    (work / "qa.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    print(f"items: {len(items)} (from {len(by_chunk)} candidate chunks)")

    vecs = embed([c["text"] for c in chunks])
    np.save(work / "chunk_vecs.npy", vecs)
    (work / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, "dim": int(vecs.shape[1]),
                                                "chunks": len(chunks), "items": len(items)}, indent=1),
                                    encoding="utf-8")
    print(f"vectors: {vecs.shape}")


def bm25_scores(query, chunks, k1=1.5, b=0.75):
    toks = re.findall(r"[a-z0-9.]+", query.lower())
    docs = [re.findall(r"[a-z0-9.]+", c["text"].lower()) for c in chunks]
    avg = sum(len(d) for d in docs) / max(len(docs), 1)
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    N = len(docs)
    scores = np.zeros(N, dtype=np.float32)
    for i, d in enumerate(docs):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in toks:
            if w not in tf:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores[i] = s
    return scores


def outcome(txt):
    """Which of three states one generation reply is in.

    "A tool reporting 0 is a broken tool, not empty data." A reply that came
    back empty because the lane spent its whole max_tokens on reasoning is a
    prompt-budget event, not a wrong answer; scoring it `correct: false` makes
    `answer_accuracy` a rate whose denominator was never measured. An <error>
    string is a third state and is not an empty reply either.
    """
    if txt.startswith("<error "):
        return "error"
    if not txt.strip():
        return "empty"
    return "answered"


def summarize(rows, arm, k):
    """The published reading: every rate states the population it divides by."""
    n = len(rows)
    answered = sum(1 for r in rows if r["state"] == "answered")
    empty = sum(1 for r in rows if r["state"] == "empty")
    errors = sum(1 for r in rows if r["state"] == "error")
    right = sum(1 for r in rows if r["correct"])
    return {"arm": arm, "k": k, "items": n,
            "hit_at_k": round(sum(r["hit"] for r in rows) / n, 4) if n else 0,
            "answer_accuracy": round(right / n, 4) if n else 0,
            "answer_accuracy_answered": round(right / answered, 4) if answered else None,
            "answered": answered, "empty_reply": empty, "errors": errors,
            "unanswered": empty + errors,
            "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 2) if n else 0,
            "mean_ret_s": round(sum(r["ret_s"] for r in rows) / n, 3) if n else 0,
            "mean_prompt_tokens": int(sum(r["prompt_tokens"] or 0 for r in rows) / n) if n else 0}


def run(args):
    work = Path(args.work)
    chunks = [json.loads(l) for l in open(work / "chunks.jsonl", encoding="utf-8")]
    items = [json.loads(l) for l in open(work / "qa.jsonl", encoding="utf-8")]
    if args.limit:
        items = items[:args.limit]
    vecs = np.load(work / "chunk_vecs.npy")

    rows = []
    for it in items:
        t_ret = time.time()
        if args.arm == "fullctx":
            picked = list(range(len(chunks)))
        else:
            qv = embed([it["question"]])[0]
            dense = vecs @ qv
            if args.arm == "dense":
                order = np.argsort(-dense)
            else:
                bm = bm25_scores(it["question"], chunks)
                rrf = np.zeros(len(chunks), dtype=np.float32)
                for rank, i in enumerate(np.argsort(-dense)[:200]):
                    rrf[i] += 1.0 / (60 + rank)
                for rank, i in enumerate(np.argsort(-bm)[:200]):
                    rrf[i] += 1.0 / (60 + rank)
                order = np.argsort(-rrf)
            picked = list(order[:args.k])
        ret_s = time.time() - t_ret

        context = "\n\n---\n\n".join(chunks[i]["text"] for i in picked)
        body = {"model": GEN_MODEL, "temperature": 0, "max_tokens": args.max_tokens,
                "messages": [{"role": "system", "content": "Answer with the value only."},
                             {"role": "user", "content": f"Reference material:\n\n{context}\n\n{it['question']}"}]}
        try:
            r, wall = post_json(GEN_URL, body)
            txt = (r["choices"][0]["message"]["content"] or "").strip()
            ptok = (r.get("usage") or {}).get("prompt_tokens")
        except Exception as e:
            txt, wall, ptok = f"<error {e}>", 0.0, None

        hit = it["gold_chunk"] in picked
        norm = lambda s: re.sub(r"[^0-9a-z.]", "", s.lower())
        correct = norm(it["gold"]) in norm(txt)
        rows.append({"qid": it["qid"], "arm": args.arm, "k": args.k, "hit": hit, "correct": correct,
                     "state": outcome(txt),
                     "gold": it["gold"], "reply": txt[:80], "ret_s": round(ret_s, 3),
                     "wall_s": round(wall, 2), "prompt_tokens": ptok})
        print(f"[{it['qid']:3d}] hit={int(hit)} ok={int(correct)} {wall:6.2f}s ptok={ptok} "
              f"gold={it['gold']:<18} reply={txt[:40]!r}", flush=True)

    summ = summarize(rows, args.arm, args.k)
    out = work / f"result-{args.arm}-k{args.k}-n{n}.json"
    out.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print("SUMMARY", json.dumps(summ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "run"])
    ap.add_argument("--docs", default="C:/REPOS/llm-toolkit/docs")
    ap.add_argument("--work", default="C:/REPOS/llm-toolkit/bench/rag-work")
    ap.add_argument("--items", type=int, default=100)
    ap.add_argument("--arm", default="dense", choices=["fullctx", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=96,
                    help="the lane thinks before it answers (reasoning_content) - 24 tokens is "
                         "all reasoning and an empty reply, which reads as a wrong answer")
    a = ap.parse_args()
    (build if a.mode == "build" else run)(a)


if __name__ == "__main__":
    main()
