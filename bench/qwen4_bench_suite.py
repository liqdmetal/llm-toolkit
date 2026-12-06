#!/usr/bin/env python3
"""Qwen4 lane bench: throughput, long-context recall, tool calls, Rosetta envelope
compliance, concurrency, and GPU telemetry.

Runs against any OpenAI-compatible endpoint. Designed to run ON the serving box so
telemetry (nvidia-smi) and the prompt traffic stay local.

    python3 qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 \
        --model qwen4-35b-a3b-1m-q4kxl --suite quick --out out.json
    python3 qwen4_bench_suite.py ... --suite deep          # adds 524k / 900k needles

`--rosetta-module` points at rosetta_envelope_v2.py; when given, the rosetta test
validates what the model emitted with the real decoder (the code decides, not the model).
"""
import argparse
import importlib.util
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

FILLER = ("The tide tables for the outer harbour were revised again this season, and the "
          "harbourmaster noted that the dredging schedule would shift by two weeks. ")


# ---------------------------------------------------------------- transport
def chat(url, model, messages, max_tokens=256, temperature=0, timeout=1800, extra=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature}
    if extra:
        body.update(extra)
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": "HTTP %d: %s" % (e.code, e.read()[:300].decode("utf-8", "replace")),
                "wall": time.time() - t0}
    except Exception as e:
        return {"error": str(e)[:300], "wall": time.time() - t0}
    wall = time.time() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    text = content if content.strip() else reasoning
    u = d.get("usage") or {}
    return {"text": text.strip(), "content": content.strip(), "reasoning": reasoning.strip(),
            "prompt_tokens": u.get("prompt_tokens") or 0,
            "completion_tokens": u.get("completion_tokens") or 0, "wall": wall,
            "tok_s": (u.get("completion_tokens") or 0) / wall if wall else 0.0}


def doc_tokens(target_tokens):
    """Filler sized to roughly `target_tokens`; the server's usage is the truth."""
    per = len(FILLER) / 16.0          # ~16 chars/token for this text
    n = max(50, int(target_tokens / per * 16 / len(FILLER) * 1.0))
    return [FILLER] * n


# ---------------------------------------------------------------- telemetry
class Telemetry:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = None

    def _read(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            util, mem, pw, temp, clk = [x.strip() for x in out.strip().splitlines()[0].split(",")]
            return {"util": float(util), "mem_mib": float(mem), "power_w": float(pw),
                    "temp_c": float(temp), "sm_mhz": float(clk)}
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            s = self._read()
            if s:
                self.samples.append(s)
            self._stop.wait(self.interval)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=3)
        if not self.samples:
            return {}
        def agg(k):
            v = [s[k] for s in self.samples]
            return {"avg": round(statistics.mean(v), 1), "max": round(max(v), 1)}
        return {"gpu_util": agg("util"), "mem_mib": agg("mem_mib"), "power_w": agg("power_w"),
                "temp_c": agg("temp_c"), "sm_mhz": agg("sm_mhz"), "samples": len(self.samples)}


# ---------------------------------------------------------------- tests
def t_decode(url, model, ctx, out_tokens=256):
    parts = doc_tokens(ctx)
    parts.append("\n\nWrite a compact numbered list of 20 facts about tides.")
    prompt = [{"role": "user", "content": "".join(parts)}]
    first = chat(url, model, prompt, max_tokens=1)          # prefill only -> TTFT
    if "error" in first:
        return {"test": "decode", "ctx_target": ctx, "error": first["error"]}
    ttft = first["wall"]
    r = chat(url, model, prompt, max_tokens=out_tokens)
    if "error" in r:
        return {"test": "decode", "ctx_target": ctx, "error": r["error"]}
    dec = r["completion_tokens"] / max(1e-9, (r["wall"] if r["wall"] <= ttft else r["wall"] - ttft))
    return {"test": "decode", "ctx_target": ctx, "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"], "ttft_s": round(ttft, 2),
            "wall_s": round(r["wall"], 1), "decode_tok_s": round(dec, 1),
            "prefill_cached": r["wall"] <= ttft,
            "prefill_tok_s": round(r["prompt_tokens"] / ttft, 0)}


def t_needle(url, model, ctx, depth=0.6, key=None, tag="needle"):
    key = key or "ZQ-%04d-MARLIN" % random.randint(1000, 9999)
    parts = doc_tokens(ctx)
    parts[int(len(parts) * depth)] = "The maintenance passkey for the north lock is %s. " % key
    parts.append("\n\nQuestion: what is the maintenance passkey for the north lock? Answer with the code only.")
    r = chat(url, model, [{"role": "user", "content": "".join(parts)}], max_tokens=32)
    if "error" in r:
        return {"test": tag, "ctx_target": ctx, "depth": depth, "error": r["error"]}
    return {"test": tag, "ctx_target": ctx, "prompt_tokens": r["prompt_tokens"], "depth": depth,
            "hit": key in r["text"], "ttft_s": round(r["wall"] - (r["completion_tokens"] / max(r["tok_s"], 1e-9)), 1),
            "wall_s": round(r["wall"], 1), "answer": r["text"][:80].replace("\n", " ")}


def t_multineedle(url, model, ctx=200000, n=6):
    keys = ["MN-%02d-%s" % (i, random.choice(["ALPHA", "BRAVO", "COBALT", "DELTA", "EAGLE", "FOX"])) for i in range(n)]
    parts = doc_tokens(ctx)
    for i, k in enumerate(keys):
        at = int(len(parts) * (i + 0.5) / n)
        parts[at] = "Record %d: the inspection code for bay %d is %s. " % (i + 1, i + 1, k)
    parts.append("\n\nList every inspection code in order, one per line, codes only.")
    r = chat(url, model, [{"role": "user", "content": "".join(parts)}], max_tokens=128)
    if "error" in r:
        return {"test": "multineedle", "error": r["error"]}
    found = sum(1 for k in keys if k in r["text"])
    return {"test": "multineedle", "prompt_tokens": r["prompt_tokens"], "needles": n,
            "found": found, "score": "%d/%d" % (found, n), "wall_s": round(r["wall"], 1),
            "answer": r["text"][:160].replace("\n", " | ")}


TOOLS = """You have exactly three tools:
  find_invoice  {"invoice_id": string}
  post_journal  {"date": "YYYY-MM-DD", "amount": number, "account": string}
  search_docs   {"query": string}
Reply with ONE JSON object and nothing else: {"name": <tool>, "arguments": {...}}.
If no tool fits, reply {"name": null, "arguments": {}}."""

TOOL_CASES = [
    ("Pull up invoice INV-8841.", "find_invoice", {"invoice_id": "INV-8841"}, ()),
    ("Post $1,250.00 of office rent on 2026-12-01 to account 6100.", "post_journal",
     {"date": "2026-12-01", "amount": 1250.0, "account": "6100"}, ()),
    ("Find our documents about the Q3 bank reconciliation.", "search_docs", {"query": "Q3 bank reconciliation"}, ()),
    ("What invoices do we have for Acme?", None, None, ("search_docs",)),   # no id -> abstain OR search
    ("Book 400 dollars of fuel on 2026-11-30 to 6200.", "post_journal",
     {"date": "2026-11-30", "amount": 400.0, "account": "6200"}, ()),
    ("Show me invoice 2026-0042.", "find_invoice", {"invoice_id": "2026-0042"}, ()),
    ("Search for the lease agreement.", "search_docs", {"query": "lease agreement"}, ()),
    ("Post a $75.50 software subscription to 6300 dated 2026-12-05.", "post_journal",
     {"date": "2026-12-05", "amount": 75.5, "account": "6300"}, ()),
    ("Tell me a joke about accountants.", None, None, ()),            # no tool fits
    ("Look up invoice A-77 and tell me the total.", "find_invoice", {"invoice_id": "A-77"}, ()),
]


def _json_object(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def t_tools(url, model):
    ok, sem, rows = 0, 0, []
    for prompt, name, args, alt in TOOL_CASES:
        r = chat(url, model, [{"role": "system", "content": TOOLS}, {"role": "user", "content": prompt}],
                 max_tokens=400)
        if "error" in r:
            rows.append({"prompt": prompt, "error": r["error"]})
            continue
        obj = _json_object(r["text"])
        bare_null = r["text"].strip() == "null"
        good = False
        if obj is not None and "name" in obj and "arguments" in obj:
            if name is None:
                good = obj["name"] in (None, "") and obj["arguments"] in ({}, None)
            elif obj.get("name") == name and isinstance(obj.get("arguments"), dict):
                a = {k.lower(): v for k, v in obj["arguments"].items()}
                good = all(k in a and (str(a[k]).strip().lower() == str(v).strip().lower()
                                       if not isinstance(v, float) else abs(float(a[k]) - v) < 1e-6)
                           for k, v in args.items())
        acceptable = good
        if not acceptable and name is None and bare_null:
            acceptable = True                      # abstained, just not in the asked shape
        if not acceptable and name is None and obj and obj.get("name") in alt:
            acceptable = True                      # a defensible alternative call
        if not acceptable and obj and obj.get("name") == name:
            acceptable = True                      # right tool, sloppy args
        ok += good
        sem += acceptable
        rows.append({"prompt": prompt, "want": name, "got": obj, "bare_null": bare_null,
                     "ok": good, "acceptable": acceptable})
    return {"test": "tools", "cases": len(TOOL_CASES), "passed": ok, "acceptable": sem,
            "score": "%d/%d" % (ok, len(TOOL_CASES)), "semantic_score": "%d/%d" % (sem, len(TOOL_CASES)),
            "rows": rows}


ROSETTA_SPEC = """Rosetta v2 envelope, EXACTLY these 7 root fields and no others:
  rosetta   integer 2
  event_id, task_id, attempt_id, producer   ASCII ids matching [A-Za-z0-9][A-Za-z0-9._:-]{0,95}
  kind      "claim" or "check"
  payload   object
claim payload has EXACTLY: summary (nonempty string <=2048 bytes), artifact
check payload has EXACTLY: claim_id, artifact, outcome ("passed"|"failed"|"incomplete"), evidence
artifact and evidence are EXACTLY: {"ref": string, "sha256": 64 lowercase hex, "bytes": integer}
Reply with ONE JSON object and nothing else. No markdown fences, no commentary, no
reasoning or prose before or after the object."""


def _rosetta_validate(mod, text):
    if mod is None:
        return None, "no module"
    body = text.strip()
    m = re.search(r"\{.*\}", body, re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return mod.decode_event(m.group(0).encode()), None
    except Exception as e:
        return None, str(e)[:200]


def t_rosetta(url, model, mod):
    sha = "9f2c" * 16
    cases = [
        ("claim", "Emit a claim envelope: you, producer \"qwen4-5090\", summarising that "
                  "docs/qwen4-labstack.md was updated with routing lanes. Artifact ref "
                  "\"docs/qwen4-labstack.md\", sha256 %s, bytes 5412. task t-1, attempt a-1, event e-1." % sha),
        ("check", "Emit a check envelope: producer \"qwen4-5090\", claim_id \"e-1\", artifact ref "
                  "\"docs/qwen4-labstack.md\", sha256 %s, bytes 5412, outcome passed, evidence ref "
                  "\"logs/gates.txt\" with the same sha256 and 880 bytes. task t-1, attempt a-1, event e-2." % sha),
        ("claim", "Emit a claim envelope with a summary of at most 100 characters for artifact ref "
                  "\"out/report.md\", sha256 %s, bytes 12, producer \"qwen4-5090\", task t-2, attempt a-2, event e-3." % sha),
    ]
    rows, ok = [], 0
    for kind, prompt in cases:
        r = chat(url, model, [{"role": "system", "content": ROSETTA_SPEC},
                              {"role": "user", "content": prompt}],
                 max_tokens=2500)
        if "error" in r:
            rows.append({"kind": kind, "error": r["error"]})
            continue
        ev, err = _rosetta_validate(mod, r["content"] or r["text"])
        good = ev is not None and ev.get("kind") == kind
        ok += good
        rows.append({"kind": kind, "valid": good, "error": err,
                     "reply": r["text"][:400].replace("\n", " ")})
    return {"test": "rosetta", "cases": len(cases), "valid": ok,
            "score": "%d/%d" % (ok, len(cases)), "rows": rows}


def t_concurrency(url, model, streams=2, out_tokens=256):
    res = [None] * streams

    def run(i):
        res[i] = chat(url, model, [{"role": "user", "content": "Count from 1 to 60 in words."}],
                      max_tokens=out_tokens)

    t0 = time.time()
    th = [threading.Thread(target=run, args=(i,)) for i in range(streams)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.time() - t0
    toks = sum((r or {}).get("completion_tokens", 0) for r in res)
    return {"test": "concurrency", "streams": streams, "completion_tokens": toks,
            "wall_s": round(wall, 1), "aggregate_tok_s": round(toks / wall, 1) if wall else 0,
            "per_stream": [round((r or {}).get("tok_s", 0), 1) for r in res]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", choices=("quick", "deep"), default="quick")
    ap.add_argument("--rosetta-module")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="comma list: decode,needle,tools,rosetta,concurrency")
    a = ap.parse_args()

    mod = None
    if a.rosetta_module:
        spec = importlib.util.spec_from_file_location("rosetta_envelope_v2", a.rosetta_module)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    want = [x.strip() for x in a.only.split(",") if x.strip()]
    def on(name):
        return not want or name in want

    results, tel = [], Telemetry().start()
    def record(fn, *args, **kw):
        tel.start()
        r = fn(*args, **kw)
        r["telemetry"] = tel.stop()
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("rows",)}, default=str)[:400])
        return r

    if on("decode"):
        for ctx in (2048, 32768, 131072, 262144):
            record(t_decode, a.url, a.model, ctx)
    if on("needle"):
        sizes = [131072] if a.suite == "quick" else [131072, 524288, 900000]
        for ctx in sizes:
            record(t_needle, a.url, a.model, ctx)
        record(t_multineedle, a.url, a.model)
    if on("tools"):
        record(t_tools, a.url, a.model)
    if on("rosetta"):
        record(t_rosetta, a.url, a.model, mod)
    if on("concurrency"):
        record(t_concurrency, a.url, a.model)

    out = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": a.url, "model": a.model,
           "suite": a.suite, "results": results}
    path = a.out or "qwen4-bench-%s.json" % out["when"].replace(":", "")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nwrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
