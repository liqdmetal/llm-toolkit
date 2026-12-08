#!/usr/bin/env python3
"""What a short request costs when the lane is busy.

Three measurements, all streamed and timed at the client (queue wait is the point here):
  solo    one short request alone                      -> ttft, decode tok/s
  pair    two short requests at once                   -> per-stream and total tok/s
  behind  a cold BIG-token prompt, then 1 s later a
          short request                                -> the short one's ttft and wall time

usage: contend_probe.py <label> [BIG=30000] [REPS=3]
env:   AB_URL, AB_MODEL
"""
import http.client, json, os, sys, threading, time, urllib.parse

label = sys.argv[1]
BIG = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
URL = os.environ.get("AB_URL", "http://127.0.0.1:18451")
MODEL = os.environ.get("AB_MODEL", "qwen4-35b-a3b-darkfrost-3090")
U = urllib.parse.urlparse(URL)
SHORT = ["Explain how a hash map handles collisions.", "Describe the water cycle in detail.",
         "Explain TCP slow start.", "Explain how a B-tree stays balanced."]


def filler(n_tokens, tag):
    # ~13 tokens per line; every line differs, so nothing is cached or looked up
    lines = [f"Record {tag}-{i}: sensor {i * 7 % 997} reported value {i * 31 % 10007} at step {i}."
             for i in range(n_tokens // 22)]
    return "\n".join(lines) + "\n\nHow many records are listed above? Answer briefly."


def stream(content, max_tokens, out, key):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    h = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
    t0 = time.time()
    h.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    tf = tl = None
    usage = {}
    for raw in h.getresponse():
        ln = raw.decode(errors="replace").strip()
        if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
            continue
        j = json.loads(ln[5:])
        usage = j.get("usage") or usage
        for ch in j.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or "") + (d.get("reasoning_content") or ""):
                tl = time.time()
                tf = tf or tl
    n = usage.get("completion_tokens") or 0
    out[key] = {"t0": t0, "ttft": round(tf - t0, 2) if tf else None, "wall": round((tl or time.time()) - t0, 2),
                "end": tl, "ptok": usage.get("prompt_tokens"), "tok": n,
                "tok_s": round((n - 1) / (tl - tf), 1) if tf and tl and tl > tf and n > 1 else None}


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


uid = int(time.time())
stream("warm up: count to twenty", 48, {}, "w")
solo, pair, behind = [], [], []
for r in range(REPS):
    o = {}
    stream(f"[{uid}-s{r}] {SHORT[r % 4]}", 384, o, "a")
    solo.append(o["a"])

    o = {}
    ths = [threading.Thread(target=stream, args=(f"[{uid}-p{r}{k}] {SHORT[(r + i) % 4]}", 384, o, k)) for i, k in enumerate("ab")]
    [t.start() for t in ths]; [t.join() for t in ths]
    tot = (o["a"]["tok"] + o["b"]["tok"]) / (max(o["a"]["end"], o["b"]["end"]) - min(o["a"]["t0"], o["b"]["t0"]))
    pair.append({"a": o["a"]["tok_s"], "b": o["b"]["tok_s"], "total": round(tot, 1),
                 "ttft": max(o["a"]["ttft"], o["b"]["ttft"])})

    o = {}
    big = threading.Thread(target=stream, args=(f"[{uid}-b{r}] " + filler(BIG, f"{uid}{r}"), 256, o, "big"))
    big.start()
    time.sleep(1.0)
    stream(f"[{uid}-q{r}] {SHORT[(r + 2) % 4]}", 384, o, "short")
    big.join()
    behind.append({"big_ptok": o["big"]["ptok"], "big_ttft": o["big"]["ttft"], "big_tok_s": o["big"]["tok_s"],
                   "short_ttft": o["short"]["ttft"], "short_wall": o["short"]["wall"], "short_tok_s": o["short"]["tok_s"]})

print(json.dumps({
    "label": label, "reps": REPS,
    "solo_ttft": med(x["ttft"] for x in solo), "solo_tok_s": med(x["tok_s"] for x in solo),
    "solo_wall": med(x["wall"] for x in solo),
    "pair_each_tok_s": med([x["a"] for x in pair] + [x["b"] for x in pair]), "pair_total_tok_s": med(x["total"] for x in pair),
    "pair_ttft": med(x["ttft"] for x in pair),
    "big_ptok": behind[0]["big_ptok"], "big_ttft": med(x["big_ttft"] for x in behind),
    "short_behind_ttft": med(x["short_ttft"] for x in behind), "short_behind_wall": med(x["short_wall"] for x in behind),
    "short_behind_tok_s": med(x["short_tok_s"] for x in behind), "big_tok_s": med(x["big_tok_s"] for x in behind),
    "raw": {"solo": [[x["ttft"], x["tok_s"]] for x in solo], "pair": pair, "behind": behind}}))
