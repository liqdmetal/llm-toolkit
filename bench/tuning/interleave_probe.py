#!/usr/bin/env python3
"""Does a long conversation stay cached while small one-shot prompts run in between?

For each K: open a BIG-token conversation (turn 1), send K unrelated one-shot prompts of SMALL tokens,
then send turn 2 of the conversation. Turn 2 should read only its new tokens. Reports, from the
engine's own /metrics entry, how much of turn 2 was reused and how long its read took.

usage: interleave_probe.py <label> [BIG=50000] [SMALL=2600] [K list, default 0,1,6]
env:   AB_URL, AB_MODEL
"""
import json, os, sys, time, urllib.request

label = sys.argv[1]
BIG = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
SMALL = int(sys.argv[3]) if len(sys.argv) > 3 else 2600
KS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,1,6").split(",")]
URL = os.environ.get("AB_URL", "http://127.0.0.1:18451")
MODEL = os.environ.get("AB_MODEL", "qwen4-35b-a3b-darkfrost-3090")


def filler(n_tokens, tag):  # about 22 tokens a line, every line different
    return "\n".join(f"Record {tag}-{i}: sensor {i * 7 % 997} reported value {i * 31 % 10007} at step {i}."
                     for i in range(n_tokens // 22))


def chat(messages, max_tokens=48):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0, "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    t0 = time.time()
    out = json.load(urllib.request.urlopen(req, timeout=900))
    wall = time.time() - t0
    ptok = out["usage"]["prompt_tokens"]
    reqs = json.load(urllib.request.urlopen(URL + "/metrics", timeout=10))["requests"]
    mine = [r for r in reqs[-4:] if ptok in (r.get("prompt_tokens"), r.get("prompt_total"))]
    m = mine[-1] if mine else {}
    if m and m.get("reused") is None and m.get("prompt_read") is not None:
        m = dict(m, reused=ptok - m["prompt_read"])
    return out["choices"][0]["message"].get("content") or "", ptok, m.get("reused"), m.get("prompt_ms"), wall


uid = int(time.time())
for k in KS:
    sysmsg = {"role": "system", "content": "You are a careful log analyst. " + filler(3000, f"sys{uid}{k}")}
    turn1 = {"role": "user", "content": filler(BIG, f"c{uid}{k}") + "\n\nWhat is the step number of the last record? Answer briefly."}
    a1, p1, r1, ms1, w1 = chat([sysmsg, turn1])
    for j in range(k):
        chat([{"role": "user", "content": filler(SMALL, f"s{uid}{k}{j}") + "\n\nHow many records are above? One number."}], 16)
    a2, p2, r2, ms2, w2 = chat([sysmsg, turn1, {"role": "assistant", "content": a1},
                                {"role": "user", "content": "And the sensor number of that record? Answer briefly."}])
    print(json.dumps({"label": label, "k_small_between": k, "turn1_ptok": p1, "turn1_read_s": round((ms1 or 0) / 1000, 2),
                      "turn2_ptok": p2, "turn2_reused": r2, "turn2_read": (p2 - r2) if r2 is not None else None,
                      "turn2_read_s": round((ms2 or 0) / 1000, 2), "turn2_wall_s": round(w2, 2)}), flush=True)
