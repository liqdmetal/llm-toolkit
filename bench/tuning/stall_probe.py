"""Does decode slump after a long prompt is read?  (The "stalls" seen in the 2026-12-07 sweeps.)

Phase 1: short requests, the steady-state decode rate.
Phase 2: one cold long prompt (BIG tokens, 1 output token), so the prompt path runs.
Phase 3: short requests back to back; prints each one's engine decode rate and the seconds
         since the long prompt finished, so a recovery curve is visible.

Short prompts are under 64 tokens: the engine reads those through the decode windows, not the
batched prompt path, so they do not themselves borrow expert-cache slots.

usage: stall_probe.py <label> [BIG=60000] [N_AFTER=14]      env: AB_URL, AB_MODEL
"""
import json, os, sys, time, urllib.request, uuid

URL = os.environ.get("AB_URL", "http://127.0.0.1:18451")
MODEL = os.environ.get("AB_MODEL", "qwen4-35b-a3b-darkfrost-1m")
FILL = ("The tide tables for the outer harbour were revised again this season, and the "
        "harbourmaster noted that the dredging schedule would shift by two weeks. ")  # ~29 tokens
SHORT = "Write a short story about a lighthouse keeper who finds a radio that receives tomorrow's weather."


def post(content, max_tokens):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def last():
    return json.load(urllib.request.urlopen(URL + "/metrics", timeout=30))["requests"][0]


def short(tag):
    d = post("[%s %s] %s" % (tag, uuid.uuid4().hex[:6], SHORT), 256)
    r = last()
    ok = r["output_tokens"] == d["usage"]["completion_tokens"]
    return {"decode_tok_s": r["decode_tok_s"] if ok else None, "foreign": not ok,
            "mtp": "%d/%d" % (r["drafts_by_kind"]["mtp"]["accepted"], r["drafts_by_kind"]["mtp"]["offered"]),
            "ram_blobs": r.get("ram_blobs"), "file_blobs": r.get("file_blobs"), "hit_rate": r.get("hit_rate")}


def main():
    label = sys.argv[1]
    big = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
    n_after = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    out = {"label": label, "big_target": big, "before": [], "after": []}
    for _ in range(4):
        out["before"].append(short("pre"))
    print("before:", [r["decode_tok_s"] for r in out["before"]], flush=True)
    t = time.time()
    d = post("[big %s]\n" % uuid.uuid4().hex[:8] + FILL * (big // 29) + "\n\nReply with the single word OK.", 1)
    r = last()
    out["big"] = {"prompt_tokens": d["usage"]["prompt_tokens"], "secs": round(time.time() - t, 2),
                  "prompt_ms": r.get("prompt_ms")}
    print("big:", out["big"], flush=True)
    t0 = time.time()
    for _ in range(n_after):
        s = time.time() - t0
        row = short("post"); row["t_since_big_s"] = round(s, 1)
        out["after"].append(row)
        print("  +%5.1fs  %s tok/s  mtp %s  ram_blobs %s file_blobs %s hit %s%s" % (
            s, row["decode_tok_s"], row["mtp"], row["ram_blobs"], row["file_blobs"], row["hit_rate"],
            "  FOREIGN" if row["foreign"] else ""), flush=True)
    json.dump(out, open("stall-probe-%s.json" % label, "w"), indent=1)


if __name__ == "__main__":
    main()
