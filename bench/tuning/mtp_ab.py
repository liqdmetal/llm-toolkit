"""MTP A/B: fixed greedy workload, read MTP acceptance + decode from the lane's /metrics.

usage: mtp_ab.py <label> [rounds]
Each request opens with a unique tag, so the conversation cache can't serve it. Requests are
matched in /metrics by count; if anything else hit the lane during the run, it says so.
"""
import json, sys, time, uuid, urllib.request

URL = "http://127.0.0.1:18451"
MODEL = __import__("os").environ.get("AB_MODEL", "qwen4-35b-a3b-darkfrost-1m")
PROMPTS = [
    "Write a Python function that merges overlapping intervals, with a docstring and three asserts.",
    "Explain how a B-tree insert splits nodes, step by step, for a first-year CS student.",
    "Write a short story (about 250 words) about a lighthouse keeper who finds a radio that receives tomorrow's weather.",
    "Prove that the square root of 2 is irrational, then explain the proof in plain words.",
    "Return a JSON object describing three fictional employees with name, role, start_date and skills (a list).",
    "Write a bash script that rotates log files in /var/log/app, keeping the last 7, compressing older ones.",
    "Compare TCP and UDP in a markdown table with eight rows, then give two use cases for each.",
    "Translate into French, then into Spanish: 'The meeting moved to Thursday because the projector broke again.'",
]


# Copy-heavy workload: rewrite this script with one small change. Most of the output repeats
# the prompt, which is what code edits and tool-call arguments look like (AB_WORKLOAD=edit).
EDITS = [
    "rename the function `chat` to `send_chat` everywhere",
    "change the default max_tokens from 384 to 512",
    "add a module-level constant TIMEOUT = 600 and use it in both urlopen calls",
    "rename the variable `mine` to `kept` everywhere",
]


def workload():
    if __import__("os").environ.get("AB_WORKLOAD", "general") != "edit":
        return PROMPTS, 384
    src = open(__file__, encoding="utf-8").read()
    return ["Here is a Python file.\n\n```python\n%s```\n\nRewrite the whole file with this change: %s. "
            "Output only the complete file in one code block." % (src, e) for e in EDITS], 1800


def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=30))


def chat(prompt, max_tokens=384):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": float(__import__("os").environ.get("AB_TEMP", "0")),
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"[ab {uuid.uuid4().hex[:8]}]\n{prompt}"}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def main():
    label = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    mine, foreign = [], 0
    prompts, mt = workload()
    for _ in range(rounds):
        for p in prompts:
            d = chat(p, mt)
            r = get("/metrics")["requests"][0]
            if r["output_tokens"] != d["usage"]["completion_tokens"]:
                foreign += 1
                continue
            mine.append(r)
    st = get("/metrics")
    extra = foreign
    lk_off = sum(r["drafts_by_kind"]["lookup"]["offered"] for r in mine)
    lk_acc = sum(r["drafts_by_kind"]["lookup"]["accepted"] for r in mine)
    off = sum(r["drafts_by_kind"]["mtp"]["offered"] for r in mine)
    acc = sum(r["drafts_by_kind"]["mtp"]["accepted"] for r in mine)
    toks = sum(r["output_tokens"] for r in mine)
    dms = sum(r["decode_ms"] for r in mine)
    rates = sorted(r["decode_tok_s"] for r in mine)
    out = {"label": label, "requests": len(mine), "foreign_requests": extra,
           "mtp_offered": off, "mtp_accepted": acc,
           "mtp_accept_rate": round(acc / off, 4) if off else None,
           "lookup_offered": lk_off, "lookup_accepted": lk_acc,
           "output_tokens": toks, "decode_tok_s_pooled": round(toks / (dms / 1000), 1),
           "decode_tok_s_median": rates[len(rates) // 2],
           "vram_mib": round(st["hardware"]["gpu_mem_used"] / 2**20)}
    print(json.dumps(out))
    json.dump(out, open(f"mtp-ab-{label}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
