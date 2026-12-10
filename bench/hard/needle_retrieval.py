"""12-needle test, retrieval-first: same haystack as the 10/12 run, but the codes are
found by the /search service on the OCR bridge and only the shortlist reaches the model.

Baseline to beat: 10/12 codes, 308,534 prompt tokens, 81 s, all 12 dumped in context.
"""
import glob
import json
import os
import re
import sys
import time
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attribution import attribution_of, record  # noqa: E402

MODEL_URL = "http://127.0.0.1:18451/v1/chat/completions"
SEARCH_URL = "http://192.168.1.102:8791/search"
MODEL = "qwen4-35b-a3b-darkfrost-1m"
N_CODES = 12


def haystack(chars):
    parts, total = [], 0
    for path in sorted(glob.glob("/home/strata-qwen4/docs/*.md")):
        t = open(path, encoding="utf-8", errors="replace").read()
        parts.append(t)
        total += len(t)
        if total >= chars:
            break
    body = "".join(parts)
    if len(body) < chars:
        for path in sorted(glob.glob("/home/strata-qwen4/terminal/**/*.py", recursive=True)):
            body += open(path, encoding="utf-8", errors="replace").read()
            if len(body) >= chars:
                break
    return body[:chars]


def plant(body, n=N_CODES):
    codes = ["CODE-%s" % uuid.uuid4().hex[:6].upper() for _ in range(n)]
    step = len(body) // n
    out = []
    for i, c in enumerate(codes):
        a, b = i * step, min(len(body), (i + 1) * step)
        mid = body.rfind("\n", a, b) if b - a > 2000 else a
        mid = mid if mid > a else a + (b - a) // 2
        out.append(body[a:mid] + "\n\n[AUDIT LINE %d] reference %s applies to this section.\n" % (i + 1, c) + body[mid:b])
    return "".join(out), codes


def post(url, payload, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


body = haystack(1_000_000)
hay, codes = plant(body)
print("haystack chars: %d, codes: %d" % (len(hay), len(codes)), flush=True)

t0 = time.time()
sr = post(SEARCH_URL, {"text": hay, "query": "CODE-[A-Z0-9]{6}", "mode": "regex", "k": 12,
                       "chunk_chars": 1500, "ignore_case": False}, timeout=300)
search_s = time.time() - t0
print("search: mode=%s hits=%s chunks=%s shortlist_chars=%s in %.2fs" %
      (sr.get("mode"), sr.get("hits"), sr.get("chunks_returned"), sr.get("shortlist_chars"), search_s), flush=True)

shortlist = sr["text"]
q = (shortlist + "\n\nList every CODE-XXXXXX reference you saw in the retrieved excerpts above. "
                 "Output them as a plain comma separated list, nothing else.")

t0 = time.time()
r = post(MODEL_URL, {"model": MODEL, "messages": [{"role": "user", "content": q}],
                     "max_tokens": 400, "temperature": 0.0,
                     "chat_template_kwargs": {"enable_thinking": False}})
gen_s = time.time() - t0
record(r)
txt = r["choices"][0]["message"].get("content") or ""
u = r.get("usage", {})
found = set(re.findall(r"CODE-[A-Z0-9]{6}", txt))
hit = [c for c in codes if c in found]
missing = [c for c in codes if c not in found]

res = {"n_codes": N_CODES, "recovered": len(hit), "recall_pct": round(100.0 * len(hit) / N_CODES, 1),
       "missing": missing, "search_secs": round(search_s, 2), "model_secs": round(gen_s, 1),
       "total_secs": round(search_s + gen_s, 1), "prompt_tokens": u.get("prompt_tokens"),
       "shortlist_chars": len(shortlist), "hits": sr.get("hits"), "mode": sr.get("mode"),
       "baseline": {"recovered": 10, "prompt_tokens": 308534, "secs": 81}}
res["model"] = MODEL
res["attribution"] = attribution_of(MODEL)
res["served_models"] = res["attribution"]["served_models"]
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open("/home/qwen4-uncensored/bench/needle_retrieval.json", "w"), indent=1)
