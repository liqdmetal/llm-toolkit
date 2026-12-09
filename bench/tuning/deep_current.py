"""Re-measure Hermes' deep-context rows on the current 5090 config (prefill auto, MTP e45bb95).

Cold decode at ~57k / ~219k / ~539k, then four concurrent ~108k requests. Every prompt opens
with a unique run tag (no conversation-cache reuse). Foreign traffic is counted from /metrics.
"""
import json, sys, threading, time, urllib.request
sys.path.insert(0, "/home/upstream-test/suite_new")
import qwen4_bench_suite as B

URL, MODEL = "http://127.0.0.1:18451/v1", "qwen4-35b-a3b-darkfrost-1m"


def reqs():
    return json.load(urllib.request.urlopen("http://127.0.0.1:18451/metrics", timeout=30))["totals"]["requests"]


def vram():
    return json.load(urllib.request.urlopen("http://127.0.0.1:18451/metrics", timeout=30))["hardware"]["gpu_mem_used"] // 2**20


out = {"decode": [], "concurrency": None}
for ctx in (57000, 219000, 539000):
    n0 = reqs()
    r = B.t_decode(URL, MODEL, ctx)
    r = {k: r.get(k) for k in ("prompt_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s", "error")}
    r["foreign_requests"] = reqs() - n0 - 1
    r["vram_mib"] = vram()
    print(json.dumps(r), flush=True)
    out["decode"].append(r)

res = [None] * 4
def one(i):
    res[i] = B.t_decode(URL, MODEL, 108000)
n0 = reqs(); t0 = time.time()
ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
wall = time.time() - t0
c = {"streams": 4, "wall_s": round(wall, 1), "foreign_requests": reqs() - n0 - 4,
     "prompt_tokens": [r.get("prompt_tokens") for r in res],
     "ttft_s": [round(r.get("ttft_s") or 0, 1) for r in res],
     "decode_tok_s": [r.get("decode_tok_s") for r in res], "vram_mib": vram()}
print(json.dumps(c), flush=True)
out["concurrency"] = c
json.dump(out, open("/home/upstream-test/deep-current.json", "w"), indent=1)
