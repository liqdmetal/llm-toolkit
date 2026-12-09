"""Decode at depth for one sweep point: cold prompts at ~33k / 131k / 262k tokens.

usage: ctx_decode.py <label>     (5090; needs the fixed suite in /home/upstream-test/suite_new)
"""
import json, sys, urllib.request
sys.path.insert(0, "/home/upstream-test/suite_new")
import qwen4_bench_suite as B

URL, MODEL = "http://127.0.0.1:18451/v1", "qwen4-35b-a3b-darkfrost-1m"
rows = []
for ctx in (32768, 131072, 262144):
    r = B.t_decode(URL, MODEL, ctx)
    rows.append({k: r.get(k) for k in ("prompt_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s", "error")})
m = json.load(urllib.request.urlopen("http://127.0.0.1:18451/metrics", timeout=30))
out = {"label": sys.argv[1], "rows": rows, "expert_slots": m["engine"]["expert_slots"],
       "kv_resident": m["engine"]["kv_resident"], "vram_mib": m["hardware"]["gpu_mem_used"] // 2**20}
print(json.dumps(out))
json.dump(out, open("/home/upstream-test/ctx-decode-%s.json" % sys.argv[1], "w"), indent=1)
