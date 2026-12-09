#!/usr/bin/env bash
# Prefix caching A/B on a live vLLM lane: same requests, one flag different.
#
# This answers "is the cache engaged, and does it help on repeated prefixes". It does NOT answer
# "where should the volatile part of my prompt go" - that experiment already exists and is better:
#   comms-lane/vllm_prefix_cache_probe.py
#     stable prompt 95.8% block hit / 0.035 s
#     timestamp at the FRONT 0.0% / 0.055 s   (+56% wall)
#     timestamp at the BACK  88.4% / 0.039 s
# Note that probe's warning: vllm:prefix_cache_queries_total counts BLOCKS, not requests.
#
# Usage: bash prefix_cache_ab.sh [model]     (needs a vLLM venv on PATH)
set -uo pipefail
MODEL="${1:-facebook/opt-125m}"
# expects an activated vLLM environment; set VENV=/path/to/venv to activate one here
if [ -n "${VENV:-}" ]; then . "$VENV/bin/activate"; fi
export OMP_NUM_THREADS=12
PORT=8011

run_arm () {           # $1=label  $2...=extra serve flags
  local label=$1; shift
  echo "=================== ARM: $label ($*) ==================="
  pkill -f "vllm serve $MODEL" 2>/dev/null; sleep 2
  rm -f /tmp/arm_$label.log
  vllm serve "$MODEL" --port $PORT --max-model-len 2048 --gpu-memory-utilization 0.45 \
    --kv-cache-metrics --kv-cache-metrics-sample 1.0 \
    --disable-log-requests "$@" > /tmp/arm_$label.log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do
    curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 $pid 2>/dev/null || { echo "SERVER DIED"; tail -20 /tmp/arm_$label.log; return 1; }
    sleep 2
  done
  python - "$PORT" "$label" "$MODEL" <<'PY'
import json, sys, time, urllib.request, statistics
port, label, MODEL = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"
def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:400].decode(errors="replace"))
        raise
    return time.perf_counter() - t0
def metrics():
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        return r.read().decode()

# opt-125m has max_position_embeddings 2048; ~22 tokens per repeat, 75 repeats ~= 1.65k
filler = ("The quick brown fox jumps over the lazy dog and then keeps running through the field. " * 75)
shared = "Summarize the following text in one word:\n" + filler
uniq = [f"Summarize item {i} in one word:\n" + filler for i in range(4)]

# report the REAL token count instead of trusting the estimate
def count_tokens(prompt):
    req = urllib.request.Request(base + "/tokenize",
                                 data=json.dumps({"model": MODEL, "prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["count"]
n_tok = count_tokens(shared)
print(f"[arm {label}] prompt = {n_tok} tokens")
if n_tok + 2 > 2048:
    raise SystemExit(f"prompt {n_tok} + max_tokens does not fit the 2048 window")

# warm both paths once so we measure steady state, not first-touch
post("/v1/completions", {"model": MODEL, "prompt": shared, "max_tokens": 1})
m0 = metrics()

t_shared = []
for _ in range(4):
    t_shared.append(post("/v1/completions",
                         {"model": MODEL, "prompt": shared, "max_tokens": 1, "temperature": 0}))
t_uniq = []
for p in uniq:
    t_uniq.append(post("/v1/completions",
                       {"model": MODEL, "prompt": p, "max_tokens": 1, "temperature": 0}))

m1 = metrics()
def series(text, needle):
    out = {}
    for line in text.splitlines():
        if line.startswith("vllm:") and needle in line and not line.startswith("#"):
            out[line.split("{")[0]] = line.rsplit(" ", 1)[-1]
    return out
s0, s1 = series(m0, "cache"), series(m1, "cache")
keep = lambda k: k.endswith("_total") and "config" not in k
hits = {k: {"before": s0.get(k), "after": v} for k, v in s1.items() if keep(k)}
print(json.dumps({
  "label": label,
  "shared_prefix_ms_mean": round(statistics.mean(t_shared) * 1000, 1),
  "unique_prefix_ms_mean": round(statistics.mean(t_uniq) * 1000, 1),
  "shared_ms_all": [round(x * 1000, 1) for x in t_shared],
  "unique_ms_all": [round(x * 1000, 1) for x in t_uniq],
  "prefix_cache_series_before_after": hits,
}, indent=2))
PY
  pkill -f "vllm serve $MODEL" 2>/dev/null; sleep 2
}

run_arm cache_on
run_arm cache_off --no-enable-prefix-caching
echo "M1 DONE"
