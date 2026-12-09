#!/usr/bin/env bash
# M1: prefix caching A/B on a live vLLM lane.  Same requests, one flag different.
# Usage: wsl -d Ubuntu-24.04 -- bash /mnt/c/inference-lab/m1_kv.sh [model]
set -uo pipefail
MODEL="${1:-facebook/opt-125m}"
cd "$HOME/inference-lab"; . .venv/bin/activate
export OMP_NUM_THREADS=12
PORT=8011

run_arm () {           # $1=label  $2...=extra serve flags
  local label=$1; shift
  echo "=================== ARM: $label ($*) ==================="
  pkill -f "vllm serve $MODEL" 2>/dev/null; sleep 2
  rm -f /tmp/arm_$label.log
  vllm serve "$MODEL" --port $PORT --max-model-len 2048 --gpu-memory-utilization 0.45 \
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
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()
    return time.perf_counter() - t0
def metrics():
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        return r.read().decode()

filler = ("The quick brown fox jumps over the lazy dog and then keeps running through the field. " * 120)
shared = "Summarize the following text in one word:\n" + filler
uniq = [f"Summarize item {i} in one word:\n" + filler for i in range(4)]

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
hits = {k: (m0.get(k), v) for k, v in series(m1, "prefix_cache").items()}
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
