#!/bin/bash
# Start the 5090 lane with a given config, health-gate it, run the bench suite against
# it, and print the engine's own lines about cache and VRAM. Does NOT restore: the
# caller decides, so a failing trial cannot silently leave production broken.
set -u
CFG=$1; TAG=$2; shift 2
OUT=/home/qwen4-bench/trials
mkdir -p "$OUT"

pkill -f "serve.server --engine strata" 2>/dev/null
for _ in $(seq 1 40); do
  pgrep -f "serve.server --engine strata" >/dev/null || break
  sleep 1
done

echo "== starting $CFG"
( cd /home/strata-qwen4/terminal && PYTHONPATH=. setsid nohup /home/qwen4-venv/bin/python -m serve.server \
    --engine strata --config "$CFG" --port 18451 < /dev/null > "$OUT/serve-$TAG.out" 2>&1 & )

code=000
for _ in $(seq 1 140); do
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18451/v1/models)
  [ "$code" = "200" ] && break
  sleep 3
done
if [ "$code" != "200" ]; then
  echo "== START FAILED (http $code)"
  tail -12 "$OUT/serve-$TAG.out" 2>/dev/null
  exit 1
fi

MODEL=$(python3 -c "import json;print(json.load(open('$CFG'))['model_name'])")
LOG=$(python3 -c "import json;print(json.load(open('$CFG'))['log'])")
echo "== up: model $MODEL"
nvidia-smi --query-gpu=memory.used,memory.total,power.draw --format=csv,noheader
grep -m1 -E "expert cache|batch|slots" "$LOG" 2>/dev/null | tail -2
free -g | sed -n 2p

python3 /home/qwen4-bench/qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 \
  --model "$MODEL" "$@" 2>&1 | grep -E '"test"|error'
