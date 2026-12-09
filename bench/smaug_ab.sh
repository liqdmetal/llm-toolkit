#!/bin/bash
# A/B: run the same 504 stratified MMLU-Pro items against the Smaug abliterated lane.
# Takes the 5090 lane down for the duration and ALWAYS restores it, even if the bench fails.
set -u
BENCH=/home/qwen4-uncensored/bench
PY=/home/qwen4-venv/bin/python
LOG=$BENCH/smaug_ab.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

restore() {
  say "restoring Dark-Frost lane"
  [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null
  sleep 5
  systemctl start strata-qwen4-1m
  for i in $(seq 1 40); do
    c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18451/v1/models)
    [ "$c" = "200" ] && { say "lane restored (http $c)"; return 0; }
    sleep 10
  done
  say "WARNING lane did not come back after restore"
}
trap restore EXIT

say "stopping Dark-Frost lane"
systemctl stop strata-qwen4-1m
sleep 8

say "starting Smaug lane (cvec stripped)"
cd /home/strata-upstream/src/terminal || exit 1
export PYTHONPATH=.
setsid nohup "$PY" -m serve.server --engine strata \
  --config /home/qwen4-uncensored/strata-1m-smaug-nocvec.json --port 18451 \
  >> /home/qwen4-uncensored/smaug-bench.log 2>&1 &
SERVE_PID=$!
say "serve pid $SERVE_PID"

for i in $(seq 1 60); do
  c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18451/v1/models)
  [ "$c" = "200" ] && break
  sleep 10
done
say "smaug http=$c"
[ "$c" = "200" ] || exit 1

MODEL=qwen4-35b-a3b-smaug-1m \
CKPT=$BENCH/mmlu_smaug.jsonl \
OUT=$BENCH/mmlu_smaug.json \
TEMP=0 TOPP=1 \
"$PY" -u "$BENCH/mmlu_8k_slice.py" >> "$BENCH/mmlu_smaug.log" 2>&1

say "smaug bench done: $(python3 -c 'import json;d=json.load(open("/home/qwen4-uncensored/bench/mmlu_smaug.json"));print(d["correct"],"/",d["total"],"=",d["accuracy"])' 2>/dev/null)"
