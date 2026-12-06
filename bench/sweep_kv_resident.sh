#!/bin/bash
# Sweep --kv-resident on the 5090 Q4_K_XL lane, measure decode at 4 contexts,
# then restore the production value. Every step is logged; a failed start is recorded,
# not fatal.
set -u
CFG_SRC=/home/qwen4-uncensored/strata-1m-q4kxl-opt.json
BASE=/home/qwen4-bench/sweep
mkdir -p "$BASE"

stop_serve() {
  pkill -f "serve.server --engine strata" 2>/dev/null
  for _ in $(seq 1 40); do
    pgrep -f "serve.server --engine strata" >/dev/null || return 0
    sleep 1
  done
  pkill -9 -f "serve.server --engine strata" 2>/dev/null
  sleep 2
}

write_cfg() {  # $1 = resident cells
  python3 - "$1" <<'PY'
import json, sys
res = int(sys.argv[1])
d = json.load(open("/home/qwen4-uncensored/strata-1m-q4kxl-opt.json"))
a = d["args"]
a[a.index("--kv-resident") + 1] = str(res)
d["log"] = "/home/qwen4-uncensored/strata-res-%d.log" % res
json.dump(d, open("/home/qwen4-bench/cfg-%d.json" % res, "w"), indent=1)
print("wrote", "/home/qwen4-bench/cfg-%d.json" % res)
PY
}

start_serve() {  # $1 = resident cells; returns 1 if it never answers
  write_cfg "$1"
  ( cd /home/strata-qwen4/terminal && PYTHONPATH=. setsid nohup /home/qwen4-venv/bin/python -m serve.server \
      --engine strata --config "/home/qwen4-bench/cfg-$1.json" --port 18451 \
      < /dev/null > "$BASE/serve-$1.out" 2>&1 & )
  for _ in $(seq 1 140); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18451/v1/models)
    [ "$code" = "200" ] && return 0
    sleep 3
  done
  return 1
}

for RES in "$@"; do
  echo "=== resident $RES: stopping"
  stop_serve
  echo "=== resident $RES: starting"
  if start_serve "$RES"; then
    sleep 5
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "=== resident $RES: up, VRAM ${VRAM} MiB"
    grep -m1 "expert cache 10240\|expert cache" "/home/qwen4-uncensored/strata-res-$RES.log" 2>/dev/null | tail -1
    python3 /home/qwen4-bench/qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 \
      --model qwen4-35b-a3b-1m-q4kxl --suite quick --only decode \
      --out "$BASE/decode-$RES.json" 2>&1 | grep -E '"test": "decode"'
  else
    echo "=== resident $RES: FAILED TO START (see $BASE/serve-$RES.out)"
    tail -5 "$BASE/serve-$RES.out" 2>/dev/null
  fi
done

echo "=== restoring 786432"
stop_serve
start_serve 786432 && echo "=== restored" || echo "=== RESTORE FAILED"
curl -s -m 5 -o /dev/null -w "final:%{http_code}\n" http://127.0.0.1:18451/v1/models
