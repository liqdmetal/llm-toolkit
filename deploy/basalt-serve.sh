#!/bin/bash
# Trial: serve Qwen4-35B-A3B from a .basalt pack on the 5090 with the basalt engine.
# NOT a production lane. Written 2026-12-05 from the model card and the engine's
# README; it has never been run. See docs/basalt-trial.md before using it.
#
#   /home/basalt-serve.sh preflight   # checks only: touches nothing
#   /home/basalt-serve.sh start       # stops :8081 and :8090, serves basalt on 127.0.0.1:8084
#   /home/basalt-serve.sh stop        # stops basalt; bring the lane back with restore-vllm-5090.sh
set -u
BASALT_DIR="${BASALT_DIR:-/home/basalt}"
PACK="${BASALT_PACK:-/home/models/qwen4-basalt/Qwen4-35B-A3B-Parasyte.basalt}"
PACK_SHA256="${BASALT_PACK_SHA256:-}"          # the SHA-256 published on the model card; required
CTX="${BASALT_CTX:-262144}"                    # same window as the llama.cpp Qwen4 profile, so the arms compare
PORT=8084
LOG=/home/logs/basalt-serve.log

pid_on() { ss -ltnp 2>/dev/null | grep ":$1 " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2; }

preflight() {
  local bad=0
  [ -x "$BASALT_DIR/bin/basalt" ] || { echo "[OPEN] no built engine at $BASALT_DIR/bin/basalt"; bad=1; }
  [ -f "$PACK" ] || { echo "[OPEN] no pack at $PACK"; bad=1; }
  [ -n "$PACK_SHA256" ] || { echo "[OPEN] BASALT_PACK_SHA256 is not set: copy it from the model card"; bad=1; }
  if [ -f "$PACK" ] && [ -n "$PACK_SHA256" ]; then
    have=$(sha256sum "$PACK" | cut -d' ' -f1)
    [ "$have" = "$PACK_SHA256" ] && echo "[FACT] pack checksum matches" || { echo "[OPEN] pack checksum is $have, card says $PACK_SHA256"; bad=1; }
  fi
  # The card keeps a ~20.5 GB table in system RAM, plus whatever experts miss VRAM.
  # Measured while the production lane is still up, so it understates what the trial
  # will have: stopping vLLM frees its host memory. Below 24 GB even then is a stop;
  # start() checks again after the lane is down.
  free_gb=$(free -g | awk '/^Mem:/{print $7}')
  echo "note: ${free_gb:-?} GB RAM available with the current lane up (checked again after it stops)"
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
  [ "$cap" = "12.0" ] && echo "[FACT] GPU compute capability 12.0" || { echo "[OPEN] GPU compute capability is '${cap:-unknown}', engine wants 12.0"; bad=1; }
  for port in 8081 8090; do p=$(pid_on $port); [ -n "${p:-}" ] && echo "note: :$port is serving (pid $p) and start will stop it"; done
  return $bad
}

case "${1:-}" in
  preflight) preflight ;;
  start)
    preflight || { echo "preflight has open lines; not starting"; exit 1; }
    for port in 8081 8090 $PORT; do p=$(pid_on $port); [ -n "${p:-}" ] && kill "$p" 2>/dev/null && echo "stopped :$port pid=$p"; done
    sleep 6
    free_gb=$(free -g | awk '/^Mem:/{print $7}')
    if [ "${free_gb:-0}" -lt 24 ]; then
      echo "[OPEN] ${free_gb:-?} GB RAM available with the lane down; the pack keeps about 20.5 GB in RAM. Not starting."
      echo "restore the lane with /home/restore-vllm-5090.sh"; exit 1
    fi
    echo "[FACT] ${free_gb} GB RAM available with the lane down"
    cd "$BASALT_DIR" || exit 1
    # Bound to 127.0.0.1 on purpose: the engine has no auth unless --api-key is given. Reach it over an ssh tunnel.
    setsid nohup bin/basalt serve --model "$PACK" --host 127.0.0.1 --port $PORT --max-context "$CTX" \
      > "$LOG" 2>&1 < /dev/null &
    echo "starting basalt on 127.0.0.1:$PORT (ctx $CTX); log $LOG"
    for i in $(seq 1 60); do curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "up after ${i}0 s"; exit 0; }; sleep 10; done
    echo "not answering after 10 minutes; last log lines:"; tail -20 "$LOG"; exit 1 ;;
  stop)
    p=$(pid_on $PORT); [ -n "${p:-}" ] && kill "$p" && echo "stopped basalt pid=$p" || echo "basalt was not serving"
    echo "bring the production lane back with /home/restore-vllm-5090.sh" ;;
  *) echo "usage: $0 {preflight|start|stop}" >&2; exit 2 ;;
esac
