#!/bin/bash
# Toggle the 5090 between the production vLLM lane (:8081 q27b-ultra-q6) and Qwen4 (:8090).
#   /home/qwen4-serve.sh heretic   -> Heretic IQ3_XXS, fully on GPU, 262144 ctx  (~195 tok/s decode)
#   /home/qwen4-serve.sh base      -> base UD-Q4_K_M with --cpu-moe, 262144 ctx   (~45 tok/s)
#   /home/restore-vllm-5090.sh     -> back to production
set -u
MODE="${1:-heretic}"

stop() {
  for port in 8081 8090; do
    P=$(ss -ltnp 2>/dev/null | grep ":$port" | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
    [ -n "${P:-}" ] && kill "$P" 2>/dev/null && echo "stopped :$port pid=$P"
  done
  sleep 6
}

case "$MODE" in
  heretic)
    stop
    setsid nohup /home/llama-new/build/bin/llama-server \
      -m /home/models/qwen4-heretic/Qwen4-35B-A3B-Heretic-IQ3_XXS.gguf \
      -a qwen4-heretic --host 0.0.0.0 --port 8090 \
      -c 262144 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 12 -b 2048 -ub 512 --jinja \
      > /home/logs/q4-heretic-serve.log 2>&1 < /dev/null &
    echo "serving qwen4-heretic on :8090 (ctx 262144)"
    ;;
  base)
    stop
    setsid nohup /home/llama-new/build/bin/llama-server \
      -m /home/models/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
      -a qwen4-35b-a3b --host 0.0.0.0 --port 8090 \
      -c 262144 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -cmoe -np 1 -t 12 -b 2048 -ub 512 --jinja \
      > /home/logs/q4-serve.log 2>&1 < /dev/null &
    echo "serving qwen4 base on :8090 (ctx 262144, cpu-moe)"
    ;;
  *)
    echo "usage: $0 {heretic|base}" >&2; exit 2
    ;;
esac
for i in $(seq 1 30); do
  sleep 5
  code=$(curl -s -o /dev/null -m 4 -w '%{http_code}' http://127.0.0.1:8090/v1/models)
  [ "$code" = "200" ] && { echo "ready (http=200)"; break; }
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
