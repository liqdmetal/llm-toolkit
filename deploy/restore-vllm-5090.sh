#!/bin/bash
# q27b-ultra-q6 vLLM lane, restored with correct quoting (JSON args single-quoted)
[ -f /root/.vllm-lane.env ] && set -a && . /root/.vllm-lane.env && set +a
cd /root || exit 1
exec /home/vllm-speedtest-20261128/bin/python -m vllm.entrypoints.openai.api_server \
  --model /home/models/ultra-q6-ar/ultra-q6-bf16-w4g128/ \
  --served-model-name q27b-ultra-q6 \
  --tokenizer /home/models/q27b-fast \
  --host 0.0.0.0 --port 8081 \
  --max-model-len 262144 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype nvfp4 \
  --gdn-prefill-backend cutedsl \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32],"cudagraph_mode":"FULL_DECODE_ONLY"}'
