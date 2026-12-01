#!/bin/bash
# Serve a hybrid Qwen3.5-family GGUF on one card with vLLM, thinking left ON.
#
# Everything here is a parameter because the same script drives two very different
# cards. The flags that are NOT optional are the two parsers: without a reasoning
# parser the model's thinking is glued onto `content`, and without a tool-call
# parser a tools request returns prose instead of tool_calls, which silently breaks
# every agent loop that expects structured calls.
#
# Sizing: run bench/gguf_geometry.py first. Hybrid models keep a cache in only the
# full-attention layers (16 of 64 on this family), so 262k costs ~4 GiB at nvfp4
# rather than the ~16 GiB a dense model of the same size would need. If vLLM
# refuses with "KV cache is needed, which is larger than the available KV cache
# memory", the answer is a smaller window, a smaller KV dtype, or freeing another
# tenant of the card - not a bigger util value.
#
# Usage:
#   MODEL=/models/27b TOKENIZER=/models/27b-tok PORT=8082 ./vllm-hybrid-serve.sh
set -euo pipefail

MODEL=${MODEL:?set MODEL to the .gguf or HF directory}
TOKENIZER=${TOKENIZER:-$MODEL}      # for GGUF: a dir whose config.json matches the weights
SERVED=${SERVED:-local-model}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8082}
MAX_LEN=${MAX_LEN:-262144}
KV_DTYPE=${KV_DTYPE:-nvfp4}
UTIL=${UTIL:-0.95}
SEQS=${SEQS:-8}
BATCHED=${BATCHED:-2048}
VLLM=${VLLM:-vllm}

# --- workarounds for hosts without sudo (drop these if the box is clean) --------
# 1) torchaudio built for a different CUDA than torch raises at import, which kills
#    every start for a text-only model. A shadow module earlier on PYTHONPATH
#    avoids touching the root-owned venv.
# export PYTHONPATH=/path/to/shadow:$PYTHONPATH
# 2) Triton JIT-compiles its driver helper with gcc and needs Python.h, which ships
#    in python3-devel. Point the compiler at copied headers if the package cannot
#    be installed.
# export CPATH=/path/to/pyheaders/python3.12${CPATH:+:$CPATH}

exec "$VLLM" serve "$MODEL" \
  --served-model-name "$SERVED" \
  --tokenizer "$TOKENIZER" \
  --host "$HOST" --port "$PORT" \
  --kv-cache-dtype "$KV_DTYPE" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$SEQS" \
  --gpu-memory-utilization "$UTIL" \
  --max-num-batched-tokens "$BATCHED" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --trust-remote-code
