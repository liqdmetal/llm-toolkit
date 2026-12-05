#!/usr/bin/env bash
# Matched 5090 profiles for the Ultra checkpoint. The caller owns GPU availability.
# Usage: VLLM_PORT=18091 ./vllm-ultra-5090.sh baseline|suffix-k1|suffix-k4
set -euo pipefail
set +x

spec_args=()
case "${1:-}" in
    baseline) ;;
    suffix-k1|suffix-k4)
        width=${1#suffix-k}
        spec_args=(
            --speculative-config "{\"method\":\"suffix\",\"num_speculative_tokens\":$width,\"suffix_decoding_corpus_tokens\":0}"
            --per-request-spec-decode-metrics summary
        )
        ;;
    *) echo "Usage: $0 baseline|suffix-k1|suffix-k4" >&2; exit 2 ;;
esac
if (( $# != 1 )); then
    echo "Expected exactly one profile name." >&2
    exit 2
fi

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/vllm-speedtest-20261128/runtime-cache}"
export TMPDIR="${TMPDIR:-$XDG_CACHE_HOME/tmp}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export PYTHONPATH="${VLLM_PLUGIN_PATHS-/home/qp-5090:/home/vllm-gguf-q3-split32-plugin}"
export VLLM_QUANTPACK_INT4_KV=0
if [[ -z ${VLLM_API_KEY:-} ]]; then
    key_file=${VLLM_API_KEY_FILE:-/etc/llama-5090.keys}
    if [[ ! -r $key_file ]]; then
        echo "Supply VLLM_API_KEY or a readable VLLM_API_KEY_FILE." >&2
        exit 1
    fi
    VLLM_API_KEY=$(<"$key_file")
    : "${VLLM_API_KEY:?The API key file is empty}"
    export VLLM_API_KEY
fi

exec "${VLLM_PYTHON:-/home/vllm-speedtest-20261128/bin/python}" -m vllm.entrypoints.openai.api_server \
    --model "${VLLM_MODEL:-/home/models/ultra-q6-ar/ultra-q6-bf16-w4g128/}" \
    --served-model-name "${VLLM_SERVED_NAME:-q27b-ultra-q6}" \
    --tokenizer "${VLLM_TOKENIZER:-/home/models/q27b-fast}" \
    --host "${VLLM_HOST:-127.0.0.1}" --port "${VLLM_PORT:-18091}" \
    --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.90 --kv-cache-dtype nvfp4 --gdn-prefill-backend cutedsl \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    "${spec_args[@]}"
