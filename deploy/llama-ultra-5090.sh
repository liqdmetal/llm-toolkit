#!/usr/bin/env bash
# Run a measured 32K GGUF profile on a loopback port. The caller owns the GPU.
# Override the artifacts with LLAMA_BINARY, LLAMA_MODEL and LLAMA_DRAFT.
set -euo pipefail
set +x

if (( $# != 1 )); then
    echo "Usage: $0 baseline|mtp1|ngram4|dflash7" >&2
    exit 2
fi

build_dir=/home/llm-lab-builds/llamacpp-sm120-8e23278-prtov0tn
case "$1" in
    baseline) spec_args=(--spec-type none) ;;
    mtp1) spec_args=(--spec-type draft-mtp --spec-draft-n-max 1) ;;
    ngram4)
        spec_args=(--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 4)
        ;;
    dflash7)
        draft=${LLAMA_DRAFT:-$build_dir/Qwen3.8-27B-DFlash2-Q4_K_M.gguf}
        spec_args=(--spec-type draft-dflash2 --spec-draft-model "$draft" --spec-draft-n-max 7)
        ;;
    *) echo "Unknown 5090 profile: $1" >&2; exit 2 ;;
esac

if [[ -z ${LLAMA_API_KEY:-} ]]; then
    if [[ -n ${VLLM_API_KEY:-} ]]; then
        LLAMA_API_KEY=$VLLM_API_KEY
    else
        key_file=${LLAMA_API_KEY_FILE:-${VLLM_API_KEY_FILE:-/etc/llama-5090.keys}}
        if [[ ! -r $key_file ]]; then
            echo "Supply LLAMA_API_KEY, VLLM_API_KEY or a readable key file." >&2
            exit 1
        fi
        LLAMA_API_KEY=$(<"$key_file")
        : "${LLAMA_API_KEY:?The API key file is empty}"
    fi
fi
export LLAMA_API_KEY

exec "${LLAMA_BINARY:-$build_dir/build/bin/llama-server}" \
    --model "${LLAMA_MODEL:-/home/models/ultra-q6/Qwen3.8-27B-Ultimate-Heretic-Uncn-Turbo-Brilli-50x-AGI-NEO-MTP-Q6_K.gguf}" \
    --alias "${LLAMA_SERVED_NAME:-q27b-ultra-q6}" --host 127.0.0.1 --port "${LLAMA_PORT:-18091}" \
    --ctx-size 32768 --parallel 4 --gpu-layers 99 --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 --jinja --reasoning off --metrics \
    "${spec_args[@]}"
