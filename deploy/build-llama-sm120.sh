#!/usr/bin/env bash
# Build the tested 5090 llama-server from a local ggml-org/llama.cpp checkout.
# Usage: bash build-llama-sm120.sh /path/to/llama.cpp /path/to/new-build-directory
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'usage: build-llama-sm120.sh SOURCE_CHECKOUT NEW_BUILD_DIRECTORY' >&2
    exit 2
fi

revision=8e23278c7c36f4429fb237467d50e2935a91e655
source_checkout=$(cd -- "$1" && pwd)
git -C "$source_checkout" cat-file -e "${revision}^{commit}"
mkdir -- "$2"
build_root=$(cd -- "$2" && pwd)
git clone --local --no-checkout --no-tags -- "$source_checkout" "$build_root/src"
git -C "$build_root/src" checkout --detach "$revision"

cmake -S "$build_root/src" -B "$build_root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a-real \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$build_root/build" --target llama-server --parallel "${BUILD_JOBS:-3}"
cd -- "$build_root"
CUDA_VISIBLE_DEVICES='' build/bin/llama-server --version > version.txt 2>&1
CUDA_VISIBLE_DEVICES='' build/bin/llama-server --help > help.txt 2>&1
sha256sum build/bin/llama-server > binary.sha256
cat version.txt binary.sha256
