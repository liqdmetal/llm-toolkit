# Serving a hybrid GGUF with vLLM

For the 5090's 27B model, see [measured speculative-decoding profiles and build instructions](5090-speculation.md).
For Qwen4-35B-A3B on the same card — two GGUF profiles, a 262k window, and the
measured decode rates — see [5090-qwen4-heretic.md](5090-qwen4-heretic.md)
(`qwen4-serve.sh` / `restore-vllm-5090.sh` toggle the card between them).

Four failures cost hours on a two-card lab. Each one looks like a different bug and
three of them are the same shape: the server cannot see something it needs and says
so in a place far from the cause.

## 1. `size mismatch, got input (4096), mat (4096x5120), vec (0)`

vLLM reads the architecture from the `--tokenizer` directory's `config.json`, not
from the GGUF. Point it at a config describing a different model and the weights
cannot be bound.

Fix: give the GGUF a tokenizer directory whose `config.json` matches it — layer
count and `layer_types` in particular. Everything else in this family (hidden size,
heads, KV heads, head dim, SSM parameters) is shared across sizes, so cloning the
bigger model's directory and editing those two fields is enough. `bench/gguf_geometry.py`
prints the exact values to write.

## 2. `To serve at least one request with the model's max seq len (N), (X GiB KV cache is needed, which is larger than the available KV cache memory (Y GiB))`

Do the arithmetic before the boot, not after:

    python bench/gguf_geometry.py model.gguf

Hybrid models cache only their full-attention layers, so a 27B with
`full_attention_interval 4` needs ~16 KiB/token at 4-bit KV, not the ~100 KiB a
dense model would. The levers, in order of cost: a smaller KV dtype, a smaller
window, fewer slots, or freeing another GPU tenant. Raising
`--gpu-memory-utilization` cannot create memory that a co-tenant already holds —
on the 24 GB card here, a 1.9 GiB service on the same GPU was the entire
difference between a 262,144 window and a 160,000 one.

## 3. `torchaudio` aborts the start with a CUDA version complaint

torchaudio is built against a specific CUDA version and raises at import when torch
reports a different one. transformers imports it from `audio_utils`, so a text-only
model dies before loading.

Fix without root: put a shadow `torchaudio.py` earlier on `PYTHONPATH`. Nothing in a
text serve calls the audio helpers, so any real call can raise a clear error.

## 4. `fatal error: Python.h: No such file or directory` from `triton/backends/nvidia/driver.c`

Triton JIT-compiles a small C helper with the system compiler and needs the Python
headers, which ship in `python3-devel`. On a host without sudo, copy the headers
from another machine of the same Python minor version and point the compiler at
them:

    export CPATH=/path/to/pyheaders/python3.12${CPATH:+:$CPATH}

## 5. Thinking that eats the answer, or vanishes

`--reasoning-parser qwen3` keeps the reasoning out of `content`; without it the
whole deliberation arrives as the answer and every downstream parser breaks.
Check the field name on your vLLM version — 0.34 emits `message.reasoning`, older
builds emit `reasoning_content`, and a client reading the wrong one sees "no
thinking" when the model is in fact thinking. Reasoning tokens are billed and can
consume the whole budget: a hard prompt at `max_tokens 300` returned
`finish_reason: length` with 300 reasoning tokens and `content: null`.
