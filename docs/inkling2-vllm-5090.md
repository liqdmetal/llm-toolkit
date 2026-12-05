# Inkling 2 Mini on one 5090: it runs, and the context is 6k

2026-12-05. `thinkingmachines/Inkling-2-Mini` (26B MoE, 3.5B active, 1M max context)
served under vLLM nightly on the 32 GB card. The model loads and answers; the
context is not 1M, and the reason is the KV allocator, not the weights.

## What it takes

- vLLM **0.35.0rc1.dev290+gf8d351340** (`min_vllm_version: 0.35.0`; 0.34.0 has no
  `Inkling2LoopForConditionalGeneration` at all). Installed to `/home/vllm-nightly`
  so the patched 0.34.0 lane keeps its Qwen3.5 package, `_deepselect_C.abi3.so`
  and Q3 plugins.
- Weights: `thinkingmachines/Inkling-2-Mini`, 19.53 GB safetensors (nvfp4 variant)
  plus `mtp.safetensors` 0.64 GB (the DSpark drafter). Public, ungated.
- **`--kv-cache-dtype nvfp4` is rejected:** `Inkling2 KV cache dtype must be one of
  ('auto', 'bfloat16', 'float16', 'fp8', 'fp8_e4m3')`. Use fp8.
- sm_120 is fine — vLLM's `csrc/inkling2` build sets `SM120_ARCHS 12.0a 12.1a`
  (12.8: `12.0a 12.1a`, 13.0: `12.0f`), which is why the recipe's hardware list
  omitting consumer Blackwell does not matter here.

## The KV number that decides everything

vLLM's own arithmetic, from the two refusals and the successful start:

| window | KV demanded | available |
|---:|---:|---:|
| 32,768 | 27.01 GiB | 7.81 GiB |
| 8,192 | 6.76 GiB | 5.76 GiB |
| 6,144 | fits | pool 6,963 tokens, 1.13x concurrency |

That is **~868 KiB per token at fp8** (27.01 GiB ÷ 32,768 = 884,736 B). Extrapolated:
1M tokens needs ~217 GiB of KV, so the 1M headline is datacenter memory, not one card.

Naive geometry says it should be far cheaper. The model is 24 layers, 8 KV heads,
head_dim 128, and **20 of 24 layers carry a 1024-token sliding window**
(`local_layer_ids`), i.e. only four global layers should scale with context:
~8 KiB/token at fp8. The measured 868 KiB/token is 100x that — it matches
`24 layers x 3 loop passes x 6 n_layers_per_attn_res_block x 8 heads x 128 x K+V`,
which is the full stack allocated at full context with the sliding window not
honoured in allocation. Worth an upstream report before anyone buys a bigger card
for this model.

## Measured throughput

256 completion tokens, 24-token prompt, temperature 0: **3.57 s wall (~72 tok/s)**,
`finish_reason: length` with all of it in `reasoning` — the Inkling reasoning parser
works and the Brilliance mode thinks before it answers, so budget tokens for it.

For scale on the same card: `q27b-ultra-q6` runs 85.7 tok/s at 262,144 context, and
the Qwen4-35B-A3B heretic GGUF on llama.cpp hit 195 tok/s at 262,144.

## Verdict

- Inkling 2 in vLLM on a 5090 is a **6k-context** model. Short agent turns only.
- If a long window matters, the GGUF path (DavidAU NEO, IQ4/Q4_K_M) under
  llama.cpp b13004+ is the only local option left — llama.cpp allocates the
  sliding window itself.
- The production lane was restored after the test: `q27b-ultra-q6`, 262,144,
  27,785 MiB resident.

## Reproducing

```bash
python3.12 -m venv /home/vllm-nightly
/home/vllm-nightly/bin/pip install --pre vllm \
  --extra-index-url https://wheels.vllm.ai/nightly \
  --extra-index-url https://download.pytorch.org/whl/cu130
KVD=fp8 CTX=6144 /home/inkling-serve.sh      # stops :8081/:8090, serves on :8090
/home/restore-vllm-5090.sh                    # back to production
```
