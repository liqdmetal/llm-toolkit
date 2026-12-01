# Post draft — Community tab, the hybrid 27B GGUF / quant repos

Title: **Serving this hybrid in vLLM at 262k: two working configs, the tokenizer trap, and the KV math**

---

If vLLM refuses a GGUF of this model with

```
RuntimeError: size mismatch, got input (4096), mat (4096x5120), vec (0)
```

the weights are fine. vLLM's GGUF path reads the architecture from the
`--tokenizer` directory's `config.json`, not from the GGUF header. Point it at a
sibling model's config — a 96-layer one, say — and 64-layer weights cannot be
bound, and the error names tensor shapes instead of the cause.

**Two configs that work**

Both are the same 27B hybrid, at 262,144, on consumer cards.

| | W4A16 safetensors | Q6_K GGUF |
|---|---|---|
| weights | 15 GB, compressed-tensors `pack-quantized` | 21 GB |
| card | 24 GB | 32 GB |
| KV dtype | `int4_per_token_head` | `nvfp4` |
| KV pool | **279,240 tokens** | **335,544 tokens** (1.28x) |
| VRAM | 22,330 MiB | 30,425 MiB |
| decode | 50.8 tok/s single stream | — |

The safetensors path needs no tricks: the repo ships a `config.json` vLLM can
read. The GGUF path needs a tokenizer directory whose `config.json` matches the
weights — layer count and `layer_types` are the fields that matter, the rest of
the family config is shared. Copy the tokenizer files next to it and pass
`--tokenizer /that/dir`.

**Why 262k fits on 24 GB**

64 layers, every fourth one full attention (`full_attention_interval 4`), so only
16 layers hold a KV cache: 16 layers × 4 KV heads × 2 × 256 head_dim = 32,768
elements per token. At 4-bit that is 16 KiB per token, about 18 KiB with the
per-token-head scales the engine actually allocates. A dense model of the same
size would be 4× that, and 262,144 tokens would need ~16 GiB — it would not fit.

Sizing a window from parameter count gets this wrong by four times in the wrong
direction, which is why people conclude 262k needs a 48 GB card.

**Find your own ceiling from the refusal**

The server tells you what it needs and what it had:

```
KV cache is needed (4.45 GiB) ... larger than available KV cache memory (2.51 GiB)
```

`max_len ≈ requested × available / needed`, rounded down to a multiple of 4096.
Recheck after changing anything else on the card: a process holding 1.9 GiB of
CUDA context was, exactly, the difference between a 160k and a 262k window here.

**Flags that matter**

```
--kv-cache-dtype nvfp4                  # or int4_per_token_head; nvfp4 is faster
--max-model-len 262144
--max-num-seqs 4                        # 8 on the larger card
--enforce-eager                         # graph capture costs ~2.7 GiB you wanted for KV
--gdn-prefill-backend triton            # hybrid models: the GDN prefill path
--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Without the reasoning parser the deliberation arrives as the answer. vLLM 0.34
puts it in `message.reasoning`; older builds use `reasoning_content`, so a client
reading the wrong field reports "no thinking" while the model thinks. To turn
thinking off server-side, `--default-chat-template-kwargs '{"enable_thinking":false}'`
— and note that a lane with that flag behaves differently from one without, which
is easy to forget when both sit behind the same client.

**Pick weights before you pick a KV dtype**

Same weights, KV dtype swapped (nvfp4 vs fp8): +0.11% perplexity, top-1 token
agreement 96.87%, KL 0.056. Weights swapped (IQ4_XS vs Q3_K): +8.41% perplexity,
top-1 85.4%, KL 0.406. The quant is the quality decision; the KV dtype is a
capacity knob.

**Four traps on a clean host**

- torchaudio built against a different CUDA aborts the serve at import, even for a
  text-only model. Shadow the module on `PYTHONPATH`.
- Triton JIT-compiles `driver.c` with gcc and needs `Python.h` from python3-devel.
- CUDA graph capture silently takes ~2.7 GiB; `--enforce-eager` returns it to KV.
- Killing the API server leaves `EngineCore` alive holding its VRAM. Kill the
  child too, or the next load fails with no visible cause.

`max_model_len` is a promise. Confirm it with a retrieval probe at depth — plant a
random string about 10% into a long filler prompt and ask for it back.

Scripts for the above: [gguf_geometry.py](https://github.com/liqdmetal/llm-toolkit/blob/master/bench/gguf_geometry.py) sizes a window from a GGUF header without downloading the tensors, [needle.py](https://github.com/liqdmetal/llm-toolkit/blob/master/bench/needle.py) is the depth check, and [deploy/README.md](https://github.com/liqdmetal/llm-toolkit/blob/master/deploy/README.md) documents the failures. MIT.
