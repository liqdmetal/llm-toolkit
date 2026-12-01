# Post draft — Community tab, the 27B hybrid GGUF repo

Title: **Serving this GGUF in vLLM: the tokenizer-config trap, and why 262k fits on a 24 GB card**

---

If vLLM refuses this model with

```
RuntimeError: size mismatch, got input (4096), mat (4096x5120), vec (0)
```

the weights are fine. vLLM reads the architecture from the `--tokenizer`
directory's `config.json`, not from the GGUF header. Point it at a sibling
model's config (a 96-layer one, say) and the 64-layer weights cannot be bound,
and the error names tensor shapes instead of the cause.

Fix: give the GGUF a tokenizer dir whose `config.json` matches it — layer count
and `layer_types` are the two fields that matter, the rest of the family config
is shared. Then `--tokenizer /path/to/that/dir`.

**Why a quarter-million context fits**

This family is a hybrid: 64 layers, of which 16 are full attention
(`full_attention_interval 4`). Only those keep a KV cache. At 4-bit KV that is
about 18.2 KiB per token, so 262,144 tokens costs ~4.5 GiB. A dense model of the
same parameter count would want ~100 KiB per token and would not fit on the card
at all. Sizing a window by parameter count gets this wrong by six times.

Measured, 27B W4A16 with `int4_per_token_head` KV on a 24 GB card:
`--max-model-len 262144` → KV pool 279,240 tokens, 22,330 MiB VRAM, 50.8 tok/s
single stream. A 240,070-token prompt returned a planted string, so the window is
usable, not just configured.

40B IQ4_XS at 262,144 on a 32 GB card: pool 335,544 tokens, 1.28x concurrency,
30,425 MiB.

**Flags that matter**

```
--kv-cache-dtype int4_per_token_head   # or nvfp4 on sm_120; nvfp4 is the faster one
--max-model-len 262144
--max-num-seqs 4
--enforce-eager                        # graph capture costs ~2.7 GiB you wanted for KV
--reasoning-parser qwen3
--enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Without the reasoning parser the deliberation arrives as the answer. On vLLM
0.34 thinking lands in `message.reasoning`; older builds use `reasoning_content`,
so a client reading the wrong field reports "no thinking" while the model thinks.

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
  child too, and check the card is back to idle before restarting, or the next
  load fails for no visible reason.

`max_model_len` is a promise. Confirm it with a retrieval probe at depth.
