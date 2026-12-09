# The 5080's model: Qwen3-8B at 4-bit

The operator 5080 is not a serving lane (`docs/lab-map.md`). It still needs *a* model, because every
measurement in `perf/` — KV growth, prefix cache, batching, speculative decoding — needs a target that
fits, is big enough to show the prefill/decode split, and leaves room for the experiment itself.

## The pick

**Qwen3-8B, 4-bit. `Q4_K_M` GGUF for `llama.cpp`, AWQ or GPTQ-Int4 for vLLM.**

## Why, in arithmetic

Decode ceilings below use the *measured* effective bandwidth of this card, 425 GB/s, not the 960 GB/s
spec sheet — the whole point of `docs/roofline-5080.md`. 32k context, 16 GiB card, 13.6 GiB actually free.

| model | weights | KV/token | KV @32k | decode ceiling | fits | verdict |
|---|---:|---:|---:|---:|:--:|---|
| 4B Q4_K_M *(already on disk)* | 2.77 GB | – | – | 153 tok/s *measured* | yes | the calibration anchor; too small to stress KV |
| **Qwen3-8B Q4_K_M** | **4.85 GB** | **128 KiB** | **4.0 GB** | **87.6 tok/s** | yes | **the pick** |
| Qwen3-14B NVFP4 | 8.27 GB | 192 KiB | 6.0 GB | 51.4 tok/s | yes, 1 seq | 8.3 + 6.0 = 14.3 GiB — no room for a draft model |
| Qwen3-32B W4A16 | 17.42 GB | 256 KiB | 8.0 GB | 24.4 tok/s | **no** | 1.4 GB over the card before any KV exists |

The 8B is the largest model that leaves real headroom **after** the exercise is loaded:

- 4.85 GB weights + 4.0 GB KV @32k = **8.9 GiB of 13.6 free**, so ~4.7 GiB spare.
- That spare is what module M6 spends on a **0.6B draft model** (~400 MB at Q8) plus its KV, and what M3
  spends on a second KV block set when testing spill-to-host. A 14B leaves 1 concurrent sequence and no
  room for either.
- Decode is unambiguously memory-bound (87.6 ceiling, arithmetic intensity ~2 FLOP/byte against a ridge of
  141) while prefill is unambiguously compute-bound (>6,000 tok/s). That 70x gap between phases is the
  lesson; on a 4B it is only 40x and on a 32B the model does not load.

## Why not the 4B that is already on disk

It is the model every predictor in `perf/` was calibrated against — 153.3 tok/s decode, 6,576 tok/s prefill,
425 GB/s effective — so it stays as the *reference*, not the target. At 2.77 GB its KV at 32k is a rounding
error, so it cannot demonstrate cache growth, eviction, or spill. Keep it for regression, use the 8B for
the exercises.

## Engine

`llama.cpp` native Windows is the lane: ~2 s start/stop, releases VRAM the moment the process ends, which
matters on a box that also hosts Hermes and games. vLLM in WSL2 only for the exercises that *need* it —
continuous batching, prefix-cache metrics, `--kv-cache-metrics` — because WSL holds VRAM while resident and
tears the server down with the launching shell.

Full engine comparison, including vision and quantised-KV flags: `docs/plan-5080-gemma-ocr.md`.

## The first command

```bash
# 4-bit GGUF, one file, no conversion. ~5 GB.
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 32768 --flash-attn on \
             -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --parallel 1 --jinja
```

Quantised KV halves the 4.0 GiB to 2.0 GiB at ~0.2 % quality cost, which is the difference between 32k and
48k on this card.

## What this pick is not

It is not a claim that the 5080 should serve. It is the target for measurement work, and the ruling in
`lab-map.md` stands: the card belongs to the operator.
