# Lab map — what runs where, as of 2026-12-01

One page that is true today, so the rest of the docs can stop guessing. Hosts are
written as `<5090-host>`, `<3090-host>`, `<5080-host>`; the real addresses live
outside this repo.

## The three machines

| role | machine | what runs on it |
|---|---|---|
| big lane | RTX 5090, 32 GB | vLLM: 27B Q6_K at 262,144 with NVFP4 KV |
| second lane | RTX 3090, 24 GB | vLLM: 27B at 262,144 with int4 KV |
| operator box | RTX 5080, 16 GB, Windows | Hermes Agent, Lorca, MCP bridges, OpenDecider (CPU) |

The 5080 does not serve a model. Its card belongs to the operator and to games.

## The two serving lanes

| | 5090 | 3090 |
|---|---|---|
| engine | vLLM 0.34 | vLLM 0.34 |
| weights | 27B Q6_K GGUF, 21 GB | 27B W4A16 safetensors, 14.5 GB |
| window | 262,144 | 262,144 |
| KV dtype | nvfp4 | int4_per_token_head |
| KV pool | 335,544 tokens | 279,240 tokens |
| VRAM | 30,425 MiB | 22,330 MiB |
| served name | `q40b-q3k` (historical; the weights are the 27B) | `q27b-fast` |
| endpoint | `<5090-host>:8081` | `<3090-host>:8082`, tunnel `127.0.0.1:18082` |
| decode | not measured on these weights | 50.8 tok/s at c1 |

Both parsers are on: `--reasoning-parser qwen3` and
`--enable-auto-tool-choice --tool-call-parser qwen3_coder`. Thinking arrives in
`message.reasoning` on vLLM 0.34 (older builds use `reasoning_content`), and tool
calls arrive structured.

## Why both windows are 262,144

The 27B is a hybrid: 64 layers, of which 16 are full attention
(`full_attention_interval 4`). Only those 16 keep a cache, so it needs about
18.2 KiB per token at 4-bit KV instead of the ~100 KiB a dense model of the same
size would need. That is what makes a quarter-million window fit on a 24 GB card.

`bench/gguf_geometry.py` reads this from the GGUF header without downloading the
tensors. Run it before picking a window; `docs/vllm-kv-sizing.md` explains the
rest.

The 3090 needed the whole card for this: a 1.9 GiB service held a CUDA context on
it and the server refused 262,144 rather than silently truncate. With that service
moved off the card, the window is 262,144 and the pool is 279,240.

## OpenDecider

Runs on the 5080, CPU only, bound to loopback, supervised by a scheduled task that
restarts it after a crash. It never touches a GPU, so games and the serving lanes
are unaffected. A decision costs about 280 ms on CPU against 60 ms on the 3090's
GPU; the difference is the price of a card with no CUDA context on it.

The model is 3.5 MB. The 1.9 GiB the GPU path used was the torch context, not the
weights.

## Clients

- Hermes Agent: `providers.q38` → 5090, `providers.3090` → 3090, aliases `local`
  and `3090` to the 3090 lane. See `docs/lorca-wiring.md` for the shape of both
  client configs.
- Lorca: `custom:q38` and `custom:qwen3090`, both pinned to their server's window.
- The 3090 is reached through an SSH tunnel kept alive by a scheduled task, so a
  reboot of the 3090 does not require touching the client config.

## Tools in this repo

- `bench/gguf_geometry.py` — window and KV cost from a GGUF header, no download.
- `bench/needle.py` — retrieval at depth; reports the API's own prompt token count.
- `bench/ppl_kl.py` — perplexity and KL between two stacks over the same corpus.
- `bench/suite_runner.py` — instruction-following and knowledge suites.
- `deploy/vllm-hybrid-serve.sh` — the boot script both lanes are built from.
- `deploy/README.md` — the five ways a hybrid GGUF fails to serve, and the fix for
  each.
