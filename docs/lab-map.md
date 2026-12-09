# Lab map — what runs where, as of 2026-12-01

One page that is true today, so the rest of the docs can stop guessing. Hosts are
written as `<5090-host>`, `<3090-host>`, `<5080-host>`; the real addresses live
outside this repo.

## The three machines

| role | machine | what runs on it |
|---|---|---|
| big lane | RTX 5090, 32 GB | vLLM: 27B W4A16 at 262,144 with NVFP4 KV |
| second lane | RTX 3090, 24 GB | vLLM: 27B at 262,144 with int4 KV |
| operator box | RTX 5080, 16 GB, Windows | Hermes Agent, Lorca, MCP bridges, OpenDecider (CPU) |

The 5080 does not serve a model. Its card belongs to the operator and to games.
(Verified 2026-12-08: it *can* — `vllm 0.35.0` served `opt-125m` on sm_120 inside WSL2 for a
measurement-only run. That is a proof of capability, not a lane; the ruling above is unchanged.
`docs/roofline-5080.md` has the numbers it produced.)

## The two serving lanes

| | 5090 | 3090 |
|---|---|---|
| engine | vLLM 0.34 | vLLM 0.34 |
| weights | 27B W4A16 safetensors, 15 GB | 27B W4A16 safetensors, 15 GB |
| window | 262,144 | 262,144 |
| KV dtype | nvfp4 | int4_per_token_head |
| KV pool | 587,202 tokens | 279,240 tokens |
| VRAM | 27,917 MiB | 22,330 MiB |
| served name | `q27b-int4` | `q27b-fast` |
| endpoint | `<5090-host>:8081` | `<3090-host>:8082`, tunnel `127.0.0.1:18082` |
| max-num-seqs | 32 | 16 |
| max-num-batched-tokens | 8,192 | 1,024 |
| power limit / cap | 600 W (cap 600) | **390 W of a 480 W cap** |
| decode | 54.1 tok/s c1, 419.5 at c8, 825.9 at c16, 1,605.1 at c32 | 50.8 tok/s c1, 312.3 at c8, 481.9 at c16, 483.4 at c32 |

**The 3090's concurrency row is measured by our own harness, not carried from a
faster config.** Its c8 read was 178.5 tok/s before `max-num-seqs` rose 4 -> 16;
re-measured at 16 it is **312.3**, and it saturates at c16 (481.9) with c32 flat
at 483.4. A client concurrency of 32 above a server `max-num-seqs` of 16 does not
raise throughput — the extra twelve queue, so per-request rate halves while the
aggregate holds. That flatness is the scheduler cap, not a card limit.

**The 3090 has 90 W of unused power headroom and the serving box is already
root.** `nvidia-smi -q` reports `power.limit` 390 W against `power.max_limit`
480 W, and `whoami` over `ssh 3090` returns `root`, so raising it needs no new
access. It is *not* raised: a power-limit change is a host setting, and the bar
for it is an explicit word rather than an inference from available privilege.
Unverified alongside it: whether 390 W actually binds. The 3090 idles at 34 W
and its c16 arm needs a sampler run under load to say.

**The 5090's service unit still carries the previous model's name.**
`vllm-q3tensor-5090.service` describes itself as *"Qwen 40B Q3_K vLLM tensor
core full-context service"* while serving the 27B W4A16 lane. This is the same
class as the retired `q40b-q3k` served id, one layer down: the unit name is
cosmetic to vLLM but it is what an operator reads first, so it is recorded as a
known-stale label rather than silently renamed mid-run.

**Both lanes were corroborated on-box, not taken from the report.** Measured
argv matches on both hosts (`--max-num-seqs 32/8192` and `16/1024`,
`--kv-cache-dtype nvfp4` and `int4_per_token_head`, window 262,144 on each), and
the 5090 read **600/600 W** with SM at 2,895 MHz. The 5090's own curve is
**unmeasured by us at this config**: it sat at 64% utilisation and 354 W
throughout the window, so no client load was placed on it.

Both parsers are on: `--reasoning-parser qwen3` and
`--enable-auto-tool-choice --tool-call-parser qwen3_coder`. Thinking arrives in
`message.reasoning` on vLLM 0.34 (older builds use `reasoning_content`), and tool
calls arrive structured.

## Why the 5090 serves 4-bit weights

Both 27B checkpoints in the lab are the same family and the same tokenizer; the
difference is the weight format. Measured on one harness (greedy, 256 new
tokens, wikitext-2 test for quality):

| 5090, window 262,144, NVFP4 KV | Q6_K GGUF 21 GB | Q4_K_M MTP GGUF 18.5 GB | W4A16 15 GB |
|---|---|---|---|
| decode c1 | 56.2 tok/s | 54.8 tok/s | 54.1 tok/s |
| decode c8 aggregate | 158.8 tok/s | 195.4 tok/s | 419.5 tok/s |
| cold prefill | 3,139 tok/s | 3,048 tok/s | 3,631 tok/s |
| KV pool | 335,544 tokens | 487,587 tokens | 587,202 tokens |
| concurrent 262k requests | 1.28x | 1.86x | 2.24x |
| perplexity (30,214 tokens) | 4.9688 | 4.9897 (+0.42%) | 5.2139 (+4.93%) |

The 4-bit arm is slower at batch 1 (dequant has nothing to amortise) and 2.6x
faster at batch 8, and it keeps the whole 262,144 window because 6 GB of weights
turn into KV. That trade favours the lane's actual job - many parallel agent
sessions - so it is the default.

The middle column is the fallback: the Q4_K_M MTP GGUF is within half a percent
of the Q6_K's quality and only costs 2.5 GB, but it gives up more than half the
batch throughput, because a GGUF expands its 4-bit weights to fp16 for compute
while the W4A16 checkpoint has a fused int4 GEMM. Switch by pointing the drop-in
`/etc/systemd/system/vllm-q3tensor-5090.service.d/w4a16.conf` at
`launch-q4km.sh` instead of `...-launch-w4a16.sh`, then `daemon-reload` and
restart; the served name changes with it (`q27b-q4km-mtp`), so clients need
re-pinning. `pcoff.conf.bak-gguf` beside it restores the Q6_K lane.

The W4A16 checkpoint needs `vllm_quantpack` 0.1.10 on `PYTHONPATH`: it stores
`embed_tokens` as `weight_packed`, and stock vLLM 0.34 has no such parameter
(`ValueError: There is no module or parameter named 'embed_tokens.weight_packed'`).
The plugin registers through the `vllm.general_plugins` entry point.

Reverting is one file: the drop-in
`/etc/systemd/system/vllm-q3tensor-5090.service.d/pcoff.conf` points at the
launch script, and `.bak-gguf` beside it restores the GGUF lane.

## Spec decode does not work on this model, in vLLM 0.34

Two methods were tried on a lane that carries a real MTP head. `qwen3_5_mtp`
with 2 draft tokens produced byte-identical output and no throughput change,
and `/metrics` exposed no `spec_decode_*` counters. `ngram` behaved the same:
three-run medians matched the baseline exactly (48.1 echo / 51.4 rivers in both
arms). Note the GGUF spelling of the MTP head is `nextn` (`blk.64.nextn.*`,
65 blocks) - `grep mtp` on a GGUF will report zero and mislead you into thinking
the head was stripped.

## The knobs that actually moved throughput

Four of them, in order of size. Everything else tried on these lanes was flat.

**CUDA graphs, by a wide margin.** The 5090 lane carried `--enforce-eager`, which
disables graph capture entirely, so every op was launched on its own. Removing it
(and updating the capture sizes to match the batch sizes actually in use, `[1,2,4,
8,16,32]` instead of the stale `[1,2,4,8]`) took single-stream from 54.4 to 95.3
tok/s, c8 423 -> 682, c16 826 -> 1217 and c32 1605 -> 1812 with the KV pool
unchanged. At 95.3 tok/s over 15 GB of weights the card is pulling ~1,430 GB/s of
its 1,792 GB/s rating, i.e. it is now at the memory wall rather than launch-bound.
The 3090 never had this problem: `enforce_eager=False` plus
`VLLM_USE_BREAKABLE_CUDAGRAPH=1` are its defaults, and at 51.5 tok/s over 15 GB it
sits at ~83% of its own 936 GB/s wall, so it has little c1 headroom left.

**`--max-num-seqs`.** Set far too low on both cards. Aggregate throughput went flat
the moment more clients queued behind it: the 5090 sat at ~417 tok/s for c16 *and*
c32 with `--max-num-seqs 8`, the 3090 at ~179 for both with 4. Raising it to 32 and
16 took c16 to 826 and 530 with c1 and the pool untouched. The diagnostic that
matters: if c16 == c32 to within noise, the scheduler is the bottleneck, not the
card. 32 sequences on the 3090 fails to load at a 262,144 window; 16 is its
ceiling. `--max-num-batched-tokens 8192` rides along, 512/1024 being far too small
to feed a 32-sequence batch.

**Prefix caching** (on by default, and worth measuring because no synthetic c1/c8
number shows it): on a 6,850-token shared prefix, cold 5.22 s vs warm 0.65 s for
the same request - 8.1x time-to-first-token, effective prefill 1,313 -> 10,596
tok/s. Agent traffic re-sends the same system prompt every turn, so this is the
most valuable behaviour on the box. Never disable it.

**Power limits**, cheap to fix where you have privileges: the 5090 shipped at 575 W
of a 600 W limit and reaches 589 W under load, while the 3090 sits at 390 W of
480 W and cannot be raised because `nvidia-smi -pl` needs root the serving account
does not have.

Two things that look like levers and are not: `--async-scheduling` is
indistinguishable from off once graphs are on (95.4 vs 95.3 c1, 682 vs 681 c8), and
KV dtype is a capacity choice rather than a speed one - fp8 is ~5% faster than
nvfp4 everywhere but halves the pool (587,202 -> 314,572), so nvfp4 stays.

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
