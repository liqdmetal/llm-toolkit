# Paste-ready post — Qwen4-35B-A3B UD-Q4_K_XL at 1,048,576 tokens on one 32 GB card

Title: **1,048,576 tokens on a single RTX 5090 — measured, with the two settings that make it fit**

---

This is `UD-Q4_K_XL` shard 1 from this repo, unmodified, running on one 32 GB consumer
card at a **1,048,576-token window**, with all 10,240 experts resident. Shard 1 hashes to
`c70ce391c1a6bb464837…`, matching the file published here — so every number below is this
repo's weights, not a rebuild.

| | |
|---|---|
| card | RTX 5090, 32,607 MiB (sm_120) |
| box | 30 GB system RAM |
| weights | UD-Q4_K_XL shard 1 (23.02 GiB); shard 2 is the per-layer embedding table |
| KV | 4-bit, 5.28 KiB/token, 786,432 cells resident in VRAM |
| experts | 10,240 / 10,240 resident |
| VRAM | 31,291 MiB |

**Decode, measured as completion ÷ (wall − TTFT) with TTFT from a separate
`max_tokens=1` call** (so prefill is not folded into the number):

| prompt tokens | TTFT | prefill tok/s | decode tok/s |
|---|---|---|---|
| 1,487 | 0.38 s | 3,934 | **783** |
| 10,680 | 1.89 s | 5,665 | 377 |
| 42,696 | 7.39 s | 5,778 | 327 |
| 85,384 | 10.13 s | 8,431 | 308 |
| 902,252 | 346 s | 2,605 | needle retrieved at 86% of the window |

321 tok/s at 262,144 with KV fully resident; 235 tok/s streamed at 1M. The window is
**native**: the GGUF declares `context_length = 1048576` and `rope.freq_base = 1e7`, and
the "past the trained context of 262144" warning some engines print is a compiled default
for models whose file omits `rope.scaling.original_context_length` — not a model limit.

### Get it prebuilt

The engine-specific rearrangement of these exact weights — trunk view, expert pool, MTP
drafter in runtime form, and the serve config used for every number here — is published so
nobody has to redo the conversion:

**https://huggingface.co/liqdmetal/Qwen4-35B-A3B-1M-Strata-Pack** (46.9 GB, Apache-2.0)

### The two settings that matter

1. **The expert arena lives in system RAM, and the PLE table must be streamed, not
   locked.** With the embedding table mlocked, a 30 GB box has nothing left: the engine
   waits, allocates anyway, and the OOM killer takes it. Streaming that table from disk
   frees ~11.5 GiB.
2. **At 1M the KV cache is a few hundred MiB short of fitting**, so keep 3/4 of the
   window resident in VRAM and the rest in pinned RAM. Letting the expert tier spill
   instead costs about 40% of decode.

### Two changes that look like wins and are not

- **Making the whole window VRAM-resident.** It fits (32,148 of 32,607 MiB) and is slower
  at every depth above 10k tokens — 315 / 267 / 254 tok/s versus 377 / 327 / 308 — because
  the last 262,144 KV cells displace **281 experts to RAM**. The engine's own sizing line
  says it: `10240 slots` → `9959 slots`.
- **Batch slots (4 concurrent sessions).** The batching works (7.69 tokens per window,
  98.2% speculative-draft acceptance) and still loses to one stream: 236 → 325 → 378 → 382
  tok/s aggregate at 1 / 2 / 4 / 8 clients against 425 for a single client, because four
  slots take 7.41 GiB that the expert cache needed. On a 32 GB card, VRAM is the binding
  constraint before the scheduler is.

### Same window, uncensored weights

The identical pipeline runs an abliterated IQ4_XS build of this model — Smaug's
`Uncensored-Dial` — at the same 1,048,576 tokens, and it *fits better* because the expert
tier is smaller:

| | UD-Q4_K_XL (base) | Smaug IQ4_XS (uncensored) |
|---|---|---|
| slots | 1,048,576 | 1,048,576 |
| VRAM | 31,291 MiB | **26,517 MiB** |
| decode at 1.5k / 10.7k / 42.7k / 85.4k | 783 / 377 / 327 / 308 | **401 / 347 / 371 / 321** |
| needle at 42,692 (60% depth) | hit | hit |
| six planted needles at 65,086 | 6/6 | 6/6 |
| refusals, 12-prompt probe | 6/6 refused with the steering vector off | **0** |

That 4.8 GB of headroom is expert cache or context, free.

### Quality at this quant

Needle retrieval at 42.7k tokens (60% depth): hit. Six planted needles: 6/6. Structured
JSON output through a strict schema validator: 3/3, and 3/3 after a repair round-trip.
30 tool-call cases: 22/30 exact, 28/30 semantically correct. Native tool-call objects
score ~7 points lower than asking for JSON in the text channel (21/30 vs 28/30) on two
different cards and two different quants, so that part is the engine's parser, not the
weights.

### Notes for anyone reproducing on a 32 GB card

- 4-bit KV is what buys the window: at 5.28 KiB/token, 1M tokens is ~5.2 GiB. At 16-bit
  it is ~21 GiB and the window does not fit at any usable quant.
- Speculative decoding from a drafter packed out of the same file's `blk.40` gives 1.79
  tokens per round at 78% acceptance — worth an hour of setup on interactive work.
- **If you point the PLE argument at the full source model, every shared tensor reports as
  a duplicate** — the engine loads that file as a second shard. Extract
  `per_layer_token_embd.weight` into its own ~11.5 GB GGUF and pass that instead.
- **IQ4_XS sources need one extra step:** the shared-expert projections
  (`ffn_{down,gate,up}_shexp`) are Q8_0 in UD-Q4_K_XL but IQ4_XS in most other quants, and
  the engine's native path only accepts the Q8_0 layout. Re-quantize those 120 tensors
  shape-preserving before packing — and pass the *byte* shape to the GGUF writer, which
  reverses it, or every matrix lands transposed.
- Bench scripts (decode ladder, needle/multi-needle, schema validity, 30-case tool suite,
  paired A/B with a bootstrap CI): `github.com/liqdmetal/llm-toolkit/tree/master/bench`.
  MIT.
