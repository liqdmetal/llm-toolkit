# Qwen4 bench results — 5090 vs 3090, 2026-12-06

Same script (`bench/qwen4_bench_suite.py`), same 30 tool cases, same prompts, run on each
serving box against its own `:18451`.

| lane | model | quant | ctx | card |
|---|---|---|---|---|
| 5090 | `qwen4-35b-a3b-1m-q4kxl` | UD-Q4_K_XL | 1,048,576 | RTX 5090 32 GB, sm_120 |
| 3090 | `qwen4-35b-a3b-uncensored` | UD-IQ4_XS | 262,144 | RTX 3090 24 GB, sm_86 |

## Throughput (real prompt tokens, not filler estimates)

| prompt tokens | 5090 decode | 3090 decode | 5090 prefill | 3090 prefill |
|---|---|---|---|---|
| 1,487 | **783 tok/s** | 191 tok/s | 3,934 | 911 |
| 10,680 | **377** | 201 | 5,665 | 3,036 |
| 42,696 | **327** | 185 | 5,778 | 3,057 |
| 85,384 | **308** | 176 | 8,431 | 4,722 |

The 5090 leads 4.1× at 1.5k but only **1.8× at 85k**: its decode falls 2.5× across that
range while the 3090 falls 8%. Same KV quant (`q4_0`) on both, so the 5090 is paying for
its 1M KV layout (resident split + allocator) somewhere the 3090 is not. That is the
thing the `--kv-resident` sweep is for.

## Long-context and structure

| test | 5090 | 3090 |
|---|---|---|
| needle @42.7k, 60% depth | HIT (5.0 s) | HIT (11.0 s) |
| 6 needles scattered in 65k | 6/6, in order | 6/6, in order |
| Rosetta envelope, 3 cases | 3/3 valid | 3/3 valid |
| Rosetta repair (broken → fixed) | 3/3 | 3/3 |
| tools, JSON-in-text, 30 cases | 22 strict / **28 semantic** | 22 strict / **27 semantic** |
| tools, native `tool_calls`, 30 cases | 16 strict / **21 semantic** | 16 strict / **21 semantic** |
| concurrency sweep (aggregate tok/s) | 424 → 422 → 426 → 426 | 213 → 233 → **247** → 247 |

Both cards score identically on every structural test — text-JSON 27-28/30 semantic,
native 21/30, needle and Rosetta clean on both.

## Three findings worth keeping

1. **Concurrency is a queue, not a batch — and the two cards disagree.**
   The 5090 is flat from 1 to 8 streams (424 → 426 tok/s) while per-stream rates divide
   exactly (425 → 213 → 142 → 107 → 61): it is saturated by a single stream, so extra
   sessions only add latency. The 3090 gains **+16%** to 4 streams (213 → 247) before
   flattening, which means it still had compute to sell. Practical rule: one session on
   the 5090, up to four on the 3090.
2. **Native tool calls lose to JSON in text on this fork.** Text-JSON 28/30 semantic;
   `tools`/`tool_calls` reaches for `search_docs` on journal prompts and sometimes emits
   nothing. Prompt for JSON, parse the last balanced object (the model self-corrects
   mid-reply), do not rely on the dialect.
3. **Card utilisation is honest.** 5090: 94-99% util, 31,351/32,607 MiB, 416-496 W,
   62-66 °C, SM 2,793-2,895 MHz. 3090: 24,087 MiB, 268-389 W, 59-65 °C, SM 1,884-1,965
   MHz. Neither card is being throttled; both sit near their power limits under load.

## The kv-resident sweep: negative result, production value stands

| prompt tokens | 786,432 (production) | 524,288 | 1,048,576 |
|---|---|---|---|
| 1,487 | 783 | **966** | 609 † |
| 10,680 | **377** | 328 | 315 |
| 42,696 | **327** | 300 | 267 |
| 85,384 | **308** | 284 | 254 |
| VRAM | 31,291 MiB | 29,895 MiB | 32,148 MiB |

† the same full-resident config measured 1,225 tok/s at this size on a cold first
attempt — the 1.5k point is dominated by clocks and graph capture and is not usable for
a decision.

**Verdict: keep 786,432.** Full residency barely fits (32,148 of 32,607 MiB, 459 MiB
spare) and costs 8-18% from 10k upward; halving it frees 1.4 GiB and costs 6-9% beyond
10k. The mechanism is in the engine's own log: at 786,432 it sizes
`expert cache auto: 21.06 GiB free -> 10240 slots` (the whole expert tier); at 1,048,576
it reports `19.70 GiB free -> 9959 slots`, i.e. **281 experts evicted to RAM** to buy the
last 262,144 KV cells. That trade is never worth it on this card — the long-context
degradation is **not** caused by the resident split, so that hypothesis is dead and the
next one is the indexer/attention path (`--native`).

## Quality parity

The uncensored IQ4_XS (3090) and the UD-Q4_K_XL (5090) builds answer the same on every
structural test here — same needles, same envelopes, same tool behaviour. At this sample
size there is no measurable quality argument for one quant over the other; use the 5090
for window and speed, the 3090 for availability.
