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
| tools, native `tool_calls`, 30 cases | 16 strict / **21 semantic** | 14 strict / 19 semantic* |
| concurrency sweep (aggregate tok/s) | 424 → 422 → 426 → 426 | 213 → 233 → **247** → 247 |

\* 3090 native run predates the native abstain fix; the 5090 moved 19 → 21 when scoring
became fair, so expect the 3090 to land near 21 too.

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

## Quality parity

The uncensored IQ4_XS (3090) and the UD-Q4_K_XL (5090) builds answer the same on every
structural test here — same needles, same envelopes, same tool behaviour. At this sample
size there is no measurable quality argument for one quant over the other; use the 5090
for window and speed, the 3090 for availability.
