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

## Batch slots: works as designed, and still loses on this card

`--batch 4 --batch-mtp` at 262,144 (config `cfg-batch4.json`), from the engine's own log:

| reading | value | meaning |
|---|---|---|
| slot cost | **1.85 GiB each**, 7.41 GiB for 4 | taken straight out of the expert tier |
| expert cache `auto` | **8,824 slots** (from 10,240) | 1,416 experts pushed to RAM |
| expert cache hit | **90.3%** (+3.1% over PCIe) | ~1 in 10 routed experts crosses the bus |
| batch window | **18.76 ms** for avg **7.69 rows** | = ~410 tok/s aggregate |
| window split | GPU-reach 9.88 ms + **CPU experts 6.03 ms** + commit/emit 2.85 | a third of every window is the evicted experts |
| MTP | **503 of 512 proposals accepted (98.2%)** | the drafter is not the problem |

So batching genuinely works — 7.69 tokens per window, 98.2% draft acceptance — and still
lands at ~410 tok/s aggregate against 425 tok/s for a single request. **VRAM is the
binding constraint, not the scheduler.** Every slot you add takes RAM-resident experts
away, and the expert miss cost eats the batching gain almost exactly.

Measured concurrency curve in batch mode (4 slots, 262k), against the unbatched lane:

| streams | `--batch 4` aggregate | per stream | production aggregate |
|---|---|---|---|
| 1 | 236 | 236 | **425** |
| 2 | 325 | 163 | 422 |
| 4 | 378 | ~95 | 426 |
| 8 | **382** | 48-98 | 426 |

Batch mode buys conversation count, not throughput: 1.62x scaling to 8 streams, every
slot staying live at ~95 tok/s, and it still finishes *behind* the unbatched lane because
the evicted experts cost more than the shared window saves. Quality is unaffected —
needle hit, multi-needle 6/6 in batch mode.

Correction on the earlier record: an intermediate read reported the 8-stream arm as hung.
It was not — the engine log had not flushed. The run completed, and the numbers above are
its output.

Next experiment, with the prediction written first: **batch 4 at 65,536** — slots should
cost ~0.46 GiB each, the expert tier should survive intact, and the window should drop to
~12 ms → roughly 640 tok/s aggregate. If that holds, the lab gets a throughput lane and
the 1M lane stays for depth.

## Cheap cloud models, measured (2026-12-06)

Same 30 tool cases, same parser, Nous portal, live non-batch endpoints only:

| model | $/M in | $/M out | window | strict | acceptable |
|---|---|---|---|---|---|
| upstage/solar-mini-4-5 | 0.010 | 0.040 | 524,288 | 29/30 | 30/30 |
| ~z-ai/glm-flash-latest | 0.036 | 0.081 | 1,048,576 | 25/30 | 28/30 |
| deepseek/deepseek-v4.1-flash-1017 | 0.030 | 0.120 | 1,048,576 | 30/30 | 30/30 |
| qwen/qwen3.7-flash | 0.030 | 0.130 | 1,000,000 | 25/30 | 27/30 |
| stealth/tinsel-alpha | 0 | 0 | 1,048,576 | 21/30 | 22/30 |

Two traps worth writing down: `:batch` ids (`glm-5.3-flash:batch`, `gpt-oss-20b:batch`,
`deepseek-v4.1-flash-1017:batch`) are only on `/api/v1/batches` and return 404 on
`/chat/completions`; the free tier of `solar-mini-4-5` rejects requests with
`400 missing tags`, i.e. it wants the payload tagged for data use.

## Tool-call ceiling, and what a prompt is worth

Same 30 cases, same parser, one variable: the system prompt. The original said "if no tool
fits, reply null"; the rewrite spells out which *questions* are not tool calls (balances,
totals, reconciliations, "what did we book") and forbids guessing a missing value.

| model | original prompt | tightened prompt |
|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` (cloud) | 25/30 strict, 28/30 acceptable | **30/30** |
| `qwen4-35b-a3b-smaug-1m` (5090) | 22/30 strict, 28/30 acceptable | **27/30** |

A repair turn ("reply with only the JSON") fixed **zero** cases on either model, so the
residual misses are capability, not formatting: multi-tool ordering and asks that need a
judgement call. Worth knowing before blaming a parser.

The tightened prompt is now the suite's default; numbers recorded before this change were
measured against the older wording and are ~5 cases pessimistic for both models.

## Batch 2 on the Smaug lane: still loses

Same question asked of the 1M lane (IQ4_XS, `--batch 2 --batch-mtp`, ~500-token prompts with
a distinct prefix every round, 192 output tokens):

| config | 1 stream | 2 streams aggregate | VRAM |
|---|---|---|---|
| baseline | **251 tok/s** | **318** | 26,517 MiB |
| `--batch 2` | 123 | 165 | 32,015 MiB |

Both axes halve, and the slots take 5.5 GiB. Two concurrent streams on the *unbatched* lane
still reach 318 against 251 for one, so the engine interleaves without slots — batching
subtracts from that, it does not add.

Method note: the first attempt sent one prompt to every request, so the two-stream arm rode
the prefix cache the one-stream arm had just filled and reported 186 tok/s against 41. That
is a measurement artifact, not a batching win. Distinct prefixes, or the number is fiction.

Also tested and rejected on this lane: full KV residency (`--kv-resident 1048576`, 27,907 MiB)
measured 393.9 / 345.7 / 377.9 / 325.1 against the baseline's 401.4 / 346.7 / 370.6 / 321.1 —
inside run-to-run noise, for 1.4 GiB of VRAM. KV residency is not a lever; expert residency is.

## Quality parity

The uncensored IQ4_XS (3090) and the UD-Q4_K_XL (5090) builds answer the same on every
structural test here — same needles, same envelopes, same tool behaviour. At this sample
size there is no measurable quality argument for one quant over the other; use the 5090
for window and speed, the 3090 for availability.

Final gate on the restored 5090 production lane (1M, `--kv-resident 786432`):

| test | result |
|---|---|
| needle at 42,692 prompt tokens, 60% depth | **hit** (ZQ-4909-MARLIN) |
| multi-needle, 6 planted | **6/6** |
| Rosetta envelope validity | **3/3** |
| Rosetta repair round-trip | **3/3** |
| tool cases | 22/30 strict, **28/30 semantic** |

## What is still unproven

- `--native` (stream-token, QSA, indexer, PLE postops) has not been A/B'd; it is the only
  remaining candidate for the long-context collapse.
- `--spec 2/6` and `--spec-min-p` have not been swept; MTP accepts 98.2% at `--spec 4`,
  which suggests the draft length is already near the ceiling but the interaction with
  context depth is unmeasured.
- Batch at a context small enough to preserve the expert tier (predicted 640 tok/s) is
  untested.
- Every number here is single-shot per configuration except where stated; `qwen4_ab.py`
  exists so the ones that matter get repeated and gated.
