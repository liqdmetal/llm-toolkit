# Long-context needle suite — live probe (5090, 2026-12-24)

Publishable README section for the Hugging Face dataset
[liqdmetal/long-context-needle-suite](https://huggingface.co/datasets/liqdmetal/long-context-needle-suite).
Mirror into that dataset's `README.md` when a write token exists; the exact
paste-in diff is in [`docs/hf-needle-suite-PATCH.md`](hf-needle-suite-PATCH.md).
Probe: [`bench/needle.py`](../bench/needle.py). Results:
[`bench/needle-muse-5090-20261224.json`](../bench/needle-muse-5090-20261224.json).

## What the suite measures

The dataset and the probe answer the same question two ways: at a given
context length, can the model still find one exact string buried in the
middle of the context — and can it collect *all* of them when there are
several? The dataset
([`liqdmetal/long-context-needle-suite`](https://huggingface.co/datasets/liqdmetal/long-context-needle-suite))
is fixed and deterministic: seven configs (`needle_32k`, `needle_128k`,
`needle_512k`, `needle_1m`, `multi_needle_128k`, `multi_needle_300k`,
`lost_in_middle_245k`), a fixed corpus, derived needle codes, exact-match
scoring, no sampling and no LLM judge. The live probe
([`bench/needle.py`](../bench/needle.py)) is the opposite end of the same
idea: it plants a marker in a filler haystack and asks for it by name
against any OpenAI-compatible endpoint. Length is set by `--target-tokens`,
the marker's position by `--depth` (default 0.1), and the API's own `prompt_tokens` count is what gets reported, so a
mis-sized haystack shows up as a smaller number instead of a silent pass.
A server that reports a large `max_model_len` has only promised a number;
this checks whether the serve actually reads at depth N.

## How it runs

One arm, rebuilt from the fields in the receipt (the shell history was not kept):

```bash
python bench/needle.py --base-url http://127.0.0.1:18452/v1/chat/completions \
    --model muse-glimmer-1.5-30b-uncensored --target-tokens 130048 \
    --depth 0.5 --max-tokens 256
```

Arms: `--target-tokens` 31744 and 130048, each at `--depth` 0.1, 0.5 and 0.9.
`needle.py` defaults are `--depth 0.1`, `--max-tokens 700`, `--timeout 3600`.
The quant is not in the receipt; Q5_K_M comes from
[`muse-glimmer-lane-20261223.md`](muse-glimmer-lane-20261223.md), which
describes the 5090 lane the day before.

## Results

| model | quant | target_tokens | depth | prompt_tokens | max_tokens | verdict | elapsed_s | date |
|---|---|---|---|---|---|---|---|---|
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 31744 | 0.1 | 31904 | 64 | TRUNCATED (exit 4) | 8.4 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 31744 | 0.1 | 31904 | 256 | FOUND (exit 0) | 0.6 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 31744 | 0.5 | 31904 | 256 | FOUND (exit 0) | 9.2 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 31744 | 0.9 | 31904 | 256 | FOUND (exit 0) | 9.0 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 130048 | 0.1 | 130211 | 256 | FOUND (exit 0) | 41.5 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 130048 | 0.5 | 130211 | 256 | FOUND (exit 0) | 41.8 | 2026-12-24 |
| muse-glimmer-1.5-30b-uncensored | Q5_K_M | 130048 | 0.9 | 130211 | 256 | FOUND (exit 0) | 41.9 | 2026-12-24 |

**6 of 6 arms FOUND**, to 130,211 prompt tokens. The first 31,744 @ 0.1 run used
`--max-tokens 64` and came back TRUNCATED with an empty answer; the retry at 256
is the arm that counts. Limits of this result:

- One probe per arm, at temperature 0. It is a pass/fail check, not a rate.
- `needle.py` seeds its generator with a constant, so all six arms planted the
  same code. The arms vary length and depth, not the needle.
- The 0.6 s retry repeated a prompt the server had just read, so it is most
  likely a prefix-cache hit. Do not read it as prefill speed.
- 130k tokens is about half the lane's 262,144 context. Nothing deeper was run.

## TRUNCATED vs MISSED

- TRUNCATED (exit 4): the reply stopped at `max_tokens` (`finish_reason: length`) before it answered — a harness cap set too low, not a retrieval failure.
- MISSED (exit 2): the reply was complete and did not name the code — the model read the haystack and answered wrongly.
- FOUND (exit 0) whenever the reply names the code, even if cut off exactly at the finished code (flagged truncated); INCONCLUSIVE (exit 3) for empty or reasoning-only replies.
