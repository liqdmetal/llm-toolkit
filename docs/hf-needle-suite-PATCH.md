# PATCH — paste into the HF dataset README.md

Dataset: https://huggingface.co/datasets/liqdmetal/long-context-needle-suite
File: `README.md` on HF (fetched 2026-12-24: HTTP 200, 6,847 bytes, 159 lines,
last modified 2026-12-07T22:24:32Z, commit `2518e9a8ae3155f92e41a4b982e6ec8ffd477c86`).

Insert the new section **after** the `## Reference results` table and
**before** `## What this benchmark does not measure`. Nothing else changes:
no `data/*.parquet`, `eval.yml`, `build_dataset.py`, or `validate.py` edits.

## Before

```markdown
## Reference results

Greedy, thinking off, `harness/run.py`, on a 35B-A3B MQ4 pack served by the Strata engine on a
24 GB RTX 3090 (131,072-token window):

| task | score | notes |
|---|---|---|
| `needle_32k` | **3/3** | 52 s total |
| `needle_128k` | **3/3** | 298 s total, ~90 s per 130k-token prompt |
| `multi_needle_128k` | **1/2** | 8/8 and 7/8 recovered |

Single-needle retrieval holds to the edge of the window; aggregation is where it
starts to slip.
That gap is why the multi-needle tasks exist — a model that scores 3/3 on `needle_128k` and 1/2 on
`multi_needle_128k` is not the same tool as one that scores 2/2.

## What this benchmark does not measure
```

## After

```markdown
## Reference results

Greedy, thinking off, `harness/run.py`, on a 35B-A3B MQ4 pack served by the Strata engine on a
24 GB RTX 3090 (131,072-token window):

| task | score | notes |
|---|---|---|
| `needle_32k` | **3/3** | 52 s total |
| `needle_128k` | **3/3** | 298 s total, ~90 s per 130k-token prompt |
| `multi_needle_128k` | **1/2** | 8/8 and 7/8 recovered |

Single-needle retrieval holds to the edge of the window; aggregation is where it
starts to slip.
That gap is why the multi-needle tasks exist — a model that scores 3/3 on `needle_128k` and 1/2 on
`multi_needle_128k` is not the same tool as one that scores 2/2.

## Live probe: bench/needle.py (5090, 2026-12-24)

A server that reports a large `max_model_len` has only promised a number.
[`bench/needle.py`](https://github.com/liqdmetal/llm-toolkit/blob/master/bench/needle.py)
plants a marker in a filler haystack and asks for it by name against any
OpenAI-compatible endpoint. Length is set by `--target-tokens`, the marker's
position by `--depth`, and the API's own `prompt_tokens` count is what gets reported, so a mis-sized
haystack shows up as a smaller number instead of a silent pass. Results:
`bench/needle-muse-5090-20261224.json` in `llm-toolkit`.

```bash
python bench/needle.py --base-url http://127.0.0.1:18452/v1/chat/completions \
    --model muse-glimmer-1.5-30b-uncensored --target-tokens 130048 \
    --depth 0.5 --max-tokens 256
```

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

TRUNCATED (exit 4) means the reply stopped at `max_tokens` before it
answered — a harness cap, not a retrieval failure. MISSED (exit 2) means
the reply was complete and did not name the code. FOUND (exit 0) whenever
the reply names the code, even if cut off exactly at the finished code.

## What this benchmark does not measure
```

## Verified against the live README (2026-12-24)

- Fetched with `curl -sL …/raw/main/README.md`: HTTP 200, 6,847 bytes, 159 lines.
- YAML front matter: `license: cc-by-4.0`, `language: en`,
  `task_categories: text-generation`, configs for the seven `data/*.parquet`
  files named in the handoff.
- Sections present: `# Long-Context Needle Suite`, `## Tasks`,
  `## How a prompt is built`, `## Scoring`, `## Running it`,
  `## Reference results`, `## What this benchmark does not measure`,
  `## Provenance`. No `needle.py` / `bench/` section exists yet.
- `## Reference results` (35B-A3B MQ4, Strata, RTX 3090, 131,072-token
  window): `needle_32k` **3/3**, `needle_128k` **3/3**,
  `multi_needle_128k` **1/2** — quoted verbatim in the Before block above.
- The new section is an insertion only; its table is
  generated from `bench/needle-muse-5090-20261224.json`. The quant is the one
  column not in that file; it comes from `docs/muse-glimmer-lane-20261223.md`.
