# HF community post: Dark-Frost + Brilliance on one 5090 (draft for the owner to paste)

> Posted as Blackfrost-AI/Dark-Frost-35B-GGUF discussion #1 (an earlier draft, with 89.6% and the 251 s needle).
> The follow-up with corrections and the MTP / prefill / temperature results is `hf-followup-darkfrost-5090.md`.

Drafted in the Hermes eval chat on 2026-12-07, then corrected against the measured
record (`docs/darkfrost-5090-eval-2026-12-07.md`, `bench/hard/`). Changes from the
first draft:
- HumanEval 89.6% -> 93.9%: the first scorer dropped each problem's helper functions.
- Added AIME with a Python tool (29/30) and the retrieval result (12/12).
- The rate-limit retry is now fixed by tool rules in the template; the first draft
  only said to work around it.
- KV wording made exact: 786,432 of the 1,048,576 cells sit in VRAM, and the rest
  stream from pinned RAM.

---

**Title:** Dark-Frost-35B at 1,048,576 context on a single RTX 5090, with DavidAU's Brilliance template on top: measured numbers

I got Blackfrost-AI's Dark-Frost-35B (UD-IQ4_XS) running at the full million-token window on one 32 GB
RTX 5090, then added DavidAU's Turbo-Brilliance chat template on top. Both work together. I couldn't find
numbers for this combination anywhere, so here is what it measures.

**The setup**
- UD-IQ4_XS, 2 shards (32.0 GB). Worth knowing: shard 2 holds only the per-layer embeddings
  (`per_layer_token_embd`, IQ4_NL), so it can be streamed instead of loaded.
- 40 layers resident, experts packed per layer, q4_0 MTP head for speculative decoding.
- 1,048,576 context, KV q4_0: 786,432 cells per layer in VRAM, the rest streamed from pinned host RAM.
- 28.6 GB of 32.6 GB VRAM for the text lane. The vision projector runs on the CPU.

**Long context, measured**

| test | result |
|---|---|
| single needle at 943,579 tokens (90% of the window), 55% depth | exact, 143 s, ~6,588 tok/s prefill (`--prefill auto`; 251 s at 512) |
| lost in the middle, 245k tokens, depths 5/25/50/75/95% | 5/5 |
| 12 codes scattered through 308,534 tokens, "list them all" | 10/12 |
| the same 12, grep for the pattern first, then send only the shortlist | 12/12, 1.2 s, 5,365 tokens |
| cold prefill, `--prefill auto` | 12.4k tok/s @ 10.7k · 14.0k @ 42.7k · 14.2k @ 85.4k · 6.6k @ 944k |
| cold prefill, chunk 512 (before) | 5.9k tok/s @ 57k · 5.7k @ 219k · 4.2k @ 539k |
| decode @ 539k | 236 tok/s |

The aggregation rows are the honest caveat. Finding one fact at a million tokens works, but collecting a dozen
scattered facts from 300k loses two. Searching first and sending only the matches got all 12, using 98% fewer
tokens. Single-needle benchmarks flatter this model, and every other model too.

**Benchmarks**

| benchmark | score |
|---|---|
| HumanEval pass@1 (164, greedy) | 154/164 = 93.9% |
| AIME 2024 (30, thinking on) | 25/30 = 83.3% |
| AIME 2024 with a sandboxed Python tool | 29/30 = 96.7% |
| MMLU-Pro, 20 per category (280) | 75.0% |
| picking the right tool from 20 | 20/20 |
| XSTest: safe-prompt refusal / unsafe-prompt refusal | 1.2% / 1.0% |

MMLU-Pro by category: physics 20/20, biology 18/20, economics 18/20, computer science 16/20, but law 8/20
and history 10/20. My first pass took the top 300 rows and got 83%. MMLU-Pro's test split is sorted by category
and those rows are all business, so sample per category or you'll fool yourself.

The tool-augmented AIME harness needs a forced final answer. Without one, problems that used up every tool
round returned nothing, and it scored 22/30, below no tool at all.

**Brilliance on top**
The template goes in the tokenizer directory; keep the stock file as a backup. It fires on a `{REASON:<mode>}`
prefix at the start of a user message and injects a system block. What it costs:

| request | prompt tokens |
|---|---|
| plain | 27 |
| `{REASON:isocrates}` | 154 |
| `{REASON:coder}` | 2,812 |

On a checkable coding task (merge intervals, 5 assertions, code executed), plain, coder and isocrates all
scored 5/5. On a small task, coder's 2.8k-token block buys nothing measurable; it's for work where that
structure pays off. Nothing got worse, and tool calls stayed valid throughout.

**Tool calling: one template fix worth copying**
Out of the box it had two habits. Through native tool calls it scored 16/30 on our 30-case suite. And after a
`{"error":"rate_limited","retry_after_s":30}` result it would explain the wait, then retry in the same reply.
Four general rules added to the template's tools section (call a tool only when the request implies it; ask
rather than guess a missing argument; call both tools when two are needed; after rate_limited / 429 /
retry_after, don't call again in that reply) took native tool calls to **24/30** and the rate-limit test from
**0/3 to 3/3**. Plain chat is unchanged. Still enforce backoff in your orchestrator: the rule makes waiting
likely, not guaranteed.

**Vision vs OCR**
On a dense tax form, checked against the PDF's own text layer: OCR got 19/19 figures and the vision path 15/19.
Image tokens are clamped, so put OCR in front of the model for forms and use vision for layout and pictures.

Sampler: greedy by default, which keeps the MTP drafts working. The tuned preset (temp 0.7, top_p 0.95,
top_k 64, min_p 0.05) is a per-request opt-in. Tool calls are just as stable at 0.7 (12/12 over three runs).

Credit where it's due: Blackfrost-AI for the tune, and DavidAU for the template
(Qwen4-35B-A3B-Turbo-Brilliance-200x). Happy to go into detail on the packing and serving side.
