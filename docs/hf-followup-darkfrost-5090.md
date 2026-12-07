# Follow-up for Dark-Frost discussion #1 (draft for the owner to paste)

Where: https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF/discussions/1, as a reply.
That thread carries the first draft of `hf-post-darkfrost-5090.md` (posted 18:27 UTC), which
still had HumanEval 89.6% and the 251 s needle. Blackfrost-AI replied suggesting temperature
0.7-0.9, and we said we'd report back. This is that report. Every number below is in
`docs/darkfrost-5090-eval-2026-12-07.md`.

Why a reply and not a model repo of our own: Dark-Frost is Apache-2.0, but Blackfrost-AI
manual-gates it ("authorized research", access reviewed by hand). Putting a repacked copy on an
ungated repo would route around that gate. The engine side already lives on our own card
(`liqdmetal/Qwen4-35B-A3B-1M-Strata-Pack`). If they want a Strata pack of Dark-Frost, offer it
for their repo, or for ours under the same gate, with their OK first.

---

Reporting back as promised, with two corrections and three things that made it faster.

**Corrections to my first post**
- HumanEval is **93.9% (154/164)**, not 89.6%. My first scorer dropped each problem's helper
  functions and imports, which failed correct solutions. Same generations, fixed scorer.
- The 943,579-token needle now takes **143 s** (6.6k tok/s prefill), down from 251 s. See prefill below.

**1. Your Dec 7 MTP update is worth taking: +15% decode**
I converted the new `blk.40.*` from shard 1 (Qwen's `e45bb95` weights) into Strata's runtime drafter
and A/B'd it against the old head on the same workload (16 greedy requests: code, prose, math, JSON,
bash, a table, translation; every prompt cold):

| card | old head | new head |
|---|---:|---:|
| RTX 5090 | 452 tok/s | **514-526 tok/s** |
| RTX 3090 | 244 tok/s | **276-285 tok/s** |

The acceptance *rate* didn't move (~65%). The new head is more confident, so it clears the draft gate
about 25% more often, and the same share of those drafts land. It also uses slightly less VRAM. The
needle, tools and rate-limit tests are unchanged.

**2. Temperature 0.8, as you suggested**
I ran each benchmark once greedy and three times at 0.8:

| | greedy | 0.8 (three runs) |
|---|---:|---:|
| HumanEval (164) | 156 | 157 / 156 / 155 |
| AIME 2024 (30) | 25 | 24 / 26 / 25 |

(HumanEval greedy is 156 here and 154 in the correction above because the two runs used different
system prompts; the model is the same.)

Same totals, different misses: one AIME problem that greedy always gets wrong was solved in all three
0.8 runs, while each 0.8 run dropped one to three others. So 0.8 doesn't cost accuracy. MTP keeps
working with it too, at about 5% less speed (501 against 527 tok/s). Tool calls held at 0.7 (12/12 over
three runs).

**3. Prefill: bigger chunks, 2-2.4x faster**
Strata's `--prefill auto` (chunks up to 32k, instead of 512):

| prompt | before | after |
|---:|---:|---:|
| 57k | 5.9k tok/s | 14.0k tok/s |
| 219k | 5.7k tok/s | 13.0k tok/s |
| 539k | 4.2k tok/s (128 s) | 10.5k tok/s (51 s) |

Four concurrent 108k requests now finish in 42 s instead of 77 s. Long prompts still queue on one
lane; it just drains faster. VRAM is flat at 28.6 GB.

**4. Tool calling: four lines in the template**
Out of the box, native tool calls scored 16/30 on my suite. After a `rate_limited` result, it would
also explain the wait and then retry in the same reply. Four general rules in the template's tools
block took it to **24/30** and the rate-limit test from **0/3 to 3/3**, with plain chat unchanged:
- call a tool only when the request names or clearly implies it;
- ask rather than guess a missing argument;
- call both tools, in order, when two are needed;
- after `rate_limited`, a 429 or a `retry_after`, don't call a tool again in that reply.

Happy to share the template diff or a Strata pack if either is useful to you. Thanks again for the
tune: it's now the default on both of my cards.

---

## Short version for X (Blackfrost-AI suggested posting there)

Dark-Frost-35B (@ Blackfrost-AI) at the full 1M context on one RTX 5090, measured:
- needle at 943k tokens: exact, 143 s
- HumanEval 93.9%, AIME 83% (97% with a Python tool)
- 514-526 tok/s decode with their new MTP head (+15%)
- 10-14k tok/s prefill

Numbers and method: huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF/discussions/1
