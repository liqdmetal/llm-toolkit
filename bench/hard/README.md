# Hard battery: Dark-Frost on the 5090, 2026-12-07

These were written and run from the Hermes eval chat and copied here unchanged so the
numbers can be reproduced. They run **on the 5090**: the lane is
`http://127.0.0.1:18451/v1` and the model is `qwen4-35b-a3b-darkfrost-1m`; data and
results live under `/home/qwen4-uncensored/bench/`.

| script | what it measures | result |
|---|---|---|
| `hard_battery.py` | A: AIME 2024 (30, thinking on, greedy). B: MMLU-Pro. C: 12 codes planted in a 308k-token document, "list every one". D: picking the right tool from 20 | A **25/30**, C **10/12**, D **20/20**. B is superseded, see below |
| `mmlu_balanced.py` | MMLU-Pro, 20 per category (280), thinking off | **210/280 = 75.0%** (11 answers it couldn't parse) |
| `aime_tool.py` | AIME 2024 with a sandboxed `python` tool, up to 10 rounds, then a forced final answer | **29/30 = 96.7%**, 4.0 tool calls per problem, 349 s |
| `temp_ab.py [T] [REPS]` | HumanEval and AIME, greedy once and REPS runs at temperature T | at 0.8: HumanEval 157/156/155 vs 156 greedy; AIME 24/26/25 vs 25 |
| `needle_retrieval.py` | the same 12-code document, but `/search` regex first and only the shortlist sent to the model | **12/12**, 5,365 prompt tokens, 1.2 s (vs 10/12, 308,534 tokens, 81 s) |

MMLU-Pro by category: physics 20, biology 18, economics 18, chemistry / CS / engineering / math 16,
business / health 15, philosophy / psychology / other 14, **history 10, law 8** (each out of 20).

## Before reusing a number

- `hard.json`'s `B_mmlu_pro` (83.0%) is **not** an MMLU-Pro score. MMLU-Pro's test
  split is sorted by category, so its first 300 rows are all business questions. Use
  `mmlu_balanced_result.json`, which samples evenly across categories.
- AIME with the tool and AIME without it are different claims; label which one a
  number is. The first tool harness had no forced final answer: problems that used up
  every round returned nothing, and it scored **22/30**, *below* no-tool. Every tool
  loop needs a final answer it is forced to give.
- `needle_retrieval.py` searches for a known pattern (`CODE-[A-Z0-9]{6}`). That proves
  retrieval for patterned lookups (codes, ids, amounts), not for ranking prose. Run
  case-sensitive: with `ignore_case` on, `[A-Z0-9]` also matches lowercase, the
  shortlist grew to 79k characters, and the model scored **9/12**, worse than reading
  the whole document.
- The datasets are not committed. AIME 2024 and MMLU-Pro come from their public
  Hugging Face datasets; the scripts expect `aime2024.json` and `mmlu_pro_balanced.json`
  beside the results.
