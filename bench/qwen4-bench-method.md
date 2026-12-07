# How we prove an optimisation on these lanes

One run is an anecdote. These lanes have prefix caching, thermal drift and a 30 GB box
fighting its own page cache, so a single before/after pair can be wrong by 2×. The rule
below is what turns a change into a number we can defend.

## 1. The shape of a valid experiment

| requirement | why | how the harness enforces it |
|---|---|---|
| one config flag differs between arms | two changes at once cannot be attributed | `mkcfg.py` writes the trial config from the base, changing only named flags |
| arms interleaved A B A B … | clocks and thermals drift across a run; interleaving puts both arms in the same drift | `qwen4_ab.py decode` alternates per rep |
| ≥5 reps per arm | at the observed stdev (~8-12%) five reps put the 95% CI near ±10% | `--reps 5`, every sample kept |
| decision by CI, not by means | a 3% "win" inside the noise is not a win | bootstrap CI on the ratio of medians; verdict is `faster` / `slower` / `inconclusive` |
| same prompt tokens in both arms | decode cost depends on real context, and filler estimates drift 3× | the harness reports `prompt_tokens` from the server and refuses to compare arms whose counts differ by >2% |
| quality guard alongside speed | a faster config that drops a needle or breaks an envelope is a regression | run `needle,rosetta` on the winning config before adopting it |
| the lane is warm | expert pre-fill and CUDA graphs change the first numbers | wait for `pre-filled 10240 of 10240 slots` in the engine log |

## 2. Metrics that actually decide

| metric | unit | how it is measured | why it matters here |
|---|---|---|---|
| decode | tok/s | completion ÷ (wall − TTFT), TTFT from a `max_tokens=1` call | the number people quote; inflated if prefill is folded in |
| TTFT | s | the `max_tokens=1` call | the only latency a user feels on a long prompt |
| **tok/J** | tokens per joule | mean package watts × wall, from `nvidia-smi` sampled at 4 Hz | both cards sit near their power limit; a speed win that costs the same watts is a different win than one that does not |
| aggregate @N streams | tok/s | N concurrent 128-token requests | the metric that decides whether batching is worth VRAM |
| quality | pass/fail | needle at 60% depth, Rosetta envelope validity (judged by `rosetta_envelope_v2.decode_event`) | a gate, not a score |
| backoff | pass/fail | after a tool answers "rate limited, retry in N s", the reply must contain no tool call | an agent loop that trusts the model to wait hammers the limited service |
| HumanEval pass@1 | % of 164 | `bench/humaneval_score.py`, greedy, prompt kept in the scored program | code correctness the tool and needle tests do not see |

## 3. Confounders we have already been bitten by

1. **Prefix cache.** The second identical request skips prefill, so `wall` can be shorter
   than the TTFT measured a moment earlier. Always derive decode from the uncached first
   call or subtract a separately measured TTFT; the harness does the latter and flags
   `prefill_cached`.
2. **Reasoning tokens.** A reasoning model spends the completion budget thinking. Budget
   at 2,500 tokens for structured output, or the JSON is truncated mid-object and scored
   as a model failure when it was a harness failure.
3. **PLE paging.** `--ple-io ram` on a 30 GB box locks 11.5 GB and the OOM killer takes
   the process; every trial on the 32 GB cards runs `--ple-io direct`.
4. **Serialisation.** Without `--batch N` the server answers one request at a time, so a
   concurrency test measures the queue, not the card. Always state the batch setting with
   any concurrency number.
5. **Power.** A 5090 at 490 W and the same card at 400 W are different machines. Report
   watts with every arm.
6. **A shared prefix between depths.** Every depth used to start with the same filler, so
   the deeper TTFT call reused the shallower prompt's cache and "cold" prefill read 7.4k
   to 12k tok/s. Each request now starts with its own `[bench run <hex>]` line. A tag at
   the end does not help: prefix matching stops at the first token that differs.
7. **An absent judge scored as a failure.** With no Rosetta validator loaded, every
   envelope was recorded invalid (0/3, 0/3) while the replies were well formed; with the
   validator the same model scored 3/3 and 3/3. A test nothing judged is `skipped`, and the
   scorecard shows "-". The suite finds the validator from `--rosetta-module`,
   `$ROSETTA_MODULE`, a copy beside the script, or the sibling `rosetta` checkout.
8. **A scorer that drops the prompt.** HumanEval problems define helpers and imports in
   the prompt; scoring only the extracted code under-counted Dark-Frost by 7 problems
   (89.6% vs 93.9%).
9. **Live traffic on the lane.** A lane with a client on it cannot give a decode rate:
   on 2026-12-07 the same Dark-Frost lane read 532 then 835 tok/s at 1.5k, and 330 then 46
   at 85k, between an idle run and one shared with a bot. Check the serve log for
   other prompts during the run, and discard rate rows from a busy run; quality rows
   survive.
10. **A dataset slice sorted by category.** MMLU-Pro's test split is ordered by category, so
    "the first 300 rows" are all business questions and scored 83.0%. Sampled evenly,
    20 per category, it is 75.0%. Stratify before quoting any subset.
11. **A tool loop with no forced final answer.** AIME with a Python tool first scored 22/30,
    below the 25/30 without a tool, because problems that used up every round returned
    nothing. With a forced "answer now" turn it scored 29/30.
12. **Case-insensitive retrieval of a case-sensitive pattern.** `[A-Z0-9]` under IGNORECASE
    matched lowercase words too: 21 "hits" for 12 codes, a 79k-character shortlist, and
    9/12, worse than reading the whole document. Run patterned searches case-sensitive.

## 4. Experiment matrix (in order, each with its predicted outcome written first)

| # | change | predicted | metric that must move | kill criterion |
|---|---|---|---|---|
| 1 | `--kv-resident` 786432 → 1048576 / 524288 | full resident is faster at ≤85k, may not fit | decode at 1.5k/10.7k/42.7k/85.4k | no gain ≥5% or start fails |
| 2 | `--batch 4` + `--batch-mtp` @262k | aggregate ×2.5-4 at 4 streams | aggregate tok/s at 1/2/4/8 | aggregate gain <50% |
| 3 | `--native <shard1>` | fixes long-context decode collapse via the indexer path | decode at 42.7k and 85.4k | gain <10% or quality guard fails |
| 4 | `--spec 2/4/6`, `--spec-min-p` 0.25-0.5 | MTP accept rate is the lever, 4 may not be optimal | decode at 10.7k | gain <5% |
| 5 | `--suffix-draft 32 --lookup-chain 2` | helps edit-style prompts, nothing on chat | decode on a quote-the-input prompt | gain <5% on that prompt class |
| 6 | `--kv q4_0` vs int8 | q4_0 is faster and smaller; int8 is more accurate | decode + needle quality | any needle miss |

## 5. Reporting template

Every result lands as one row and one file:

```
test  context  arm A            arm B            ratio [95% CI]   verdict        tok/J A→B
decode 85,384  resident 786432  resident 1048576  x.xx [x.xx,x.xx] faster/slower  a → b
```

and the JSON from `qwen4_ab.py --out` is committed next to it, so the claim can be
re-derived without re-running the GPU.

## 6. The gate

`qwen4_ab.py gate --result new.json --baseline accepted.json --max-regress 0.05` fails
when a lane's median decode drops more than 5% against the accepted baseline. Wire it
into `.mission.json` so a config change that is not a win cannot ship quietly.
