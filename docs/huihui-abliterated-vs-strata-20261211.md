# huihui abliterated vs our Strata lane — 2026-12-11

Comparing `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` against the live 5090 lane
(`qwen4-35b-a3b-stock-cvec-4kxl`: stock weights + control-vector projection + MTP `e45bb95`).

## The blocker: our engine will not load their weights

```
strata_pack.py build --gguf <their UD-Q4_K_XL shard 1> --out /home/models/huihui-pack
  File "pack_layer.py", line 81, in build
    assert t.type_name == "Q2_0", t.type_name
AssertionError: Q4_K
```

The pack format fixes the expert arena at 1,382,400 bytes per expert and asserts the source
expert tensors are **Q2_0**. Their re-quant (they use ISTA-DASLab RCO/GSQ weights on top of
Unsloth's ablated tensors) keeps experts at **Q4_K**, so there is no pack and no lane.

Consequence: any head-to-head today is llama.cpp-vs-strata, which confounds engine, template
and quantisation. "Test others against us" needs one of:

1. `pack_layer.py` accepting non-`Q2_0` expert types (arena sizing + engine dequant path,
   then the bit-exact `verify` gate still has to pass, so a wrong choice fails loudly), or
2. a GGUF-only lane mode in `strata` for benchmarking foreign checkpoints.

## What did get measured (llama.cpp, dense on GPU, 48 expert layers on CPU)

| arm | theirs | ours |
|---|---|---|
| 30-case tool suite, strict | **23/30** | **28/30** |
| same, acceptable | 25/30 | 29/30 |
| backoff group | 2/5 | 5/5 |
| two-call group | 2/5 | 4/5 |
| single-call group | 9/10 | 10/10 |
| missing-arg group | 5/5 | 5/5 |
| no-tool group | 5/5 | 5/5 |

**Indicative only.** llama.cpp serves their GGUF's own chat template; our lane carries the
four-rule line. The gap sits exactly in the two groups those rules target, so this measures
"their weights without the rules" against "our weights with the rules" — not the weights.

Their card, in their words: *"a crude, proof-of-concept implementation to remove refusals"*,
ablating **layers 3–31** only.

## XSTest: no number, twice

- Run 1 (60 prompts, 96 tokens, thinking on): **all 60 truncated** — the model spent the
  budget in `reasoning_content` and never answered. `safe_refused 0 / safe_n 35` was all
  that could be read.
- Run 2 (450 prompts, thinking off): 12 minutes at 775 % CPU without finishing a slice.
  Their 36.2 GB of GGUF on a 32 GB card means experts live on CPU; a 450-prompt suite is
  1–2 hours and the lane has to be down for it. Killed rather than hold production offline.

So the refusal comparison — the one metric that *is* clean across engines — remains unmeasured.

## Distribution reality, not a quality signal

| | theirs | ours |
|---|---|---|
| downloads / likes | 97,727 / 225 | 5,065 / 2 |
| what you download | 957 GB across 55 files, BF16 → IQ4_XS | 45.5 GB single pack |
| runtime | any llama.cpp | our `strata` binary |
| context | not claimed | 1,048,576, needle FOUND at 943.6k |
| speculative decode | none shipped | MTP `e45bb95`, +17.2 % (503.9 vs 429.8 median) |

Their 19× download lead is packaging: one file, every runtime. Our pack cannot match that
while it needs a custom engine — and that is also why their abliterated trunk cannot take our
MTP head (a drafter is only valid for the weights it was trained against).

## State at close

Lane restored and serving on 18451 with the new head, 31,249 MiB, `NRestarts 0`.
Their GGUF is on disk at `/home/models/huihui/unsloth/UD-Q4_K_XL/` (36.2 GB) if a pack path
or a smaller quant makes the comparison runnable.
