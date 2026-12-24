# HF deliverable #2: code-preserving prune of Muse-Glimmer 1.5 30B

Plan, 2026-12-24. No pruning has been run. **Baselines are in, and they argue
against it: see Progress. Recommended status: paused.** Every number is labelled
**measured here**, **published** (someone else's card, not reproduced),
**supplied** (from the brief, not re-checked) or **computed**.

## Decision

Build a **5-10 % FFN-neuron prune chosen by code importance, with the surviving
weights refitted**, and publish it only if it beats plain quantisation at the
same file size.

- Do not attempt 20 %. A published 20 % static prune of this exact model fell
  from 97.5 % to 27.3 % accuracy.
- Do not expect speed on the 5090. The published 10 % prune ran at 352 tok/s
  against 354 when everything fits on the card.
- The likely winner is the 3090 lane, where the freed bytes buy precision that
  lane is short of. The 5090 is the build and reference card.
- A negative result is publishable: "at equal bytes, quantise, don't prune".

"Best use of connections, not most" is read here as **quality per surviving
weight at a fixed byte budget**, with code as the ability that may not drop.

## Why this model

| candidate | fact | verdict |
|---|---|---|
| DeepSeek Flash | 763B parameters, 510 GB (supplied) | too large to prune on this hardware |
| Loyal-Puli-30B | ternary, 27.85B parameters, 6.9 GB (published) | a warning about code, not a base |
| **Muse-Glimmer 1.5 30B** | the 5090 lane; Apache 2.0; BF16 weights public | **target** |

### What Puli shows, and which model it is compared with

| benchmark | Muse-Glimmer 1.0 | Loyal-Puli-30B | Muse-Glimmer 1.5 | Loyal-Puli-1.5 |
|---|---:|---:|---:|---:|
| HumanEval+ | 90.9 | 76.2 | 93.9 | 82.9 |
| MBPP+ | 80.7 | 65.9 | not on card | not on card |
| IFBench | 66.0 | 44.7 | not on card | not on card |

All published, from the two Loyal cards. **The 90.9 / 80.7 / 66.0 baselines are
Muse-Glimmer 1.0, not the 1.5 model we serve.** Do not use them as our
baseline. The successor on 1.5 still loses 11 points on HumanEval+.

Puli kept every connection and cut each to about 1.6 bits; code and instruction
following paid most. We test the opposite trade: fewer connections, more bits each.

**Licence:** Puli's changes are under the "No Anthropic License", which bars use
with Anthropic products, Claude Code included, in automated workflows. Cite its
public scores only. Do not download, run, distil from or merge its weights in
this project. Start from Meta's Apache-2.0 weights.

## Where the weights are

From Meta's `config.json`: 52 layers, hidden 6656, FFN 19,968, 32 query / 2 KV
heads, 3 sliding-window layers to 1 global. Computed, text model only:

| part | weights | share |
|---|---:|---:|
| FFN (gate, up, down) | 20.73B | 74.4 % |
| attention Q, output, gate | 4.25B | 15.3 % |
| embeddings + output head | 2.69B | 9.7 % |
| attention K, V | 0.18B | 0.6 % |
| **total** | **27.85B** | |

- **FFN: prune this.** It is where the bytes are.
- **Attention: leave alone.** Only 2 KV heads, and global layers carry the
  long-context retrieval we just verified.
- **Whole layers: leave alone.** Skipping single FFN layers gave 0.3-54 % top-1
  agreement (published).
- **Vocabulary: leave alone in v1.** The DFlash-2 drafter must agree with the
  target on token ids, and dropping non-Latin tokens can break code that
  contains such strings.

## Prior art to beat

[sambit9238/Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF](https://huggingface.co/sambit9238/Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF)
already does the obvious version. All published:

| | official Q4_K | 10 % pruned |
|---|---:|---:|
| file | 15.69 GB | 14.52 GB |
| HumanEval, 82 tasks | 93.9 % | 90.2 % (95 % CI of change: -9.8 to +2.4) |
| code answers that loop to the token limit | not split out | 6.1 % |
| draft acceptance | 45.0 % | 42.7 % |

It selects neurons by how often they rank in a token's top 20 % by activation,
over mixed calibration text, with no refit. It cut 9 layers hard (0, 2, 45-50;
layer 1 slightly) and left 43 untouched. It did not test tool calls or context
above 16K. Our additions are the three things it skipped: **a code-weighted
score, a refit, and an equal-bytes comparison.**

## The bar: equal bytes

Sizes and top-1 agreement with BF16 for the unpruned uncensored GGUFs
(published, AtomicChat card):

| quant | GB | text top-1 |
|---|---:|---:|
| Q6_K | 22.87 | 96.85 % |
| Q5_K_M | 19.81 | 96.08 % |
| IQ4_XS | 15.22 | 94.91 % |
| IQ3_S | 12.52 | 92.06 % |

Our lane doc records 95.32 % for Q5_K_M; the source of the gap is unknown, so
stage 0 re-measures both arms rather than mixing the two figures.

Computed effect of pruning at an unchanged quant mix:

| FFN cut | weights removed | Q5_K_M becomes | IQ3_S becomes | average bits if 12.52 GB is kept |
|---:|---:|---:|---:|---:|
| 5 % | 1.04B (3.7 %) | 19.07 GB | 12.05 GB | 3.60 -> 3.73 |
| 7.5 % | 1.56B (5.6 %) | 18.70 GB | 11.82 GB | 3.60 -> 3.81 |
| 10 % | 2.07B (7.4 %) | 18.34 GB | 11.59 GB | 3.60 -> 3.89 |

On the 5090, 10 % frees about 1.5 GB. Dropping to IQ4_XS frees 4.6 GB for about
1.2 points of top-1. That is a hard bar, and why the 3090 is the better bet.

## Method

1. **Base.** `meta-models/Muse-Glimmer-1.5-30B` BF16, revision pinned, SHA-256
   recorded. Always quantise from BF16, never requantise a GGUF.
2. **Calibration text**, about 100k tokens per bucket, kept separate:
   code (permissively licensed repos: Python, C/C++, Rust, Go, TypeScript,
   shell, diffs), tool calls and JSON, instructions, general prose. Exclude
   HumanEval, MBPP and every evaluation item; run a 13-gram overlap check and
   save its output. Hold out 10 % of each bucket.
3. **Score each neuron per bucket.** For neuron *i*, the mean over tokens of
   `(gate_i * up_i)^2 * ||down_i||^2`: what it writes, not only whether it fires.
   Normalise within layer and bucket, then take
   `max(code, tools, 0.5 * instructions, 0.5 * prose)`. Using the maximum means
   a neuron vital to code cannot be averaged away.
4. **Allocate the cut across layers** greedily by measured held-out output error
   per weight removed. Cap any layer at a 50 % cut (prior art went to 82 %).
   Round widths to multiples of 256, the k-quant block size.
5. **Refit `down_proj`.** Solve a ridge regression per pruned layer so the kept
   neurons reproduce the dense FFN output. Closed form, no training run. The
   19,968-square Gram matrix is 1.6 GB at float32. Fit after the preceding
   layers are pruned, so each layer corrects for real inputs. FFN output passes
   through an RMSNorm before the residual add, so measure error after that norm.
6. **Export.** Per-layer `feed_forward_length`, then the same imatrix and quant
   recipe for pruned and unpruned arms. Stock llama.cpp rejects per-layer widths
   for this architecture; the prior-art repo publishes a 3-line loader patch.
   Review it and build to a new path, leaving the lane binary alone.

BF16 text weights are 55.7 GB, so they do not fit a 32 GB card. Steps 3-5 stream
one layer at a time and cache activations. Check host RAM and disk first; allow
about 200 GB of disk for weights, activations and exports.

## Arms

| arm | cut | score | refit | purpose |
|---|---:|---|---|---|
| A0 | 0 | - | - | Q5_K_M, current 5090 reference |
| A1 | 0 | - | - | IQ4_XS and IQ3_S, quantisation-only controls |
| B | 10 % | activation frequency | no | reproduce prior art |
| C | 10 % | code-weighted | no | does the score help? |
| D | 10 % | code-weighted | yes | does the refit help? |
| E | 5 % | code-weighted | yes | fallback if D fails on code |
| F | best of D/E | as chosen | yes | **quantised to 12.52 GB, against IQ3_S** |

F is the deliverable's headline comparison. If D passes easily, try 12.5 % once;
stop there.

## Evaluation and gates

Same harness, prompts, seeds, reasoning effort and token limit for every arm.
Re-measure baselines; never subtract from a published score. Set the token limit
high enough that A0 is not truncated: the needle run gave TRUNCATED at 64 tokens
and FOUND at 256 on the same prompt.

| gate | test | pass |
|---|---|---|
| G1 screen | held-out top-1 and KL per bucket (`bench/ppl_kl.py`) | code top-1 no worse than the A1 quant nearest in size |
| **G2 code** | HumanEval+ and MBPP+, paired by task | pooled change >= -1.0 point **and** lower 95 % bound >= -3.0, against the unpruned model at the same quant |
| G3 loops | answers that hit the token limit | no more than 1 point above that control |
| G4 instructions | IFBench | change >= -2.0 points |
| G5 tools | tool-call suite, `bench/qwen4_bench_suite.py` | no more failures than that control |
| G6 context | the six needle arms, `--max-tokens 256` | 6 of 6 FOUND |
| G7 drafting | acceptance and tok/s on the lane doc's fixed prompts | code tok/s within 3 % of that control |
| **G8 value** | F against IQ3_S at equal bytes | pooled code score higher, lower 95 % bound above 0 |

- G1 to G7 decide whether the prune is safe. **G8 decides whether it is useful.**
  Passing the first seven alone means "smaller, slightly different", and the
  card must say so.
- HumanEval+ is 164 tasks, so one task is 0.6 points. If G8 lands inside the
  noise, report "no measurable difference", not a win.
- Add one code set newer than the calibration text, since HumanEval and MBPP are
  widely leaked. Report it; do not gate on it.
- `needle.py` uses one fixed code for every arm. Add a `--seed` option before
  G6 so a repeat run is a new needle.
- Scoring executes model-written code. Run it in a container with no network.

## Stages and stop rules

| stage | work | stop if |
|---|---|---|
| 0 | pin weights, build patched llama.cpp, re-measure A0 and A1 | the unpruned GGUF does not give identical greedy output on patched and stock builds |
| 1 | calibration set, scores, arm B | B is far from the published 10 % result: fix the pipeline first |
| 2 | arms C and D, G1 then G2 | D is no better than B on code: skip to E |
| 3 | arm E if needed, then F | neither D nor E passes G2: publish the negative result |
| 4 | G3 to G8 on the finalist | G8 fails: publish as a study, do not deploy |
| 5 | model card, owner review, upload | no owner approval |

GPU work goes through the box's scheduler or lease, in a window the owner agrees,
because it takes the lane down. Keep `start.sh` untouched, use a separate
`start.sh.<tag>`, and check `/health` after restoring. The 5080 is on owner hold.

## What ships

- GGUF of the finalist, plus BF16 safetensors if a loader for per-layer widths exists
- `kept_neurons.json`, per-layer widths, loader patch, pruning and refit scripts
- raw per-task results for every arm, including the failed ones
- a card with the equal-bytes table first, prior art credited, limits stated,
  Apache-2.0 licence and Meta's usage policy

Say on the card that vision and safety behaviour are untested unless we test them.

## Owner decisions (2026-12-24)

1. **3090 lane quality is worth the GPU time:** yes. Arm F is the headline.
2. **Base:** owner unsure, so the recommended default applies: Meta's stock 1.5,
   revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. Can change until scoring
   starts. The uncensored edit changes `down_proj` in all 52 layers, so a lane
   build needs its own scores and refit; a stock mask cannot be copied over.
3. **Taking the 5090 lane down:** approved. Go through the lease queue, behind
   the job already waiting, and queue only when a GPU step is ready to run:
   a queued claim stops the lane's own lease from renewing.

Disk on 2026-12-24: 139 GB free on the 5090's `/home` before the 59.6 GB base
download, 1.1 TB free on the 3090's `/mnt/modellib`. Exports and cached
activations that do not fit go to the latter. Host RAM on the 5090 is 60 GB, so
layer streaming is required, not optional.

## Progress

**Stage 0, first half: passed (2026-12-24).** Measured on the 5090, all files in
`/home/muse-prune`.

- Base weights downloaded at the pinned revision. All 13 LFS files (12 weight
  shards and the tokenizer) match Hugging Face's SHA-256 values.
- llama.cpp b13638 (`cbe12fc`) built with and without the per-layer-width patch.
- Greedy parity on the unpruned uncensored Q5_K_M: 8 fixed prompts, 256 tokens
  each, 16,384 context, q8_0 KV.

| comparison | identical outputs |
|---|---:|
| unpatched, run twice | 8 of 8 |
| lane's release binary vs unpatched build | 8 of 8 |
| **unpatched vs patched** | **8 of 8** |
| **unpatched vs patched, DFlash-2 drafter on** | **8 of 8** |

A first run gave the same table but was void: the binaries carry an RPATH to
`build/bin`, so both arms loaded the unpatched library. The harness now fails if
an arm maps a library outside its own folder. This shows the patch is harmless on
unpruned files; loading a file with per-layer widths is still untested.

Turning the drafter on changes the text on 6 of 8 prompts, in both builds.
**Every arm in a comparison must therefore use the same drafter setting.**

**Stage 0, second half: baselines measured (2026-12-24).** Low reasoning effort,
greedy, 8,192-token limit, one request at a time, EvalPlus 0.3.1. 540 tasks:
`HumanEval/32` and `Mbpp/255` are dropped because their own reference solutions
fail the scorer. Harness: [`bench/prune`](../bench/prune). Raw answers and
per-task results: `bench/results/muse-qwen4-code-low-20261224`.

| arm | HumanEval+ (163) | MBPP+ (377) | pooled | change vs Q5_K_M (95 % CI) | tokens | generation |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer Q5_K_M, 19.8 GB | 155 | 292 | 82.8 % | - | 214k | 782 s |
| Glimmer IQ4_XS, 15.2 GB | 152 | 304 | 84.4 % | +1.7 (-0.4 to +3.7) | 222k | 752 s |
| Glimmer IQ3_S, 12.5 GB | 156 | 298 | 84.1 % | +1.3 (-0.4 to +3.1) | 224k | 784 s |
| Qwen4 tc-cvec-4kxl, low | 146 | 290 | 80.7 % | -2.0 (-4.8 to +0.7) | 240k | 385 s |
| Qwen4 tc-cvec-4kxl, thinking off | 145 | 295 | 81.5 % | -1.3 (-4.1 to +1.7) | 171k | 270 s |

- **IQ3_S shows no measurable code loss**, so G8 has nothing to win back: a
  pruned file at 12.52 GB would have to beat a model already level with Q5_K_M.
- The three Glimmer quants are a tie. The smaller ones are not proven better.
- Glimmer IQ4_XS and IQ3_S beat Qwen4 low by 3.7 (+0.9 to +6.5) and 3.3 (+0.6 to
  +6.1) points. Q5_K_M against Qwen4 low is not resolved. Intervals are not
  corrected for making several comparisons.
- Qwen4 generated about twice as fast. Both sides used their own drafter and
  engine. It is our tuned ThinkingCap build with a control vector, and Glimmer is
  the uncensored edit, so neither row is the stock model.
- One run per arm on short Python functions. Long agentic coding, tool use and
  higher effort are untested, and are where a quantisation loss could still hide.

Next, only if the prune is still wanted: a harder coding test on Q5_K_M and
IQ3_S. No gap there means close this plan and publish the IQ3_S result instead.

## Sources

- In this repo: [`muse-glimmer-lane-20261223.md`](muse-glimmer-lane-20261223.md),
  [`hf-needle-eval-20261224.md`](hf-needle-eval-20261224.md)
- [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (card, `config.json`)
- [Loyal-Puli-30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B),
  [Loyal-Puli-1.5-30B](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) (cards only)
- [FFN-Pruned10](https://huggingface.co/sambit9238/Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF) (card, patch)
- [AtomicChat uncensored GGUFs](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (card)
- [OpenUncensored 1.5](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (which tensors the edit changes)
