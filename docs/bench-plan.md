# Benchmarking the local models: a cheap screen and three agentic suites

Two different questions, two different instruments. The screen asks "did the
quantization damage the model", costs minutes, and can be re-run on every config
change. The agentic suites ask "can it actually finish work", cost GPU-days, and
should only ever be spent on arms the screen did not eliminate.

## 1. The screen — `bench/ppl_kl.py`

Perplexity, top-1 agreement and KL divergence, all from one pass per arm.

| metric | what it catches | what it misses |
|---|---|---|
| PPL (mean NLL on fixed text) | general damage, and it is absolute, so it needs no reference | anything the corpus does not exercise |
| top-1 agreement | a model that now prefers a different token | a model confidently wrong in the same way as before |
| KL (over union of top-k, both directions) | how much probability mass moved | mass outside the top-k — so every KL ships with its coverage |

Design decisions worth knowing before reading the numbers:

- **One pass per arm.** The probe writes every position's top-k distribution to
  `bench/results/<label>.jsonl.gz`; every comparison afterwards is arithmetic
  over those files. Three arms cost three passes, not nine.
- **It refuses to compare across tokenizers.** Past 1% position mismatches the
  comparison exits 3 instead of emitting a plausible number. Two different
  tokenizers split one word into one token and three, and every aggregate after
  that is misaligned arithmetic.
- **The corpus is frozen into `bench/corpus/corpus-v1.jsonl`** (29 segments,
  54,300 chars, ~13.6k tokens; 14,900 scored positions) and mixes prose, code,
  JSON, a numeric table and dialogue, so damage to code cannot average away
  against prose.
- **KL is truncated at top-20 per position.** Reported coverage on this corpus is
  printed with every result; if coverage drops much below 1.0 the number is a
  floor, not a value.

Run it:

```bash
python3 bench/ppl_kl.py build-corpus --out bench/corpus/corpus-v1.jsonl
python3 bench/ppl_kl.py probe --base-url URL --model NAME --label q3k \
    --api-key-file PATH --out bench/results/q3k.jsonl.gz
python3 bench/ppl_kl.py compare --ref bench/results/iq4xs.jsonl.gz \
    --cand bench/results/q3k.jsonl.gz
```

## 2. The agentic suites

All three are Harbor-format task datasets, so one harness runs all of them. The
facts below are from the datasets' own repositories, checked 2026-11-30.

| suite | tasks | tasks to run | harness | notes |
|---|---|---|---|---|
| DeepSWE v1.1 | 113 (5 languages) | `pier run -p deep-swe/tasks -n N --sample-seed 0` | Pier (`uv tool install datacurve-pier`), agent `mini-swe-agent` | original tasks, hand-written verifiers, 9,000 s cap per rollout, binary reward, graded in a pristine container from the committed diff |
| Terminal-Bench 2.1 | 89 | `harbor run -d terminal-bench/terminal-bench-2-1` | Harbor | prebuilt images, no builds; 28 tasks fixed versus 2.0; `qemu-startup` and `qemu-alpine-ssh` are known-broken upstream |
| SWE-bench Pro V2 | 642, HARD-51 subset | `harbor run -p v2/tasks` | Harbor + `v2/tooling` | public `ghcr.io/scaleapi/swe-bench_pro-v2:<id>` images; locked protocol re-grades the diff in a fresh container with the network closed except the model endpoint |

Order matters. Do the cheap one first: Terminal-Bench 2.1 has prebuilt images
and terminal-shaped tasks, and it separates a model that can drive a shell from
one that cannot. DeepSWE is the most expensive per task and the most informative
about long-horizon coding. SWE-bench Pro is the widest distribution, so it is the
right choice only once the other two have already told you which arms are worth
the images.

### Statistical honesty

Pass rate on a subset of N tasks is a coin flip with wide error bars. 95% Wilson
intervals:

| N | observed 3/10 | interval width |
|---|---|---|
| 10 | 30% | 11–60% |
| 25 | 30% | 16–49% |
| 50 | 30% | 19–44% |

So a 10-task run can tell 40% from 0% and cannot tell 30% from 40%. Report the
interval, not the point, and never rank two arms whose intervals overlap. If two
arms land within noise, re-run only the tasks where their outcomes differed —
that is the paired comparison, and it is far cheaper than widening both samples.

### Cost, sized to one 32 GB card

At roughly 20–25 output tokens/s for a 40B Q3 on this card, and agent
trajectories that run 40–120k output tokens, one task is 30–90 minutes of wall
time. Fifteen tasks across three arms is about 45 GPU-hours — two nights. Two
consequences: run one rollout per task (pass@1), and run the suites in the order
above so a broken arm is discovered on the cheapest suite.

## 3. Prerequisites, measured on this lab

- Docker is installed and running on the GPU host (29.9.2) and on the Windows
  workstation (Docker Desktop 29.9.3). The GPU host's `/` has 3.2 GB free and its
  `/home` has 1.4 TB, so **move the docker data-root to `/home` before pulling
  images** or the first suite will fill the root filesystem.
- `harbor` and `pier` are not installed anywhere yet. Both install with `uv tool`.
- The model endpoint must be reachable from inside the agent container. On the
  GPU host vLLM listens on the LAN address; from a container that is the docker
  bridge gateway rather than `127.0.0.1`, and SWE-bench Pro's locked protocol
  needs that host passed as `--allow-agent-host`.
- Run the oracle first, before blaming the model:

  ```bash
  harbor run -d terminal-bench/terminal-bench-2-1 -a oracle -l 5
  ```

  A harness that cannot pass its own reference patches produces scores that look
  like model failure and are not.

## 4. Reporting

Every run reports, per arm: suite name and version, subset size and sampling
seed, harness commit, engine and KV dtype, window, one-rollout pass rate with a
Wilson interval, mean output tokens and wall time per task, and the tasks that
failed with their verifier output. A score without those is not comparable to
anything, including a rerun of itself.

## 5. Measured so far

### 5.1 Same engine, same corpus (vLLM 0.34, NVFP4 KV, corpus-v1, 14,900 scored positions)

The weights quant is where quality goes; the KV dtype is noise next to it.

| comparison | PPL ref -> cand | ΔPPL | top-1 agreement | KL (ref‖cand) | JSD |
| --- | --- | --- | --- | --- | --- |
| 40B IQ4_XS vs 40B Q3_K | 5.3400 -> 5.7890 | **+8.41%** | 85.44% [84.86, 86.00] | **0.406** | 0.0271 |
| 40B Q3_K fp8 KV vs nvfp4 KV | 5.7824 -> 5.7890 | +0.11% | 96.87% [96.58, 97.14] | 0.0563 | 0.00268 |

Same corpus, same prompts, same tokenizer (2 mismatches in 14,900 positions, both
attributable to the tokenizer pair, not the model). The 3-bit file buys a 262,144
window at 372,244 pool; the 4-bit file buys quality at 183,006 pool. A 74x gap
between the two effects, so quant choice is a quality decision and KV dtype is a
capacity decision.

### 5.2 The live lane, corpus-v2 (66k tokens, 74,957 scored positions)

40B IQ4_XS, NVFP4 KV, 180,224 window, 5090 32 GB.

| metric | measured |
| --- | --- |
| PPL | 4.5894 (mean NLL 1.52375) |
| needle at depth | 5/5 passcodes at 151,475 prompt tokens |
| script-mixing canary, 5 seeds @ temp 1.0 | 0/5 |
| decode, concurrency 1 | 43.6 tok/s |
| decode, concurrency 8 | 68.4 tok/s aggregate (8.5 per request) |
| prefill | 1,922 prompt tok/s (45,439 tokens in 23.65 s -> ~17 s for 32K) |
| VRAM at full window | 31,367 MiB |

### 5.3 Window cost of the next quant up (same card, NVFP4 KV, 28.9 KiB/token)

| weights | file | GiB | predicted pool |
| --- | --- | --- | --- |
| IQ4_XS (measured) | 21.99 GB | 20.48 | **183,006** |
| Q4_K_S | 22.72 GB | 21.16 | ~158,000 |
| Q4_K_M | 24.20 GB | 22.54 | ~108,000 |

Q4_K_M is ~2-3% better PPL than IQ4_XS by the usual 4.85-vs-4.45-bpw gap and costs
41% of the window. Q4_K_M's ~108k does not fit the Chef lane's live 118,670-token
chat, so IQ4_XS is the only 4-bit arm that keeps that lane alive.

### 5.4 Published 27B-4bit numbers, with the harness that produced them

These are not interchangeable — the same 27B at 4 bits scores 82.8 on MMLU-Pro in
one harness and 57.5 in another.

| source | build / hardware | MMLU-Pro | GPQA-D | AIME'25 | IFBench/IFEval | LCB | decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QDA W4A16 card | 19.5 GB, vLLM, H100, thinking, 16-32 seeds, 32-82k caps | 82.8 | 81.9 | 89.4 | 67.6 | 86.9 | 107 tok/s @b1 |
| Minima NVFP4 W4A4 paper | 17.5 GiB, vLLM 0.27.1, RTX PRO 6000 96 GB | 79.7 | 85.1 | 86.7 | – | 78.5 | 1,154 tok/s @c32 |
| Bob's 5090 recipe | MLX 4-bit, one RTX 5090, letter-only, thinking off, 48-token cap | 57.5 ±4.8 | 41.9 ±6.8 | – | 80.5 ±5.5 | 50.0 ±14.8 | 262,144 window |
| Quesma | llama.cpp Q4_K_M 17 GB, F16 KV, xhigh effort | – | ≈BF16 | – | ≈BF16 | – | Terminal-Bench 2.1 ≈BF16 |

Consequences for any comparison against our lane:

- PPL cannot cross corpora (WikiText-2 7.68 vs our 4.5894 measures the text, not the model).
- Long-context recall is comparable as a ceiling: Minima RULER 100 at 32K/64K, our
  needle 5/5 at 151,475 — both saturate, so neither distinguishes the models there.
- The only honest head-to-head is a task score in a matched harness: MMLU-Pro
  400 letter-only and IFEval 200 strict (the 5090 recipe's exact settings) are the
  two cheapest that our card can also run, and they are the next step.

## 6. Task suites: 40B 4-bit vs 27B 4-bit

Same prompts, same grader, same decoding for both arms. `MMLU-Pro` first 400 test
items, 0-shot, letter-only. `IFEval` first 200 prompts with Google's own checks
(vendored by lm-eval; lm-eval 0.4.13's async client is unusable here, so the
transport is ours and only the grading is theirs).

### 6.1 Both arms on llama.cpp (identical flags, `--reasoning-budget 0`)

| arm | MMLU-Pro (n=400) | 95% CI | IFEval strict (n=200) | 95% CI | IFEval inst-level | wall (IFEval / MMLU) |
| --- | --- | --- | --- | --- | --- | --- |
| 40B IQ4_XS | **76.25%** | 71.9–80.2 | 38.5% | 32.0–45.4 | 48.3% | 1,107 s / 511 s |
| 27B Q4_K_M | 60.5% | 55.6–65.2 | **76.0%** | 69.6–81.4 | 84.2% | 242 s / 107 s |

The 40B is the better knowledge model by 16 points and the worse instruction
follower by 37. The 27B is 4.6× faster wall-clock on the same work.

### 6.2 Cross-engine check (vLLM arm against llama.cpp)

| arm | MMLU-Pro | IFEval strict |
| --- | --- | --- |
| 40B IQ4_XS on vLLM + NVFP4 KV | 66.0% | 50.0% |
| 27B Q4_K_M on vLLM (engine impossible: plugin geometry) | – | – |
| 27B Q4_K_M on llama.cpp | 60.5% / 59.5% | 76.0% / 76.0% |

The 27B reproduces to within 1.0 point across engines. The 40B does not: its vLLM
answers run past a 512-token cap mid-thought, which costs it 10 points of MMLU-Pro
and gains it 11 points of IFEval (a truncated answer that stops before it breaks a
constraint counts as following it). Treat the 40B's IFEval number as an upper bound
and its MMLU-Pro number as a lower bound; the 27B's numbers are stable and usable
as headline figures.

### 6.3 What this means for the two lanes

- Compliance and speed (agent work, tool calling, format-strict output): 27B.
- Long-context reading and knowledge (262k window, document QA): the 40B, and only
  because the 27B cannot be served above ~180k on this card at usable KV dtype.
- The 40B's instruction-following is its weak axis, not its quantization: the same
  file at 4 bits beats the 27B on knowledge by 16 points.
