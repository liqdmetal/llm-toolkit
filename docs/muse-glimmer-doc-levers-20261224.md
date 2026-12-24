# Muse-Glimmer doc levers against Rosetta and the lanes (2026-12-24)

Compares Meta's Muse Glimmer 1.5 docs with what Rosetta and the two Glimmer
lanes do today. Nothing was generated, restarted or edited for this note.

**Main findings**

1. Reasoning effort is the largest gap. Four Rosetta request paths send only
   `enable_thinking`, which the Muse template never reads, so they run at the
   default, `xhigh`. One is the live local check.
2. The lanes already carry Meta's sampling defaults. Rosetta overrides only
   `temperature` (0 to 0.6), and llama.cpp adds `min_p` 0.05, which Meta's docs
   do not list.
3. llama.cpp has its own Muse parser and separates `reasoning_content` on plain
   chat. It puts `commentary` text into `content`, where a client cannot tell it
   from the final answer.

## Sources

- Meta docs, saved pages: `prompting`, `deploy`, `recommended-settings`,
  `quantization`.
- Rosetta at `b37e6ec`, read only. The deployed `rosetta_cited.py` and
  `rosetta_lanes.py` match it apart from line endings.
- Both lanes' `GET /props` on 2026-12-24, and the llama.cpp source at tag
  b13638, the build both lanes report. "Parser source" below means
  `common/parsers/muse.cpp` in that tree.
- Saved raw answers in `bench/results/muse-qwen4-code-low-20261224/`.
- Rosetta's local-check log (metadata only), up to 2026-12-24 16:13.

Lanes: 5090 serves IQ4_XS, 3090 serves IQ3_S. Both are the uncensored edit.

## 1. `reasoning_effort`

**Docs.** Four levels; any other value is rejected. Reasoning is always on.

| level | strength | meant for |
|---|---|---|
| `low` | 8 | classification, extraction, simple questions, short tool loops |
| `medium` | 32 | general agentic work |
| `high` | 256 | multi-step reasoning, hard debugging, long tool loops |
| `xhigh` (default) | 512 | depth over latency |

A `Reasoning strength: <number>` line in the system prompt overrides the request.

**Lanes today.** `/props` lists all four levels on both. No server-side default is
set, so a request without the field gets `xhigh`. The template contains no
`enable_thinking`.

**Rosetta today.**

| path | sends | effective effort |
|---|---|---|
| `rosetta_lanes.py:114-139` (live narrator) | `reasoning_effort` from `ROSETTA_REASONING_EFFORT`, default `low` | `low` |
| `rosetta_llm.py:37,206-214` (condense, dream, plain narrator) | same variable | `low` |
| `rosetta_cited.py:57-70` (live local check, 5090) | `enable_thinking: true`, 6,000 tokens, 240 s | `xhigh` |
| `rosetta_followup.py:143-146` | `enable_thinking` only, 360 tokens by default | `xhigh` |
| `harness/tools.py:163-164` | `enable_thinking: false`, 4,096 tokens | `xhigh` |
| parked engine copy of `rosetta_llm.py` (fallback when no lane is picked) | `enable_thinking: false` | `xhigh` |

The `xhigh` rows are derived from the code and the template, not measured per
request. They apply when the path is pointed at a Glimmer lane.
`rosetta_dispatch.py:149` also sends only `enable_thinking`, but its router acts
only on `qwen4-` models, so it is not counted.

**What the local-check log shows.** The check mostly completes; it is slower.

| window | `ok` runs | model errors | median (no error) | p90 |
|---|---|---|---|---|
| 12-17 to 12-21 | 296 | 0 | 2.0 s | 4.1 s |
| 12-23 to 12-24 | 282 | 40 | 9.4 s | 18.7 s |

The served model changed between the windows, so effort is not proven to be the
cause. The 40 errors are dropped connections and HTTP 503s, not
budget failures. One run (12-23 15:16, 26.9 s) called the model and got empty
text without an error. That fits a spent budget, but `finish_reason` is not logged.

**Gap.**

- `request_body()` accepts `effort`, but `rosetta_lanes.chat()` never passes it.
  Effort is one value per process, not per task.
- The paths marked `xhigh` never chose that level.
- On b13638 a top-level `reasoning_effort: "none"` does not turn reasoning off for
  Muse. The server drops the field and the template falls back to `xhigh`
  (`tools/server/server-common.cpp:1707-1718`).

In this repo, `bench/suite_runner.py` and `bench/prune/code_eval.py` send `low`.
`bench/needle.py` sends no effort, so its needle runs were at `xhigh`.

## 2. Sampling: temperature 1.0, top_p 0.95, top_k 64

**Lanes today.** `/props` on both shows temperature 1.0, top_p 0.95, top_k 64 and
min_p 0.05. The first three are stored in the IQ4_XS GGUF. No `min_p` flag is in
the 5090's start script, so that value is llama.cpp's own default.

**Rosetta today.**

| path | temperature |
|---|---|
| narrator, condense, dream, harness tools | 0.2 |
| local check | 0.6 |
| follow-up | 0 |

None sends `top_p`, `top_k` or `min_p`, so each inherits the lane's values. Our
benchmarks run at temperature 0.

**Gap.** Temperature is the only doc default Rosetta departs from, and `min_p` is an
extra filter on top. The effect of either on Glimmer has not been measured. A low
temperature may still be right for cited narration; the docs do not settle that.

## 3. `reasoning_content`, `commentary`, `tool_calls`

**Docs.** The model addresses each message: `self` (reasoning), `commentary`
(progress updates), a tool name (call), or `user` (final answer). Reasoning should
come back in its own field and calls as `tool_calls`. Earlier reasoning goes back
as `reasoning_content` on the assistant message.

**Lanes today, from the parser source.**

| message | goes to |
|---|---|
| `to=self` | `reasoning_content` when reasoning extraction is on |
| `to=commentary` | `content`, joined with the final answer |
| `to=<tool>` | `tool_calls` |
| `to=user` | `content` |

**Evidence we have.** Plain chat at `low`, direct to llama.cpp: a reasoning field on
542 of 542 answers for each of three quants. Control markers in `content`:
Q5_K_M 0, IQ4_XS 0, IQ3_S 1. The IQ3_S case is a real leak: in `HumanEval/126` the
text contains `<|start|>assistant to=user<|message|>` partway through, after a
broken character, and then a code block.

**Rosetta today.** Both `chat()` functions return only `content`.
`reasoning_content` is dropped without being logged. `harness/tools.py:186` keeps
only `role`, `content` and `tool_calls` in the history.

**Gap.**

- Tool turns, commentary, higher efforts and requests through lane-gate are
  unverified.
- Reasoning is lost between tool turns, against the docs. The template supports
  preserving it (`supports_preserve_reasoning` is true).
- Commentary would reach a caller as part of the answer. No Rosetta code expects it.
- The local check does not look at `finish_reason`, so a cut-off reply looks like
  a normal one.

## 4. System-prompt shape

**Docs.** A one-line role, then `## Objective`, `## Priority rules` (numbered),
`## Tools`, `## Output`, `## Completion`. Put invariants first. Pass tools in
`tools` instead of describing them in the prompt.

**Rosetta today.** `rosetta.py:109` (`SYSTEM`) and `rosetta_citations.py:354`
(`SYSTEM_CITED`, extended by later rule blocks) open with a role line, then run
the rules together as prose. There are no sections, no numbered priorities and no
completion rule. `harness/tools.py:157` adds `TOOL_RULES` prose naming the tools
as well as passing `tools`.

**Gap.** The role line matches; the rest of the shape does not. The current wording
was tuned in blind rounds before Glimmer took over the lanes, so a rewrite needs
its own blind test. It is not in the proposal below, to keep that to three items.

## 5. vLLM and SGLang `muse` parsers

**Docs.** vLLM 0.35.0 or later:
`--reasoning-parser muse --tool-call-parser muse --enable-auto-tool-choice`.
SGLang 1.0.0 or later: the two parser flags. The 1.0 name `muse_glimmer` does not
apply to 1.5.

**Today.** No Glimmer lane runs on either engine, so the flags have nowhere to go.
llama.cpp picks its built-in Muse parser from the template.

**Gap.** None for the current lanes. The flags matter only if a lane moves engine;
the NVFP4 checkpoint would also need Meta's engine patches.

## 6. Muse Inference

**Docs.** Meta's own runtime: `muse-inference pull glimmer_1_5`, then
`muse-inference serve`, an OpenAI-compatible server on port 8000. It needs no
patches and can use the 4-bit KV cache the model was trained with.

**Today.** Not used in either lane, and we have no measurements of it.

**Gap.** Unknown speed and memory against our llama.cpp setup. The docs route uses
Meta's exported checkpoints; whether it can load our uncensored GGUFs was not
checked.

## 7. llama.cpp: `--jinja`, `--mmproj`

**Docs.** Use `--jinja` to apply the GGUF's template. Use `--mmproj` for images, or
omit it for text only. Image input is listed as needing a patch, as is the 4-bit KV
cache "as trained".

**Today.**

| item | state |
|---|---|
| `--jinja` | on |
| `--mmproj` | on, BF16, 3.6 GB file, `--image-max-tokens 4096` |
| image input | `/props` reports vision and video; b13638 source has a Glimmer 1.5 projector |
| Meta's image patch | not applied as far as our records show |
| KV cache | q8_0, not the trained 4-bit form |

**Gap.** We have never sent an image to these lanes, so vision is advertised but
unproven. The docs say released builds need the patch, while b13638 has some 1.5
support; whether that is enough is open. Rosetta's own calls are text only, so for
them the projector only takes up memory.

**Quantization, related.** Meta's 4-bit GGUF comes from quantization-aware training.
Ours are community quants of the uncensored edit, so Meta's 4-bit quality claims
do not carry over.

## Proposal

All three need GPU time through the lease, and items 1 and 3 need Rosetta edits or
a separate test script. None has been started.

### 1. Per-task `reasoning_effort`: NOT YET RUN

Pass `effort` through `chat()` and set it on every path in section 1. Starting
values to test:

| task | start | compare |
|---|---|---|
| narrator, condense | `low` | none, already `low` |
| local check | `medium` | `low`, `xhigh` (today) |
| follow-up | `low` | `medium`, with a larger token budget |
| harness tool loop | `medium` | `high` |

Judge the local check on saved packets with blind grading: wrong statements per
update, seconds per check, empty or cut-off replies. Keep `xhigh` if it is clearly
more accurate and still fits the 240 s limit.

### 2. One probe of `reasoning_content` separation: NOT YET RUN

Plain chat at `low` is already covered, so aim at what is not. One short script, on
each lane, direct and through lane-gate:

- a two-turn exchange with two tools, at `medium`, sending `reasoning_content` back;
- the same request with effort at the top level and in `chat_template_kwargs`.

Pass: reasoning only in `reasoning_content`, calls only in `tool_calls`, no `<|` or
`<atem:` markers in `content`, and matching prompt token counts for the two effort
forms. Record any commentary found in `content`. One probe can show a failure; it
cannot give a leak rate.

### 3. Sampling A/B: NOT YET RUN

Same packets, same effort, on the narrator and the local check:

| arm | temperature | top_p | top_k | min_p |
|---|---|---|---|---|
| A, today | 0.2 narrator, 0.6 check | 0.95 | 64 | 0.05 |
| B, Meta defaults | 1.0 | 0.95 | 64 | 0 |

Use at least three seeds per packet, since temperature 1.0 varies between runs.
Grade blind on wrong statements and citation errors. Run it after item 1, because
effort may change the result. If B wins, split temperature from `min_p` in a
follow-up.
