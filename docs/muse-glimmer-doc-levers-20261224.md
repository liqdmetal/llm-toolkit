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

## Probe run 1 — 3090 IQ3_S, 2026-12-24

The 5090 lane was stopped at 17:11 MST for another lease (`muse-glimmer.service`
inactive; GPU running a `pearl-miner` job under a `t3` lease), so this run used the
live 3090 backup lane (`custom:qwen3090`, `Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf`,
llama.cpp b13638, same template and parser). No lane was restarted. Requests were
sent sequentially; one queued behind another client is called out below.

### Effort placement: top level vs `chat_template_kwargs`

`POST /apply-template` shows both forms render the same strength line:

| request field | rendered prompt |
|---|---|
| no effort | `Reasoning strength: 512.` |
| `reasoning_effort: low/medium/high/xhigh` at top level | `8 / 32 / 256 / 512.` |
| `chat_template_kwargs.reasoning_effort: low/medium/high/xhigh` | `8 / 32 / 256 / 512.` |
| top-level `low` + `chat_template_kwargs.high` | `Reasoning strength: 8.` (kwargs wins) |

With greedy decoding and a fixed seed on a one-line prompt, top-level `low` and
`chat_template_kwargs.low` both returned 23 completion tokens / 51 reasoning chars;
both `medium` forms returned 76 tokens / 284 reasoning chars. Keep sending
`chat_template_kwargs` in Rosetta: it wins when both are present and shares the
field with Qwen4-style templates.

### `reasoning_content`, tools and commentary (medium effort)

Two-turn/two-tool request, `max_tokens=6000`, temperature 0.6:

| turn | finish | wall | content chars | reasoning chars | tool calls |
|---|---|---|---|---|---|
| 1 | `tool_calls` | 3.96 s | 62 | 818 | `get_weather{"city":"Edmonton"}`, `get_time{"timezone":"America/Winnipeg"}` |
| 2 (replayed `reasoning_content` + `tool_calls`) | `stop` | 0.68 s | 80 | 25 | none; final answer |

- Reasoning arrives only in `message.reasoning_content`, not in `content`.
- Tool calls arrive only in `message.tool_calls`, valid JSON arguments.
- The turn-1 `content` was the progress note (“Checking the weather in Edmonton
  and the time in Winnipeg now.”) while `tool_calls` were present. That is the
  commentary channel being folded into `content`: **confirmed live**. No `<|`,
  `<atem:`, `to=` or `commentary` markers appeared in `content`.
- Replaying `reasoning_content` in the assistant history was accepted by the lane
  and produced a clean final answer.
- On this 3090 lane `usage` has no `completion_tokens_details` block, so
  `reasoning_tokens` is null. `finish_reason` and `reasoning_chars` still separate
  the effort levels.

### Local check effort on real saved packets

Ran the checkout's `rosetta_cited.local_check` (the new effort-aware path) with
`CHECK_PROVIDER` pointed at `custom:qwen3090`; `_log_check` captured in memory,
call log pointed at scratch. Two latest 4.5–4.6k-char feed packets, narration
4–6 sentences:

| packet | effort | wall | completion tokens | reasoning chars | finish | changed |
|---|---|---|---|---|---|---|
| 4,551 chars | low | 4.59 s | 228 | 646 | stop | no |
| | medium | 6.82 s | 470 | 1,652 | stop | no |
| | high | 14.84 s | 1,817 | 7,083 | stop | no |
| 4,614 chars | low | 4.93 s | 187 | 621 | stop | no |
| | medium | 7.90 s | 502 | 1,840 | stop | no |
| | high | 33.51 s | 2,987 | 12,136 | stop | no |

Injected-error check on the 4,614-char packet (appended a false sentence citing an
existing `[CLAIM]` line: claimed a revert and 0/21 mutants where the packet says
committed and 21/21):

| effort | wall | completion tokens | reasoning chars | result |
|---|---|---|---|---|
| low | 4.52 s | 331 | 962 | caught: false sentence replaced with the true statement |
| medium | 7.47 s | 709 | 2,542 | caught: false sentence replaced with the true statement |
| high | 17.35 s | 1,493 | 5,892 | caught: false sentence removed |

One earlier low run took 93.45 s with only 352 completion tokens: it sat behind a
long lane request (the server slot showed another 75k-token prompt in progress);
queue time, not model time. No empty or `finish_reason=length` replies in these
probes. Production local-check log entries at 17:00 and 17:03 (5090, old deployed
code, implicit `xhigh`) took 111.8 s and 147.5 s; those logged no finish reason or
effort.

**Read-out:** `medium` is a sound local-check default on this evidence: 6.8–7.9 s
on clean packets, 7.5 s and catches the injected error; `low` also caught it at
4.5 s; `high` costs 15–34 s for no demonstrated accuracy gain. `xhigh` (100 s+ in
production) is not worth keeping on 3090 evidence; probe run 2 on the 5090 puts
`xhigh` at 15.1 s, still 7x slower than `medium` (2.18 s) for the same fix.
Harness tools remain at `medium`. Vision is still open.

## Probe run 2 — 5090 IQ4_XS, 2026-12-24 19:16 MST

The 5090 lane came back active (`muse-glimmer.service`, IQ4_XS, DFlash-2,
262,144 ctx) and idle. All requests below used `custom:q38` while the lane was
between narrator ticks; no lane was restarted. Template and parser are the same
llama.cpp b13638 as the 3090.

### Effort placement and tool loop (5090)

| request | finish | wall | completion tokens | reasoning chars | content chars |
|---|---|---|---|---|---|
| turn 1, `medium` | `tool_calls` | 0.83 s | 190 | 431 | 52 |
| turn 2 replay, `medium` | `stop` | 0.18 s | 34 | 7 | 61 |
| turn 1, `high` | `tool_calls` | 1.41 s | 308 | 955 | 48 |
| turn 2 replay, `high` | `stop` | 0.33 s | 51 | 69 | 61 |

Both efforts returned two valid calls (`get_weather{"city":"Edmonton"}`,
`get_time{"timezone":"Winnipeg"}`), no markers in `content`, and the same folded
commentary sentence (“Checking Edmonton weather and Winnipeg time…”) in `content`
alongside the calls. Replaying `reasoning_content` and `tool_calls` produced the
clean two-line final answer. `medium` is enough for the harness loop; `high`
costs 1.7x wall and 2.2x reasoning chars for the same result. A direct
`/apply-template` check on 5090 matches the 3090 table: top-level and kwargs effort
both render `8/32/256/512`, absent renders 512.

### Local check effort (5090)

| packet | effort | wall | completion tokens | reasoning chars | finish | changed |
|---|---|---|---|---|---|---|
| 13,843 chars, 5 sentences | low | 2.12 s | 128 | 368 | stop | yes (5→4) |
| | medium | 3.77 s | 443 | 1,664 | stop | yes (5→4) |
| 12,559 chars, 7 sentences | low | 1.92 s | 142 | 317 | stop | yes (7→6) |
| | medium | 3.16 s | 451 | 1,626 | stop | yes (7→6) |

Injected false claim on the same 4,614-char packet used in run 1:

| effort | wall | completion tokens | reasoning chars | result |
|---|---|---|---|---|
| low | 1.89 s | 196 | 640 | caught: false sentence dropped |
| medium | 2.18 s | 365 | 1,237 | caught: false sentence dropped |
| high | 8.12 s | 1,676 | 6,627 | caught: false sentence dropped |
| xhigh | 15.10 s | 3,540 | 14,231 | caught: false sentence dropped |

`medium` is 2.2 s and catches the error; `xhigh` costs 7x for the same outcome.
The old production 111–147 s entries were therefore not a pure model-time cost —
queueing or the old lane state was part of them — but `xhigh` still spends
3,540 completion tokens where `medium` spends 365.

### Sampling A/B (5090, low effort, one mutated packet × 3 seeds)

Packet 4,614 chars with one digit changed (`21 of 21` → `12 of 21`), check run at
`low`, seeds 1/2/3. Arm A = lane defaults (temperature 0.6 check, top_p 0.95,
top_k 64, min_p 0.05 inherited); arm B = Meta defaults (temperature 1.0,
top_p 0.95, top_k 64, min_p 0.0 sent explicitly):

| arm | runs | wall | completion tokens | wrong phrase left | output |
|---|---|---|---|---|---|
| A, today | 3 seeds | 0.91–1.56 s | 216–221 | 0/3 | identical 946-char fix (restored `21 of 21`) |
| B, Meta defaults | 3 seeds | 0.82–1.00 s | 224–249 | 0/3 | identical 946-char fix (restored `21 of 21`) |

No accuracy or wall-time win for arm B; both repaired the claim identically, so
the current sampling stays (Arm A; no explicit sampling fields). The narrator
side of the A/B was not run — the check result alone does not justify a narrator
change. Blind grading across more packets would be needed before preferring B.

## Proposal

Status after the 2026-12-24 runs:

### 1. Per-task `reasoning_effort`: STEP 1 DONE; PROBED BOTH CARDS

Rosetta changes landed on `main` as `088f65c` (fallback compatibility `5d35b17`),
pushed 2026-12-24; deployed copies in `AppData/Local/hermes/scripts` were synced
and smoke-tested on the 5090 in a short maintenance window. Probe runs 1 and 2 cover local check
`low`/`medium`/`high` on 3090 and 5090, including an injected error; the harness
`high` comparison is done on 5090 and `medium` wins on cost; the 5090 re-run is done.
`xhigh` is rejected as a default on both cards.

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

### 2. One probe of `reasoning_content` separation: DONE ON BOTH LANES; lane-gate absent

The 3090 and 5090 probes agree: reasoning only in `reasoning_content`, calls only
in `tool_calls`, no `<|` / `<atem:` markers, commentary folded into `content`.
`lane-gate` has no implementation in either repo (only doc references), so the
through-lane-gate leg cannot be run. One probe cannot give a leak rate.

### 3. Sampling A/B: DONE — NO WIN FOR META DEFAULTS

Run on 5090, local check at `low`, one mutated packet × 3 seeds per arm: both
arms caught and repaired the change identically (0/3 wrong left; same 946-char
output), with no wall-time difference. Keep Arm A (today's sampling; no explicit
sampling fields). The narrator side of the A/B was not run.
