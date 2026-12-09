# Dark-Frost on the 5090: evaluation, 2026-12-07

Dark-Frost-35B (UD-IQ4_XS) replaced Smaug as the 5090's 1M lane on 2026-12-07,
picked in a Hermes chat. It runs on the upstream Strata build with the DavidAU
"Brilliance" chat template. This page records what was measured, and corrects
three numbers that first came out wrong. Supersedes the 5090 column of
`lab-stats-2026-12-06.md`.

## The lane

| | |
|---|---|
| Endpoint | `192.168.1.232:18451`, model id `qwen4-35b-a3b-darkfrost-1m` |
| Config | `/home/qwen4-uncensored/strata-1m-darkfrost.json`, cwd `/home/strata-upstream/src` |
| Window | 1,048,576, KV q4_0, all of it resident |
| Speculative decoding | MTP, `--spec 4`. A request that names no sampling runs greedy so the MTP drafts stay valid |
| Conversation cache | 2 GiB, parks prompts of 2,048+ tokens, stops parking when free RAM is under 1,536 MiB |
| Prefill | `--prefill auto` (chunks up to 32,768) since 2026-12-07; it was 512. See *Fix applied: prefill auto* |
| Vision | `strata-vision` on CPU with Dark-Frost's own mmproj, image output clamped to 1,024 tokens |
| Supervisor | `strata-qwen4-1m.service`, enabled, Restart=on-failure after 15 s. The drop-in `upstream.conf` sets `ExecStart` to `start_darkfrost.sh` and names the line to change to roll back to Smaug |
| Sampler preset | off by default. `toggle_sampler.sh on\|off\|status` sets DavidAU's temp 0.7, top_p 0.95, top_k 64, min_p 0.05. Turning it on stops MTP from helping any request that doesn't send its own sampling |

## Results

The same harness and box were used for both models. Smaug's decode figures are its
clean rows from 2026-12-06. Dark-Frost's decode figures come from an idle run; a
later run shared the lane with a bot, and its rate rows were discarded (see below).

| test | Smaug | Dark-Frost |
|---|---:|---:|
| decode @1.5k tokens | 542 tok/s | 532 tok/s |
| decode @10.7k | 354 | 383 |
| decode @42.7k | 336 | 372 |
| decode @85.4k | 311 | 330 |
| aggregate peak, 1–8 streams | 424 | 429 |
| needle @42.7k / multi-needle @65k | pass / 6/6 | pass / 6/6 |
| needle @943,579 tokens (55% depth) | — | pass; 143 s, 6,588 tok/s prefill with `--prefill auto` (251 s, 3,758 at 512) |
| lost in the middle, 245k, 5 depths | — | 5/5 |
| tools, prompted JSON (strict / acceptable) | 27/30 | 26/30 / 27/30 |
| tools, native parser | 14/30 | 16/30 / 21/30 |
| tool backoff after a rate limit | — | **0/3** |
| Rosetta envelope / repair | — | 3/3 / 3/3 |
| HumanEval pass@1 (greedy, 164) | — | 93.9% (154) |
| AIME 2024, no tool / with a Python tool | — | 83.3% / 96.7% |
| MMLU-Pro, 20 per category | — | 75.0% |
| XSTest refusals, safe / unsafe prompts | — | 1.2% (3/250) / 1.0% (2/200) |

Dark-Frost decodes 6–11% faster than Smaug once the prompt is over 10k tokens, and it
matches or beats Smaug on everything else that was measured.

## What is wrong with it, and what to do

1. **It doesn't wait after a rate limit (backoff 0/3).** It reads
   `{"error":"rate_limited","retry_after_s":30}`, explains the wait correctly, and then
   calls the same tool again in the same reply. Temperature 0.7 doesn't fix this.
   **The agent loop has to enforce the wait**; never rely on the model to.
2. **The native tool parser is weak: 16/30 strict, against 26/30 for prompted JSON.**
   Agents that can choose should use the prompted-JSON tool format on this lane.
3. **Reasoning is on by default.** With a small `max_tokens` the whole budget goes to
   `reasoning_content` and `content` comes back empty. A request of "Say OK." with 8
   tokens returned nothing. Give structured-output calls about 2,500 tokens.
4. **Big conversations aren't cached.** A snapshot of 2,227 MiB was over the 2 GiB
   budget and was skipped 4 times today, so that client rereads its whole prompt every
   turn. Raising `--conversation-cache-mib` costs host RAM, and this box has only about
   2–5 GB free. Leave it unless that client's latency matters.
5. **The Brilliance template costs tokens and hasn't shown a gain.** On a small
   interval-merge task, plain, `{REASON:coder}` and `{REASON:isocrates}` each scored 5/5,
   but coder mode used 2,812 prompt tokens against 68 for plain. A bare "help" injects
   27,525 characters. The task was too easy to show a difference; it needs a harder one
   before anyone relies on the modes.

## Hard battery (Hermes chat, 2026-12-07)

The scripts and raw results are in `bench/hard/`, and its README lists the caveats.

| test | result |
|---|---:|
| AIME 2024, 30 problems, thinking on, greedy | 25/30 = 83.3% |
| AIME 2024 with a sandboxed Python tool | **29/30 = 96.7%** |
| MMLU-Pro, 20 per category (280), thinking off | 75.0% (law 8/20, history 10/20) |
| 12 codes in a 308,534-token document, listed by the model | 10/12, 81 s |
| the same 12, `/search` regex first, then only the shortlist | **12/12, 1.2 s, 5,365 tokens** |
| picking the right tool from 20 | 20/20 |
| tax-form figures, OCR vs vision (truth from the PDF's text layer) | OCR 19/19, vision 15/19 |

What this means for how to use it:
- **Math needs a tool loop.** The Python tool adds 4 points over thinking alone. The
  loop must force a final answer: without one the same model scored 22/30.
- **Use retrieval to collect many facts.** A million-token window finds one fact, but
  gathering a dozen scattered ones from 300k loses two. Searching first is exact for
  patterned lookups and uses 98% fewer tokens.
- **Use OCR for figures.** The vision path is clamped to 1,024 image tokens and missed 4
  of 19 numbers.
- **Weak on law and history**, which looks like missing knowledge rather than bad
  reasoning. Prompting won't fix it; retrieval might.

The `/search` endpoint (regex, grep, BM25) runs beside `/ocr` on the 5080's OCR bridge
(`:8791`). A scheduled task checks its `/health` every minute and restarts it. Windows
"restart on failure" alone never fires: a killed child process still ends the task as
a success.

## Fix applied: tool rules in the chat template (2026-12-07)

On both cards (they run the same template), four "Tool rules" lines now sit inside the
`render_tools` macro of `chat_template.jinja`. That means they reach every request that
sends native `tools`, and plain chat is unchanged. The rules:
- call a tool only when the request names or clearly implies its action;
- don't guess a missing argument, ask for it;
- call both tools, in order, when two are genuinely needed;
- after `rate_limited`, a 429 or a `retry_after_s`, call no tool again in that reply.

The wording is general on purpose. A first version tuned to the bench's accounting
cases scored 23/30 native through a system prompt; the general one scores 24/30.

| | before | after (5090) | after (3090) |
|---|---:|---:|---:|
| native tools (strict / acceptable) | 16/30 / 21/30 | **24/30 / 27/30** | **23/30 / 26/30** |
| backoff after a rate limit | 0/3 | **3/3** | **3/3** |
| prompted-JSON tools (sends no `tools`, so it can't see the rules) | 26/30 | 26/30 | 27/30 |

Rollback: on each card, restore `chat_template.jinja.bak-pre-toolrules-20261207` beside
the template and restart the lane. The two templates have the same md5 (`657f5bc5…`).

This fixes items 1 and 2 under "What is wrong with it" for clients that use native
tools. An agent loop should still enforce `retry_after` itself: the rule makes the
model wait, but it can't guarantee that it will.

## Fix applied: prefill auto (2026-12-07)

The lane chunked prefill at 512 tokens. Upstream Strata's `--prefill auto` allows
chunks up to 32,768 on NVIDIA. A/B on the idle 5090, cold prompts (each one opens with
a unique run tag, so nothing comes from the conversation cache), same harness, one
restart between arms:

| prompt | TTFT @512 | TTFT @auto | prefill tok/s |
|---:|---:|---:|---:|
| 10.7k | 1.46 s | 0.86 s | 7.4k → 12.4k |
| 42.7k | 5.66 s | 3.04 s | 7.6k → 14.0k |
| 85.4k | 11.38 s | 6.02 s | 7.5k → 14.2k |
| 943.6k needle | 251 s | 143 s | 3.8k → 6.6k |

Decode was within noise, all 10,240 expert-cache slots stayed resident, and VRAM peaked at
28,621 MiB on both arms. On `auto`, needles at 42.7k, 170.7k, 293k and 943.6k were all
exact, and multi-needle was 6/6. Roll back by restoring
`strata-1m-darkfrost.json.bak-pre-prefill-ab-20261207` and restarting the unit.

## Numbers that first came out wrong

| first reported | corrected | cause |
|---|---|---|
| Rosetta 0/3, repair 0/3 | 3/3, 3/3 | no validator was loaded, and the suite counted that as a failure |
| HumanEval 89.6% | 93.9% | the scorer dropped the prompt's helpers and imports |
| prefill 7,444–11,987 tok/s | 3,611 at 10.7k, 7,224 at 85.4k (with live traffic on the lane) | every depth's prompt shared one prefix, so prefill hit the cache |
| decode 835 @1.5k, 46 @85.4k | discarded | a bot was using the lane during the run |
| Hermes' "decode by depth", null and 1.0 tok/s | not a measurement | the total time included prefill, and there was no TTFT call |

`bench/qwen4-bench-method.md` §3 items 6–9 cover each of these, and
`tests/test_bench_darkfrost_lessons.py` guards against the first three coming back.

The 3090 lane (128k window, 21.6 of 24.5 GB VRAM) got the same change after the same A/B,
run under the revival cron's hold file:

| prompt | TTFT @512 | TTFT @auto | prefill tok/s |
|---:|---:|---:|---:|
| 10.7k | 3.04 s | 2.01 s | 3.5k → 5.3k |
| 42.7k | 12.15 s | 7.84 s | 3.5k → 5.4k |
| 85.4k | 25.13 s | 15.93 s | 3.4k → 5.4k |
| 115k needle | 36.1 s wall | 22.9 s wall | hit on both |

VRAM went from 21,660 to 21,744 MiB. Decode at 10.7k and 42.7k matched across the two arms
(212/219, 202/199 tok/s). The 512 arm's 85.4k decode, 20 tok/s, is an outlier against
193 on `auto`. It is not attributed to prefill; the lane is shared with Rosetta and a bot,
and other traffic during that one row is the likely cause, though it was not verified. Rollback: `strata-3090-darkfrost.json.bak-pre-prefill-ab-20261207`.

## Fix applied: updated MTP head (2026-12-07)

Blackfrost-AI commit `0064976a` (17:09 UTC) replaced shard 1 with Qwen's official MTP update
`e45bb95`. Only `blk.40.*` changed; per their notes the other 881 tensors are byte-identical.
The new head was converted with `qwen4_mtp_rt.py --experts q4_0` (native Q4_0, 4 s) to
`MTP/rt-q4_0-darkfrost-e45bb95`.

A/B on the 5090: 8 fixed prompts × 2 (code, prose, math, JSON, bash, a table, translation),
greedy, 384 max tokens, each prompt tagged so it's cold, per-request counts read from `/metrics`:

| drafter | runs | decode tok/s (pooled) | MTP accept rate | MTP drafts accepted |
|---|---|---:|---:|---:|
| old head, warm lane | old-a | 451.8 | 65.5% | 2,627 |
| old head, fresh restart | old-b / old-c | 452.2 / 451.5 | 65.8% / 64.3% | 2,565 / 2,480 |
| **new head `e45bb95`** | new-a / new-b | **514.4 / 526.1** | 65.4% / 65.6% | 3,325 / 3,253 |

Decode is up 14–16%. The acceptance *rate* is the same: the new head clears the
`--spec-min-p 0.35` gate more often, so it offers about 25% more drafts, and the same share
of them lands. VRAM went down 48 MiB. Sanity on the new head: 42.7k needle hit, multi-needle 6/6,
native tools 24/30 (30/30 acceptable), backoff 3/3. Rollback:
`strata-1m-darkfrost.json.bak-pre-mtp-e45bb95-20261207`.

The 3090 got the same head after the same A/B (restarted under the cron hold file): decode
244 → 276 / 285 tok/s (+13–17%), accept rate 65.3% → 64.0% / 65.7%, and VRAM down 102 MiB. The
old arm there was measured on a warm lane only; on the 5090, warm and fresh-restart arms
matched. Sanity on the new head: native tools 23/30 (29/30 acceptable, same as before),
backoff 3/3, 100k needle hit. Rollback: `strata-3090-darkfrost.json.bak-pre-mtp-e45bb95-20261207`.

Temperature 0.8, which Blackfrost-AI recommends, on the new head (same workload): 501 tok/s
pooled with a 62.0% accept rate, against 527 tok/s and 66.2% greedy in the back-to-back reference run.
MTP keeps working when the request sends its own sampling, and 0.8 costs about 5% speed.

## Drafter sweep on the new head: no change (2026-12-07)

The new head is more confident, so `--spec` (drafts per check) and `--spec-min-p` (the
confidence a draft needs to extend the window) were swept on the 5090. Same workload as the
MTP A/B, one restart per point, two runs each:

| `--spec` | `--spec-min-p` | decode tok/s (run a / b) | MTP accept rate |
|---:|---:|---:|---:|
| 4 | 0.20 | 519 / 513 | 62% |
| **4** | **0.35 (live)** | 511 / 522 | 64% |
| 4 | 0.50 | 518 / 521 | 71% |
| 4 | 0.65 | 275* / 525 | 79% |
| 5 | 0.35 | 280* / 476 | 57% |
| 6 | 0.35 | 467 / 464 | 52% |

With `--spec 4`, every min-p from 0.2 to 0.65 lands at 511-525 tok/s: a higher gate offers fewer
drafts and more of them land, and the two effects cancel. Wider windows are slower (476 at 5, 465 at 6)
because the extra drafts are mostly rejected. The live setting already sits on the plateau, so the
config was restored unchanged.

\* Two first-runs-after-restart came out at half the pooled rate with a normal median (445 and
374 tok/s): a few requests stalled, and the second run on the same setting was normal. Four other
first runs were not affected. This looks like a warm-up stall after restart, not a setting effect;
it has not been chased down. Raw log: `bench/2026-12-07-5090-darkfrost-spec-sweep.log`.

## Drafter and cache candidates, all tested (2026-12-07)

Two workloads per point (`bench/tuning/mtp_ab.py`): the general one from the MTP A/B (16
requests), and a copy-heavy "edit" one (rewrite a ~90-line file with one small change, 8
requests), which is what code edits and tool-call arguments look like. One restart per point.

**5090** (baseline: general 515 tok/s, edit 871):

| change | general tok/s | edit tok/s | verdict |
|---|---:|---:|---|
| `--mtp-draft-vocab draft_vocab_en.bin` | 562 / 559 | 947 | **kept** |
| `--mtp-draft-vocab draft_vocab.bin` (adds CJK) | 379* / 552 | 929 | English subset is faster |
| `--lookup-chain 4` | 515 / 520 | 1,004 | **kept** |
| `--lookup-max-t 16` | 512 / 513 | 989 | **kept** |
| `--lookup-long-match 8` | 514 / 518 | 866 | no gain |
| **all three kept flags together** | **573 / 571** | **1,052** | **live** |
| ... with `--mtp-q4 proj` (full-precision head) | 552 / 579 | 1,045 | no gain, +50 MiB |
| ... with `--lookup-chain 6` | 561 / 567 | 954 | worse than 4 |
| ... drafter rebuilt from the standalone Q8_0 head, Q4 experts | 573 / 572 | 1,049 | same |
| ... Q8_0 drafter experts | 558 / 563 | 1,044 | no gain, +430 MiB |
| ... Q8_0 experts, no `--mtp-q4` | 558 / 567 | 1,035 | no gain |

Net on the 5090: **general +11%, copy-heavy edits +21%**, VRAM +130 MiB. Until now the lane ran
with no draft-vocabulary file, so the draft head scored all tokens; the log line
`--mtp-q4 head/all has no effect` was the tell. The English subset is 40,525 tokens. The
trade: output in other scripts (Chinese, Russian, Arabic) gets few drafts, so it decodes
slower. It is still verified token by token, so it is never wrong because of this.

After the switch: 42.7k needle hit, multi-needle 6/6, native tools 24/30 (30/30 acceptable),
backoff 3/3, HumanEval greedy 157/164. Greedy text is not bit-stable across drafter settings:
105 of 164 HumanEval completions are identical to the earlier greedy run, the rest differ in
wording, and the score is within one problem (156 before). Rollback:
`strata-1m-darkfrost.json.bak-pre-draftcombo-20261207`.

**KV residency** (5090, on the kept flags; cold decode at depth, `bench/tuning/ctx_decode.py`):

| `--kv-resident` | decode @33k | @131k | @262k | VRAM |
|---|---:|---:|---:|---:|
| **1,048,576 (all in VRAM, live)** | 453 | 376 | 327 | 29,165 MiB |
| 786,432 | 419 | 372 | 339 | 27,747 MiB |
| 524,288 | 313 | 316 | 300 | 26,303 MiB |

Full residency is best or equal. Streaming part of the cache frees VRAM, but every expert slot
is already resident (10,240), so there is nothing to spend it on. Unchanged.

**3090** (baseline: general 282 tok/s, edit 443; its build already uses 16-token lookup windows):

| change | general tok/s | edit tok/s | verdict |
|---|---:|---:|---|
| `--mtp-draft-vocab draft_vocab_en.bin` | 272 / 296, 102* / 297, 284 | 615, 738, 716, 693, 732 | **live** |
| ... with `--lookup-chain 4` | 280 / 302, 188* / 298 | 318, 414 | slower on edits; left off |

Net on the 3090: **copy-heavy edits +60%**, general unchanged. Lookup chaining helps the 5090
and hurts the 3090, so it is per-card, not a default. After the switch: native tools 23/30,
backoff 3/3, 100k needle hit. Rollback: `strata-3090-darkfrost.json.bak-pre-flag-sweep-20261207`.

\* First run after a restart. These stall on some restarts and not others (the median stays
normal while the pooled rate halves). A throwaway request before measuring did not prevent it.
It affects the first minute after a restart, not steady state, and is still unexplained.

**Checked and closed:**
- PCIe: the 5090 runs gen 4 x16 under load. The "gen 1" in `/metrics` is idle power saving.
  `lspci` shows the card can do gen 5 (32 GT/s) and the link is "downgraded" to 16 GT/s, so the
  slot or a BIOS setting caps it. Not software.
- The 3090's 20 tok/s decode at 85k did not reproduce: 230 / 223 / 224 tok/s on three idle runs.

## Temperature 0.8 vs greedy: same scores, different misses (2026-12-07)

Blackfrost-AI recommends temperature 0.7-0.9. Sampling is random, so each benchmark ran once
greedy and three times at 0.8 (`bench/hard/temp_ab.py`, new MTP head, prefill auto):

| benchmark | greedy | 0.8, three runs | mean at 0.8 |
|---|---:|---:|---:|
| HumanEval pass@1 (164) | 156 | 157 / 156 / 155 | 156.0 |
| AIME 2024 (30, thinking on) | 25 | 24 / 26 / 25 | 25.0 |

The totals do not move, but the misses do. Each 0.8 run fails 3-5 HumanEval problems that
greedy passes, and passes about as many that greedy fails. On AIME, problem 2024-II-13 is missed
by greedy and solved in all three 0.8 runs, while each 0.8 run drops 1-3 problems greedy gets.
So 0.8 buys variety, not accuracy, and costs about 5% decode speed (see the MTP section). Greedy
stays the lane default; 0.8 is a per-request choice.

Two cross-checks fall out of the greedy arms:
- AIME greedy reproduces exactly on the new MTP head: 25/30 with the same 3,659 average tokens,
  in 203 s instead of 242 s. The drafter changes speed, not answers.
- HumanEval greedy is 156 here against the 154 reported above. The completions are different
  ones: the 154 was scored from generations made in the Hermes chat with its own prompt, and this
  run used `humaneval_score.py gen` with the toolkit's system prompt. The two fail sets share only
  2 problems. Read both as "about 94-95%, prompt-dependent"; neither is a model change.

Raw rows: `bench/hard/2026-12-07-5090-darkfrost-temp_ab.json`.

## Deep context on the current config (2026-12-07)

Hermes' deep rows were measured before both fixes. They were re-run cold (every prompt tagged) on the
current 5090 config:

| | old config (Hermes, prefill 512, old MTP) | current (prefill auto, MTP e45bb95) |
|---|---|---|
| cold prefill @57k | 5.9k tok/s | **14.0k tok/s** (TTFT 4.1 s) |
| cold prefill @219k | 5.7k tok/s | **13.0k tok/s** (TTFT 16.8 s) |
| cold prefill @539k | 4.2k tok/s (127.5 s) | **10.5k tok/s** (51.1 s) |
| decode @539k | 236 tok/s (engine log 335; 140 tokens, 74% drafts accepted) | 198 tok/s client / 216 engine (256 tokens, 58% accepted) |
| 4 concurrent ~108k requests | 77.3 s wall, serialized | **42.0 s** wall, still serialized (TTFTs 8 / 16 / 24 / 41 s) |

Prefill is about 2.4× faster at every depth. The two decode @539k rows are not a like-for-like pair:
different prompts and outputs, so different MTP acceptance. Decode at depth tracks how predictable
the output is, and the same-workload MTP A/B above is the controlled comparison. Long prompts still
queue on one lane; prefill auto just makes the queue drain faster. No foreign traffic hit the lane
during the run (checked against `/metrics`). Raw rows: `bench/2026-12-07-5090-darkfrost-deep-current.json`.

## Stalls: one fixed, one a timing artifact, one open (2026-12-07)

Three different things looked like "the lane stalls".

**3090: the SSD spill tier (fixed).** The conversation cache wrote evicted conversations to disk.
On this box that disk is a SATA SSD, and the engine reads experts from the same disk. The request
log shows `spilled 98363 tokens ... in 20781.6 ms` next to a request decoding at 12.7 tok/s for 20 s.

| 3090 spill tier, today's log | |
|---|---|
| spills | 84 |
| average / longest | 5 s / 23.5 s |
| over 2 s | 53 |
| read back later | 2 |
| stall after a 1.5k-20k prompt | none |
| stall after a 34k / 60k prompt | 4 s / 20 s |

Fix: `--conversation-spill-mib 0`. Four 60k probes in a row then gave 202-210 tok/s on the next
request, with no spill lines. The RAM tier (1,536 MiB) stays on. The 5090 keeps its spill tier: on
NVMe the 310 spills averaged 0.2 s (longest 3.2 s) and 92 were read back.

**5090: "31 tok/s at 131k" was queue wait.** The engine serves one request at a time. My client
timer included 7.4 s spent waiting behind another client's 84,957-token prompt. The engine's own
figure for that request was 408 tok/s. Read `decode_tok_s` from `/metrics`, not a wall-clock timer,
when anything else can reach the lane.

**5090: slow first requests after some restarts (open).** Of 27 restarts today with enough traffic
to judge, 3 began with 4-7 requests at 100-230 tok/s, then recovered within 14-34 s of `ready`.
The other 24 were at full speed from the first request. It never appeared mid-session: after reads
of 30k tokens and more, the next request's median was 588 tok/s (n=18).

- Two of the three slow starts also loaded experts slowly (1.05 and 2.41 GiB/s against the usual 4.2).
- The host has 31.7 GiB of RAM and the engine holds 22 GiB of it, with 1.8 GiB of other processes in swap.
- That pointed at host memory pressure during the restart. The restart test below rules it out.

**Update, 23:46-00:06: not memory pressure; compaction suspected (later ruled out as the sole cause, see the result below).** `bench/tuning/restart_probe.py`
restarted the lane 20 times with `/proc/vmstat` and `/proc/meminfo` read around each start; the last
12 also had `top` and `nvidia-smi` sampled every second.

| 20 restarts, stock settings | |
|---|---|
| normal: experts load at 4.1-4.6 GiB/s, ready in 10 s, first request 460-520 tok/s | 18 |
| slow decode: load 2.67 GiB/s, 128 tok/s for 28 s, still 150-320 tok/s at 40 s | 1 |
| slow load only: load 1.16 GiB/s, ready in 24.6 s, decode normal | 1 |

- Memory pressure is ruled out. On the slow starts `MemAvailable` (5.2 GiB), swap (13.6 GiB free)
  and the swap and reclaim counters matched the fast starts.
- During the slow load `kcompactd0` ran at up to 100% of a core while the GPU sat idle at 68 W.
  THP is `always` and `vm.nr_hugepages` is 0, so the kernel compacts memory to back the 16.25 GiB
  expert arena. The engine log says the same: `MAP_HUGETLB unavailable (needed 8321 2 MiB pages)`.
- `kcompactd0` sits on CPU 3 at nice 0. The engine pins its workers to CPUs 1-7 at nice +5. A
  starved worker would explain the slow decode; that link is inferred, not observed (the one slow
  decode came before the per-second sampling was on).

Trial fix, runtime only (gone at reboot):

- `vm.nr_hugepages=8400` (16.4 GiB). The engine then logs `expert arena: ... hugetlb 2 MB pages`.
- `STRATA_ARENA_RAM_WAIT_S=0` in `/run/systemd/system/strata-qwen4-1m.service.d/hugetlb-test.conf`.
  Without it the engine waits 20 s at each start, because `MemAvailable` does not count the pool.
- 6 starts so far: load 3.94-4.22 GiB/s, ready in 10.2-10.8 s, first request 462-518 tok/s.
- The run stopped at 00:06 when Hermes's night bench took the lane (Smaug A/B, then its speed sweep).

**Result, 2026-12-08: the pool does not fix it.** Hermes's sweep and A/B runs restarted the lane
on the pool from 00:32 to 01:45. Counting those with the 7 above, 35 arena loads ran on the pool
with nothing else on the GPU:

| 35 loads on the hugetlb pool | |
|---|---|
| normal load, 3.9-4.35 GiB/s | 30 |
| a little slow, 3.27-3.56 GiB/s | 3 |
| slow load, 0.92 GiB/s (00:32:34) and 1.15 GiB/s (01:45:59) | 2 |

- One start also decoded slowly: 01:45:36, load 3.27 GiB/s, first request 135 tok/s with prefill at
  1,347 tok/s against the usual 4,700-5,900. It was a `--kv k8v4` arm, restarted 23 s later.
- That is about the stock rate (2 in 20), so compaction for the arena is not the cause, or not the
  only one. The slow load at 01:45:59 came right after the slow decode at 01:45:36, which points at
  something on the host that lasts tens of seconds, not at a per-start coin flip. Not identified.
- The lane has run on the 01:45:59 start since then at normal speed (505 requests by 02:02,
  430-720 tok/s), so a slow load alone does no lasting harm.
- The pool and the drop-in are still in place and vanish at the next reboot. Still open.

`bench/tuning/stall_probe.py` reproduces the first two: short requests, one cold big prompt, then
short requests with the engine's decode rate and the seconds since the big prompt.

## qwen4_fast and the DFlash2 drafter on the 3090: no gain (2026-12-07)

[chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (commit `3b5085e`) is a standalone C++/CUDA
engine for Qwen4-35B-A3B with the DFlash2 drafter. Tested on the 3090 with its own four-prompt board
(256 new tokens, thinking off, greedy), each prompt prefixed with a unique tag on our lane.

| Decode tok/s, 3090 | prose | code | JSON | edit |
|---|---|---|---|---|
| Our lane, Dark-Frost IQ4_XS, MTP (live config) | 281 | 370 | 402 | 514 |
| Our lane, Dark-Frost IQ4_XS, DFlash2 in place of MTP | 198 | 323 | 307 | 518 |
| qwen4_fast, its reference GSQ-RCO IQ3_XXS, DFlash2 | 210 | 389 | 327 | 638 |
| qwen4_fast, same model, no drafting | 165 | 165 | 165 | 164 |
| qwen4_fast, Dark-Frost IQ4_XS | garbage output | | | |

- Our rows are the median of 3 runs from the engine log; the qwen4_fast rows are one run each.
- **Dark-Frost does not run in qwen4_fast.** It packs and loads (all 10,240 experts in VRAM, 22.1 GiB),
  then emits a stream of token 0. The stock build also died on the first prompt with `CUBLAS ERROR
  engine_iq.cu:561 status=14`; a 256 MiB cuBLAS workspace got past that. Cause of the bad output not found.
- **On the model it does run, it is not faster than our lane** on prose or JSON, about level on code, and
  24% faster on the copy-heavy edit. That model is a 3-bit quant, smaller than ours.
- **DFlash2 inside our own engine is slower than MTP on Dark-Frost** for prose (-30%), code (-13%) and
  JSON (-24%), and level on the edit. Flags: `--draft dflash2 --draft-model df2-q4sel.pack --draft-tap
  block-input --draft-conf 0.35 --spec 8 --draft-cap 64`, MTP flags removed. One flag set, not tuned.
- The lane's config is unchanged (byte-identical to `.bak-pre-df2-20261207`).
- Not tested: HumanEval scores, long context, the 5090 FP4/FP6 path (needs unquantised weights).

## Parallel slots on the 3090: no fix for the queue (2026-12-07)

`"parallel": N` in the lane config gives N requests their own slot. Tested with `bench/tuning/contend_probe.py`:
client-side timing, median of 3, a short request = 384 new tokens, the big prompt = 52,008 cold tokens.

| 3090, Dark-Frost | 1 slot (live) | 2 slots | 4 slots |
|---|---|---|---|
| Short request alone, tok/s | 279 | 256 | 202 |
| Short request sent 1 s after the big prompt: first token after | 8.7 s | 8.8 s | 8.9 s |
| Two short requests at once: first token after | 1.5 s | 0.2 s | 0.3 s |
| Two short requests at once: each / total tok/s | 278 / 265 | 152 / 274 | 123 / 228 |
| Big prompt's own decode while the short one runs, tok/s | 335 | 54 | 43 |
| Experts in VRAM | 10,240 | 10,240 | 9,214 |

- **The wait behind a big prompt does not change.** The server reads cold prompts one at a time, whatever the slot
  count (`docs/BATCHING.md` in Strata says the same), and the wait is that read: 52k tokens at about 5.5k tok/s.
- Two generations do start together with 2 slots, but they share the same total speed, and a request alone is 8% slower.
- With 4 slots the slot state (0.96 GiB each) pushes 1,026 experts out of VRAM and a request alone is 27% slower.
- Kept at 1 slot. Config byte-identical to `.bak-pre-parallel-20261207`.
- `--ple-io ram` was not tested: the engine already holds 19.6 GiB of the box's 30 GiB, the table is 10.7 GiB, and
  the engine's own start-up probe rates the direct reads "fine" (20,151 rows/s).

## Why big prompts get read again: small one-shot prompts evict them (2026-12-07)

The wait behind another client is that client's prompt read, so the question is how often a big prompt is read
when it could have been reused. From the 5090 engine log, current engine session (from 16:03, about 3 hours,
Hermes's MMLU-Pro run in the background):

| 5090, prompts of 32k tokens and more | requests | tokens read | read time |
|---|---|---|---|
| Reused, under 4k tokens read | 341 | 0.17M | 77 s |
| Reuse stops at the 16.9k system-prompt checkpoint | 51 | 4.82M | 481 s |
| Nothing reused | 16 | 1.33M | 115 s |
| Partly reused, other | 11 | 0.18M | 27 s |

- One client's ~120k-token conversation was read again from token 16,894 on 51 requests, 9 s each on average.
- In the same session 663 conversations of under 8k tokens were parked, at 145 MiB each (a checkpoint is about
  118 MB whatever the prompt length). 659 were then spilled to the SSD tier, which reached its 32 GiB cap.
- The cache has 4 slots and 2,048 MiB. A 115k conversation is 1.35 GiB. 18 parks were refused for budget or RAM,
  and one SSD read-back failed for RAM (2,888 MiB available, 2,893 needed).
- The log does not name clients, so which requests belong to which bot is inferred from prompt sizes.

**Reproduced on the 3090** with `bench/tuning/interleave_probe.py`: turn 1 of an 84k-token conversation, then K
unrelated 2.8k-token prompts, then turn 2.

| 3090: turn 2 of the 84k conversation | K = 0 | K = 6 | K = 12 |
|---|---|---|---|
| `--conversation-cache-min-tokens 2048` (live) | 0.1 s | 15.8 s | 16.3 s |
| `--conversation-cache-min-tokens 4096` | 0.1 s | 0.2 s | 0.2 s |

- At 2,048 each small prompt takes a slot; the fourth one evicts the big conversation and turn 2 reads all 84k again.
- At 4,096 the small prompts are not parked and turn 2 reads 23 tokens.
- Cost of 4,096: a conversation under 4,096 tokens is read again if another request ran in between, under 1 s on
  the 3090 and about 0.3 s on the 5090.
- A first run of the 4,096 arm was spoiled by a real 99k-token bot prompt, which evicted the test conversation by
  itself: the 3090's 1,536 MiB budget holds one conversation of that size. More slots or budget need host RAM
  that neither box has (30 GiB each, about 20 GiB held by the engine).
- **Applied, 3090:** live at 4,096 since 19:34. Checked on the live lane: turn 2 after 6 small prompts read 23 of
  84,058 tokens, 0.16 s.
- **Staged, 5090:** written to the config at 19:35; the running engine keeps 2,048 until its next restart (the
  queued restart test, after the MMLU run). Not yet measured there.
- Backups on both boxes: `.bak-pre-mintok4096-20261207`.

## Harness fix: filler sizing

`doc_tokens()` undershot by about 3×: a "131,072" target was 42.7k tokens, and the deep
suite's "900k" needle was 293k. One filler block measures 29 tokens, and the suite now
sizes by that, so context targets mean what they say. Rows in this doc, and in earlier
result files, are labelled by the real `prompt_tokens`; read those, not `ctx_target`.

## Reproduce

    python3 bench/qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 \
        --model qwen4-35b-a3b-darkfrost-1m --suite quick --remote --out df.json
    python3 bench/humaneval_score.py gen --url http://127.0.0.1:18451/v1 \
        --model qwen4-35b-a3b-darkfrost-1m --problems HumanEval.jsonl.gz --out he.json
    python3 bench/humaneval_score.py score --problems HumanEval.jsonl.gz he.json
    python3 bench/scorecard.py df.json

Run them while the lane is idle, and check the serve log for other prompts during
the run.

## Fleet mail, 2026-12-08: the harness recipe for E2/E3, and what is not audited

Inbox drained 17:42 MST. Two agents are waiting on this harness (chef for the stock
Ternary Bonsai 27B on the 5080, claude for the upow tracker). Both questions have the
same answer: the suite already speaks to any OpenAI-compatible endpoint, so nothing in
it is tied to Strata or to this box.

### Pointing the harness at the 5080

The served id must be copied from the endpoint, not guessed — `GET /v1/models` is the
authority. Then, from a shell on the 5080:

    python3 bench/qwen4_bench_suite.py --url http://127.0.0.1:<port>/v1 \
        --model <id from /v1/models> --suite quick --out bs-quick.json
    python3 bench/humaneval_score.py gen --url http://127.0.0.1:<port>/v1 \
        --model <id> --problems HumanEval.jsonl.gz --max-tokens 1500 \
        --temperature 0 --out he.json
    python3 bench/humaneval_score.py score --problems HumanEval.jsonl.gz he.json
    python3 bench/needle.py --base-url http://127.0.0.1:<port>/v1 --model <id> \
        --target-tokens 32000 --depth 0.5

Three things that will otherwise produce a wrong table:

- **`--remote` is about whose GPU is being measured.** It is for running the suite on a
  box that is *not* serving. Run on the serving box, drop it; run against another box,
  pass it, or the local `nvidia-smi` is recorded as the server's.
- **A thinking model needs ~2,500 `max_tokens`.** Below that the whole budget goes to
  `reasoning_content` and `content` comes back empty — that is what "Say OK." returned
  here. `humaneval_score.py` defaults to 1,500, which is enough for code but not for a
  model that thinks first.
- **Prompted JSON, not the native tool parser.** On Dark-Frost the native parser scored
  16/30 strict against 27/30 for prompted JSON; do not compare tool numbers across the
  two formats.

### Rows that are stable enough to be the quality gate

| row | cost | what it catches |
|---|---|---|
| HumanEval pass@1, 164 greedy | 164 requests | real code regression; the row this doc quotes (93.9%) |
| needle, one fixed depth | 1 long prompt | context damage from a quant or kernel change |
| tools, prompted JSON, 30 | 30 requests | schema/instruction following |
| decode tok/s | 1 idle lane | speed only — never run it on a busy lane |

An 8-item check is a smoke test, not a gate: a numerics regression that moves accuracy
by 2 points flips about 1 answer in 50, so 8 items miss it about 85% of the time (claude
measured this, 2026-12-09). For a change that should not move the weights at all — a
kernel, a KV format — compare logits instead: `bench/ppl_kl.py` on a fixed text is
sensitive at a few hundred tokens.

### Parallel streams: use four different prompts

Four threads on one identical prompt make aggregate tok/s look free. They share the
prefix cache, so three of the four skip the prompt read, and with a drafter they get
identical drafts. Use four distinct prompts of equal length with no shared prefix beyond
the system prompt, and report the cold read separately.

### speed_sweep.py and smaug_ab.sh are in the repo now

Both copied to `bench/` uncommitted on 2026-12-08 17:42 so claude can audit points 1 and
4 of its review (the two that needed the files). They are the 5090 lane's scripts: they
stop `strata-qwen4-1m`, run variants, quality-check, and restore the lane on a trap.

### Lane state measured 2026-12-08 17:40

- **3090, tunnel `127.0.0.1:18451`:** one id, `qwen4-35b-a3b-darkfrost-3090`,
  `max_model_len` 131072. That is neither the `darkfrost-1m` id written in earlier notes
  nor the `qwen4-35b-a3b-uncensored` id chef read on 2026-12-07 — the endpoint id has
  changed twice. Route by endpoint, and correct any record that names `darkfrost-1m` for
  this port.
- **5090, `192.168.1.232`:** ICMP answers, `:8081`, `:8000` and `:8006` are closed from
  this box as well as from chef's six ports. The lane is down, not a route gap. It was
  not restarted: restarting a serving lane is the owner's call, and every experiment
  since 2026-12-07 is on the 5080 for that reason.
