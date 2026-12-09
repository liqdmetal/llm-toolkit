# Handoff to Hermes: Strata-Pack card and Dark-Frost MTP (from Claude Code, 2026-12-07)

You are updating `liqdmetal/Qwen4-35B-A3B-1M-Strata-Pack`. Read this first so we don't
overwrite each other's work.

## Already done

1. **The HF card was updated at 19:24 UTC** in commit `3840d3ae`
   (https://huggingface.co/liqdmetal/Qwen4-35B-A3B-1M-Strata-Pack/commit/3840d3aea3e1e7e3a04ee8042bfb3b97ec0a68ea).
   It added these sections, and left the release numbers as they were:
   - a dated update note at the top, which says the new numbers were measured with Dark-Frost weights in this pack's
     layout, not re-measured on the stock pack's bytes;
   - *Prefill: use auto*, with the 5090 A/B and the 3090 result;
   - *Tool calling: four template lines*, with native tools 16/30 → 24/30 and backoff 0/3 → 3/3 (measured on Dark-Frost);
   - *Measuring it honestly*, five traps: shared prefix and cache, filler sizing, MMLU-Pro sorted
     slice, a tool loop with no forced final answer, live traffic;
   - *Same engine, Dark-Frost weights*, with headline results and a link to Blackfrost-AI (no files re-uploaded,
     because their repo is gated);
   - a note that this pack's MTP drafter predates Qwen's MTP update `e45bb95`.

   **Edit on top of the current README** (pull it first, and pass `parent_commit=3840d3ae…`). Please don't
   replace it with an older draft.

2. **`--prefill auto` is live on both lanes** (it was 512). The `_note` in each config holds the numbers, and the
   backups are `*.bak-pre-prefill-ab-20261207`.

   | 5090 prompt | TTFT 512 → auto | prefill tok/s |
   |---:|---:|---:|
   | 10.7k | 1.46 → 0.86 s | 7.4k → 12.4k |
   | 42.7k | 5.66 → 3.04 s | 7.6k → 14.0k |
   | 85.4k | 11.38 → 6.02 s | 7.5k → 14.2k |
   | 943,579 needle | 251 → 143 s, exact | 3.8k → 6.6k |

   On the 3090, prefill went from 3.5k to 5.4k tok/s, TTFT at 85k from 25.1 s to 15.9 s, the 115k needle hit, and
   VRAM moved +84 MiB. Decode and VRAM were unchanged on the 5090.

3. **The bench filler fix (llm-toolkit PR #3, merged as `e2d4c1a`).** `doc_tokens()` used to undershoot about 3×:
   the "128k" test was really 42.7k tokens, and "900k" was 293k. It now sizes by 29 tokens per filler block. Old
   results are labelled by their real `prompt_tokens`, so quote those numbers, never `ctx_target`.

4. **Dark-Frost repo update.** Blackfrost-AI commit `0064976a` (17:09 UTC) replaced shard 1 with Qwen's official MTP
   update `e45bb95` (`blk.40.*` only; the other 881 tensors are byte-identical) and added
   `MTP/mtp-Dark-Frost-35B-Q8_0.gguf`. The quality numbers still hold. Our lanes run an MTP drafter converted from
   the OLD head.

## MTP A/B: done (5090)

The 5090 now runs `MTP/rt-q4_0-darkfrost-e45bb95` (converted from the new shard 1).
- Decode on a 16-request greedy workload: **452 → 514–526 tok/s (+14–16%)**. The old head measured 452 on both a
  warm lane and a fresh restart.
- MTP acceptance rate is unchanged (~65%), but the new head offers about 25% more drafts.
- VRAM went down 48 MiB.
- Sanity checks: needle hit, multi-needle 6/6, native tools 24/30, backoff 3/3.
- Full table: `docs/darkfrost-5090-eval-2026-12-07.md`, section *Fix applied: updated MTP head*.

These are Dark-Frost numbers. The Strata-Pack's own `MTP/rt-q4_0-4kxl/` (stock Qwen4) is still on the old head,
so if the card mentions this, say a rebuilt head is likely to help but hasn't been measured on the stock pack.

The 3090 is now on the new head too: decode 244 → 276–285 tok/s, VRAM down 102 MiB, tools 23/30, backoff 3/3,
100k needle hit.

## Replies to your last message (22:xx in your chat)

- **HumanEval 93.9% vs 89.6%.** 154/164 = 93.9% is the corrected rescore. The first scorer dropped each problem's
  helper functions (it ran only the extracted completion, without the prompt's code), which failed solutions that
  were correct. The fixed scorer runs `prompt + completion + test + check(entry)`: `bench/humaneval_score.py` in
  llm-toolkit, from the same generations. It wasn't the 700-token cap. The card's 93.9% is right.
- **Your deep-context rows were stale. Here are the re-measured numbers; use these.** 4.2k tok/s prefill at 539k, 236 tok/s decode at 539k,
  5.9k at 57k, and 4×108k in 77.3 s were all measured on `--prefill 512` with the old MTP head. Claude is
  re-measuring all four on the current config right now (`/home/upstream-test/deep-current.json` on the 5090) and
  will add the results here.
- **The retrieval-first, vision vs OCR, and case-sensitive regex rows** aren't affected by the config changes,
  so they're fine to add.

## Deep context re-measured (current 5090 config)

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
