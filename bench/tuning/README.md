# Lane tuning scripts (Dark-Frost, 2026-12-07)

These are the A/B scripts behind the "Fix applied" sections of `docs/darkfrost-5090-eval-2026-12-07.md`.
Each one changes a single setting, restarts the lane and measures it, and leaves a `.bak-*` of the config
behind for rollback. Paths are the lab's own; edit them for another box.

| script | runs on | what it changes / measures |
|---|---|---|
| `prefill_ab_5090.sh <512\|auto>` | 5090, root | `--prefill`, restart via systemd, cold decode suite |
| `prefill_ab_3090.sh <512\|auto>` | 3090, root | the same under the revival cron's hold file, plus a 115k needle |
| `mtp_ab.py <label> [rounds]` | either box | fixed greedy workload; MTP offered/accepted and decode per request from `/metrics`. `AB_MODEL`, `AB_TEMP` |
| `mtp_ab_3090.sh <new\|old>` | 3090, root | switches `--mtp` between the old and the `-e45bb95` drafter, restarts, runs `mtp_ab.py` twice |
| `spec_sweep_5090.sh "4:0.35 5:0.35 ..."` | 5090, root | sweeps `--spec` / `--spec-min-p`, one restart per point, `mtp_ab.py` twice each |
| `flag_sweep_5090.sh "label=--flag val ..." ...` | 5090, root | any flag set per point; general ×2 + edit ×1, or `MEASURE="python3 ctx_decode.py"` |
| `flag_sweep_3090.sh` | 3090, root | the same under the cron hold file; `KEEP=<label>` leaves that point live |
| `ctx_decode.py <label>` | 5090 | cold decode at 33k / 131k / 262k for one sweep point |
| `deep_current.py` | 5090 | cold decode at 57k/219k/539k plus 4 concurrent 108k requests (needs the fixed suite) |
| `deep_auto.sh` | 5090 | deep needles on `--prefill auto` with a VRAM sampler |

## Results

| change | 5090 | 3090 |
|---|---|---|
| `--prefill 512 → auto` | prefill 7.5k → 14.2k tok/s; 943k needle 251 → 143 s | 3.5k → 5.4k tok/s |
| MTP head → `e45bb95` (Blackfrost `0064976a`) | decode 452 → 514-526 tok/s | 244 → 276-285 tok/s |
| `--spec` 4/5/6, `--spec-min-p` 0.2-0.65 (new head) | plateau at 511-525 tok/s for spec 4; 5 and 6 are slower; kept 4 / 0.35 | not run |
| English draft vocab + `--lookup-chain 4` + `--lookup-max-t 16` | general 515 → 572, copy-heavy edit 871 → 1,052 tok/s | vocab only: edit 443 → 693-738; chaining is slower there |
| Q8_0 drafter, `--mtp-q4 proj`, long-match, lower `--kv-resident` | no gain | not run |
| temperature 0.8 vs greedy (new head) | 501 vs 527 tok/s, accept rate 62% vs 66% | not run |
| DFlash2 drafter in place of MTP (`--draft dflash2`) | not run | slower: prose 281 → 198, code 370 → 323, edit level |
| `"parallel": 2` / `4` slots | not run | no gain: wait behind a 52k prompt stays 8.7-8.9 s; alone 279 → 256 / 202 tok/s |
| `--conversation-cache-min-tokens` 2048 → 4096 | not run | next turn of an 84k conversation after 6 small prompts: 15.8 s → 0.2 s; live on the 3090, staged on the 5090 |

## Method notes

- Every prompt opens with a unique tag, so the conversation cache can't serve it.
- `/metrics` keeps only the last 12 requests, so `mtp_ab.py` reads the newest entry after each call, and
  matches it by `completion_tokens`. A mismatch counts as foreign traffic, and that request is dropped.
- `AB_WORKLOAD=edit` switches `mtp_ab.py` to the copy-heavy workload; lookup drafts dominate there, MTP drafts on the general one. Tune on both.
- The first run after a restart sometimes stalls. Read the second run, or the median.
- That happened on 3 of 27 restarts of the 5090 lane (first 4-7 requests at 100-230 tok/s, gone within 35 s). Cause not proven.
- Time decode from `/metrics` (`decode_tok_s`). A client timer also counts the wait behind other clients' prompts.
- `restart_probe.py [N] [WINDOW]` restarts the lane N times and logs decode rate with swap and reclaim counters, for the 5090 slow starts. 20 restarts on 2026-12-07: 2 slow, memory pressure ruled out, kernel compaction for the expert arena suspected. A hugetlb pool (`vm.nr_hugepages=8400`) did not fix it: 2 slow loads and 1 slow decode in 35 starts on the pool. Cause still open.
- `contend_probe.py <label> [BIG] [REPS]` times a short request alone, two at once, and one sent 1 s after a cold big prompt.
- `interleave_probe.py <label> [BIG] [SMALL] [K,K,..]` checks that a long conversation is still cached after K small one-shot prompts. Check the engine log for other clients' traffic during the run.
- `stall_probe.py <label> [BIG] [N_AFTER]` sends a cold big prompt between short requests. It found the
  3090 stall: the SSD spill tier on a SATA disk, fixed with `--conversation-spill-mib 0`.
- Run both arms after a restart, or check that warm and fresh agree. On the 5090 they did: 452 / 452 / 452.
- The MTP drafter is converted from shard 1 with Strata's `terminal/tools/qwen4_mtp_rt.py --experts q4_0`
  (`blk.40` is native Q4_0, so the conversion takes about 4 s).
