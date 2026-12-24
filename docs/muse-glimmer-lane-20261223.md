# Muse-Glimmer lane speed sweep — 5090 and 3090 (2026-12-23)

Both cards serve **Muse-Glimmer 1.5 30B Uncensored** on **llama.cpp b13638** with
**DFlash-2 speculative decoding**, 262,144 ctx, `-np 1`, `-fa on`, q8_0 K/V.

| | 5090 | 3090 |
|---|---|---|
| weights / draft | Q5_K_M (19.8 GB) + dflash Q8_0 (2.8 GB) | IQ3_S (12 GB) + dflash Q4_0 (1.5 GB) |
| mmproj | BF16 (3.6 GB) | BF16 (3.6 GB) |
| threads / unit | 8 / `muse-glimmer.service` | 12 / `muse-3090.service` |
| start script | `/home/muse-glimmer/start.sh` | `/home/a3090/muse-glimmer/start.sh` |
| raw results | `bench/2026-12-23-muse-glimmer-5090-ab.jsonl`, `-5090-multi.jsonl` | `bench/2026-12-23-muse-glimmer-3090-ab.jsonl` |

Lane state at test time: both idle, no other GPU compute on the 3090 besides the
1.9 GB OpenDecider process; the 5090 was exclusive to the lane. The 5080 stayed
untouched (owner hold).

## Method

- One config per restart (`start.sh.<tag>` kept beside `start.sh`); `/health`
  waited before measuring.
- `bench_ab.py` — three fixed prompts (prose 420 tok, code 480 tok, math 666 tok),
  temperature 0, seed 12345, 4 reps; takes the server's own
  `timings.predicted_per_second` (tg) and `draft_n_accepted / draft_n`; samples
  `nvidia-smi` power/clocks every 0.4 s. Rep 0 pays a prompt-eval step (prompt_n
  28), reps 1–3 run on the cached prompt; the median tracks reps 1–3.
- `bench_multi.py` — 3 prompts per kind, temperature 0.7, one sample per prompt
  (the content-robustness check).
- `bench_prefill.py` — 12.3k-token and 48.6k-token unique prompts, 8 output tokens.

## Baselines (fixed prompts, temp 0)

| | prose tg | code tg | math tg | draft accept (p/c/m) | decode power | SM clock |
|---|---|---|---|---|---|---|
| **5090 baseline** (4 arms agree ±0.3 %) | **109.8** | **317.4** | **297.1** | 0.085 / 0.374 / 0.345 | 517–524 W (cap 575) | 2842–2850 MHz (max 3090) |
| **3090 baseline** (4 arms agree ±1 %) | **58.8** | **158.9** | **134.0** | 0.086 / 0.355 / 0.287 | **387.8–388.2 W (cap 390)** | 1755–1785 MHz (max 2130) |

Prefill (cold unique prompt):

| | 12.3k prompt | 48.6k prompt |
|---|---|---|
| 5090 | 3,937 tok/s (3.1 s) | 3,781 tok/s (12.9 s) |
| 3090 | 1,485 tok/s (8.3 s) | 1,414 tok/s (34.4 s) |

## 5090 sweeps (all at Q5_K_M / Q8_0 draft)

| arm | prose | code | math | verdict |
|---|---|---|---|---|
| baseline (`nmax 15`, q8/q8 KV, 8 thr) | 109.8 | 317.4 | 297.1 | — |
| `--spec-draft-n-max 10` | 110.4 | 274.4 | 249.9 | worse (−14 % code, −16 % math) |
| `--spec-draft-n-max 20` | 109.8 | 317.2 | 284.4 | worse (−4 % math) |
| Q4_0 draft instead of Q8_0 | 104.1 | 278.6 | 271.9 | worse (−12 % code) |
| `--poll 100` | 109.7 | 317.2 | 297.2 | flat |
| `-b 4096 -ub 1024` (decode) | 109.8 | 317.3 | 297.2 | flat |
| `-b 4096 -ub 2048` (decode) | 109.9 | 317.6 | 297.4 | flat; prefill 48.6k 3,781 → 3,990 (+5.5 %), VRAM 29.5 → 31.1 GiB — **not adopted** (1.5 GB headroom not worth 5 % prefill) |
| draft KV q8_0 (`-ctkd/-ctvd`) | 109.7 | 315.1 | 298.1 | flat |
| `--spec-draft-backend-sampling --spec-draft-sampling greedy` | 109.8 | 317.6 | 297.1 | flat |
| K f16, V q8 (`-ctk f16 -ctv q8_0`) | 124.7 | 312.2 | 325.8 | single-fixture +7 % geo; multi-prompt: 104.8 / 211.6 / 284.3 vs base 123.2 / 227.1 / 285.5 → **not robust** |
| K q8, V f16 | 161.5 | 313.2 | 303.6 | single-fixture prose +47 %; multi-prompt 158.6 / 207.1 / 276.8 (prose +29 %, code −9 %) → **not robust** |
| full f16 KV | 157.3 | 288.1 | 301.5 | single-fixture +3 % geo; multi-prompt 121.9 / 231.7 / 270.0 → flat; loads at 30.95 GiB |
| `--spec-draft-p-min 0.30` | 214.9 | 267.2 | 275.5 | greedy fixture prose **+96 %**, code −16 %; multi temp-0.7: 110.8 / 241.1 / 281.1 vs base 123.2 / 227.1 / 285.5 → trade, **not adopted** |
| p-min 0.05/0.10/0.15/0.20 | 110 / 110 / 110 / 104 | 317 / 317 / 317 / 306 | 297 / 297 / 297 / 293 | flat below 0.25; the change is a threshold step at ~0.3 |
| `--spec-draft-p-min 0.25` | 144.9 | 297.9 | 279.6 | intermediate, still a trade |
| IQ4_XS + f16 KV + Q8 draft | 121.0 | 342.5 | 314.5 | **faster (+8 % mean)**; quality 94.91 % top-1 vs 95.32 % — owner decision, not adopted |

Why the occasional huge single-fixture swings do not count as wins: KV dtype and
p-min change the token path slightly, and a different 420-token story lands on a
different draft-acceptance lottery. Output hashes differ between arms; across
three prompts per kind at temp 0.7 the averages converge and the ordering flips.
Only the fixed-prompt greedy numbers are repeatable to ±0.3 %.

## 3090 sweeps (IQ3_S / Q4_0 draft)

| arm | prose | code | math | verdict |
|---|---|---|---|---|
| baseline (`nmax 15`, q8/q8 KV, 12 thr) | 58.8 | 158.9 | 134.0 | — |
| `--spec-draft-n-max 10` | 60.3 | 146.0 | 129.0 | worse |
| `--spec-draft-n-max 7` | 78.0 | 140.6 | 126.2 | prose +33 %, code −11 %, math −6 % — trade |
| `--spec-draft-n-max 20` | 58.6 | 158.7 | 134.6 | flat |
| `--spec-draft-p-min 0.20 / 0.30` | 58.6 / 59.2 | 153.5 / 148.0 | 124.5 / 126.2 | worse |
| threads 6 / 24 | 59.1 / 58.6 | 159.3 / 158.5 | 134.2 / 133.7 | flat |
| K f16, V q8 | 61.1 | 157.2 | 127.7 | no |
| `-b 4096 -ub 1024` | decode flat | | | prefill 48.6k 1,414 → 1,461 (+3.3 %), not adopted |

## Findings

1. **Both lanes are already at their practical flag optimum.** `n 15` beats 10
   and 20 on both cards; Q8_0 draft beats Q4_0 on the 5090; poll, draft-KV,
   backend sampling, batch/ubatch and thread count are flat on decode.
2. **Roofline check.** 5090: 19.8 GB of weights ÷ 1.79 TB/s ≈ 90 tok/s for a
   plain single-token pass; code/math run 3–3.5× faster than that only because
   spec decode carries ~4–6 tokens per pass over the weights. 3090 at
   12 GB ÷ 0.936 TB/s ≈ 78 tok/s single-pass ceiling, measured 59–159 with spec.
3. **3090 is power-capped, and that is the one unspent lever.** Decode holds
   **387.8–388.2 W against a 390 W limit** with the SM at 1755–1785 MHz
   (`power.max_limit` 480 W, max SM 2130 MHz). Raising the cap needs owner
   approval; it was NOT changed.
4. **The 5090 is not capped**: ~520 W of 575 W, SM 2842 MHz of 3090.
5. **Speed-for-quality options that exist but were not taken:**
   - 5090 IQ4_XS + f16 KV: 121 / 342.5 / 314.5 (+8 % mean), top-1 94.91 vs 95.32.
   - 5090 p-min 0.30 for prose-only traffic: prose 215 vs 110 greedy (writes a
     different 420-token story), code −16 %; multi-prompt temp-0.7 flat-to-mixed.
   - 5090 p-min 0.3 mixed with V-f16 did not stack (148 / 301 / 253).
6. **Prefill** is ~3.9k tok/s (5090) and ~1.45k tok/s (3090); a 48.6k prompt is
   12.9 s vs 34.4 s of TTFT cold. Prefix reuse in the lanes works (cache_n 145–173
   of ~168–173 on repeat), and that is worth more than any ubatch tweak.

## Final state

Both boxes were restored to their original `start.sh` (`start.sh.orig-20261223`
is the backup; every arm kept as `start.sh.<tag>`), restarted, and answered
`{"status":"ok"}`:

- 5090 live: `Muse-Glimmer…Q5_K_M` + dflash Q8_0, `n 15`, `-ctk q8_0 -ctv q8_0`,
  threads 8, VRAM 29,320 MiB.
- 3090 live: `Muse-Glimmer…IQ3_S` + dflash Q4_0, `n 15`, `-ctk q8_0 -ctv q8_0`,
  threads 12, VRAM 23,001 MiB.

Harnesses left on the boxes: `bench_ab.py`, `bench_multi.py`, `bench_prefill.py`,
`arm.sh` (env-driven arm runner; `TAG NMAX DRAFT MAIN KV THREADS EXTRA REPS`,
`MULTI=1` for multi, `MULTI=100` for prefill). Results:
`/home/muse-glimmer/{ab-results,multi}.jsonl`, `/home/a3090/muse-glimmer/ab-results.jsonl`.

## Not claimed

- Nothing was measured on the 5080 (owner hold).
- No quality evaluation was run beyond the earlier VARIANTS.md top-1 figures.
- The 3090 power-cap gain is **unmeasured** — the cap was left at 390 W.
- Multi-prompt temp-0.7 figures are n=3 per kind; they detect big swings, not
  sub-5 % differences.

## Update 2026-12-24: 5090 moved to IQ4_XS; 3090 found capped at 280 W

Receipts: `bench/2026-12-24-muse-glimmer-iq4-switch.jsonl`. The two-stream and
prefill rows below were printed by a one-off probe and are single runs.

**5090.** Owner approved the switch from Q5_K_M after the
[code baselines](hf-deliverable-2-prune-muse-glimmer-20261224.md) showed no
measurable loss. All arms ran back to back at 262,144 tokens per slot:

| | Q5_K_M | IQ4_XS (**live**) | IQ4_XS, 2 slots, `-ub 2048` (trial) |
|---|---:|---:|---:|
| VRAM used of 32,607 MiB | 29,538 | 25,140 | 28,630 (29,064 after load) |
| fixed prompts, prose / code / math tok/s | 137 / 303 / 301 | 116 / 304 / 291 | 115 / 302 / 288 |
| four coding prompts, one at a time | 228 tok/s | 237 | 250 |
| same prompts, two at once, total | 228 tok/s | 243 | **354** |
| prefill, 38k tokens | 3,799 tok/s | 4,307 | 4,544 |

IQ4_XS gains memory and prefill; single-request decoding is roughly level. The
8 % gain over the 540-task run did not show on the fixed prompts.

Rollback: copy `start.sh.q5km-20261224` over `start.sh`, restart
`muse-glimmer.service`. The two-slot trial is kept as `start.sh.iq4xs_np2`.

**3090.** The 390 W figures above are out of date. The card is at **280 W**, set by
`/usr/local/sbin/gpu-powercap.sh`, written on 2026-12-16 "to take strain off the
PSU", at 20:12 on a day when the box logged 31 boots, none after a recorded clean
shutdown. The next boot after 20:25 that day was on 2026-12-22. Its unit
is disabled, but user `a3090` ran the script by sudo 739 times between 15:38 and
16:20 on 2026-12-24. Finding 3 ("one unspent lever") is withdrawn: **do not raise
the limit until the PSU question is settled.**

| | 390 W (Dec 23) | 280 W (Dec 24) | change |
|---|---:|---:|---:|
| prose / code / math tok/s | 58.8 / 158.9 / 134.0 | 50.1 / 136.8 / 113.8 | about -15 % |
