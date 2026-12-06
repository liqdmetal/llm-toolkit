# Qwen4-35B-A3B at 1,048,576 tokens on one RTX 5090 (32 GB)

2026-12-06. Not a merge, not a new quant, not a bespoke engine: the public
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** shard 1 (24.72 GB) plus the Strata fork, on
a single 32 GB consumer card, with the whole expert tier resident.

The bytes are verifiable: our shard 1 hashes to `c70ce391c1a6bb464837…`, the same sha256
Hugging Face publishes for `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`.
Uncensored redistributions of this quant ship the same file; the difference between those
repos is in other quants, not this one.

## What actually runs

| | |
|---|---|
| GPU | RTX 5090, 32,607 MiB (`sm_120`, CUDA 13.4) |
| box | 30 GB RAM, CentOS Stream 10 |
| weights | UD-Q4_K_XL shard 1 (23.02 GiB) — shard 2 is a per-layer embedding table |
| engine | Strata fork, built `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=120` |
| context | **1,048,576** |
| KV | `--kv q4_0` (5.28 KiB/token) with `--kv-resident 786432` |
| experts | 10,240 of 10,240 resident, `--expert-cache auto` |
| VRAM | 31,291 MiB |
| RAM | 29 of 30 GB |

## Measured

Decode is completion ÷ (wall − TTFT), with TTFT taken from a separate `max_tokens=1`
call, so prefill is not folded into the decode number.

| prompt tokens | TTFT | prefill tok/s | decode tok/s |
|---|---|---|---|
| 1,487 | 0.38 s | 3,934 | **783** |
| 10,680 | 1.89 s | 5,665 | 377 |
| 42,696 | 7.39 s | 5,778 | 327 |
| 85,384 | 10.13 s | 8,431 | 308 |
| 902,252 | 346.4 s | 2,605 | needle hit at 86% of the window |

At the extremes: **321 tok/s** at 262,144 with KV fully resident, **235 tok/s** streamed
at 1M. Speculative decoding from an MTP drafter packed out of the same file's `blk.40`:
1.79 tokens per round, 78% draft acceptance. One stream saturates the card — 8 concurrent
requests give 426 tok/s aggregate against 425 for one, i.e. a queue rather than a batch
unless `--batch N` is set.

## The two settings that make 1M fit — neither is obvious

1. **The expert arena is host RAM, not VRAM.** Q4_K_XL's is 19.92 GiB. With the PLE
   table at `--ple-io ram` (11.5 GiB mlocked) a 30 GB box has nothing left: the engine
   waits 20 s for the arena, allocates anyway, and the OOM killer takes the process —
   the machine was unresponsive for ~20 minutes at load 60. `--ple-io direct` streams
   the PLE table from SSD instead and frees all 11.5 GiB.
2. **At 1M, VRAM is short by 0.44 GiB**, so `--kv-resident 786432` keeps three
   quarters of the window in VRAM and the whole K/V in pinned RAM. Without it the
   expert tier spills and decode falls from 235 to 140 tok/s.

## Two things that look like wins and are not (measured, not guessed)

**Full KV residency.** `--kv-resident 1048576` does fit — 32,148 of 32,607 MiB — and it
is slower everywhere above 10k tokens: 315 / 267 / 254 tok/s at 10.7k / 42.7k / 85.4k
against 377 / 327 / 308. The engine says why in its own log: at 786,432 it sizes
`expert cache auto: 21.06 GiB free -> 10240 slots`; at 1,048,576 it reports
`19.70 GiB free -> 9959 slots` — **281 experts pushed to RAM** to buy the last 262,144 KV
cells.

**Batch slots.** `--batch 4 --batch-mtp` works exactly as designed (avg 7.69 rows per
18.76 ms window, 98.2% MTP acceptance) and still loses: 236 → 325 → 378 → 382 tok/s
aggregate at 1 / 2 / 4 / 8 streams, against 425 unbatched. Each slot costs 1.85 GiB at
262k (7.41 GiB for four), the expert cache drops to 8,824 slots, and the CPU-expert path
takes 6.03 ms of every 18.76 ms window. VRAM, not the scheduler, is the binding
constraint on this card.

## Native 1M — and why the engine argues with itself

The engine prints `--max-context 1048576 is past the model's trained context of 262144
and no rope scaling is active`. That is a compiled default, not a model limit:
`generate.cpp` reads `rope.scaling.original_context_length` out of the file, this GGUF
carries no such key, so it keeps `RopeScaling::orig_ctx = 262144`
(`rope_scaling.hpp:63`) and measures against it. The file itself says
`qwen4exp.context_length = 1048576`, and Qwen's model card says "Context Length:
1,048,576 natively". So 1M here is **native positions with no RoPE scaling** — rope
theta 1e7 plus the hybrid linear attention and the 2048-token indexer budget are what
buy the window, and it is why the 900k needle lands exactly rather than drifting.
`--yarn-orig-ctx 1048576` makes the warning agree with the card.

## Quality on this lane, same weights

| test | result |
|---|---|
| needle at 42,692 tokens, 60% depth | hit |
| 6 planted needles | 6/6 |
| Rosetta envelope validity / repair | 3/3, 3/3 |
| tool-call cases (30) | 22/30 strict, **28/30 semantic** |

Native `tool_calls` score 7 points lower than JSON-in-text on this engine (21/30 vs 28/30
semantic), and the same gap appears on a 3090 running the IQ4_XS quant — so a client
should ask for JSON in the text channel rather than rely on the native path.

## Comparison to the 46 GB basalt pack

A single-file NVFP4 pack (`Plaguekind/Qwen4-35B-A3B-Parasyte-basalt`, 46.3 GB) plus the
basalt engine reaches 1M *with vision*. Its card claims a 5090-class card "holds the pack
whole (the experts pool is 18.1 GiB NVFP4)", so the 46 GB file size is not the resident
footprint — **we have not run it and that claim is unverified here**. The GGUF path above
*is* measured end to end: 24.7 GB across two shards, entirely in VRAM, all 10,240 experts
resident, 1M, no vision. Pick per workload; they are not the same product, and the
basalt line is the one with image and video input.

## Reproduce

```
build:  cmake -S engine -B build-sm120 -DSTRATA_ENABLE_CUDA=ON \
              -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite
pack:   qwen4_split_gguf.py --gguf <shard1> --out trunk40.gguf
        iq_pack.py --gguf trunk40.gguf --out packs/pack-trunk40-4kxl --compat-bf16 --experts-bin
profile:mkprof_qwen4.py --layers 40 --experts 256 --out prof40x256.bin   # ALL slots
mtp:    qwen4_mtp_rt.py --gguf <shard1> --out MTP/rt-q4_0-4kxl --experts q4_0
serve:  --pack packs/pack-trunk40-4kxl --native trunk40-4kxl.gguf \
        --ple-gguf <shard2> --ple-io direct --kv q4_0 \
        --max-context 1048576 --kv-resident 786432 \
        --expert-profile prof40x256.bin --expert-cache auto \
        --mtp MTP/rt-q4_0-4kxl --mtp-hnorm stream --mtp-q4 all --spec 4 --prefill 512
```

Launch the server from the directory that contains the `serve` package — starting it from
the repo root dies with `No module named serve`, which reads like a broken install.

Config and bench harness: `deploy/qwen4/` and `bench/` in `liqdmetal/llm-toolkit`
(`qwen4_bench_suite.py` for the ladder above, `qwen4_ab.py` for paired A/B with a
bootstrap CI, `qwen4-bench-method.md` for the rules the numbers were taken under).
