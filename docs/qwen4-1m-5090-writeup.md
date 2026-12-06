# Qwen4-35B-A3B at 1,048,576 tokens on one RTX 5090 (32 GB)

2026-12-06. Not a merge, not a new quant, not a bespoke engine: the public
`alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF` UD-Q4_K_XL shard 1 (24.7 GB) plus the
Strata fork, on a single 32 GB consumer card, with the whole expert tier resident.

## What actually runs

| | |
|---|---|
| GPU | RTX 5090, 32,607 MiB (`sm_120`, CUDA 13.4) |
| box | 30 GB RAM, CentOS Stream 10 |
| weights | UD-Q4_K_XL shard 1 (23.02 GiB) — shard 2 is a per-layer embedding table, shared byte-for-byte across every quant in that repo |
| engine | Strata fork, built `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=120` |
| context | **1,048,576** |
| KV | `--kv q4_0` (5.28 KiB/token) with `--kv-resident 786432` |
| experts | 10,240 of 10,240 resident, `--expert-cache auto` |
| VRAM | 31,291 MiB |
| RAM | 29 of 30 GB |

## Measured

| prompt tokens | TTFT | prefill | needle at 60% depth |
|---|---|---|---|
| 262,144 | 51.7 s | 5,070 tok/s | OK |
| 524,288 | 110.1 s | 4,760 tok/s | OK |
| 900,000 | 218.4 s | 4,120 tok/s | OK |

Decode: **235 tok/s** at 1M with KV streamed, **321 tok/s** at 262,144 with KV fully
resident. Speculative decoding via an MTP drafter packed from the same file's `blk.40`
(1.79 tokens per round, 78% draft acceptance).

## The two settings that make 1M fit — neither is obvious

1. **The expert arena is host RAM, not VRAM.** Q4_K_XL's is 19.92 GiB. With the PLE
   table at `--ple-io ram` (11.5 GiB mlocked) a 30 GB box has nothing left: the engine
   waits 20 s for the arena, allocates anyway, and the OOM killer takes the process —
   the machine was unresponsive for ~20 minutes at load 60. `--ple-io direct` streams
   the PLE table from SSD instead and frees all 11.5 GiB.
2. **At 1M, VRAM is short by 0.44 GiB**, so `--kv-resident 786432` keeps three
   quarters of the window in VRAM and the whole K/V in pinned RAM. Without it the
   expert tier spills and decode falls from 235 to 140 tok/s.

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

## Comparison to the 46 GB basalt pack

A single-file NVFP4 pack plus a bespoke engine reaching 1M with vision is a different
trade: 46 GB does not fit 32 GB, so it needs offload or a bigger card. The GGUF path
above is 24.7 GB, runs entirely in VRAM on one consumer GPU, keeps all 10,240 experts
resident, and hits 1M with no vision. Pick per workload; they are not the same product.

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

Config and bench harness: `deploy/qwen4/` and `bench/qwen4_depth_bench.py` in
`liqdmetal/llm-toolkit`.
