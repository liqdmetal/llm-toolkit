# Qwen4-35B-A3B on one 3090 — the 4-bit setup that works

Live on the 3090 (`a3090@192.168.1.124`): Strata fork, `:18451`, 262,144 context,
~180 tok/s decode, 2,600-2,900 tok/s prefill, 99.9% expert-cache hit rate.

## Files here

- `strata-3090.json` — the exact serving config (`serve.server --engine strata
  --config strata-3090.json --port 18451`). Paths point at `/home/a3090/...`.
- `mkprof_qwen4.py` — writes the STRP expert profile. **Declare all slots**: the
  engine pre-fills exactly as many experts as the profile claims, so a 4,096-slot
  file leaves 60% of the tier on disk and halves decode.

## Why each piece is needed

| piece | failure without it |
|---|---|
| build with `-DSTRATA_GEOMETRY=q4_lite` | `expert geometry is not whole blocks (n_embd 2560, n_ff 640)` — the default build target is the 64-layer/512-expert variant |
| CUDA 13 `.so`s from the 5090 in `LD_LIBRARY_PATH` | the binary links `libcudart/cublas/cublasLt.so.13`; the 3090 ships 12.8 |
| `trunk40.gguf` via `qwen4_split_gguf.py` | `iq_pack.py` crashes on the unsplit shard (`NoneType is not a mapping`) |
| `mkprof_qwen4.py` at full slots | 40% expert hit rate, 88 tok/s instead of ~180 |
| `--kv q4_0` | at 262k, int8 KV is 2.58 GiB and leaves 870 experts spilled (92.4% hits, 138-148 tok/s); q4_0 is 1.29 GiB and holds 10,182 of 10,240 (99.9%) |
| MTP runtime pack from `blk.40` (`qwen4_mtp_rt.py --experts q4_0`) | speculation off; the Q8_0 MTP GGUF in their docs does not exist for this checkpoint |

## Measured

`bench/qwen4_depth_bench.py`, 2026-12-05, q4_0 KV, 262,144 window:

| prompt depth | TTFT | prefill | needle recall |
|---|---|---|---|
| 1,000 | 0.9 s | ~1,100 tok/s | OK |
| 8,000 | 3.0 s | 2,670 tok/s | OK |
| 32,000 | 11.4 s | 2,810 tok/s | OK |
| 128,000 | 43.2 s | 2,960 tok/s | OK |
| 240,000 | 92.0 s | 2,610 tok/s | OK |

Decode: 178.6-183.7 tok/s over 400 tokens, 190.4 at 65k with int8 KV.

The stock lane (llama.cpp b13004, 196,608 ctx, 97 tok/s decode / 2,694 prefill,
no control vector) is in `docs/qwen4-3090.md` for comparison.
