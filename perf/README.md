# perf/ — measure before you optimize

Five small tools and one rule: **a tok/s number without a bandwidth check is not a result.**

Every script here answers a question the hardware can settle in under a minute, so a capacity
claim never has to rest on a spec sheet.

| file | question it settles |
|---|---|
| `roofline.py` | what should this model do on this card? (decode ceiling, KV size, concurrency, ridge point) — pure python, no deps |
| `calib.py` | does the prediction match the measurement, and which predictor was lying? |
| `gputel.py` | what did the card actually do during the run? (util, VRAM, power, clocks, energy → JSONL) |
| `m0_bw.py` | what is this card's real DRAM bandwidth at torch level? |
| `m0_gemv.py` | what does a decode step look like when nothing but weights is in the way? (batch curve) |
| `m0_flops.py` | what is the real compute peak, and how far below it does a batch-1 GEMV sit? |
| `cuda/bwsweep.cu` | the same bandwidth question with no framework in the middle, plus a spill detector |
| `prefix_cache_ab.sh` | does prefix caching actually pay on *this* traffic? same requests, one flag different |

## The one number that matters

```
decode_tok_s_ceiling = effective_bandwidth / bytes_read_per_token
```

`effective_bandwidth` is **not** the spec sheet, and it is not what a copy kernel reports either.
Measured on an RTX 5080 (960 GB/s spec, 2.77 GB model, llama.cpp): **153 tok/s → 425 GB/s**, i.e. 44 %
of spec. Predicting from the spec sheet is 2.3x optimistic; predicting from a streaming read is 1.5x
optimistic. Predict from a batch-1 GEMV, or better, from one real decode run.

Prefill is the other half, and it lands where you'd hope: 6,576 tok/s on a 4.33 B model = 57 TFLOPS,
94 % of the measured bf16 matmul peak. Compute-bound above the ridge, bandwidth-bound below it.

## Quick start

```bash
python roofline.py --preset 14b-nvfp4 --bw 960 --vram 16      # predict
python gputel.py --wrap "python m0_gemv.py --gb 7" --hz 4     # record
python calib.py --gguf-size-gb 2.77 --tg 153.3 --pp 6576 --params-b 4.33 --bw-read 620 --bw-gemv 370
```

`cuda/bwsweep.cu` builds with `nvcc -O3 -arch=sm_XXX -o bwsweep bwsweep.cu` (on Windows, run it from
a `vcvars64` shell). Run it with two buffers, never three: a third large allocation can spill to host
memory and the result collapses to ~25 GB/s, which is PCIe, not the card.

`docs/roofline-5080.md` has the full measured tables, the spill signature, and the run-to-run variance
that makes a single microbenchmark run worthless as evidence.
