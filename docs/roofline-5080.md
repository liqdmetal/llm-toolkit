# Roofline on an RTX 5080: the spec sheet is 2.3x optimistic

Measured 2026-12-08. RTX 5080 16 GB, sm_120, driver 617.14, Windows 11 + WSL2 Ubuntu-24.04,
torch 2.11.0+cu128 (later 2.14.0+cu130 after vLLM), llama.cpp build 59b716523.
Spec bandwidth 960 GB/s (`mem clock 15001 MHz × 2 × 32 bytes`).

## Headline

`tok/s = bandwidth / bytes_read_per_token`, with four different "bandwidths":

| predictor | GB/s | predicted tok/s (2.77 GB model) | measured 153.3 | error |
|---|---|---|---|---|
| spec sheet | 960 | 346 | | **+126 %** |
| streaming read kernel | 620 | 224 | | +46 % |
| batch-1 GEMV, 8192² | 370 | 133 | | −13 % |
| measured effective (153.3 × 2.77 GB) | 425 | 153 | | 0 |

A decode step is a chain of small GEMVs, so it never reaches the bandwidth a big streaming read
achieves. Use the GEMV number or you will promise 2-3x the throughput the card delivers.

## The other half: prefill is compute-bound, and it hits the measured peak

| measurement | value | interpretation |
|---|---|---|
| bf16 8192³ matmul | 60.4 TFLOPS | practical bf16 dense peak |
| `llama-bench` pp512, 4.33 B model | 6,576 tok/s × 8.66 GFLOP/token = **57.0 TFLOPS** | 94 % of the measured compute peak |
| `llama-bench` tg256, 2.58 GiB model | 153.3 tok/s × 2.77 GB = **424 GB/s** | decode lands on bandwidth, not FLOPs |

Arithmetic intensity confirms it: decode sits near 2 FLOP/byte, prefill at a 512-token batch near
1,600 FLOP/byte, against a ridge point of ~142 FLOP/byte measured (63 on spec bandwidth).

## Raw bandwidth, native CUDA (`perf/cuda/bwsweep.cu`, 84 SMs, grid 2688×256, 20 iters)

| buffer | copy GB/s | read GB/s | memcpy D2D GB/s |
|---|---|---|---|
| 0.10 GiB | 650.1 | 503.9 | 673.2 |
| 0.25 GiB | 544.2 | 692.7 | 580.9 |
| 0.50 GiB | 566.2 | 665.2 | 566.8 |
| 1.00 GiB | 554.3 | 622.1 | 576.5 |
| 2.00 GiB | 552.3 | 615.0 | 564.6 |
| 3.00 GiB | 538.6 | 618.2 | 567.2 |

WSL2 torch (`perf/m0_bw.py`): read 505-623, copy 514-592, GEMV bf16 520-690 GB/s. Native and WSL
agree within ~10 %, so the platform is not the limit.

## Synthetic decode stack (`perf/m0_gemv.py`: 20 layers, hidden 4096, inter 11008, 8.10 GB bf16)

| measurement | value |
|---|---|
| batch-1 layer chain | 10.91 ms/token → 91.7 tok/s → **742 GB/s effective** |
| one 8.10 GB matrix, single GEMV ("bulk") | 13.48 ms → 74.2 tok/s → 600.7 GB/s |
| batch curve, aggregate tok/s | 1: 91.7 · 2: 187.8 · 4: 375.6 · 8: 740.2 · 16: 1493.7 · **32: 2387.1** (603.9 GB/s) |

Two findings:

- **The batch curve is continuous batching in one picture.** Aggregate tok/s rises ~linearly to batch 16
  because one weight read serves N tokens; at batch 32 effective bandwidth falls 750 → 604 GB/s, the
  crossover into compute-bound. That crossover is why schedulers exist.
- **"Bulk" is not the upper bound.** A single 990k-row GEMV (600.7 GB/s) is *slower* than the 20-layer
  chain (742 GB/s) at identical bytes. Shape beats size.

The synthetic stack reaches 742 GB/s where the real 4 B model reaches 442 GB/s. That 1.7x gap is
dequantization, attention, KV reads and sampling — the actual optimization surface.

## Run-to-run variance is ±40 %, so quote ranges

| quantity | run A | run B | run C |
|---|---|---|---|
| bf16 matmul 8192³ | 60.4 TFLOPS | 84.8 | 80.6 (cu130) |
| tf32 | 29.2 | 40.8 | 40.6 (cu130) |
| M=1 GEMV 8192² | 370 GB/s | 501.6 | 682.5 (cu130) |
| llama-bench tg256 (4 B Q4_K_M) | 153.3 tok/s | 159.7 | 153.9 |
| llama-bench pp512 | 6,576 tok/s | 8,701 | — |

Decode tok/s is the stable one (±4 %). Compute peaks and microbenchmark bandwidth swing with power
state and torch build, so **a single microbenchmark run is not evidence**. Report the median of 3 and
the range, and calibrate against a real decode.

## Traps this exercise walked into

- **A microbenchmark that draws 70 W is not measuring the card.** During `bwsweep` the GPU sat at
  11-20 % utilization and 56-70 W; during `llama-bench` it sat at 97 %, 2812 MHz, 225-230 W, 60-63 °C.
  Sample power and utilization *during* the run or the number is meaningless.
- **A 20-30 GB/s plateau is PCIe, not DRAM.** An early three-buffer variant reported 18-30 GB/s at every
  size while the two-buffer version reported 550-690 with the same kernels. That signature means a
  buffer spilled to host memory. Suspect the spill before the card.
- **8-wide unrolling was worse** (read 533, copy 327 GB/s) than a plain `float4` grid-stride loop:
  fewer resident warps, less latency hiding.
- **CUDA 13.4 removed `cudaDeviceProp::clockRate` / `memoryClockRate`.** Read clocks from `nvidia-smi`.
- **FP8 `torch._scaled_mm` is not implemented for these shapes** on either torch build. Measure FP8
  through vLLM, not through the raw op.

## The card also serves

`vllm 0.35.0` runs on sm_120 inside WSL2 (torch 2.14.0+cu130, `opt-125m` loaded in 0.24 GiB / 18.9 s,
completion returned, 384 `vllm:*` metric lines). Startup takes ~150 s: weights, torch.compile, then a
~100 s KV profiling pass. `perf/prefix_cache_ab.sh` runs the same request set with and without
`--no-enable-prefix-caching` so the cache's value is measured on your traffic rather than assumed.
