#!/usr/bin/env python3
"""calib.py - turn one real bench run into a calibrated bandwidth model.

Feed it a llama-bench / vLLM result and the model's size, and it prints:
  * effective bytes/s during decode      (tg_tok_s * weight_GB)
  * effective FLOPS during prefill       (pp_tok_s * 2 * params)
  * the same quantities predicted from spec BW and from a read-only kernel
  * the error you would have made by trusting each predictor

Usage
  python calib.py --gguf-size-gb 2.77 --tg 153.3 --pp 6576 --params-b 4.33
  python calib.py --gguf-size-gb 2.77 --tg 153.3 --bw-read 620 --bw-gemv 370
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gguf-size-gb", type=float, required=True, help="weights on disk, GB")
ap.add_argument("--tg", type=float, required=True, help="measured decode tok/s (batch 1)")
ap.add_argument("--pp", type=float, default=None, help="measured prefill tok/s")
ap.add_argument("--params-b", type=float, default=None, help="model params, billions")
ap.add_argument("--bw-spec", type=float, default=960.0)
ap.add_argument("--bw-read", type=float, default=None, help="measured read-only GB/s")
ap.add_argument("--bw-gemv", type=float, default=None, help="measured M=1 GEMV GB/s")
ap.add_argument("--tflops-measured", type=float, default=None)
a = ap.parse_args()

eff_bw = a.tg * a.gguf_size_gb
rows = [("spec sheet", a.bw_spec)]
if a.bw_read:
    rows.append(("read-only kernel", a.bw_read))
if a.bw_gemv:
    rows.append(("batch-1 GEMV", a.bw_gemv))

print(f"measured decode : {a.tg:.1f} tok/s on {a.gguf_size_gb:.2f} GB")
print(f"effective BW    : {eff_bw:.0f} GB/s  ({eff_bw/a.bw_spec*100:.0f}% of spec)\n")
print(f"{'predictor':>20} {'GB/s':>8} {'tok/s':>9} {'error':>9}")
print("-" * 50)
for name, bw in rows:
    pred = bw / a.gguf_size_gb
    print(f"{name:>20} {bw:8.0f} {pred:9.1f} {(pred/a.tg-1)*100:+8.0f}%")
print(f"{'measured':>20} {eff_bw:8.0f} {a.tg:9.1f} {0:+8.0f}%")

if a.pp and a.params_b:
    flops = a.pp * 2 * a.params_b * 1e9
    print(f"\nprefill         : {a.pp:.0f} tok/s -> {flops/1e12:.1f} TFLOPS "
          f"({flops/1e12/(a.tflops_measured or flops/1e12)*100:.0f}% of the measured matmul peak)")
    # prefill reads the weights once for the whole batch -> intensity scales with batch size
    for bt in (128, 512, 2048):
        ai = 2 * a.params_b * 1e9 * bt / (a.gguf_size_gb * 1e9)
        tag = "compute-bound" if ai > (a.tflops_measured or 60.0) * 1e12 / (eff_bw * 1e9) else "memory-bound"
        print(f"  prefill AI @ {bt:5d}-token batch: {ai:7.0f} FLOP/byte -> {tag}")

ridge = (a.tflops_measured or 60.0) * 1e12 / (eff_bw * 1e9)
print(f"\nridge point     : {ridge:.0f} FLOP/byte at the measured numbers")
print(f"decode AI       : ~2 FLOP/byte (2 flops per weight byte) -> far below the ridge, memory-bound")
