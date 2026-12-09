#!/usr/bin/env python3
"""M0c: compute throughput and the ridge point.

  - big matmul at bf16/fp16/tf32/fp8 -> peak TFLOPS actually achievable
  - decode-shaped GEMV (M=1)          -> ~1-2% of peak, proving decode is not a FLOP problem

Ridge point = TFLOPS / BW. Anything with arithmetic intensity below it is
memory-bound; decode sits far below, prefill sits far above.

Run: python m0_flops.py [--size 8192] [--bw 960]
"""
import argparse, json, os, time

os.environ.setdefault("OMP_NUM_THREADS", "12")
import torch

assert torch.cuda.is_available(), "no CUDA device"


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--bw", type=float, default=960.0, help="measured GB/s from m0_bw.py")
    a = ap.parse_args()

    torch.set_num_threads(12)
    dev = "cuda"
    n = a.size
    flops = 2 * n ** 3
    out = {"size": n, "gflop_per_matmul": round(flops / 1e9, 1), "bw_GBs": a.bw}

    def run(dtype, label, tf32=False):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        x = torch.randn(n, n, dtype=dtype, device=dev)
        y = torch.randn(n, n, dtype=dtype, device=dev)
        try:
            t = bench(lambda: x @ y, iters=8)
            out[label] = {"TFLOPS": round(flops / t / 1e12, 1)}
        except Exception as e:
            out[label] = f"unsupported: {type(e).__name__}: {str(e)[:80]}"
        finally:
            torch.backends.cuda.matmul.allow_tf32 = False
            del x, y
            torch.cuda.empty_cache()

    run(torch.bfloat16, "bf16")
    run(torch.float16, "fp16_tc")
    run(torch.float32, "fp32_tf32", tf32=True)

    # FP8 on sm_120 via _scaled_mm (per-tensor scale)
    try:
        x = torch.randn(n, n, device=dev, dtype=torch.float8_e4m3fn)
        y = torch.randn(n, n, device=dev, dtype=torch.float8_e4m3fn)
        s = torch.tensor([1.0], device=dev)
        f = lambda: torch._scaled_mm(x, y.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        t = bench(f, iters=8)
        out["fp8_scaled_mm"] = {"TFLOPS": round(flops / t / 1e12, 1)}
        del x, y
    except Exception as e:
        out["fp8_scaled_mm"] = f"unsupported: {type(e).__name__}: {str(e)[:120]}"
    torch.cuda.empty_cache()

    # decode shape: M=1
    k = 8192
    W = torch.randn(k, k, dtype=torch.bfloat16, device=dev)
    xv = torch.randn(1, k, dtype=torch.bfloat16, device=dev)
    t = bench(lambda: xv @ W, iters=50)
    gemv_flops = 2 * k * k
    out["gemv_m1"] = {"GFLOPS": round(gemv_flops / t / 1e9, 2),
                      "GBs": round(k * k * 2 / t / 1e9, 1),
                      "pct_of_bf16_peak": round((gemv_flops / t) / (out["bf16"]["TFLOPS"] * 1e12) * 100, 2)
                      if isinstance(out["bf16"], dict) else None}

    # ridge points
    for lbl in ("bf16", "fp16_tc", "fp8_scaled_mm"):
        v = out.get(lbl)
        if isinstance(v, dict):
            out[f"ridge_{lbl}_flop_per_byte"] = round(v["TFLOPS"] * 1e12 / (a.bw * 1e9), 1)

    print(json.dumps(out, indent=2))
    print("\nJOB DONE flops")


if __name__ == "__main__":
    main()
