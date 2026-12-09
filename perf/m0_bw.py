#!/usr/bin/env python3
"""M0a: measure real memory bandwidth on this card.

Three patterns, because they answer different questions:
  copy  (read+write) : what the spec sheet number usually refers to
  triad (2R+1W)      : streaming arithmetic
  reduce (1R)        : the decode-relevant one - weights are read once, nothing written

Run:  python m0_bw.py [--gib 2] [--iters 20]
"""
import argparse, json, os, time

os.environ.setdefault("OMP_NUM_THREADS", "12")
import torch

assert torch.cuda.is_available(), "no CUDA device"


def bench(fn, iters=20, warmup=5):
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
    ap.add_argument("--gib", type=float, default=2.0, help="buffer size per tensor")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()

    torch.set_num_threads(12)
    n = int(a.gib * 2 ** 30 // 4)          # float32 elements
    print(f"device={torch.cuda.get_device_name(0)}  buffers={a.gib} GiB/f32  iters={a.iters}")

    a_ = torch.empty(n, dtype=torch.float32, device="cuda")
    b_ = torch.empty(n, dtype=torch.float32, device="cuda")
    c_ = torch.empty(n, dtype=torch.float32, device="cuda")
    a_.normal_(); b_.normal_()

    res = {}
    t = bench(lambda: c_.copy_(a_), a.iters)
    res["copy_GBs"] = round(2 * n * 4 / t / 1e9, 1)          # read a + write c

    t = bench(lambda: torch.add(a_, b_, out=c_), a.iters)
    res["triad_GBs"] = round(3 * n * 4 / t / 1e9, 1)         # read a + read b + write c

    t = bench(lambda: a_.sum(), a.iters)
    res["reduce_GBs"] = round(n * 4 / t / 1e9, 1)            # read a only

    # accumulation-form GEMV: closest analogue to a decode step over one weight matrix
    k = 4096
    W = torch.randn(n // k, k, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda")
    t = bench(lambda: torch.mv(W, x), a.iters)
    res["gemv_GBs_bf16"] = round(W.numel() * 2 / t / 1e9, 1)

    print(json.dumps(res, indent=2))
    print(f"\nDRAM peak(spec) ~{960 if '5080' in torch.cuda.get_device_name(0) else 0} GB/s"
          f" -> reduce efficiency {res['reduce_GBs']/960*100:.0f}%")
    print("reduce_GBs is the number that sets your decode ceiling: tok/s = reduce_GBs / model_GB")


if __name__ == "__main__":
    main()
