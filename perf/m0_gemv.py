#!/usr/bin/env python3
"""M0b: simulate a decode step. This is the memory wall, measured.

Builds a synthetic transformer's worth of weight matrices (no model download),
then runs batch-1 GEMV through the stack. Time per pass -> tokens/s.

Three variants:
  stack   realistic layer-by-layer (launch overhead, small-matrix tails)
  bulk    one giant matrix of the same total bytes (ideal, upper bound)
  batch   same stack at batch 1/2/4/8/16 -> aggregate tok/s curve

Run: python m0_gemv.py [--gb 7.0] [--hidden 4096] [--inter 11008] [--layers 20]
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
    ap.add_argument("--gb", type=float, default=7.0, help="target total weight bytes (bf16)")
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=11008)
    ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "int8"])
    a = ap.parse_args()

    torch.set_num_threads(12)
    dev = "cuda"
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "int8": torch.int8}[a.dtype]
    esz = 1 if a.dtype == "int8" else 2
    H, I, L = a.hidden, a.inter, a.layers

    # per layer: q,k,v,o (4*H*H) + gate,up,down (3*H*I)
    per_layer_params = 4 * H * H + 3 * H * I
    total_params = per_layer_params * L
    total_bytes = total_params * esz

    print(f"device={torch.cuda.get_device_name(0)} dtype={a.dtype}")
    print(f"synthetic model: {L}L hidden={H} inter={I} params={total_params/1e9:.2f}B "
          f"weights={total_bytes/1e9:.2f} GB")

    if a.dtype == "int8":
        Ws = [[torch.randint(-127, 127, (H, H), dtype=torch.int8, device=dev) for _ in range(4)]]
        for _ in range(1, L):
            Ws.append([torch.randint(-127, 127, (H, H), dtype=torch.int8, device=dev) for _ in range(4)])
        mlp = [[torch.randint(-127, 127, (I, H), dtype=torch.int8, device=dev),
                torch.randint(-127, 127, (H, I), dtype=torch.int8, device=dev)] for _ in range(L)]
    else:
        Ws = [[torch.randn(H, H, dtype=dt, device=dev) for _ in range(4)]]
        for _ in range(1, L):
            Ws.append([torch.randn(H, H, dtype=dt, device=dev) for _ in range(4)])
        mlp = [[torch.randn(I, H, dtype=dt, device=dev),
                torch.randn(H, I, dtype=dt, device=dev)] for _ in range(L)]

    def stack_pass(bs):
        if a.dtype == "int8":
            bs = max(bs, 17)   # torch._int_mm requires M > 16
            x = torch.randint(-127, 127, (bs, H), dtype=torch.int8, device=dev)
            for i in range(L):
                q = torch._int_mm(x, Ws[i][0].T)
                k = torch._int_mm(x, Ws[i][1].T)
                v = torch._int_mm(x, Ws[i][2].T)
                attn = (q * k).float()
                x2 = torch._int_mm(torch.clamp(attn, -127, 127).to(torch.int8), Ws[i][3].T)
                g = torch._int_mm(x2.to(torch.int8), mlp[i][0].T)
                x = torch._int_mm(g.to(torch.int8), mlp[i][1].T)
            return x
        x = torch.randn(bs, H, dtype=dt, device=dev)
        for i in range(L):
            q = x @ Ws[i][0].T
            k = x @ Ws[i][1].T
            v = x @ Ws[i][2].T
            attn = q * k
            x2 = attn @ Ws[i][3].T
            g = x2 @ mlp[i][0].T
            g = torch.nn.functional.silu(g.to(torch.float32)).to(dt)
            x = g @ mlp[i][1].T
        return x

    stack_ms = bench(lambda: stack_pass(1)) * 1e3
    out = {
        "dtype": a.dtype, "weight_GB": round(total_bytes / 1e9, 2),
        "stack_ms_per_token": round(stack_ms, 3),
        "stack_tok_s": round(1000 / stack_ms, 1),
        "stack_GBs": round(total_bytes / (stack_ms / 1e3) / 1e9, 1),
    }

    curve = {}
    for bs in (1, 2, 4, 8, 16, 32):
        try:
            ms = bench(lambda: stack_pass(bs), iters=6, warmup=2) * 1e3
            curve[str(bs)] = {"ms_per_step": round(ms, 3), "agg_tok_s": round(bs * 1000 / ms, 1),
                              "GBs_effective": round(total_bytes / (ms / 1e3) / 1e9, 1)}
        except torch.cuda.OutOfMemoryError:
            curve[str(bs)] = "OOM"
            torch.cuda.empty_cache()
            break
    out["batch_curve"] = curve

    if not getattr(a, "no_bulk", False):
        # free the stack first - a 16 GB card cannot hold both copies
        del Ws, mlp
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"after freeing stack: {free/2**30:.2f} GiB free of {total/2**30:.2f}")
        try:
            rows = total_bytes // esz // H
            Wbig = (torch.randint(-127, 127, (rows, H), dtype=torch.int8, device=dev)
                    if a.dtype == "int8" else torch.randn(rows, H, dtype=dt, device=dev))
            xb = torch.randint(-127, 127, (1, H), dtype=torch.int8, device=dev) if a.dtype == "int8" \
                else torch.randn(1, H, dtype=dt, device=dev)
            f = (lambda: torch._int_mm(xb, Wbig)) if a.dtype == "int8" else (lambda: xb @ Wbig.T)
            bulk_ms = bench(f) * 1e3
            out.update({"bulk_GB": round(Wbig.numel() * esz / 1e9, 2),
                        "bulk_ms_per_token": round(bulk_ms, 3),
                        "bulk_tok_s": round(1000 / bulk_ms, 1),
                        "bulk_GBs": round(Wbig.numel() * esz / (bulk_ms / 1e3) / 1e9, 1),
                        "stack_efficiency_pct": round(bulk_ms / stack_ms * 100, 1)})
            del Wbig, xb
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            out["bulk"] = "OOM"

    print(json.dumps(out, indent=2))
    print("\nstack < bulk    => launch overhead + small-matrix tails; CUDA graphs / fusion buy that back.")
    print("agg_tok_s rise  => why continuous batching exists: one weight read serves many tokens.")


if __name__ == "__main__":
    main()
