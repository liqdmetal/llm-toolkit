#!/usr/bin/env python3
"""M0 roofline predictor. Pure python - no torch needed.

Predict decode tok/s ceiling, KV cache size, prefill FLOPs, ridge point.
Then measure (m0_bw.py / m0_gemv.py / m0_flops.py) and explain the gap.

Usage
  python roofline.py --preset 14b-nvfp4 --bw 960
  python roofline.py --params 14 --bpw 4.5 --layers 48 --kv-heads 8 --head-dim 128 --ctx 32768 --bw 960
  python roofline.py --preset q40b-moe --bw 1792 --tflops 450
"""
import argparse, json, sys

GIB = 2 ** 30
GB = 1e9

PRESETS = {
    "8b-q4km":   dict(params=8.0,  bpw=4.85, layers=32, kv_heads=8, head_dim=128, hidden=4096,  inter=14336),
    "14b-nvfp4": dict(params=14.7, bpw=4.5,  layers=48, kv_heads=8, head_dim=128, hidden=5120,  inter=13824),
    "14b-fp8":   dict(params=14.7, bpw=8.0,  layers=48, kv_heads=8, head_dim=128, hidden=5120,  inter=13824),
    "32b-w4a16": dict(params=32.8, bpw=4.25, layers=64, kv_heads=8, head_dim=128, hidden=5120,  inter=25600),
    "q40b-moe":   dict(params=40.0, bpw=3.4,  layers=48, kv_heads=4, head_dim=128, hidden=2560,  inter=1536,
                      moe_active=3.0),   # ~3B active params per token
    "70b-fp8":   dict(params=70.6, bpw=8.0,  layers=80, kv_heads=8, head_dim=128, hidden=8192,  inter=28672),
    "llama3-70b-kv": dict(params=70.6, bpw=8.0, layers=80, kv_heads=8, head_dim=128, hidden=8192, inter=28672),
}

GPU_BW = {"5080": 960.0, "3090": 936.2, "5090": 1791.7, "4090": 1008.0, "a100-80": 2039.0, "h100-sxm": 3350.0}


def kv_bytes_token(layers, kv_heads, head_dim, kv_bytes):
    """K and V per token, all layers."""
    return 2 * layers * kv_heads * head_dim * kv_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--params", type=float, help="total params, billions")
    ap.add_argument("--moe-active", type=float, default=None, help="active params/token for MoE, billions")
    ap.add_argument("--bpw", type=float, default=16.0, help="bits per weight on disk")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="bytes per KV element (2=fp16, 1=fp8/nvfp4+scales)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--vram", type=float, default=16.0, help="GiB available to the engine")
    ap.add_argument("--bw", type=float, default=None, help="GB/s; or --gpu nickname")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--tflops", type=float, default=None, help="dense TFLOPS at serving precision")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.preset:
        p = dict(PRESETS[a.preset])
        for k, v in p.items():
            if getattr(a, k, None) in (None, 16.0, 32) or k in ("params",):
                setattr(a, k, v)
    bw = a.bw or GPU_BW.get(a.gpu or "", None)
    if not bw:
        print("need --bw GB/s or --gpu {%s}" % ",".join(GPU_BW), file=sys.stderr)
        return 2

    dense_bytes = a.params * 1e9 * a.bpw / 8
    active_b = a.moe_active if a.moe_active else a.params
    active_bytes = active_b * 1e9 * a.bpw / 8
    decode_ceiling = bw / (active_bytes / GB)

    kv_tok = kv_bytes_token(a.layers, a.kv_heads, a.head_dim, a.kv_bytes)
    kv_total = kv_tok * a.ctx
    weights_gib = dense_bytes / GIB

    spare = a.vram - weights_gib - 0.8          # 0.8 GiB activations + scratch
    fits = spare > 0
    max_seqs = max(0, int(spare * GIB // kv_total)) if (kv_total and fits) else 0

    prefill_flops = 2 * a.params * 1e9 * a.ctx
    ridge = (a.tflops * 1e12 / (bw * GB)) if a.tflops else None

    out = {
        "gpu_bw_GBs": bw,
        "params_b": a.params, "active_params_b": active_b, "bpw": a.bpw,
        "weight_GB": round(dense_bytes / GB, 2), "weight_GiB": round(weights_gib, 2),
        "active_GB_per_token": round(active_bytes / GB, 3),
        "decode_tok_s_ceiling": round(decode_ceiling, 1),
        "kv_KiB_per_token": round(kv_tok / 1024, 1),
        "kv_GiB_at_ctx": round(kv_total / GIB, 2), "ctx": a.ctx,
        "vram_GiB": a.vram, "fits": fits, "max_concurrent_seqs": max_seqs,
        "prefill_TFLOP_at_ctx": round(prefill_flops / 1e12, 1),
        "ridge_point_flops_per_byte": round(ridge, 1) if ridge else None,
    }
    if a.json:
        print(json.dumps(out, indent=2))
        return 0

    print(f"{'metric':32s}{'value':>14s}")
    print("-" * 46)
    for k, v in out.items():
        print(f"{k:32s}{str(v):>14s}")
    print()
    print("decode ceiling = BW / bytes read per token  (dense: all weights; MoE: active experts only)")
    print("KV/token       = 2 * layers * kv_heads * head_dim * kv_bytes")
    if ridge:
        print(f"ridge point    = {ridge:.0f} FLOP/byte -> above this a layer is compute-bound, below it is BW-bound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
