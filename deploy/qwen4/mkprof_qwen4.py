"""Write a v1 STRP expert profile for the Strata fork.

Format (engine/src/core/expert_cache.cpp): magic "STRP", then five little-endian
uint32 [version=1, n_layers, n_expert, slots, n_ranked], then n_ranked pairs of
uint16 (layer, expert).

slots MUST be the full layer*expert count. The engine pre-fills exactly `slots`
experts and no more: a 4096-slot file on a 40x256 model leaves 60% of the expert
tier out of VRAM, the engine logs "decode expert cache hit rate: 40.0%", and
decode halves. Declaring all 10,240 lets the engine size the tier to VRAM and
pre-fill it (observed 10,182 of 10,240 at 262k context, 99.9% hit rate).

    python3 mkprof_qwen4.py --layers 40 --experts 256 --out prof40x256.bin

Order is layer-major, expert ascending: a uniform prior that every expert is
equally hot. A learned profile (--dump-routing + make_profile_mix.py) ranks by
observed routing and matters only for the few slots that do not fit.
"""
import argparse
import struct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--slots", type=int, default=0, help="0 = all (layers*experts)")
    ap.add_argument("--out", default="prof40x256.bin")
    a = ap.parse_args()

    nl, ne = a.layers, a.experts
    total = nl * ne
    slots = min(a.slots or total, total)

    pairs = [(l, e) for l in range(nl) for e in range(ne)][:slots]

    with open(a.out, "wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", 1, nl, ne, slots, len(pairs)))
        for l, e in pairs:
            f.write(struct.pack("<2H", l, e))

    print("wrote %s: layers %d, experts %d, slots %d of %d, ranked %d"
          % (a.out, nl, ne, slots, total, len(pairs)))
    if slots < total:
        print("WARNING: %d of %d experts cannot be resident; decode stalls on the rest"
              % (total - slots, total))


if __name__ == "__main__":
    main()
