"""Size a GGUF's context window from its own header, before downloading anything.

Answers "how many tokens fit on this card" by reading the metadata block only:
the tensor data is never touched, so a 22 GB file costs a few hundred KB of reads.

The number that matters is KV bytes per token, and for hybrid architectures it is
far smaller than the parameter count suggests. A 27B with `full_attention_interval
4` keeps a cache in 16 of 64 layers, so it needs ~16 KiB/token at nvfp4 instead of
the ~100 KiB a dense model of the same size would need. Guessing from model size
gets that wrong by 6x, in both directions.

Usage:
    python bench/gguf_geometry.py model.gguf [more.gguf ...]
"""
import struct
import sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}

# bytes per element for the cache dtypes the engines actually offer
DTYPES = {"nvfp4": 0.5, "fp8": 1.0, "q8_0": 1.0625, "q4_0": 0.5625, "int4": 0.5625, "f16": 2.0}


def read_metadata(f, n):
    meta = {}
    for _ in range(n):
        klen = struct.unpack("<Q", f.read(8))[0]
        key = f.read(klen).decode("utf-8", "replace")
        t = struct.unpack("<I", f.read(4))[0]
        if t in SCALAR:
            meta[key] = struct.unpack(SCALAR[t], f.read(struct.calcsize(SCALAR[t])))[0]
        elif t == 8:
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        elif t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            if et in SCALAR:
                f.seek(cnt * struct.calcsize(SCALAR[et]), 1)
            elif et == 8:
                for _ in range(cnt):
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            else:
                raise SystemExit(f"unhandled array element type {et} for {key}")
        else:
            raise SystemExit(f"unhandled value type {t} for {key}")
    return meta


def arch_of(meta):
    """GGUF files sometimes omit general.architecture; fall back to the key prefix."""
    if meta.get("general.architecture"):
        return meta["general.architecture"]
    prefixes = {k.split(".")[0] for k in meta
                if "." in k and not k.startswith(("general", "tokenizer", "quantize"))}
    return sorted(prefixes)[0] if prefixes else "?"


def describe(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        _, ntensor, nkv = struct.unpack("<IQQ", f.read(20))
        meta = read_metadata(f, nkv)

    a = arch_of(meta)
    g = lambda k: meta.get(f"{a}.{k}")
    layers, heads, kv_heads = g("block_count"), g("attention.head_count"), g("attention.head_count_kv")
    heads_kv_list = kv_heads if isinstance(kv_heads, list) else [kv_heads] * layers
    head_dim = g("attention.key_length") or (g("embedding_length") // heads)
    interval = g("full_attention_interval")

    # Hybrid models only keep a cache where the layer is full attention.
    full_attn = layers if not interval else sum(1 for i in range(layers) if (i + 1) % interval == 0)
    kv_elems = sum(heads_kv_list[:layers]) * 2 * head_dim

    print(f"{path}")
    print(f"  arch={a} layers={layers} full_attention={full_attn}"
          f"{f' (interval {interval})' if interval else ''} kv_heads={kv_heads} head_dim={head_dim}")
    print(f"  n_ctx_train={g('context_length')} experts={g('expert_count')}")
    print(f"  KV elements/token = {kv_elems:,}")
    print(f"  {'dtype':8s} {'KiB/token':>10s} {'131k':>9s} {'180k':>9s} {'262k':>9s}")
    for name, b in DTYPES.items():
        per_tok = kv_elems * b
        cells = " ".join(f"{per_tok * c / 2**30:8.2f}G" for c in (131072, 180224, 262144))
        print(f"  {name:8s} {per_tok/1024:10.1f} {cells}")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        describe(p)
