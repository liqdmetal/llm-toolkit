"""Size a GGUF's context window from its own header, before downloading anything.

Answers "how many tokens fit on this card" by reading the metadata block only:
the tensor data is never touched, so a 22 GB file costs a few hundred KB of reads.

The number that matters is KV bytes per token, and for hybrid architectures it is
far smaller than the parameter count suggests. A 27B with `full_attention_interval
4` keeps a cache in 16 of 64 layers, so it needs ~16 KiB/token at nvfp4 instead of
the ~100 KiB a dense model of the same size would need. Guessing from model size
gets that wrong by 6x, in both directions.

It also reads the tensor table (still header only) to report the weight quant mix
and the effective bits per weight, so a 1-bit file and a Q4 file can be compared on
the same footing. `weights(path)` returns that as a dict for the bench JSON.

Usage:
    python bench/gguf_geometry.py model.gguf [more.gguf ...]
"""
import struct
import sys
from collections import Counter

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}

# bytes per element for the cache dtypes the engines actually offer
DTYPES = {"nvfp4": 0.5, "fp8": 1.0, "q8_0": 1.0625, "q4_0": 0.5625, "int4": 0.5625, "f16": 2.0}

# ggml weight types: id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    # PRISM 1-bit (vllm/sglang/llama.cpp "1-bit-turbo" forks). Files on disk use
    # 40/41; the forks remap them to 42/43 at load time. Both are accepted here.
    40: ("Q1_0", 32, 6), 41: ("Q1_0_G128", 128, 18),
    42: ("Q1_0", 32, 6), 43: ("Q1_0_G128", 128, 18),
}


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


def read_tensors(f, n):
    """(name, element count, ggml type id) for each tensor in the table."""
    out = []
    for _ in range(n):
        name = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
        ndim = struct.unpack("<I", f.read(4))[0]
        elems = 1
        for d in struct.unpack(f"<{ndim}Q", f.read(8 * ndim)):
            elems *= d
        t, _offset = struct.unpack("<IQ", f.read(12))
        out.append((name, elems, t))
    return out


def read_header(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        _, ntensor, nkv = struct.unpack("<IQQ", f.read(20))
        meta = read_metadata(f, nkv)
        tensors = read_tensors(f, ntensor)
    return meta, tensors


def weights(path):
    """Weight quant summary: dominant type, effective bits per weight, type mix.

    `quant_type` is the type holding the most parameters, which is what a file's
    name usually means by Q4_K_XL etc. `bits_per_weight` counts every tensor,
    embeddings and norms included, so it is a bit above the nominal figure.
    """
    meta, tensors = read_header(path)
    params, nbytes, unknown = Counter(), 0, set()
    for _, elems, t in tensors:
        name, blk, size = GGML_TYPES.get(t, (f"type{t}", None, None))
        params[name] += elems
        if blk is None:
            unknown.add(t)
        else:
            nbytes += elems // blk * size
    total = sum(params.values())
    return {
        "file_type": meta.get("general.file_type"),
        "quant_type": params.most_common(1)[0][0] if params else None,
        "bits_per_weight": None if unknown or not total else round(nbytes * 8 / total, 3),
        "params": total,
        "weight_bytes": nbytes,
        "type_mix": {k: round(v / total, 4) for k, v in params.most_common()},
        "unknown_types": sorted(unknown),
    }


def weights_info(gguf=None, quant=None, bpw=None):
    """The `weights` block the bench tools record: read from a GGUF, labels override.

    `quant` / `bpw` are for checkpoints with no GGUF (AWQ, GPTQ, ...), or to correct
    what the header says. With nothing given both fields are None, never guessed.
    """
    w = {"quant_type": None, "bits_per_weight": None}
    if gguf:
        w = weights(gguf)
        w["gguf"] = gguf
    if quant:
        w["quant_type"] = quant
    if bpw is not None:
        w["bits_per_weight"] = bpw
    return w


def describe(path):
    meta, _ = read_header(path)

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
    w = weights(path)
    bpw = w["bits_per_weight"]
    print(f"  weights: {w['quant_type']}  {bpw if bpw is not None else '?'} bpw  "
          f"{w['params']/1e9:.2f}B params  {w['weight_bytes']/2**30:.2f} GiB")
    print("  mix: " + ", ".join(f"{k} {v:.1%}" for k, v in w["type_mix"].items()))
    if w["unknown_types"]:
        print(f"  unknown ggml types {w['unknown_types']}: bpw not computed")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        describe(p)
