"""Weight quant and bits per weight, read from a GGUF header alone.

The bench tools record these so a 1-bit arm and a Q4 arm line up in one table.
A wrong block size would silently skew every bpw figure, so the sizes are checked
against a hand computation on a synthetic file, including the PRISM 1-bit types
under both their on-disk (40/41) and fork-runtime (42/43) ids.
"""

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gguf_geometry as G  # noqa: E402


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path, tensors):
    meta = [_s("general.architecture") + struct.pack("<I", 8) + _s("llama"),
            _s("general.file_type") + struct.pack("<II", 4, 99)]
    table = b"".join(_s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
                     + struct.pack("<IQ", t, 0) for name, dims, t in tensors)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + table)


def test_prism_1bit_bpw_matches_hand_computation(tmp_path):
    p = tmp_path / "m.gguf"
    _write_gguf(p, [("a", (4096, 1024), 41),   # Q1_0_G128, on-disk id
                    ("b", (4096, 1024), 43),   # Q1_0_G128, runtime id
                    ("emb", (512, 1024), 12),  # Q4_K
                    ("norm", (512,), 0)])      # F32
    w = G.weights(str(p))
    expected = 2 * 4096 * 1024 // 128 * 18 + 512 * 1024 // 256 * 144 + 512 * 4
    assert w["weight_bytes"] == expected
    assert w["quant_type"] == "Q1_0_G128"
    assert w["bits_per_weight"] == pytest.approx(expected * 8 / w["params"], abs=1e-3)
    assert w["unknown_types"] == []


def test_q1_0_32_block_is_1_5_bpw(tmp_path):
    p = tmp_path / "m.gguf"
    _write_gguf(p, [("a", (32, 64), 40)])
    assert G.weights(str(p))["bits_per_weight"] == pytest.approx(1.5)


def test_unknown_type_withholds_bpw_instead_of_guessing(tmp_path):
    p = tmp_path / "m.gguf"
    _write_gguf(p, [("a", (32, 64), 2), ("b", (32, 64), 250)])
    w = G.weights(str(p))
    assert w["bits_per_weight"] is None
    assert w["unknown_types"] == [250]


def test_weights_info_labels_override_and_default_to_none(tmp_path):
    assert G.weights_info() == {"quant_type": None, "bits_per_weight": None}
    p = tmp_path / "m.gguf"
    _write_gguf(p, [("a", (32, 64), 40)])
    w = G.weights_info(str(p), quant="custom", bpw=1.0)
    assert (w["quant_type"], w["bits_per_weight"], w["gguf"]) == ("custom", 1.0, str(p))
