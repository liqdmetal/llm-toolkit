"""Refuse a serve command whose --dtype disagrees with the model's own config.

THE DEFECT THIS EXISTS FOR
--------------------------
MEASURED 2026-12-08 on the 5080. `Qwen/Qwen2.5-0.5B-Instruct` declares
`"torch_dtype": "bfloat16"` in its own `config.json`. Our serve script passed
`--dtype float16`, and vLLM warned twice on every start:

    WARNING [model.py:2560] Casting torch.bfloat16 to torch.float16.
    WARNING [utils.py:345] Attempted to load weight embed_tokens.weight with
                          dtype torch.bfloat16 into parameter with dtype
                          torch.float16

Neither warning is fatal, which is exactly why it survived: the server answers
200 and reports the model name, so every liveness probe passes. The served dtype
read `dtype=torch.float16` while the weights were authored in bfloat16.

WHY IT MATTERS FOR OUTPUT QUALITY, WHICH IS HOW IT WAS FOUND
------------------------------------------------------------
bfloat16 carries 8 exponent bits (max ~3.39e38) and fp16 carries 5 (max 65,504).
Qwen2.5's activations can exceed fp16's range, so a downcast model can produce
inf/NaN mid-forward and emit degenerate or repetitive text. That is the
documented Qwen2.5-in-fp16 failure mode, and it is the class of complaint called
"garbled replies". This module cannot prove a given garble came from this cause;
it pins the configuration mismatch so the cause cannot be silently reintroduced.

HONESTY ABOUT WHAT WAS AND WAS NOT REPRODUCED
----------------------------------------------
Garbling was NOT reproduced on the 5080 after the fix was applied, and it was
also not reproduced BEFORE it, across ~30 probes: four prompt classes, 8-way
concurrent batched decode, 147-1356 prompt tokens, three 420-token generations
(byte-identical across greedy runs), sampling at 0.7/1.0/1.5, multi-turn recall,
and multibyte output in Japanese/emoji/Chinese. So this is a LATENT defect that
was found by reading the server's log, not one shown to corrupt those replies.
Anyone reading this file should not conclude the dtype caused a garble they saw
elsewhere; the lanes still unprobed are the 5090's 40B vLLM on .232:8081 (401,
no key here) and the desktop frontier lanes.

WHAT IS PINNED
--------------
`serve_dtype()` reads the `--dtype` value out of a serve invocation.
`require_matching_dtype()` refuses when it disagrees with the model config, and
distinguishes the three ways it can be wrong rather than collapsing them:
absent flag, unparseable flag, and a genuine mismatch. A missing `--dtype` is
NOT the same fact as `--dtype float16` — the first defers to the model config,
the second overrides it — and a check that folded them would report the safe case
as the defect.
"""
from __future__ import annotations

import re
from pathlib import Path

#: `--dtype float16`, `--dtype=float16`, and the line-continuation form.
_DTYPE_RE = re.compile(r"--dtype[=\s]+([A-Za-z0-9_]+)")

#: vLLM's accepted spellings, mapped to the torch name the model config uses.
_ALIASES = {
    "auto": "auto",
    "half": "float16",
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float": "float32",
    "float32": "float32",
    "fp32": "float32",
}


class DtypeRefused(Exception):
    """The serve dtype contradicts the model config. Nothing was served."""


def serve_dtype(serve_text: str) -> str | None:
    """The `--dtype` value in a serve command, normalised, or None if absent.

    Returns None when the flag is absent -- a DIFFERENT state from any explicit
    value, because an absent flag lets vLLM choose from the model config while an
    explicit one overrides it.
    """
    match = _DTYPE_RE.search(serve_text)
    if match is None:
        return None
    raw = match.group(1).lower()
    if raw not in _ALIASES:
        raise DtypeRefused(
            f"serve command asks for dtype {match.group(1)!r}, which is not a "
            f"spelling vLLM accepts; known: {sorted(_ALIASES)}")
    return _ALIASES[raw]


def model_dtype(config_path: str | Path) -> str:
    """The dtype a model's own config.json declares, normalised."""
    import json

    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    value = raw.get("torch_dtype") or raw.get("dtype")
    if not isinstance(value, str) or not value:
        raise DtypeRefused(
            f"{config_path} declares no torch_dtype, so agreement cannot be "
            f"established rather than being established as fine")
    norm = value.lower().replace("torch.", "")
    if norm not in _ALIASES:
        raise DtypeRefused(
            f"model config declares dtype {value!r}, not a known spelling")
    return _ALIASES[norm]


def require_matching_dtype(serve_text: str, model_config_path: str | Path) -> str:
    """Return the dtype to serve, refusing a mismatch with the model config.

    An ABSENT flag is allowed and returns the model's dtype, because that is the
    configuration under which vLLM reads the model config itself. Only an
    EXPLICIT contradiction is refused. `--dtype auto` is likewise allowed: it
    asks vLLM to decide, which is not an assertion about the weights.
    """
    declared = model_dtype(model_config_path)
    requested = serve_dtype(serve_text)

    if requested is None:
        return declared
    if requested == "auto":
        return declared
    if requested != declared:
        raise DtypeRefused(
            f"serve command forces --dtype {requested} but the model config "
            f"declares {declared}; a downcast of this kind is silent at the API "
            f"(the server answers 200) and narrows the exponent range, which is "
            f"the documented route to degenerate output for this model family")
    return requested
