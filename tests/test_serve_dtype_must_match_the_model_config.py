"""A serve command may not downcast a model below the dtype its own config declares.

THE DEFECT
----------
MEASURED 2026-12-08 on the 5080. `Qwen/Qwen2.5-0.5B-Instruct` declares
`"torch_dtype": "bfloat16"` in its own `config.json`. Our turbo serve script
passed `--dtype float16`, and vLLM logged both warnings on every start:

    WARNING [model.py:2560] Casting torch.bfloat16 to torch.float16.
    WARNING [utils.py:345] Attempted to load weight embed_tokens.weight with
                          dtype torch.bfloat16 into parameter with dtype
                          torch.float16
    (and the same for layers.0.input_layernorm.weight, and every other weight)

Neither warning is fatal, which is why it survived: the server answers 200 and
reports the served model name, so every liveness probe this lab had said fine.
The served dtype read `torch.float16` while the weights were authored in
bfloat16.

WHY IT IS A REAL DEFECT AND NOT A COSMETIC WARNING
---------------------------------------------------
bfloat16 carries 8 exponent bits (max ~3.39e38); fp16 carries 5 (max 65,504).
Qwen2.5's activations can exceed fp16's range, so a downcast model can produce
inf/NaN mid-forward and emit degenerate or repetitive text. That is the
documented Qwen2.5-in-fp16 failure mode. This test cannot prove any particular
garble came from it -- see the honesty note below -- but it pins the
configuration so it cannot be reintroduced silently.

MEASURED AFTER THE FIX, same endpoint, same model, same turbo flags
-------------------------------------------------------------------
    before: dtype=torch.float16, 1 cast warning, decode median 368.0 tok/s
    after : dtype=torch.bfloat16, 0 cast warnings, decode median 476.3 tok/s
    (TTFT median moved 16.0 -> 31.0 ms, which is INSIDE the 15-47 ms jitter this
     endpoint already shows run to run, so it is not reported as a regression)

WHAT WAS NOT REPRODUCED, STATED SO NOBODY OVERREADS THIS
--------------------------------------------------------
Garbling was NOT reproduced on the 5080, before or after the fix, across ~30
probes: four prompt classes; 8-way concurrent batched decode; prompt growth
147-1356 tokens; three 420-token generations byte-identical across greedy runs;
sampling at 0.7/1.0/1.5; multi-turn recall; multibyte Japanese/emoji/Chinese
output; and adversarial high-perplexity, numeric, dense-math and code prompts
(min logprob >= -3.7, zero -inf/NaN). So this is a LATENT configuration defect
found by reading the server's log, and it must not be recorded as "the garble was
fixed". The lanes still unprobed for garbling are the 5090's 40B vLLM on
.232:8081 (401, no key here) and the desktop frontier lanes.

THE NEGATIVE CONTROL IS THE LOAD-BEARING PART
----------------------------------------------
Asserting "a matching dtype passes" would pass on a module that returned True
unconditionally. Two independent controls: the LITERAL pre-fix serve text (the
exact `--dtype float16` line that shipped) must be REFUSED, and the pre-fix
implementation must be shown absent -- the pre-fix blob of `vllm_baseline.py`
carries zero mentions of dtype, so there was no check at all before this module.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import dtype_preflight as dp  # noqa: E402

#: The exact serve line that shipped on the 5080 before this fix. A LITERAL, kept
#: verbatim from serve-turbo.sh:42 so the control cannot drift onto the fixed file.
PRE_FIX_SERVE = """\
  --dtype float16 \\
"""

#: The line as it stands after the fix.
FIXED_SERVE = """\
  --dtype bfloat16 \\
"""

#: The model config as Qwen2.5-0.5B-Instruct actually ships it.
QWEN_CONFIG = {"torch_dtype": "bfloat16", "architectures": ["Qwen2ForCausalLM"]}

#: A hypothetical fp32-native model, to prove the check is not hardcoded to bf16.
FP32_CONFIG = {"torch_dtype": "float32"}


def _config(tmp_path, payload, name="config.json"):
    p = tmp_path / name
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


# ------------------------------------------------------------------- the guard


def test_the_shipped_float16_serve_line_is_refused(tmp_path):
    """THE GUARD. This is the exact configuration that ran on the 5080."""
    cfg = _config(tmp_path, QWEN_CONFIG)
    with pytest.raises(dp.DtypeRefused) as excinfo:
        dp.require_matching_dtype(PRE_FIX_SERVE, cfg)
    message = str(excinfo.value)
    assert "float16" in message and "bfloat16" in message, (
        "the refusal must name BOTH the requested and the declared dtype, or a "
        "reader cannot tell which side is wrong: %r" % message)


def test_the_fixed_serve_line_is_accepted(tmp_path):
    """No over-refusal: the corrected line must pass."""
    cfg = _config(tmp_path, QWEN_CONFIG)
    assert dp.require_matching_dtype(FIXED_SERVE, cfg) == "bfloat16"


def test_the_check_is_not_hardcoded_to_bfloat16(tmp_path):
    """COUNTER: a model that declares float32 must reject a bf16 downcast.

    Without this, a check written as `if 'bfloat16' in serve: ok` would pass
    every arm above while enforcing nothing.
    """
    cfg = _config(tmp_path, FP32_CONFIG)
    with pytest.raises(dp.DtypeRefused):
        dp.require_matching_dtype(FIXED_SERVE, cfg)
    assert dp.require_matching_dtype("--dtype float32 \\", cfg) == "float32"


# ------------------------------------------- three distinct non-matching states


def test_an_absent_dtype_flag_defers_to_the_model_config(tmp_path):
    """ABSENT is not MISMATCH.

    An absent `--dtype` lets vLLM read the model config, so it is the SAFE case.
    A check that folded it into the defect would refuse the safest configuration
    in the file.
    """
    cfg = _config(tmp_path, QWEN_CONFIG)
    assert dp.serve_dtype("vllm serve some/model --port 8000 \\") is None
    assert dp.require_matching_dtype("vllm serve some/model --port 8000 \\",
                                     cfg) == "bfloat16"


def test_dtype_auto_is_allowed_because_it_asserts_nothing_about_weights(tmp_path):
    cfg = _config(tmp_path, QWEN_CONFIG)
    assert dp.require_matching_dtype("--dtype auto \\", cfg) == "bfloat16"


def test_an_unparseable_dtype_is_refused_rather_than_treated_as_absent():
    """A typo must not silently become "no flag": that would serve a mystery."""
    with pytest.raises(dp.DtypeRefused, match="not a spelling vLLM accepts"):
        dp.serve_dtype("--dtype float64 \\")


def test_a_model_config_without_a_dtype_is_unmeasurable_not_fine(tmp_path):
    """A missing torch_dtype means agreement CANNOT BE ESTABLISHED."""
    cfg = _config(tmp_path, {"architectures": ["X"]})
    with pytest.raises(dp.DtypeRefused, match="cannot be"):
        dp.require_matching_dtype(FIXED_SERVE, cfg)


# ------------------------------------------------------- spellings and parsing


@pytest.mark.parametrize("text,want", [
    ("--dtype float16", "float16"),
    ("--dtype=float16", "float16"),
    ("--dtype fp16", "float16"),
    ("--dtype half", "float16"),
    ("--dtype bf16", "bfloat16"),
    ("--dtype bfloat16", "bfloat16"),
    ("--dtype float32 \\", "float32"),
    (" --dtype   HALF  \\", "float16"),
])
def test_every_spelling_vllm_accepts_normalises_to_one_name(text, want):
    """vLLM accepts aliases; the check must compare meanings, not spellings."""
    assert dp.serve_dtype(text) == want


def test_the_alias_table_is_what_makes_fp16_equal_float16(tmp_path):
    """COUNTER: without normalisation, `bf16` vs `bfloat16` would read as a
    mismatch and refuse a correct configuration."""
    cfg = _config(tmp_path, QWEN_CONFIG)
    assert dp.require_matching_dtype("--dtype bf16 \\", cfg) == "bfloat16"


# --------------------------------------------------------- the negative control


def test_negative_control_the_pre_fix_tree_had_no_such_check(tmp_path):
    """NEGATIVE CONTROL. Prove the defect existed and the guard is new.

    The pre-fix `vllm_baseline.py` blob carries zero mentions of dtype, so
    nothing in this repo could have refused the shipped serve line. Pinned by
    literal blob, never `HEAD:`, so it cannot drift onto the fixed file.
    """
    PRE_FIX_BLOB = "027615a90d32c13dd5ba5aa27fc1d168b773c0b5"
    out = subprocess.run(["git", "-C", ROOT, "cat-file", "blob", PRE_FIX_BLOB],
                         capture_output=True, check=True)
    source = out.stdout.decode("utf-8")
    assert "dtype" not in source.lower(), (
        "the pinned pre-fix blob now mentions dtype, so it is not the pre-fix "
        "state and this control measures nothing")
    # And the defect itself was real: the shipped line requested float16 while
    # the model declares bfloat16 -- the pair this module now refuses.
    assert dp.serve_dtype(PRE_FIX_SERVE) == "float16"
    assert dp.model_dtype(_config(tmp_path, QWEN_CONFIG,
                                 "qwen-negctl.json")) == "bfloat16"


def test_negative_control_the_module_refuses_the_exact_shipped_pair(tmp_path):
    """The pair that actually ran, refused by value rather than by shape."""
    cfg = _config(tmp_path, QWEN_CONFIG)
    refused = False
    try:
        dp.require_matching_dtype(PRE_FIX_SERVE, cfg)
    except dp.DtypeRefused:
        refused = True
    assert refused, "the shipped float16/bf16 pair was NOT refused"
