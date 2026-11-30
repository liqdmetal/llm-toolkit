"""A setting the engine never read is worse than one that was never set.

THE DEFECT THESE ARMS GUARD
---------------------------
The 5080 serve script carried, for months:

    export VLLM_ATTENTION_BACKEND=TORCH_SDPA

with a comment explaining that SDPA "needs no compiled flash kernels". vLLM 0.34
does not read that variable. It says so once, at startup:

    WARNING ... Unknown vLLM environment variable detected: VLLM_ATTENTION_BACKEND

and then selects FLASH_ATTN. The script asked for one backend, the engine used
another, and every measurement in that window was taken on a backend nobody
chose. An unset knob invites a question; a set one does not. That asymmetry is
why this tool exists.

THE THREE-VERDICT RULE, AND WHY SILENCE IS NOT CONSENT
-----------------------------------------------------
    HONOURED   the log STATES the resolved value and it matches what was asked
    INERT      the log NAMES this setting as one it did not read
    UNVERIFIED the log is silent

Most settings land UNVERIFIED, and that is the honest answer. A tool that said
HONOURED whenever the log was quiet would have called VLLM_ATTENTION_BACKEND fine
right up until someone read the warning — silence read as success, which is the
absent-vs-zero defect applied to configuration.

TWO DEFECTS IN MY OWN TOOL, FOUND BY RUNNING IT ON THE REAL SCRIPT
------------------------------------------------------------------
1. It treated the script's own locals (HOST=, PORT=, LOG=, SRV=$!) as engine
   settings. Running it produced 16 findings of which 15 could not possibly
   matter, burying the one that did. Fixed with an ENGINE_ENV_PREFIXES allowlist.
2. It parsed prose comments as config: the line
   `# NO --enforce-eager: this is the whole experiment.`
   produced a finding named "--enforce-eager:" — a flag existing only in a
   sentence. Fixed by stripping comments before parsing argv.

Both are pinned below, because a parser that reads comments is reading the
author's intent in two voices and reporting them as one.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import serve_config_audit as audit  # noqa: E402

#: The real script's shape, reduced to the lines that matter.
PRE_FIX_SCRIPT = """
HOST=127.0.0.1
PORT=8000
LOG=/root/serve-turbo.log
export VLLM_ATTENTION_BACKEND=TORCH_SDPA
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# NO --enforce-eager: this is the whole experiment.
nohup /root/vllm-lab/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \\
  --host "$HOST" --port "$PORT" \\
  --max-model-len 2048 \\
  --gpu-memory-utilization 0.55 \\
  --dtype float16 \\
  --served-model-name qwen2.5-0.5b >> "$LOG" 2>&1 &
SRV=$!
"""

#: The real engine log's line about the variable it did not read.
INERT_LOG = """
INFO 11-29 19:37:25 [interface.py:1500] Unknown vLLM environment variable detected: VLLM_ATTENTION_BACKEND
INFO 11-29 19:37:39 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends
"""

#: A log where the engine cast the weights down.
CAST_LOG = """
WARNING 11-29 19:37:36 Casting torch.bfloat16 to torch.float16
"""


# ------------------------------------------------- the finding that matters


def test_the_real_inert_setting_is_reported_as_inert():
    """THE GUARD. VLLM_ATTENTION_BACKEND was set and never read."""
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    assert findings["VLLM_ATTENTION_BACKEND"]["verdict"] == audit.INERT
    assert "unknown variable" in findings["VLLM_ATTENTION_BACKEND"]["reason"]


def test_an_inert_setting_is_not_excused_by_a_missing_warning():
    """With a log that never mentions it, the same setting is UNVERIFIED --
    never HONOURED. Absence of a complaint is not evidence of effect."""
    findings = audit.audit(PRE_FIX_SCRIPT, "")
    assert findings["VLLM_ATTENTION_BACKEND"]["verdict"] == audit.UNVERIFIED
    assert "absence of a complaint" in findings["VLLM_ATTENTION_BACKEND"]["reason"]


def test_a_downcast_dtype_is_reported_as_inert_with_both_widths():
    findings = audit.audit(PRE_FIX_SCRIPT, CAST_LOG)
    entry = findings["--dtype"]
    assert entry["verdict"] == audit.INERT
    assert "bfloat16" in entry["reason"] and "float16" in entry["reason"]


def test_a_matching_dtype_is_honoured_only_when_the_log_says_so():
    findings = audit.audit(PRE_FIX_SCRIPT, "")
    assert findings["--dtype"]["verdict"] == audit.UNVERIFIED, (
        "no cast line is what a matching dtype looks like -- but it is also "
        "what a log that never got that far looks like, so it stays unverified")


# --------------------------------- my own two defects, now pinned


def test_shell_locals_are_not_reported_as_engine_settings():
    """DEFECT 1. HOST/PORT/LOG/SRV cannot possibly be read by the engine, and
    reporting them buries the one variable that matters."""
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    for local in ("HOST", "PORT", "LOG", "SRV"):
        assert local not in findings, (
            "%s is a shell local, not an engine setting" % local)


def test_prose_comments_do_not_parse_as_flags():
    """DEFECT 2. `# NO --enforce-eager: ...` produced a finding that exists
    only in a sentence."""
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    assert "--enforce-eager:" not in findings
    assert "--enforce-eager" not in findings, (
        "the only mention of --enforce-eager is in a comment saying it is NOT "
        "used, so it is not a setting this script passes")


def test_launcher_flags_are_not_reported_as_engine_settings():
    """--host/--port/--served-model-name are launcher decisions, not settings
    whose effect the engine could confirm or ignore."""
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    for flag in ("--host", "--port", "--served-model-name"):
        assert flag not in findings


def test_a_real_engine_flag_still_survives_the_allowlist():
    """The allowlist must not be so narrow that it hides the real settings."""
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    assert "--max-model-len" in findings
    assert "--gpu-memory-utilization" in findings
    assert "--dtype" in findings


# --------------------------------------------------------------- parsing


def test_last_assignment_wins_for_a_reassigned_variable():
    script = "export VLLM_X=first\nVLLM_X=second\n"
    assert audit.parse_env(script)["VLLM_X"] == "second"


def test_quoted_values_are_unquoted():
    assert audit.parse_env('export VLLM_Y="hello"\n')["VLLM_Y"] == "hello"


def test_a_flag_value_is_read_when_the_next_token_is_not_a_flag():
    flags = audit.parse_flags("vllm serve --dtype bfloat16 --max-model-len 2048")
    assert flags["--dtype"] == "bfloat16"
    assert flags["--max-model-len"] == "2048"


def test_a_valueless_flag_gets_none_rather_than_the_next_flag():
    flags = audit.parse_flags("vllm serve --enforce-eager --dtype bfloat16")
    assert flags["--enforce-eager"] is None
    assert flags["--dtype"] == "bfloat16"


def test_the_equals_form_is_parsed():
    flags = audit.parse_flags("vllm serve --dtype=bfloat16")
    assert flags["--dtype"] == "bfloat16"


# --------------------------------------------------------------- summary


def test_summary_lists_the_inert_names_so_a_caller_need_not_recount():
    findings = audit.audit(PRE_FIX_SCRIPT, INERT_LOG)
    result = audit.summary(findings)
    assert "VLLM_ATTENTION_BACKEND" in result["inert"]
    assert result["inert_count"] == len(result["inert"])


def test_a_clean_audit_still_reports_its_unverified_settings():
    """Clearing the one inert line must not make the run look fully confirmed."""
    clean = PRE_FIX_SCRIPT.replace(
        "export VLLM_ATTENTION_BACKEND=TORCH_SDPA\n", "")
    findings = audit.audit(clean, "")
    result = audit.summary(findings)
    assert result["inert_count"] == 0
    assert len(result["unverified"]) > 0, (
        "every remaining setting is unconfirmed, and saying so is the point")
