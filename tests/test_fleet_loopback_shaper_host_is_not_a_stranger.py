"""This box's OWN ollama was reported as if it were an unreachable stranger.

THE MEASURED DEFECT, 2026-12-20 at blob 708e4456 on DESKTOP-V52NF2O
-------------------------------------------------------------------
`shape.SHAPE_LADDER` rung 2 is `("http://127.0.0.1:11434", "qwen2.5:0.5b")`.
`_pair_verdict` looked for a roster row and, finding none, returned:

    "http://127.0.0.1:11434 is not one of the probed lanes, so whether it
     carries 'qwen2.5:0.5b' was NOT established"

Measured on this box with plain curl and netstat, no fixture:

    netstat -ano | grep :11434  -> pid 53680  ollama.exe   (THIS machine)
    curl 127.0.0.1:11434/api/tags       -> ['qwen2.5:0.5b', 'qwen2.5:7b']
    curl 192.168.1.124:11434/api/tags   -> ['nomic-embed-text:latest',
                                            'qwen3.5:27b']   (the 3090)

Different machines, different model sets, and rung 2's model is PRESENT. So the
question the report called "NOT established" was answerable by one dial. It was
filed in the same sentence as a documentation address -- which no dial can ever
settle -- so an operator could not tell "the token lever is inert because the
roster does not dial loopback" from "the ladder points at a placeholder". Those
have opposite remedies: widen the roster, versus re-point the ladder.

WHY IT IS STILL None, NOT True
------------------------------
The roster genuinely has no row, so NO LANE measured it. Promoting it to True
from a daemon I happened to curl by hand would put an unmeasured fact into a
measured report -- the same ABSENT != ZERO error in the other direction. The fix
is that the CAUSE becomes legible, not that the verdict flips.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "comms-lane" / "fleet_probe.py"

#: comms-lane/fleet_probe.py as it stood before this change. A BLOB id, so
#: `git cat-file blob`; `git show <blob>:<path>` is a TREE lookup and dies.
PRE_FIX_BLOB = "708e44569e0706bca3ae0bbd6696d39865ea5df3"

LOOPBACK_SELF = "http://127.0.0.1:11434"
INKLING_TUNNEL = "http://127.0.0.1:18082"
DEFIANT_TUNNEL = "http://127.0.0.1:8090"
DOC_ADDR = "http://203.0.113.11:11434"
FOREIGN_HOST = "http://10.0.0.9:11434"
SHAPER_MODEL = "qwen2.5:0.5b"


def _load(name, source=None, path=None):
    spec = importlib.util.spec_from_file_location(name, path or MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if source is None:
        spec.loader.exec_module(module)
    else:
        exec(compile(source, f"<prefix {PRE_FIX_BLOB}>", "exec"), module.__dict__)
    return module


def _current():
    return _load("fleet_probe_loopback_current")


def _pre_fix():
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True,
    )
    source = out.stdout.decode("utf-8")
    # A pin that quietly acquired the fix would make the control vacuous.
    assert "_is_loopback_self" not in source, (
        "the pinned blob already carries _is_loopback_self, so it is not the "
        "pre-fix source and the by-value control measures nothing")
    return _load("fleet_probe_loopback_prefix", source=source)


def _row(lane, url, models, *, reachable=True, error=None):
    return {
        "lane": lane, "url": url, "kind": "ollama", "reachable": reachable,
        "error": error, "models": models,
        "model_count": None if models is None else len(models),
        "resident": [], "resident_count": 0,
        "serving": False, "parked": None, "slots": None,
        "slots_error": None, "slots_cause": None,
        "resident_error": None, "latency_ms": 1, "key_source": None,
        "slot_ctx": None, "slot_ctx_slots": None,
        "address_is_placeholder": False, "address_placeholder_reason": None,
    }


def _rows():
    """The roster as it actually is: no row for 127.0.0.1:11434."""
    return [
        _row("nous", "http://127.0.0.1:8099", ["m1"]),
        _row("5090", "http://203.0.113.10:11434", ["7b-qwen-q4:latest"]),
        _row("q38", "http://203.0.113.10:8081", None),
        _row("3090", DOC_ADDR, ["qwen3.5:27b"]),
        _row("3090-inkling", INKLING_TUNNEL, None),
        _row("3090-defiant", DEFIANT_TUNNEL, ["defiant-vision.gguf"]),
    ]


def _verdict(module, host):
    return module._pair_verdict(_rows(), host, SHAPER_MODEL)


# --------------------------------------------------------------- the helper

def test_loopback_self_is_recognised():
    """PIN. Pre-fix this helper did not exist at all."""
    assert _current()._is_loopback_self(LOOPBACK_SELF) is True


def test_localhost_by_name_is_also_self():
    assert _current()._is_loopback_self("http://localhost:11434") is True


def test_a_tunnel_is_NOT_this_machine():
    """CONTROL. The tunnels answer on loopback but measure the 3090.

    Calling them "THIS machine" would be the same false-locality error this
    helper exists to prevent, one box over -- and both already have roster rows,
    so the wrong answer would also be invisible.
    """
    module = _current()
    assert module._is_loopback_self(INKLING_TUNNEL) is False
    assert module._is_loopback_self(DEFIANT_TUNNEL) is False


def test_a_documentation_address_is_not_self():
    module = _current()
    assert module._is_loopback_self(DOC_ADDR) is False
    assert module._is_loopback_self(FOREIGN_HOST) is False
    assert module._is_loopback_self("") is False
    assert module._is_loopback_self(None) is False


# -------------------------------------------------------------- the verdict

def test_the_loopback_shaper_rung_names_the_real_cause():
    """PIN. Pre-fix: 'not one of the probed lanes', shared with a placeholder."""
    carried, reason, listed, lane = _verdict(_current(), LOOPBACK_SELF)
    assert carried is None, (
        "a roster-less host must stay UNMEASURED; promoting it would put a "
        "hand-dialled fact into a measured report: %r" % (carried,))
    assert "not one of the probed lanes" not in reason, (
        "the one-dial-settleable loopback host kept the placeholder-shaped "
        "sentence, so its remedy is unreadable: %r" % (reason,))
    assert "loopback" in reason.lower(), reason
    assert "NOT established" in reason, reason


def test_a_foreign_unrostered_host_keeps_the_original_sentence():
    """CONTROL. The fix must not rewrite the case it was not about."""
    carried, reason, _listed, _lane = _verdict(_current(), FOREIGN_HOST)
    assert carried is None
    assert "not one of the probed lanes" in reason, reason


def test_a_rostered_lane_is_unaffected():
    """CONTROL. A host with a row still gets a real listing verdict."""
    carried, _reason, _listed, lane = _verdict(_current(), DOC_ADDR)
    assert carried is False, "the 3090 row lists qwen3.5:27b, not this model"
    assert lane == "3090"


# -------------------------------------------------- negative control by value

@pytest.fixture(scope="module")
def pre_fix():
    """The pre-fix reporter, loaded once from its pinned blob."""
    return _pre_fix()


def test_control_the_pre_fix_reporter_filed_loopback_as_a_stranger(pre_fix):
    """NEGATIVE CONTROL by value on blob 708e4456.

    It must give the placeholder-shaped sentence for THIS machine's own ollama,
    which is the defect this file names.
    """
    carried, reason, _listed, _lane = pre_fix._pair_verdict(
        _rows(), LOOPBACK_SELF, SHAPER_MODEL)
    assert carried is None, (
        "the pre-fix reporter did not return None, so it is not the source this "
        "control names: %r" % (carried,))
    assert "not one of the probed lanes" in reason, (
        "the pre-fix reporter did not use the shared sentence, so it controls "
        "nothing: %r" % (reason,))
