"""PREFLIGHT CALLED AN OWNER'S STOP A CRASH.

THE DEFECT, MEASURED 2026-12-20 on DESKTOP-V52NF2O
-------------------------------------------------
`shape.py` carries `SHAPE_NOT_LANES`, a table of hosts deliberately out of
service, and of `http://127.0.0.1:8000` it says:

    "the 5080's vLLM is STOPPED BY THE OWNER so the card can serve miner
     benchmarks and decompile work; vLLM must not be auto-restarted, and no
     lane may dispatch onto it until the owner says the card is free"

`preflight()` -- the guard a caller reaches for BEFORE shaping, and the guard
`resolve_lane()` reaches for on a stated pair -- never consulted it. Driven
directly:

    preflight('http://127.0.0.1:8000', 2.0, 'qwen2.5:0.5b')
      -> ShaperUnavailable:
         "127.0.0.1:8000 unreachable (TimeoutError)"

So the one host the module itself marks as must-not-be-dispatched-to published
a fault, and an operator reading it goes hunting a crash on a card its owner
deliberately cleared for benchmarks. This is the same failure the 2026-12-13
note on `declared_offline_reason()` records one layer down -- the hourly canary
and metrics sampler both printed `unreachable (connection_refused)` and not one
line said the endpoint was down on purpose. Both were taught to read the table.
`preflight` was not.

WHAT THIS PINS
--------------
1. A declared-offline host names the owner's instruction and says no daemon
   needs starting.
2. A genuinely unreachable address that is NOT declared still says
   "unreachable" and still names its exception class. Without this arm the fix
   could be "call every unreachable host an owner stop", which is worse.
3. A documentation placeholder is still classified as a placeholder, so the new
   branch did not swallow the cause that was fixed on 2026-12-09.
4. By value on the pre-fix blob: the same call must answer "unreachable" and
   must NOT name the owner at all. It bites.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "comms-lane" / "shape.py"
# Literal pre-fix blob id, never `HEAD:` -- once this lands, HEAD:path resolves
# to the FIX and the by-value arms would compare the fix to itself.
PREFIX_SHA = "a3255ed6d98b41122d7f242a918506db82c95ad8"

DECLARED = "http://127.0.0.1:8000"       # owner-stopped 5080 vLLM
UNDECLARED = "http://127.0.0.1:1"        # nothing bound, not in the table
PLACEHOLDER = "http://203.0.113.11:11434"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_prefix():
    blob = subprocess.run(
        ["git", "cat-file", "blob", PREFIX_SHA],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8",
    )
    assert blob.returncode == 0, blob.stderr
    source = blob.stdout
    # If the pin ever acquires the fix the by-value arms measure nothing.
    assert "SHAPE_NOT_LANES" in source, (
        "the pinned source lost the owner table entirely")
    assert "DECLARED OFFLINE BY THE OWNER" not in source, (
        "the pinned preflight already names the owner stop")
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("shape_owner_prefix", None))
    module.__dict__["__name__"] = "shape_owner_prefix"
    exec(compile(source, "<blob %s>" % PREFIX_SHA, "exec"), module.__dict__)
    sys.modules["shape_owner_prefix"] = module
    return module


@pytest.fixture(scope="module")
def shape():
    return _load(MODULE_PATH, "shape_owner_fixed")


@pytest.fixture(scope="module")
def prefix():
    return _load_prefix()


def _raise_of(fn, *a, **kw):
    with pytest.raises(Exception) as ei:  # noqa: PT011 - type asserted below
        fn(*a, **kw)
    return ei.value


def test_the_table_really_does_declare_this_host(shape):
    """The premise. If the entry goes away this file measures nothing."""
    reason = shape.declared_offline_reason(DECLARED)
    assert reason, "SHAPE_NOT_LANES no longer declares %s" % DECLARED
    assert "STOPPED BY THE OWNER" in reason, reason


def test_a_declared_stop_is_not_reported_as_unreachable(shape):
    """THE DEFECT: this sentence used to be the only one on offer."""
    doc = str(_raise_of(shape.preflight, DECLARED, 2.0, "qwen2.5:0.5b"))
    assert "DECLARED OFFLINE BY THE OWNER" in doc, doc
    assert "STOPPED BY THE OWNER" in doc, doc


def test_a_declared_stop_says_no_daemon_needs_starting(shape):
    """The remedy is the opposite of a crash, so it must be stated."""
    doc = str(_raise_of(shape.preflight, DECLARED, 2.0, "qwen2.5:0.5b"))
    assert "not a crash" in doc, doc
    assert "no daemon needs starting" in doc, doc


def test_an_undeclared_unreachable_address_still_says_unreachable(shape):
    """Without this arm the fix could be 'every dead host is an owner stop'."""
    err = _raise_of(shape.preflight, UNDECLARED, 2.0, "qwen2.5:0.5b")
    doc = str(err)
    assert type(err).__name__ == "ShaperUnavailable", type(err).__name__
    assert "unreachable" in doc, doc
    assert "DECLARED OFFLINE BY THE OWNER" not in doc, doc


def test_a_placeholder_is_still_a_placeholder(shape):
    """The 2026-12-09 cause must survive the new branch above it."""
    doc = str(_raise_of(shape.preflight, PLACEHOLDER, 2.0, "qwen2.5:0.5b"))
    assert "never dialled" in doc, doc
    assert "RFC 5737" in doc, doc
    assert "DECLARED OFFLINE BY THE OWNER" not in doc, doc


def test_the_owner_branch_reads_the_table_not_a_copy(shape):
    """Removing the entry must stop the naming, with no second edit."""
    saved = dict(shape.SHAPE_NOT_LANES)
    try:
        shape.SHAPE_NOT_LANES.pop(DECLARED, None)
        doc = str(_raise_of(shape.preflight, DECLARED, 2.0, "qwen2.5:0.5b"))
        assert "DECLARED OFFLINE BY THE OWNER" not in doc, doc
        assert "unreachable" in doc, doc
    finally:
        shape.SHAPE_NOT_LANES.clear()
        shape.SHAPE_NOT_LANES.update(saved)


# --------------------------------------------------------------------------
# The defect, by value, on the pre-fix module.
# --------------------------------------------------------------------------

def test_pinned_pre_fix_source_calls_the_owner_stop_unreachable(prefix):
    assert prefix.declared_offline_reason(DECLARED), (
        "the pre-fix blob did not carry the entry, so this control bounds "
        "nothing")
    doc = str(_raise_of(prefix.preflight, DECLARED, 2.0, "qwen2.5:0.5b"))
    assert "unreachable" in doc, doc


def test_pinned_pre_fix_source_never_names_the_owner(prefix):
    doc = str(_raise_of(prefix.preflight, DECLARED, 2.0, "qwen2.5:0.5b"))
    assert "DECLARED OFFLINE BY THE OWNER" not in doc, doc
    assert "STOPPED BY THE OWNER" not in doc, doc
