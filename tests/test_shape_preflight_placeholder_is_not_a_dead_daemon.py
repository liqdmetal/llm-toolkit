"""A preflight against a documentation address is not a dead daemon.

THE DEFECT, MEASURED 2026-12-09 ON THIS BOX
-------------------------------------------
`SHAPE_LADDER` carries RFC 5737 TEST-NET addresses because this file is
published and a real host does not belong in a commit. `resolve_lane()` was
taught to name that redaction -- a rung carrying no routable address says so
instead of blaming a daemon. Its sibling `preflight()`, the guard a caller
reaches for BEFORE shaping, was not, so on the pre-fix blob e92a4c19:

    preflight('http://203.0.113.11:11434', timeout=2)
        -> ShaperUnavailable: "203.0.113.11:11434 unreachable (TimeoutError)"
    preflight('http://127.0.0.1:11434', timeout=2)
        -> ShaperUnavailable: "127.0.0.1:11434 unreachable (TimeoutError)"

Byte-identical apart from the address, and the remedies are opposite: a
documentation address means the rung was never pointed at a routable host, a
real dead address means start the daemon. An operator reading the first would
go restart a server that was never there -- and under ROUTING.md rule 1 shaping
is a SOFT dependency, so the refusal is not even an error anyone sees; it
becomes "use the caller's own prompt".

WHAT THIS PINS
--------------
1. A documentation address names the redaction and says nothing was proven
   about the lane -- by value, on the pre-fix blob.
2. A genuinely unreachable REAL address still says "unreachable" and still
   names its exception class. Without this arm the fix could be "stop saying
   unreadable", which is worse than the defect.
3. A live listener still passes, so a preflight that always raised could not
   satisfy this file.
"""
import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "comms-lane" / "shape.py"
# Literal pre-fix blob id. NEVER `HEAD:` -- once this is committed, HEAD:path
# resolves to the FIX and every by-value arm would compare the fix to itself.
PREFIX_SHA = "e92a4c1944325d143bb3d8d20e2b0031f89280eb"

DOC_ADDR = "http://203.0.113.11:11434"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_prefix():
    blob = subprocess.run(
        ["git", "cat-file", "blob", PREFIX_SHA],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8",
    )
    assert blob.returncode == 0, blob.stderr
    source = blob.stdout
    # If the pin ever acquires the fix, the by-value arms measure nothing.
    assert "placeholder_address_reason" in source, (
        "the pinned source lost the placeholder classifier entirely")
    # NOTE: "is never dialled" ALREADY exists in this blob -- `resolve_lane()`
    # was taught to name the redaction at 97190c9. The guard must therefore
    # target a phrase unique to the PREFLIGHT fix, or it fires on the wrong
    # function and the by-value arms never run.
    assert "nothing was proven about the lane" not in source, (
        "the pinned preflight already names the redaction")
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("shape_preflight_prefix", None))
    module.__dict__["__name__"] = "shape_preflight_prefix"
    exec(compile(source, f"<blob {PREFIX_SHA}>", "exec"), module.__dict__)
    sys.modules["shape_preflight_prefix"] = module
    return module


@pytest.fixture(scope="module")
def shape():
    return _load(MODULE_PATH, "shape_preflight_fixed")


@pytest.fixture(scope="module")
def prefix():
    return _load_prefix()


def _raise_of(fn, *a, **kw):
    with pytest.raises(Exception) as ei:  # noqa: PT011 - type asserted below
        fn(*a, **kw)
    return ei.value


# --------------------------------------------------------------------------
# The defect, by value, on the pre-fix module.
# --------------------------------------------------------------------------

def test_pinned_pre_fix_source_blames_a_documentation_address(prefix):
    err = _raise_of(prefix.preflight, DOC_ADDR, timeout=2)
    assert type(err).__name__ == "ShaperUnavailable", type(err).__name__
    assert "unreachable" in str(err), str(err)


def test_pinned_pre_fix_source_reads_a_placeholder_as_a_dead_daemon(prefix):
    """The two causes were one message: that is the whole defect."""
    doc = str(_raise_of(prefix.preflight, DOC_ADDR, timeout=2))
    assert "unreachable" in doc
    assert "RFC 5737" not in doc, doc
    assert "never dialled" not in doc, doc


# --------------------------------------------------------------------------
# The fix.
# --------------------------------------------------------------------------

def test_a_documentation_address_names_the_redaction(shape):
    err = _raise_of(shape.preflight, DOC_ADDR, timeout=2)
    doc = str(err)
    assert "never dialled" in doc, doc
    assert "RFC 5737" in doc, doc


def test_a_documentation_address_claims_nothing_about_the_lane(shape):
    """A never-dialled rung must not be reported as a measured failure."""
    doc = str(_raise_of(shape.preflight, DOC_ADDR, timeout=2))
    assert "not a down daemon" in doc, doc
    assert "nothing was proven" in doc, doc


def test_the_second_documentation_rung_is_classified_the_same_way(shape):
    """SHAPE_LADDER has two TEST-NET rungs; both must be named as such."""
    doc = str(_raise_of(shape.preflight, "http://203.0.113.10:11434", timeout=2))
    assert "RFC 5737" in doc, doc


# --------------------------------------------------------------------------
# The other direction: a real dead address is still a dead address.
# --------------------------------------------------------------------------

def test_a_real_unreachable_address_still_says_unreachable(shape):
    """Without this arm the fix could be 'stop saying unreadable'."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    finally:
        s.close()
    err = _raise_of(shape.preflight, f"http://127.0.0.1:{port}", timeout=1.0)
    doc = str(err)
    assert "unreachable" in doc, doc
    assert "RFC 5737" not in doc, doc
    assert "never dialled" not in doc, doc


def test_a_real_dead_address_still_names_its_exception_class(shape):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    finally:
        s.close()
    doc = str(_raise_of(shape.preflight, f"http://127.0.0.1:{port}", timeout=1.0))
    assert "(" in doc and ")" in doc, doc
    assert "Error" in doc or "Refused" in doc or "refused" in doc, doc


def test_a_live_listener_still_passes_preflight(shape):
    """Positive control: a preflight that always raised cannot pass this."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        shape.preflight(f"http://127.0.0.1:{port}", timeout=2.0)
    finally:
        srv.close()


def test_the_two_entry_points_agree_about_which_addresses_can_be_dialled(shape):
    """resolve_lane and preflight must not disagree on the same address.

    They did: resolve_lane named the redaction, preflight blamed a daemon.

    MEASURED while writing this: only rung 1 of SHAPE_LADDER is a documentation
    address. Rung 2 is 127.0.0.1 -- a real loopback host that simply has no
    ollama listening, so it must keep reading as an unreachable real address.
    An earlier version of this arm asserted BOTH rungs were placeholders and
    failed on rung 2; the assumption was mine, not the code's.
    """
    placeholders = [w for w, _m in shape.SHAPE_LADDER
                    if shape.placeholder_address_reason(w) is not None]
    assert placeholders, "no rung is a documentation address"
    for where in placeholders:
        doc = str(_raise_of(shape.preflight, where, timeout=2))
        assert "RFC 5737" in doc, (where, doc)
        assert "unreachable" not in doc, (
            "a never-dialled rung was still reported as a measured failure: "
            f"{doc}")


def test_a_real_loopback_rung_is_not_treated_as_a_placeholder(shape):
    """The fixture fact above, pinned: a private address is dialled for real."""
    assert shape.placeholder_address_reason("http://127.0.0.1:11434") is None
    doc = str(_raise_of(shape.preflight, "http://127.0.0.1:11434", timeout=2))
    assert "unreachable" in doc, doc
    assert "RFC 5737" not in doc, doc
