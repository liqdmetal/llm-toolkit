"""One word, `unreachable`, headed three connection failures with opposite remedies.

THE DEFECT, MEASURED 2026-12-04 on DESKTOP-V52NF2O. MeasureFailure's own
docstring argues the point and the code did the opposite:

    `cause` is one of "unreachable", "http_error", "unparseable" -- never the
    transport exception's class name, because URLError is both a refusal and a
    timeout and the two do not share a remedy.

Every URLError-shaped failure nonetheless landed on `cause == "unreachable"`.
Measured against raw-socket truth, independently of urllib's wrapping:

    fixture          raw-socket truth                     decode_rate cause
    genuine refusal  ConnectionRefusedError WinError 10061   unreachable
    unresolvable     gaierror [Errno 11001] getaddrinfo      unreachable
    blackhole        TimeoutError: timed out                 unreachable

The remedies are start the daemon / fix the address / the box cannot be reached,
so an operator reading the one word is told where NOT to look. This is the same
class the canary (`7239179`) and the metrics sampler (`da43b23`) were fixed for,
one instrument over.

MY OWN FIRST PROBE MEASURED NOTHING. I took 127.0.0.1:9 as the "refused" fixture
and on this box connecting there TIMES OUT, so raw truth and urllib agreed for
the wrong reason. The refusal fixture here binds an ephemeral port, closes it and
connects at once, which refuses deterministically; an arm asserts the fixture
really is refused before trusting what it measures.

MEASURED ON THIS BOX: A CLOSED LOOPBACK PORT IS NOT A DETERMINISTIC
REFUSAL, so the transport arms inject the inner exception instead.

I first built the fixtures by binding an ephemeral port, closing it and
connecting. That is the textbook shape and it is WRONG HERE: measured
2026-12-04, a closed loopback port sometimes returns ConnectionRefusedError
and sometimes TIMES OUT after ~2.0 s, on two ports created identically seconds
apart. So one arm read `connect_timed_out` for a fixture labelled "refusal" and
failed against correct code -- my fixture disagreeing with my own label, which is
the same class as a control that dies of a decode error: it measured nothing
about the subject.

Worth keeping, because it is also the point: the ESTABLISHED fixture is the
inner exception, which is exactly what `connect_cause` classifies. The live
end-to-end arm is kept for the one failure that IS deterministic here (a
blackholed address times out every time).
"""

import importlib.util
import socket
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "comms-lane" / "vllm_decode_rate.py"

#: The pinned PRE-FIX blob. A literal blob sha, never "HEAD:" -- once the fix is
#: committed "HEAD:" would resolve to the fixed file and every arm below would
#: measure nothing.
PRE_FIX_BLOB = "0bf9b5818dde02a47b7d60d7d8951f77577bda26"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_pre_fix():
    blob = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8",
    )
    if blob.returncode != 0:
        pytest.fail("cannot read the pinned pre-fix blob: %s" % blob.stderr)
    tmp = REPO / ".pinned_decode_rate_prefix.py"
    tmp.write_text(blob.stdout, encoding="utf-8", newline="")
    try:
        return _load(tmp, "decode_rate_prefix")
    finally:
        tmp.unlink()


@pytest.fixture(scope="module")
def dr():
    return _load(MODULE_PATH, "decode_rate_fixed")


@pytest.fixture(scope="module")
def dr_prefix():
    return _load_pre_fix()


def _raise_urlopen(inner):
    """Raise a URLError wrapping `inner`, the way urllib wraps every failure.

    Deterministic by construction, and it measures the right subject: the thing
    classify_cause reads IS the inner exception. See the module docstring for why
    a bound-then-closed port cannot be used as the refusal fixture here.
    """
    import unittest.mock as mock

    def boom(*args, **kwargs):
        raise urllib.error.URLError(inner)
    return mock.patch.object(urllib.request, "urlopen", boom)


def _cause_for(dr, url, timeout=2.0):
    try:
        dr.measure(url, "m", "p", 4, 1, timeout)
    except dr.MeasureFailure as failure:
        return failure
    pytest.fail("%s produced no failure, so it measured nothing" % url)


# --------------------------------------------------------------------------
# the three members
# --------------------------------------------------------------------------

def test_a_refused_connection_names_the_refusal(dr):
    inner = ConnectionRefusedError(10061, "No connection could be made")
    with _raise_urlopen(inner):
        failure = _cause_for(dr, "http://127.0.0.1:1")
    assert failure.cause == "unreachable", failure.cause
    assert failure.connect_cause == "connection_refused", failure.connect_cause
    assert failure.label() == "unreachable (connection_refused)"


def test_an_unresolvable_host_names_dns(dr):
    import socket as _s
    inner = _s.gaierror(11001, "getaddrinfo failed")
    with _raise_urlopen(inner):
        failure = _cause_for(dr, "http://no-such-host.invalid:8000")
    assert failure.connect_cause == "dns_resolution_failed", failure.connect_cause
    assert "dns_resolution_failed" in failure.label()


def test_a_blackholed_address_names_the_timeout_live(dr):
    """NO INJECTION: 10.255.255.1 is non-routable, so the SYN goes nowhere and
    the socket times out for real. This is the one transport failure this box
    produces deterministically, so it is the arm that proves the wiring end to
    end rather than through a double."""
    failure = _cause_for(dr, "http://10.255.255.1:8000", timeout=2.0)
    assert failure.connect_cause == "connect_timed_out", failure.connect_cause
    assert failure.label() == "unreachable (connect_timed_out)"


def test_three_members_are_three_distinct_words(dr):
    """The arm that would have caught the original defect.

    All three were `unreachable`. If the member is ever folded away again this
    set collapses and the arm fails BY SET, not by one assertion at a time.
    """
    import socket as _s
    made = []
    for inner, url in (
            (ConnectionRefusedError(10061, "refused"), "http://127.0.0.1:1"),
            (_s.gaierror(11001, "getaddrinfo failed"),
             "http://no-such-host.invalid:8000"),
            (TimeoutError("timed out"), "http://10.255.255.1:8000")):
        with _raise_urlopen(inner):
            made.append(_cause_for(dr, url))
    members = {f.connect_cause for f in made}
    assert members == {"connection_refused", "dns_resolution_failed",
                       "connect_timed_out"}, members
    # ...and the family word still holds for all three, so the exit-code table
    # and every pre-existing caller keep working.
    assert {f.cause for f in made} == {"unreachable"}


# --------------------------------------------------------------------------
# controls: the fallback must not invent a cause, and the family must not move
# --------------------------------------------------------------------------

def test_an_unknown_inner_type_keeps_its_own_name(dr):
    """A cause the table does not know must not be folded into one it does."""
    class Weird(Exception):
        pass

    def boom(*args, **kwargs):
        raise urllib.error.URLError(Weird("what"))

    import unittest.mock as mock
    with mock.patch.object(dr.urllib.request, "urlopen", boom):
        failure = _cause_for(dr, "http://x")
    assert failure.connect_cause == "Weird", failure.connect_cause
    assert failure.label() == "unreachable (Weird)"


def test_a_failure_with_no_member_prints_the_bare_family_word(dr):
    """A record that predates this change must not start claiming a cause."""
    failure = dr.MeasureFailure("unreachable", "detail only")
    assert failure.connect_cause is None
    assert failure.label() == "unreachable"


def test_the_exit_code_table_is_unchanged(dr):
    for cause, code in (("unreachable", 2), ("http_error", 3), ("unparseable", 4)):
        assert dr.MeasureFailure(cause, "d").exit_code == code


# --------------------------------------------------------------------------
# the negative control, BY VALUE, on the pinned pre-fix source
# --------------------------------------------------------------------------

def test_control_the_pre_fix_source_cannot_name_the_member(dr_prefix):
    """The blob must demonstrate the defect this commit removes.

    Required to (a) have no `connect_cause` helper at all, and (b) report ONE
    identical word for a refusal and a timeout -- the two fixtures that differ
    only in the member. If either half passes, the fix was not load-bearing.
    """
    assert not hasattr(dr_prefix, "connect_cause"), (
        "the pinned pre-fix source already has a connect_cause helper, so it is "
        "not the pre-fix source and this control measures nothing")

    with _raise_urlopen(ConnectionRefusedError(10061, "refused")):
        refused = _cause_for(dr_prefix, "http://127.0.0.1:1")
    with _raise_urlopen(TimeoutError("timed out")):
        timeout = _cause_for(dr_prefix, "http://10.255.255.1:8000")

    assert refused.cause == "unreachable"
    assert timeout.cause == "unreachable"
    assert not hasattr(refused, "connect_cause"), (
        "pre-fix MeasureFailure grew a connect_cause attribute")
    # The defect stated positively: one word, two opposite remedies, and no way
    # to tell them apart from the failure object.
    assert refused.cause == timeout.cause
