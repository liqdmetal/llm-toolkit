"""Three opposite remedies wore one word, on the field the tool exists to report.

THE MEASURED DEFECT
-------------------
`sample_once()` ended its connection-failure branch with

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, type(exc).__name__

For EVERY connection failure urllib raises the SAME wrapper type, `URLError`, so
the history recorded the identical string `"URLError"` for three situations
whose fixes are mutually exclusive.

MEASURED 2026-12-04 on DESKTOP-V52NF2O. Raw socket truth first, so the fixtures
are the box's real behaviour and not a guess:

    raw connect 127.0.0.1:8000      -> ConnectionRefusedError errno=10061
    urllib http://127.0.0.1:8000/metrics              -> inner ConnectionRefusedError
    urllib http://no-such-host-...invalid:8000/metrics -> inner gaierror errno=11001
    urllib http://10.255.255.1:8000/metrics            -> inner TimeoutError

and at blob 0088b693, executing the pre-fix `sample_once` against those three
inner causes:

    refused  -> 'URLError'
    dns      -> 'URLError'
    timeout  -> 'URLError'

THE REMEDIES ARE OPPOSITE AND ONLY ONE IS EVER RIGHT
----------------------------------------------------
    connection_refused        the daemon is DOWN            -> start it
    dns_resolution_failed     the ADDRESS is wrong          -> restarting cannot help
    connect_timed_out         host unreachable or overloaded -> check route and load

`"URLError"` is also not a diagnosis at all: it is the wrapper's name, i.e.
"something in urllib failed", which is equally true of all three. An operator
reading it learns that a read failed and nothing about what to do.

WHY THIS IS THE AXIS THE TOOL EXISTS FOR
----------------------------------------
This sampler's own docstring says a missed sample is recorded as an UNREACHABLE
line rather than skipped, "because a sample with no line would read as nothing
happened". Recording the line and throwing away the cause keeps half that
promise: the interval is visibly missed, and the reason is a wrapper name that
three different outages share.

THE FIX
-------
`failure_cause(exc)` unwraps `URLError.reason`, which is where urllib keeps the
real exception, and maps it through `_CAUSE_BY_INNER_TYPE`. An inner type not in
the table keeps ITS OWN name rather than borrowing a cause it was not measured
to have; an exception carrying no inner cause at all (a bare `TimeoutError` or
`OSError`, which the same `except` catches directly) keeps its outer name. So
nothing is folded and nothing is invented.

`HTTPError` is untouched: `http_<code>` was already a real cause.

WHAT IS PINNED
--------------
  - refused, dns and timeout publish THREE DISTINCT causes
  - each one names its own remedy-bearing cause, not merely "different"
  - the unrecognised inner type is not folded into a known cause
  - the exception carrying no inner cause keeps its own name
  - an HTTP status still reports as `http_<code>`

NEGATIVE CONTROL is BY VALUE on blob 0088b693, materialised and executed: it
must return the SAME string for all three inner causes, so a guard that only
asserts "the three differ" cannot be satisfied by a tree that already differed.
Read as BYTES and decoded in process -- `text=True` with no `encoding=` decodes
with the locale codec (cp1252 here), and a decode failure would wear the costume
of "the pre-fix module did not do the thing".
"""

import importlib.util
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
MODULE = PROJECT / "comms-lane" / "vllm_metrics_history.py"

#: The BLOB that published the wrapper name for every connection failure. A blob
#: sha, so it goes to `git cat-file blob` and never to `git show <sha>:path` --
#: that form treats the sha as a COMMIT and fails, which is a control that
#: cannot read its subject.
PRE_FIX_BLOB = "0088b69342d9db011cecebe4359853d0b9dbe937"

#: The three inner causes, as the box actually produces them. The dicts hold the
#: exception urllib would WRAP, so the wrapper is applied the same way urllib
#: applies it and the arm measures the real shape.
INNER_CAUSES = {
    "connection_refused": ConnectionRefusedError(10061, "actively refused"),
    "dns_resolution_failed": socket.gaierror(11001, "getaddrinfo failed"),
    "connect_timed_out": TimeoutError("timed out"),
}


def _load(path=None, name="metrics_history_cause"):
    spec = importlib.util.spec_from_file_location(name, path or MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cause_of(module, inner):
    """Run `sample_once` with urlopen raising `URLError(inner)`, return reason.

    The wrapper is constructed the way urllib constructs it, so the arm is
    measuring the same shape the live path sees rather than a bare exception
    that never travels through `URLError`.
    """
    original = urllib.request.urlopen

    def boom(*args, **kwargs):
        raise urllib.error.URLError(inner)

    urllib.request.urlopen = boom
    try:
        values, reason = module.sample_once("http://127.0.0.1:8000/metrics", 1.0)
    finally:
        urllib.request.urlopen = original
    assert values is None, "a failed read must not return values"
    return reason


# ------------------------------------------------------------------ guards --


def test_the_three_connection_causes_are_three_reasons():
    """The defect itself: one wrapper name for three opposite remedies."""
    module = _load()
    observed = {label: _cause_of(module, inner)
                for label, inner in INNER_CAUSES.items()}
    distinct = set(observed.values())
    assert len(distinct) == 3, (
        "these three failures have opposite remedies and must not share a "
        "reason: %r" % (observed,))
    assert "URLError" not in distinct, (
        "the wrapper's own name was published as the cause: %r" % (observed,))


@pytest.mark.parametrize("label", sorted(INNER_CAUSES))
def test_each_cause_is_named_for_the_remedy_it_needs(label):
    """Distinct is not enough -- each must name the thing an operator acts on."""
    module = _load()
    observed = _cause_of(module, INNER_CAUSES[label])
    assert observed == label, (
        "cause %r published as %r; the expected name is the one whose remedy "
        "matches the failure" % (label, observed))


# ---------------------------------------------------------------- controls --


def test_control_an_unrecognised_inner_type_keeps_its_own_name():
    """No cause may be borrowed. An unknown failure reports what it is."""
    module = _load()
    observed = _cause_of(module, RuntimeError("something else entirely"))
    assert observed == "RuntimeError", (
        "an unrecognised inner type was folded into a known cause, which "
        "would send an operator after the wrong remedy: %r" % (observed,))


def test_control_an_exception_with_no_inner_cause_keeps_its_outer_name():
    """The same `except` catches bare TimeoutError/OSError before wrapping.

    Those carry no `.reason`, so there is nothing to unwrap and the outer name
    is the only honest answer.
    """
    module = _load()
    assert module.failure_cause(TimeoutError("t")) == "TimeoutError"
    assert module.failure_cause(OSError(5, "io")) == "OSError"


def test_control_an_http_status_is_still_an_http_status():
    """`http_<code>` was already a real cause and must not be unwrapped away."""
    module = _load()
    original = urllib.request.urlopen

    def boom(*args, **kwargs):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:8000/metrics", 503, "Service Unavailable",
            {}, None)

    urllib.request.urlopen = boom
    try:
        values, reason = module.sample_once(
            "http://127.0.0.1:8000/metrics", 1.0)
    finally:
        urllib.request.urlopen = original
    assert values is None
    assert reason == "http_503", reason


def test_control_a_good_read_still_measures():
    """The added unwrapping must not touch the success path."""
    module = _load()

    class FakeResponse:
        def read(self):
            return b"vllm:num_requests_running 0.0\n"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    original = urllib.request.urlopen
    urllib.request.urlopen = lambda *a, **k: FakeResponse()
    try:
        values, reason = module.sample_once(
            "http://127.0.0.1:8000/metrics", 1.0)
    finally:
        urllib.request.urlopen = original
    assert reason is None, reason
    assert values and values.get("vllm:num_requests_running") == 0.0, values


def test_control_the_pre_fix_blob_gives_all_three_the_same_reason(tmp_path):
    """BY VALUE on blob 0088b693: the defect, executed.

    A guard that only asserts "these three differ" is satisfiable by a tree
    that already differed. This runs the pre-fix `sample_once` over the same
    three inner causes and requires it to answer the SAME string every time,
    so the two trees are shown to disagree on identical input.
    """
    proc = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                          capture_output=True, cwd=str(PROJECT))
    assert proc.returncode == 0, (
        "pre-fix blob %s unavailable: %r"
        % (PRE_FIX_BLOB, (proc.stderr or b"")[:200]))
    assert proc.stdout, "git cat-file produced no bytes for the pinned blob"

    path = tmp_path / "metrics_history_prefix_cause.py"
    path.write_text(proc.stdout.decode("utf-8"), encoding="utf-8", newline="\n")
    module = _load(str(path), name="metrics_history_prefix_cause")

    observed = {label: _cause_of(module, inner)
                for label, inner in INNER_CAUSES.items()}
    distinct = set(observed.values())
    assert distinct == {"URLError"}, (
        "the pre-fix blob no longer collapses these causes to the wrapper "
        "name, so this control is not measuring the defect it names: %r"
        % (observed,))
    assert not hasattr(module, "failure_cause"), (
        "the pre-fix blob already carries failure_cause(), so the pin is not "
        "on the pre-fix tree")
