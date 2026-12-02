"""A dead lane, a refused request and a garbage body all exited 1 with no word.

MEASURED 2026-12-10 at 8d6ff52 against a refused 5080 connection:

    vllm_decode_rate.py --model qwen2.5-0.5b
      -> rc 1, ZERO bytes on stdout,
         urllib.error.URLError: [WinError 10061] ... on stderr

Three faults reach that same shape, and their remedies are OPPOSITE:

    nothing serving the base URL        -> start the lane
    an HTTP status refusal              -> fix the request / model / auth
    a body that is not completions      -> fix the path or the proxy

A wrapper reading only the process could not tell them apart, and this lab's
rule is that one status serving several causes with opposite remedies is a
defect. It is the same class the canary and the metrics sampler were each fixed
for one instrument over.

The arithmetic refusals -- same token count, longer-run-not-slower -- already
printed an UNMEASURED reason and returned 1, so they were ALSO indistinguishable
from a dead lane by exit code. They keep 1; the transport causes get their own.
"""

import importlib.util
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "comms-lane" / "vllm_decode_rate.py"


#: The pre-fix source. A LITERAL blob sha, never "HEAD:" -- once the fix is
#: committed, "HEAD:" would resolve to the fixed file and every arm below would
#: measure nothing.
PRE_FIX_BLOB = "8d6ff52"

#: A port nothing will ever listen on: connecting to it is refused immediately
#: rather than timing out, so the arm measures the cause and not the clock.
DEAD_URL = "http://127.0.0.1:1"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_pre_fix():
    blob = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB + ":comms-lane/vllm_decode_rate.py"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8",
    )
    if blob.returncode != 0:
        raise AssertionError("cannot read %s: %s" % (PRE_FIX_BLOB, blob.stderr))
    source = blob.stdout
    # If the pin ever acquires the fix, the control measures the wrong code.
    # Assert on a name the fix introduces, and on a name it removes.
    assert "MeasureFailure" not in source, (
        "the pinned blob already carries MeasureFailure; it is not the pre-fix source")
    assert "EXIT_UNREACHABLE" not in source, (
        "the pinned blob already carries the exit-code map")
    assert "with urllib.request.urlopen(request, timeout=timeout)" in source, (
        "the pinned blob no longer holds the unguarded urlopen this arm is about")
    path = REPO / "comms-lane" / "_pre_fix_vllm_decode_rate.py"
    path.write_text(source, encoding="utf-8")
    try:
        return _load(path, "vllm_decode_rate_pre_fix")
    finally:
        path.unlink()


@pytest.fixture(scope="module")
def dr():
    return _load(MODULE_PATH, "vllm_decode_rate_undertest")


@pytest.fixture(scope="module")
def pre():
    return _load_pre_fix()


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------
# the cause is named at the raise site, not inferred from the exception class
# --------------------------------------------------------------------------

def test_a_refused_connection_is_unreachable(dr):
    with pytest.raises(dr.MeasureFailure) as caught:
        dr.measure(DEAD_URL, "m", "p", 8, 1, 2.0)
    assert caught.value.cause == "unreachable"
    assert caught.value.exit_code == 2
    # The detail has to say how far the run got, or "refused on run 1" and
    # "refused on run 4" read alike and the second is a mid-run collapse.
    assert "0 of 1 run(s) completed" in caught.value.detail


def test_an_http_status_is_its_own_cause_not_a_dead_lane(dr, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.HTTPError(
            "http://x/v1/completions", 404, "Not Found", {}, None)

    monkeypatch.setattr(dr.urllib.request, "urlopen", refuse)
    with pytest.raises(dr.MeasureFailure) as caught:
        dr.measure("http://x", "m", "p", 8, 1, 2.0)
    # HTTPError subclasses URLError. Catching the parent first would label a
    # 404 as an unreachable lane and send someone to restart a healthy server.
    assert caught.value.cause == "http_error"
    assert caught.value.exit_code == 3
    assert "NOT a dead lane" in caught.value.detail


def test_a_body_that_is_not_completions_is_unparseable(dr, monkeypatch):
    monkeypatch.setattr(dr.urllib.request, "urlopen",
                        lambda *a, **k: _FakeResponse(b"<html>502 Bad Gateway</html>"))
    with pytest.raises(dr.MeasureFailure) as caught:
        dr.measure("http://x", "m", "p", 8, 1, 2.0)
    assert caught.value.cause == "unparseable"
    assert caught.value.exit_code == 4
    # The byte count is what separates "a proxy page" from "an empty body".
    assert "28 B" in caught.value.detail


# --------------------------------------------------------------------------
# main(): one line on STDOUT and a distinct code per cause
# --------------------------------------------------------------------------

def _raise(cause, detail="detail"):
    def raiser(*args, **kwargs):
        raise _RAISE[0](cause, detail)
    return raiser


_RAISE = [None]


@pytest.mark.parametrize("cause,code", [
    ("unreachable", 2),
    ("http_error", 3),
    ("unparseable", 4),
])
def test_main_prints_the_cause_and_returns_its_own_code(dr, monkeypatch, capsys,
                                                        cause, code):
    _RAISE[0] = dr.MeasureFailure
    monkeypatch.setattr(dr, "measure", _raise(cause))
    rc = dr.main(["--model", "m", "--base-url", "http://x"])

    out = capsys.readouterr()
    assert rc == code, "cause %r returned %d, wanted %d" % (cause, rc, code)
    # stdout, not stderr: a wrapper that reads only stdout must still learn the
    # remedy. The pre-fix shape wrote ZERO bytes there.
    assert "UNMEASURED (%s)" % cause in out.out
    assert out.err == ""


def test_main_keeps_the_arithmetic_refusal_on_its_own_code(dr, monkeypatch,
                                                           capsys):
    monkeypatch.setattr(dr, "measure", lambda *a, **k: (0.1, 32))
    rc = dr.main(["--model", "m", "--base-url", "http://x"])
    out = capsys.readouterr()
    assert rc == 1
    assert "UNMEASURED (no_slope)" in out.out


def test_main_returns_zero_only_when_it_measured_something(dr, monkeypatch,
                                                           capsys):
    walls = {"n": 0}

    def measure(*args, **kwargs):
        walls["n"] += 1
        return (0.086, 32) if walls["n"] == 1 else (0.484, 256)

    monkeypatch.setattr(dr, "measure", measure)
    rc = dr.main(["--model", "m", "--base-url", "http://x"])
    out = capsys.readouterr()
    assert rc == 0
    assert "DECODE" in out.out


# --------------------------------------------------------------------------
# negative control: the pinned pre-fix source, by value
# --------------------------------------------------------------------------

def test_negative_control_the_pre_fix_main_leaks_the_transport_exception(
        pre, monkeypatch, capsys):
    """The pre-fix main() had no handler, so the fault escaped as a traceback.

    Two things are asserted together, and both are the defect: the exception is
    the transport class rather than a named cause, and nothing at all reached
    stdout -- which is why a wrapper reading the process saw rc 1 and no reason.
    """
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(pre, "measure", refuse)
    with pytest.raises(urllib.error.URLError):
        pre.main(["--model", "m", "--base-url", "http://x"])

    out = capsys.readouterr()
    assert out.out == "", (
        "the pre-fix main printed %r to stdout; this arm expects silence"
        % out.out)


def test_negative_control_the_pre_fix_measure_has_no_named_cause(pre,
                                                                 monkeypatch):
    """measure() leaked URLError directly, so there was no cause to report."""
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(pre.urllib.request, "urlopen", refuse)
    with pytest.raises(urllib.error.URLError) as caught:
        pre.measure("http://x", "m", "p", 8, 1, 2.0)
    assert not hasattr(caught.value, "cause"), (
        "the pre-fix exception grew a cause; this arm is not measuring the defect")
    assert not hasattr(pre, "MeasureFailure"), (
        "the pre-fix module grew the failure type; this arm is not measuring the defect")
