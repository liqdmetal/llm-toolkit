"""A bare preflight() asked about a model the fleet stopped carrying.

THE DEFECT, MEASURED 2026-12-08 AT 1d22e4a
------------------------------------------
`resolve_lane()` was taught to walk `SHAPE_LADDER` and to refuse an unroutable
pair (the fix pinned by tests/test_shape_default_lane_resolves.py). `preflight()`
was not touched by that change, and it still decides WHICH model to look for with

    wanted = model or MODEL

`MODEL` is `os.environ.get("SHAPE_MODEL", "defiant9b-abliterated:256k")` -- a
constant that is installed on NO host in this fleet. Measured on the live boxes:

    shape.MODEL = 'defiant9b-abliterated:256k'
    preflight('http://203.0.113.11:11434')  REFUSED: model 'defiant9b-...' is
        not installed on 203.0.113.11:11434 (2 model(s) listed: ...)
    preflight('http://127.0.0.1:11434')      REFUSED: same reason

while the ladder's own rung 1 on that same host --

    ('http://203.0.113.11:11434', 'qwen3.5:27b')

-- shaped a real task in this same session (462 chars out, 87 completion tokens).
So the readiness check answered "this box cannot shape" about a box that had just
shaped. That is the defect: `preflight(host)` is the function whose entire job is
"is this lane usable", and it answered a question about a model nobody elected.

WHY IT SURVIVED. Every production caller passes a model explicitly
(`resolve_lane` at the `preflight(where, model=wanted, ...)` site), and the
existing bare-call pins each `monkeypatch.setattr(shape, "MODEL", <something>)`
first -- so the stale default was replaced in every test that exercised it and
never in production. The tell is a default that no test and no caller reads.

WHAT IS ASSERTED
----------------
Two arms, both hermetic (a real listener on loopback answers the connect; the
model listing is a module-local stub, never a patched stdlib function):

    1. a bare preflight(host) uses the model SHAPE_LADDER names FOR THAT HOST,
       so a lane that can shape is not reported as unusable;
    2. the check still refuses when that ladder model is genuinely absent --
       the control, because a "fix" that stopped comparing anything would pass
       arm 1 by never refusing at all.

Arm 2 is the load-bearing one. Without it, deleting the comparison entirely
would satisfy arm 1, and the function would go from wrongly refusing to never
refusing, which is the more dangerous direction for a readiness guard.
"""
from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import shape  # noqa: E402


def _listener():
    """A real loopback listener: preflight's first question is a TCP connect.

    A real socket rather than a patched `socket.create_connection`, because
    assigning to a name on the stdlib `socket` module would leak out of this
    test and into every other one in the run.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    stop = threading.Event()

    def _accept():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except (socket.timeout, OSError):
                continue
            conn.close()

    t = threading.Thread(target=_accept, daemon=True)
    t.start()
    return srv, stop, t


def _fleet(monkeypatch, installed, ladder_model):
    """Point the module at a loopback host the ladder also names."""
    srv, stop, t = _listener()
    port = srv.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    monkeypatch.setattr(shape, "SHAPE_LADDER", ((url, ladder_model),))
    monkeypatch.setattr(shape, "_installed_models",
                        lambda ollama=None, timeout=1.0: set(installed))
    return url, (srv, stop, t)


def _teardown(handle):
    srv, stop, t = handle
    stop.set()
    t.join(timeout=2.0)
    srv.close()


def test_a_bare_preflight_asks_about_the_ladder_model_for_that_host(monkeypatch):
    """THE GUARD. The lane can shape, so the readiness check must not refuse it."""
    url, handle = _fleet(monkeypatch, installed={"qwen3.5:27b"},
                         ladder_model="qwen3.5:27b")
    try:
        # No model= argument: exactly the call that used to ask about the stale
        # module constant instead of the model this lane actually carries.
        shape.preflight(url)
    except shape.ShaperUnavailable as e:
        pytest.fail(
            "preflight(%r) refused a host whose ladder model IS installed: %s\n"
            "The check asked about shape.MODEL (%r) rather than the model "
            "SHAPE_LADDER names for this host (%r), so a lane that can shape is "
            "reported unusable -- which makes every caller that ignores "
            "ROUTING.md rule 1 skip the shaper for a reason that is not true."
            % (url, e, shape.MODEL, "qwen3.5:27b"))
    finally:
        _teardown(handle)


def test_the_control_still_refuses_when_the_ladder_model_is_absent(monkeypatch):
    """THE CONTROL. A guard that never refuses is not a guard.

    If the fix were "stop comparing", arm 1 would pass and this would fail.
    """
    url, handle = _fleet(monkeypatch, installed={"some-other:1b"},
                         ladder_model="qwen3.5:27b")
    try:
        with pytest.raises(shape.ShaperUnavailable) as ei:
            shape.preflight(url)
        assert "qwen3.5:27b" in str(ei.value), (
            "the refusal did not name the model it looked for; an operator "
            "cannot fix a config from a message that hides the expectation: %r"
            % (str(ei.value),))
    finally:
        _teardown(handle)


def test_an_explicit_model_still_wins_over_the_ladder(monkeypatch):
    """COUNTER-CONTROL. The ladder is a DEFAULT, never a displacement.

    `resolve_lane` refuses to remap an explicitly stated pair; preflight must
    keep that contract or the fix would silently override a caller's choice.
    """
    url, handle = _fleet(monkeypatch, installed={"qwen3.5:27b", "pinned:7b"},
                         ladder_model="qwen3.5:27b")
    try:
        # The stated model is present -> passes.
        shape.preflight(url, model="pinned:7b")
        # The stated model is ABSENT -> refuses, even though the ladder model is.
        with pytest.raises(shape.ShaperUnavailable) as ei:
            shape.preflight(url, model="absent:1b")
        assert "absent:1b" in str(ei.value), (
            "an explicitly stated model was displaced by the ladder default; "
            "handing back a different model than the caller asked for is the "
            "defect test_shape_lane_argument_is_honored.py already pins on the "
            "library side: %r" % (str(ei.value),))
    finally:
        _teardown(handle)


def test_a_host_the_ladder_does_not_name_is_unchanged(monkeypatch):
    """A host outside the ladder has no ladder model, so the old rule applies.

    This keeps the change bounded: it is a default, not a rewrite of what
    preflight does for hosts the fleet table never mentions.
    """
    srv, stop, t = _listener()
    port = srv.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(shape, "SHAPE_LADDER",
                        (("http://203.0.113.11:11434", "qwen3.5:27b"),))
    monkeypatch.setattr(shape, "_installed_models",
                        lambda ollama=None, timeout=1.0: {"qwen3.5:27b"})
    try:
        # The ladder says nothing about this host, so the module default is what
        # gets asked about -- and it is absent, so the answer is still a refusal.
        with pytest.raises(shape.ShaperUnavailable) as ei:
            shape.preflight(url)
        assert shape.MODEL in str(ei.value), (
            "a host outside SHAPE_LADDER must still be checked against the "
            "module default, not silently passed: %r" % (str(ei.value),))
    finally:
        stop.set()
        t.join(timeout=2.0)
        srv.close()
