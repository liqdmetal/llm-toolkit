"""A shaping timeout escaped the documented failure contract as a bare TimeoutError.

THE DEFECT, MEASURED 2026-12-08 AT 5c30a96
------------------------------------------
`comms-lane/ROUTING.md` rule 1 makes shaping a SOFT dependency: callers catch
`ShaperUnavailable` and fall back to their own prompt. `shape.py`'s own docstring
makes the same promise, and one exception handler already calls an escaping
exception "the exact defect" it was written to stop:

    # ROUTING.md rule 1 tells callers to catch ShaperUnavailable and fall back to
    # their own prompt, and an escaping HTTPError is an exception type no caller
    # is told to handle. Shaping then hard-blocks the work it exists to help.

MEASURED on the shipping tree, two causes, opposite outcomes:

    http://127.0.0.1:9  (nothing listening)  -> ShaperUnavailable   CONTRACT OK
    a host that answers but is SLOW          -> TimeoutError         ESCAPES

The first is caught by `preflight`, which does its own `socket.create_connection`
with its own timeout and converts the failure. The second passes preflight -- the
host is listening and lists its model -- and then the GENERATION call exceeds
`timeout`, where the only handler is `except urllib.error.HTTPError`. A bare
`TimeoutError` leaves `shape()`/`shape_with_usage()` into a caller that was told
to catch one specific class.

WHY THIS IS NOT A THEORETICAL RACE. The ladder's rung 1 is CPU-bound inference and
it is SLOW relative to the budget:

    MEASURED, same task, same session, 5c30a96:
      203.0.113.11:11434  qwen3.5:27b    87.83 s   exp 7.97x
      127.0.0.1:11434      qwen2.5:0.5b    4.88 s   exp 0.99x
      203.0.113.11:11434  qwen3.5:27b    70.64 s   exp 3.76x
      127.0.0.1:11434      qwen2.5:0.5b    0.50 s   exp 5.38x

with `TIMEOUT = 180` by default. Two samples at 70 s and 88 s against a 180 s
budget is not comfortable headroom: a longer task, a loaded CPU or a cold model
load crosses it, and the crossing is the escape above. A caller that wraps its
shaping call in `except ShaperUnavailable` -- which is what the documents tell it
to write -- hard-blocks on exactly the case shaping is slowest.

WHAT IS ASSERTED
  1. a generation timeout surfaces as ShaperUnavailable;        <- the guard
  2. it is NOT a bare TimeoutError;                             <- the shape of the escape
  3. its message NAMES the timeout, so a reader knows which failure this was;  <- this
     repo's named defect class: a status with no subject
  4. CONTROL: a healthy stub still returns text and raises nothing, so arm 1
     cannot be satisfied by "always raise ShaperUnavailable";
  5. CONTROL: an unreachable host is STILL ShaperUnavailable, so the fix did not
     disturb the contract that already held;
  6. NEGATIVE CONTROL by value: the pinned pre-fix blob is materialised and must
     raise a bare TimeoutError on the same slow stub -- proving the defect existed
     and that these arms are aimed at it;
  7. COUNTER-CONTROL: the pre-fix module is a different object, so arm 6 is not
     quietly measuring the fixed file.

Arm 6 is load-bearing. Without it, arms 1-3 could pass on a tree that never had
the escape, and "the timeout is converted now" would be a claim about nothing.
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import types
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import shape  # noqa: E402

#: comms-lane/shape.py at 5c30a96, before this fix. A LITERAL blob: `HEAD:` would
#: start meaning the fixed file the moment this commits.
PRE_FIX_BLOB = "7404e96a5d7032c9e2a542f8fbb15a0e74749634"

#: How long the stub sleeps before answering. Comfortably past the 1 s timeout
#: these arms pass, and short enough that a broken run still ends.
STUB_DELAY_S = 3.0

STUB_MODEL = "slow-fixture:1b"


class _SlowServer(http.server.BaseHTTPRequestHandler):
    """Answers /api/tags immediately and /api/generate late.

    The split is the point: preflight must PASS, so the failure this file is
    about happens at GENERATION. A stub that failed preflight would measure the
    contract that already works.
    """

    def do_GET(self):  # noqa: N802
        body = json.dumps({"models": [{"name": STUB_MODEL}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        time.sleep(STUB_DELAY_S)
        body = json.dumps({
            "model": STUB_MODEL, "response": "late", "done": True,
            "prompt_eval_count": 10, "eval_count": 2, "done_reason": "stop",
        }).encode()
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The client gave up, which is the behaviour under test.
            pass

    def log_message(self, *a):
        pass


class _SlowHost:
    """Point `mod` at a slow local stub for the duration of a test."""

    def __init__(self, mod, delay_s: float = STUB_DELAY_S):
        self.mod = mod
        self.delay_s = delay_s

    def __enter__(self):
        _SlowServer.delay = self.delay_s
        self.server = http.server.HTTPServer(('127.0.0.1', 0), _SlowServer)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self._saved = self.mod.OLLAMA
        self.mod.OLLAMA = 'http://127.0.0.1:%d' % self.server.server_port
        return self

    def __exit__(self, *exc):
        self.mod.OLLAMA = self._saved
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self):
        return self.mod.OLLAMA


def _pre_fix_module():
    """The pinned pre-fix shape.py as its own importable module."""
    import subprocess
    out = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob",
                          PRE_FIX_BLOB], capture_output=True, check=True)
    source = out.stdout.decode("utf-8")
    assert "timed out after" not in source, (
        "the pinned blob already carries the converted-timeout message, so the "
        "negative control measures nothing")

    module = types.ModuleType("shape_pre_fix")
    module.__file__ = str(ROOT / "comms-lane" / "shape.py")
    sys.modules["shape_pre_fix"] = module
    exec(compile(source, f"<prefix {PRE_FIX_BLOB}>", "exec"), module.__dict__)
    return module


def _shape_slow(mod, timeout=1):
    """Drive one generation against the slow stub and return what escaped."""
    import decimal  # noqa: F401  (kept off the hot path on purpose)
    with _SlowHost(mod) as host:
        return mod.shape_with_usage("shape this slowly", model=STUB_MODEL,
                                    ollama=host.url, timeout=timeout)


# ---------------------------------------------------------------- the guard


def test_a_generation_timeout_surfaces_as_shaper_unavailable():
    """ARM 1: the documented class, not whatever urllib raised."""
    try:
        _shape_slow(shape)
    except shape.ShaperUnavailable:
        return
    except BaseException as exc:            # noqa: BLE001  -- the point
        pytest.fail(
            "a generation timeout escaped as %s: %r.\n"
            "ROUTING.md rule 1 tells every caller to catch ShaperUnavailable and "
            "fall back to its own prompt, so this exception type is one nothing "
            "is told to handle -- shaping then HARD-BLOCKS the work it exists to "
            "help. The ladder's rung 1 answers in 70-88 s against a 180 s budget, "
            "so this is reachable, not theoretical."
            % (type(exc).__name__, str(exc)[:120]))
    pytest.fail("a slow generation returned normally; the stub did not delay, so "
                "this arm measured nothing")


def test_the_escape_is_not_a_bare_timeout_error():
    """ARM 2: name the shape of the escape, so a fix cannot widen it later."""
    with pytest.raises(shape.ShaperUnavailable) as ei:
        _shape_slow(shape)
    assert not isinstance(ei.value, TimeoutError), (
        "the converted exception is still a TimeoutError, so a caller catching "
        "only ShaperUnavailable would still see it only by luck of the hierarchy")


def test_the_reason_names_the_timeout():
    """ARM 3: a status with no subject is this repo's named defect class."""
    with pytest.raises(shape.ShaperUnavailable) as ei:
        _shape_slow(shape)
    reason = str(ei.value).lower()
    assert "tim" in reason or "timeout" in reason, (
        "the timeout refusal says %r, which does not name a timeout; a reader "
        "cannot tell this from a missing model or a dead port" % str(ei.value))


# ------------------------------------------------------------- the controls


def test_control_a_healthy_host_still_shapes():
    """ARM 4: 'always raise ShaperUnavailable' must not satisfy arm 1."""
    _SlowServer.delay = 0.0
    with _SlowHost(shape, delay_s=0.0) as host:
        text, usage = shape.shape_with_usage("shape this", model=STUB_MODEL,
                                             ollama=host.url, timeout=30)
    assert text, "a healthy stub returned no text"
    assert usage.get('task_chars')


def test_control_an_unreachable_host_is_still_shaper_unavailable():
    """ARM 5: the contract that already held must keep holding."""
    with pytest.raises(shape.ShaperUnavailable):
        shape.shape_with_usage("x", model=STUB_MODEL,
                               ollama="http://127.0.0.1:9", timeout=2)


# ------------------------------------------------------- the negative control


def test_the_pre_fix_blob_escaped_as_a_bare_timeout_error():
    """ARM 6: old source, same slow stub, must give the UNCONVERTED exception."""
    pre = _pre_fix_module()
    with pytest.raises(BaseException) as ei:      # noqa: BLE001
        _shape_slow(pre)
    exc = ei.value
    assert not isinstance(exc, pre.ShaperUnavailable), (
        "the pinned pre-fix blob already converts a timeout into "
        "ShaperUnavailable, so this file's premise is wrong and arms 1-3 are "
        "measuring a defect that did not exist there")
    assert isinstance(exc, TimeoutError), (
        "the pre-fix blob raised %s rather than TimeoutError; the escape changed "
        "shape, so arm 2 is aimed at the wrong thing" % type(exc).__name__)


def test_counter_control_the_pre_fix_module_is_a_different_object():
    """ARM 7: arm 6 must not be measuring the fixed file."""
    pre = _pre_fix_module()
    assert pre.shape_with_usage is not shape.shape_with_usage
    assert pre.ShaperUnavailable is not shape.ShaperUnavailable
    with pytest.raises(pre.ShaperUnavailable):
        pre.shape_with_usage("x", model=STUB_MODEL,
                             ollama="http://127.0.0.1:9", timeout=2)
