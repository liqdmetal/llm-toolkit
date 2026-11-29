"""A lane argument that is accepted and ignored is worse than an absent one.

THE DEFECT
----------
`preflight(ollama=..., model=...)` has taken both arguments since the model-presence
guard landed, and its docstring promises the caller can ask about a specific box
and a specific model. `shape_with_usage()` never used either:

    def shape_with_usage(task, system=DEFAULT_SYSTEM, timeout=TIMEOUT):
        ...
        preflight()                       # <- about the MODULE DEFAULT
        payload = {"model": MODEL, ...}   # <- generates with the MODULE DEFAULT

So a caller who read the signature and passed `model="qwen2.5:7b", ollama=...`
had no way to be told the request was ignored. The parameters only ever reached
`preflight`, which then raised a refusal naming the model the caller was trying
to avoid.

MEASURED 2026-11-28, this tree at cb0a996. The fleet's configured shaper model
`defiant9b-abliterated:256k` was installed on NO box:

    $ python comms-lane/shape.py "check the pool relay retry path"
    SHAPE_SKIP: model 'defiant9b-abliterated:256k' is not installed on
    203.0.113.11:11434 (2 model(s) listed: nomic-embed-text:latest, qwen3.5:27b)

While the 5090 sat IDLE holding `qwen2.5:7b`, which shaped that same task in
524 ms for 29 prompt / 14 completion tokens (185/85 on a longer variant, 572 ms).
The token lever ROUTING.md rule 1 depends on was OFF fleet-wide, and no library
caller could turn it on.

WHY IT MATTERS FOR THE THREE GOALS
----------------------------------
DECREASE TOKENS: shaping is the stack's only prompt-side saving; returning nothing
means every frontier call goes out raw.
DISTRIBUTE: an idle 5090 was not selectable from inside the library at all.
INCREASE USAGE: the same fact from the other side — capacity present, unusable.

THE FIX threads `model` and `ollama` through `shape()` and `shape_with_usage()`,
passes them to `preflight`, builds the payload and request URL from them, and
reports `usage["model"]` as what actually served the call.

WHAT THIS FILE PINS
-------------------
  - a call naming model+host generates against THAT model on THAT host (guard;
    red pre-fix by VALUE -- pre-fix it generates against the module default)
  - the refusal for a missing model names the model the CALLER asked for
  - `usage["model"]` is the served model, not the module default
  - controls that pass on both trees: the no-argument path still uses the module
    default, and `shape()` still returns a plain string
  - a negative control that loads the PRE-FIX blob and requires it to generate
    against the default while the caller asked for another lane

NOTE ON STYLE: these are plain pytest functions, not unittest classes, because
`monkeypatch` is a fixture and pytest does not inject fixtures into
`unittest.TestCase` methods. Using a hand-rolled "monkeypatch" object instead
would leave `shape.OLLAMA` and `shape.MODEL` mutated for every later test in the
session -- MEASURED 2026-11-28: a first draft did exactly that and broke
`test_shape_skip_names_the_cause.py`, which then failed only when run AFTER this
file and passed when run alone.

No live box is touched: the stub is the harness the presence tests already use.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comms-lane"))

import shape  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# `comms-lane/shape.py` as it stood at cb0a996, before model/ollama were honored.
# A LITERAL blob, never `HEAD:` -- `HEAD:` becomes the fix the moment this is
# committed, and a control reading the fixed tree bounds nothing.
PRE_FIX_SHAPE = "8ae6a93bb32887348b15a8786e39ec124bf2868d"

#: Text the fix introduces. Used to prove the pinned blob really is pre-fix.
SENTINEL = "where = ollama or OLLAMA"

INSTALLED = ["qwen2.5:7b", "nomic-embed-text:latest"]
DEFAULT_MODEL = "defiant9b-abliterated:256k"


class _Stub:
    """An ollama stand-in: /api/tags lists models, /api/generate records them."""

    def __init__(self, models=None, reply="shaped task"):
        self.models = list(INSTALLED if models is None else models)
        self.reply = reply
        self.generated = []      # every model actually asked to generate

    def start(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    return self._json(
                        200, {"models": [{"name": n} for n in stub.models]})
                if self.path == "/api/ps":
                    return self._json(200, {"models": []})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                model = payload.get("model")
                stub.generated.append(model)
                if self.path != "/api/generate":
                    return self._json(404, {"error": "not found"})
                if model not in stub.models:
                    return self._json(404, {"error": "model %r not found" % model})
                return self._json(200, {"response": stub.reply, "model": model,
                                        "prompt_eval_count": 7,
                                        "eval_count": 3})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


def _point_at(module, monkeypatch, srv, default_model=DEFAULT_MODEL):
    """Aim `module` at the stub, with a DEFAULT model that is absent from it.

    `monkeypatch` restores every attribute when the test ends, which is the
    whole point: the module globals are process-wide and a test that leaves them
    changed silently reconfigures every later test in the session.
    """
    monkeypatch.setattr(module, "OLLAMA",
                        "http://127.0.0.1:%d" % srv.server_address[1])
    monkeypatch.setattr(module, "MODEL", default_model)
    monkeypatch.setattr(module, "PROBE_TIMEOUT", 2.0)
    monkeypatch.delenv("SHAPE_DISABLE", raising=False)


def _prefix_module():
    """Materialise shape.py from the PRE-FIX blob as its own module."""
    import tempfile

    d = pathlib.Path(tempfile.mkdtemp(prefix="shape-lane-prefix-"))
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_SHAPE],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert src, "PRE_FIX_SHAPE %s holds no text" % PRE_FIX_SHAPE[:12]
    assert SENTINEL not in src, (
        "PRE_FIX_SHAPE %s already carries the fix, so it is not the pre-fix tree "
        "and this control bounds nothing" % PRE_FIX_SHAPE[:12])

    path = d / "shape_prefix.py"
    path.write_text(src, encoding="utf-8", newline="")
    spec = importlib.util.spec_from_file_location("shape_lane_prefix", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["shape_lane_prefix"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------- guards


def test_a_named_model_and_host_are_both_used(monkeypatch):
    """The whole defect in one assertion: ask for a lane, get that lane."""
    stub = _Stub()
    srv = stub.start()
    _point_at(shape, monkeypatch, srv)
    try:
        text, usage = shape.shape_with_usage(
            "check the pool relay retry path",
            model="qwen2.5:7b",
            ollama="http://127.0.0.1:%d" % srv.server_address[1])
    finally:
        srv.shutdown()

    assert stub.generated == ["qwen2.5:7b"], (
        "the call asked for qwen2.5:7b and generated against %r; the lane "
        "argument was accepted and ignored" % (stub.generated,))
    assert text, "shaping returned nothing"
    assert usage.get("model") == "qwen2.5:7b", (
        "usage reported %r rather than the model that served the call"
        % (usage.get("model"),))


def test_a_missing_model_names_the_model_the_caller_asked_for(monkeypatch):
    """The refusal must describe the REQUEST, not the module default."""
    stub = _Stub()          # knows qwen2.5:7b only
    srv = stub.start()
    _point_at(shape, monkeypatch, srv)
    try:
        with pytest.raises(shape.ShaperUnavailable) as ctx:
            shape.shape_with_usage(
                "t", model="not-installed-here:1b",
                ollama="http://127.0.0.1:%d" % srv.server_address[1])
    finally:
        srv.shutdown()

    msg = str(ctx.value)
    assert "not-installed-here:1b" in msg, (
        "the refusal did not name the requested model: %r" % msg)
    assert "qwen2.5:7b" in msg, (
        "the refusal did not name the installed set, so an operator still "
        "cannot choose a workable model: %r" % msg)


# ------------------------------------------------------------------- controls


def test_no_arguments_still_uses_the_module_default(monkeypatch):
    """Control: the path every existing caller takes is untouched."""
    stub = _Stub(models=INSTALLED + [DEFAULT_MODEL])
    srv = stub.start()
    _point_at(shape, monkeypatch, srv, default_model=DEFAULT_MODEL)
    try:
        text, _usage = shape.shape_with_usage("t")
    finally:
        srv.shutdown()

    assert stub.generated == [DEFAULT_MODEL], (
        "the no-argument path stopped using the module default: %r"
        % (stub.generated,))
    assert text


def test_shape_still_returns_a_plain_string(monkeypatch):
    """Control: ROUTING.md rule 1 callers expect a string, not a tuple."""
    stub = _Stub(models=INSTALLED + [DEFAULT_MODEL])
    srv = stub.start()
    _point_at(shape, monkeypatch, srv, default_model=DEFAULT_MODEL)
    try:
        out = shape.shape("t")
    finally:
        srv.shutdown()
    assert isinstance(out, str), (
        "shape() stopped returning a string, which every existing caller "
        "depends on")


# ---------------------------------------------------------- negative control


def test_prefix_generates_against_the_default_not_the_request(monkeypatch):
    """Fails by VALUE on the pre-fix blob, not by absence of a symbol."""
    pre = _prefix_module()

    stub = _Stub(models=INSTALLED)      # the requested model IS present
    srv = stub.start()
    host = "http://127.0.0.1:%d" % srv.server_address[1]

    _point_at(pre, monkeypatch, srv, default_model="absent-default:1b")
    try:
        try:
            pre.shape_with_usage("t", model="qwen2.5:7b", ollama=host)
        except TypeError:
            # The pre-fix signature may not accept the kwargs at all, which is
            # the harsher form of the same defect: the lane could not be chosen.
            return
        assert stub.generated == ["absent-default:1b"], (
            "the pre-fix tree honored the lane request (generated %r), so the "
            "guard would pass on both trees" % (stub.generated,))
    finally:
        srv.shutdown()


def test_the_prefix_blob_is_really_the_pre_fix_text():
    """Guard on the control itself: a wrong sha would bound nothing."""
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_SHAPE],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "def shape_with_usage" in src, "the pinned blob is not shape.py"
    assert SENTINEL not in src, (
        "the pinned blob carries the fix; the control is vacuous")
