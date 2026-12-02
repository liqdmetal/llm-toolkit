"""A lane whose loaded name CAN be read must not report that it cannot.

THE FINDING, measured 2026-12-01 on the live fleet
--------------------------------------------------
``list_resident()`` answered the llama.cpp question from ``/health`` and then
published the model name as a fixed denial::

    return ["<loaded; name key-gated>"]

on the reasoning that llama.cpp's ``/v1/models`` is key-gated, so the name is
not recoverable. Measured against the 3090's vLLM lane on 127.0.0.1:18082, which
now serves ``q27b-fast`` with a 262144-token window::

    /health      -> 200
    /v1/models   -> 200 {"data":[{"id":"q27b-fast"}]}      (keyless, on loopback)

and the probe published::

    models   = ['q27b-fast']
    resident = ['<loaded; name key-gated>']

So the same row carried the name in one field and a denial in the next. That is
the absent-vs-fabricated-absence class this module exists to catch, one field
over: the LLM stack's whole distribution goal rests on being able to say WHICH
model answered, and a name that is readable but published as unreadable makes a
serving lane indistinguishable from one behind a key.

WHY THE MARKER IS NOT SIMPLY DELETED
------------------------------------
The marker was written for a real case and that case is kept: a lane that
answers ``/health`` and refuses ``/v1/models`` with 401/403 genuinely cannot name
what it loaded, and inventing a name there would be the opposite error. The same
holds for a listing that errored -- a 500 is not evidence of nothing loaded. So
the fix READS the name when the read succeeds and falls back to the marker when
it does not, and arms below hold all four directions apart.

CONTROL BY VALUE, NOT BY STASH
------------------------------
Stashing the source cannot answer here: the pre-fix module has no
``_loaded_names`` at all, so an arm that calls it would fail with AttributeError
rather than by value, and a symbol-missing failure proves nothing about the
behaviour. ``pre_fix_loaded_names()`` therefore materialises blob ``1d5caaac``
(never ``HEAD:``) and drives the SAME fixture through the OLD code, requiring it
to publish the denial while the new code reads the name.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comms-lane"))

import fleet_probe  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRE_FIX_BLOB = "1d5caaac30bd43ea3c35d266f156b7cb2b769c2e"


class _Lane(BaseHTTPRequestHandler):
    """A llama.cpp/vLLM-shaped lane whose two answers are configured per test."""

    health_status = 200
    models_status = 200
    models_body = {"data": [{"id": "q27b-fast"}]}
    seen = []

    def do_GET(self):  # noqa: N802 - http.server API
        cls = type(self)
        cls.seen.append(self.path)
        if self.path == "/health":
            code = cls.health_status
            body = json.dumps({"status": "ok"})
        elif self.path == "/v1/models":
            code = cls.models_status
            body = json.dumps(cls.models_body)
        else:
            code, body = 404, json.dumps({"error": "not found"})
        payload = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):  # keep pytest output clean
        pass


@pytest.fixture()
def lane():
    """Start one fake lane on a free port and hand back its base URL."""
    srv = HTTPServer(("127.0.0.1", 0), _Lane)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % srv.server_port
    finally:
        srv.shutdown()
        srv.server_close()


def _reset(**kw):
    for name, value in kw.items():
        setattr(_Lane, name, value)
    _Lane.seen = []


def pre_fix_loaded_names():
    """The PRE-FIX behaviour, materialised from its blob and driven by value.

    Returns the list the old code published for a lane that answers /health 200
    and /v1/models 200 with a readable name. It must be the denial: that is what
    makes the new arms load-bearing rather than merely descriptive.
    """
    # The blob is UTF-8 source and carries two 0x9d bytes, which cp1252 cannot
    # decode at all. Pinning the encoding is HARDENING, not a reproduction:
    # MEASURED on this host 2026-12-09, locale.getpreferredencoding(False) is
    # 'utf-8', so text=True would have decoded the blob fine here and this file
    # passes with the kwarg removed. It is kept because the failure it prevents
    # is real on a cp1252 host and silent when it happens: the crash leaves
    # stdout None, which the control then reports as a missing pre-fix source
    # rather than as a decode failure.
    source = subprocess.run(
        ["git", "-C", REPO, "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    assert "<loaded; name key-gated>" in source, (
        "blob %s is not the expected pre-fix source" % PRE_FIX_BLOB)
    assert "_loaded_names" not in source, (
        "pre-fix blob unexpectedly already defines _loaded_names")

    tmpdir = tempfile.mkdtemp(prefix="preblob-")
    path = os.path.join(tmpdir, "fleet_probe_prefix.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(source)

    saved = sys.path[:]
    sys.path.insert(0, os.path.join(REPO, "comms-lane"))
    try:
        spec = importlib.util.spec_from_file_location("fleet_probe_prefix", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


# ---------------------------------------------------------------------------
# The fix: a readable name is read.
# ---------------------------------------------------------------------------
def test_a_readable_loaded_name_is_published_not_denied(lane):
    """MEASURED before the fix: ['<loaded; name key-gated>'] for this fixture."""
    _reset(health_status=200, models_status=200,
           models_body={"data": [{"id": "q27b-fast"}]})
    assert fleet_probe.list_resident(lane, "llamacpp") == ["q27b-fast"]


def test_every_reported_name_is_published(lane):
    _reset(health_status=200, models_status=200,
           models_body={"data": [{"id": "q27b-fast"}, {"id": "qwen3.5:27b"}]})
    assert fleet_probe.list_resident(lane, "llamacpp") == [
        "q27b-fast", "qwen3.5:27b"]


def test_the_name_read_does_not_claim_residency_from_an_absent_listing(lane):
    """A 200 with an empty list is 'answered nothing', never a loaded name."""
    _reset(health_status=200, models_status=200, models_body={"data": []})
    resident = fleet_probe.list_resident(lane, "llamacpp")
    assert resident == ["<loaded; name key-gated>"]


# ---------------------------------------------------------------------------
# The marker is KEPT for the case it was written for.
# ---------------------------------------------------------------------------
def test_a_key_gated_listing_still_reports_unknown(lane):
    _reset(health_status=200, models_status=401,
           models_body={"error": {"message": "Invalid API Key", "code": 401}})
    assert fleet_probe.list_resident(lane, "llamacpp") == [
        "<loaded; name key-gated>"]


def test_a_failing_listing_is_not_read_as_nothing_loaded(lane):
    _reset(health_status=200, models_status=500, models_body={"error": "boom"})
    assert fleet_probe.list_resident(lane, "llamacpp") == [
        "<loaded; name key-gated>"]


def test_a_lane_that_is_still_loading_reports_no_resident(lane):
    """A 503 health is 'up, no capacity yet' -- unchanged by this fix."""
    _reset(health_status=503, models_status=200,
           models_body={"data": [{"id": "q27b-fast"}]})
    assert fleet_probe.list_resident(lane, "llamacpp") == []


def test_a_refused_connectivity_error_is_not_read_as_nothing_loaded():
    """An unreachable lane cannot answer the residency question at all."""
    with pytest.raises(Exception):
        fleet_probe.list_resident("http://127.0.0.1:1", "llamacpp")


# ---------------------------------------------------------------------------
# Control by value: the pre-fix code denies the name on the SAME fixture.
# ---------------------------------------------------------------------------
def test_control_pre_fix_code_denies_a_name_it_could_have_read(lane):
    _reset(health_status=200, models_status=200,
           models_body={"data": [{"id": "q27b-fast"}]})

    old = pre_fix_loaded_names()
    old_answer = old.list_resident(lane, "llamacpp")
    new_answer = fleet_probe.list_resident(lane, "llamacpp")

    assert old_answer == ["<loaded; name key-gated>"], (
        "the pre-fix blob did not reproduce the defect; this control proves "
        "nothing and the arms above may be vacuous")
    assert new_answer == ["q27b-fast"]
    assert old_answer != new_answer


def test_control_pre_fix_module_has_no_name_reader():
    """The fix is new code, not a constant moved from one branch to another."""
    old = pre_fix_loaded_names()
    assert not hasattr(old, "_loaded_names")
    assert hasattr(fleet_probe, "_loaded_names")
