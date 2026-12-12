"""A LANE THAT SAYS "HTTP 500" HAS TOLD US NOTHING WE CAN ACT ON.

THE MEASURED DEFECT
-------------------
MEASURED 2026-12-12 from DESKTOP-V52NF2O against the real 3090 lane at
``192.168.1.124:11434``:

    POST /v1/chat/completions  ->  HTTP 500 after 75.7 s
    body: {"error":{"message":"llama-server process has terminated: exit status 1:
          ggml_gallocr_reserve_n_impl: failed to allocate Vulkan0 buffer of size
          180162560\\ngraph_reserve: failed to allocate compute buffers\\n
          llama_init_from_model: failed to initialize the context: failed to
          allocate compute pp buffers","type":"api_error"}}

``_request()`` returned ``(500, "HTTP 500")`` -- eight bytes. The server named the
exact failing component in 337 bytes and the instrument kept the status and threw
the cause away.

Why that is the standing defect class and not an inconvenience: the state ladder
is what a router reads to decide where work goes, and the whole purpose of this
module (see its own docstring) is that a verdict must answer the question its
reader is asking. "HTTP 500" answers "did it answer" and leaves "what do I fix"
unanswered, so the operator's next move is a guess between restarting the lane,
freeing VRAM held by another tenant, or changing the model. The body said which
one: an allocation failure at init, on Vulkan, for a 180 MB buffer.

This compound is exactly what the module already does on the OTHER side of the
same call: a non-200 on ``/v1/models`` is filed RFC-style as ``"HTTP %s" % code``
and ``classify`` reads it with ``startswith("HTTP 401")`` / ``startswith("HTTP ")``.
So the prefix had to survive -- every existing reader and every log line keeps
its meaning -- and the cause had to be appended, not substituted.

WHAT IS DELIBERATELY NOT CLAIMED
--------------------------------
This does not classify a 500 as a lane-specific state. A 5xx stays
``MODELS_ONLY`` under the module's own rule, because a lane that answers the
model list and fails to generate is not proved able to generate. What changes is
only that the reason now carries the server's words instead of a bare code.

An unreadable or empty body is a FACT about the body and is said as one
("body unreadable (ValueError)", "empty body"), never silently rendered as an
empty cause -- a cause-shaped hole is what the defect was.

THE CONTROL IS BY VALUE ON THE PRE-FIX BLOB
-------------------------------------------
``test_control_the_pre_fix_reader_kept_only_the_status`` loads the module as it
existed at ``PRE_FIX_COMMIT`` and drives its OWN ``_request`` against the same
stub, asserting it returns exactly ``"HTTP 500"`` with the allocation text
absent. If that arm ever stops finding the eight-byte body, the guards above
have gone vacuous rather than the defect having been fixed.

The commit is NAMED rather than reached for via HEAD: this repository already
learned that lesson when a manifest control anchored on HEAD rotted the instant
its fix landed (cutlass_miner 454a4520).
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOL = REPO / "comms-lane" / "lane_liveness.py"

#: The PRE-FIX BLOB the eight-byte body was measured at. A blob, not a commit:
#: my first draft wrote the abbreviated hash and used `git show <rev>:<path>`,
#: which failed with exit 128 because a blob id does not resolve as a tree-ish.
#: Read it with `git cat-file blob` instead, and NAME it rather than reaching for
#: HEAD, so the control does not become a test of the fixed tree.
PRE_FIX_BLOB = "6f2e7002b86fa6ba3d9be597aee8b00c7276e01f"

#: The 3090's own words, abridged to the part that names the component. Kept as
#: a literal because the pin's job is that these bytes survive the reader.
ALLOCATION_CAUSE = (
    '{"error":{"message":"llama-server process has terminated: exit status 1: '
    "ggml_gallocr_reserve_n_impl: failed to allocate Vulkan0 buffer of size "
    '180162560","type":"api_error"}}'
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ll = _load(TOOL, "lane_liveness_after")


@pytest.fixture(scope="module")
def pre_fix_tool(tmp_path_factory):
    """The pre-fix module, read out of git by blob. Fails loudly, never skips."""
    blob = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True)
    assert blob.stdout, "git cat-file returned nothing for the pre-fix blob"
    out = tmp_path_factory.mktemp("prefix") / "lane_liveness_prefix.py"
    out.write_bytes(blob.stdout)
    return _load(out, "lane_liveness_prefix")


class _Failing(BaseHTTPRequestHandler):
    """A lane that answers every path with the same 500 and the same body."""

    status = 500
    body = ALLOCATION_CAUSE.encode()
    send_body = True

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if _Failing.send_body:
            self.wfile.write(_Failing.body)

    do_GET = _reply
    do_POST = _reply

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def failing_lane():
    srv = HTTPServer(("127.0.0.1", 0), _Failing)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield "http://127.0.0.1:%d" % srv.server_port
    srv.shutdown()


def _ask(module, base):
    return module._request(base + "/v1/chat/completions",
                           payload={"model": "m", "messages": []}, timeout=10)


# ---------------------------------------------------------------------------
# THE GUARD: the cause reaches the caller.
# ---------------------------------------------------------------------------

def test_a_500_reason_carries_the_servers_own_words(failing_lane):
    status, reason = _ask(ll, failing_lane)
    assert status == 500
    assert "Vulkan0" in reason, (
        "the reason does not name the failing component; it reads %r" % reason)
    assert "failed to allocate" in reason


def test_the_reason_still_begins_with_the_status_token(failing_lane):
    """Every existing startswith("HTTP ...") reader must keep working.

    ``classify`` reads ``models_error.startswith("HTTP 401")`` and
    ``startswith("HTTP ")``; a reader in a log scraper or a future state arm may
    read the same shape. Appending the cause is only safe if the prefix is
    unchanged, so this asserts the first token explicitly rather than trusting
    the format string.
    """
    _, reason = _ask(ll, failing_lane)
    assert reason.startswith("HTTP 500"), reason
    assert reason.startswith("HTTP 500: "), (
        "the cause must be separated from the code, not glued onto it: %r"
        % reason)


def test_the_carried_cause_is_bounded(failing_lane):
    """A giant body must not become a giant verdict line."""
    _Failing.body, original = (b"x" * 50000), _Failing.body
    try:
        _, reason = _ask(ll, failing_lane)
    finally:
        _Failing.body = original
    assert len(reason) <= len("HTTP 500: ") + ll.ERROR_CAUSE_CHARS + 3, len(reason)
    assert reason.endswith("..."), "a truncated cause must say it was truncated"


# ---------------------------------------------------------------------------
# SAME-DIRECTION CONTROLS: these must pass on both trees, or the guard above is
# measuring the fixture rather than the defect.
# ---------------------------------------------------------------------------

def test_a_successful_body_is_returned_untouched(failing_lane):
    """The fix must not decorate a 200. A happy path has no cause to add."""
    _Failing.status, original_status = 200, _Failing.status
    _Failing.body, original_body = b'{"data":[]}', _Failing.body
    try:
        status, body = _ask(ll, failing_lane)
    finally:
        _Failing.status, _Failing.body = original_status, original_body
    assert status == 200
    assert body == '{"data":[]}', body


def test_an_empty_error_body_is_stated_not_rendered_blank(failing_lane):
    """A cause-shaped hole is the defect; an empty body is a stated fact."""
    _Failing.send_body, original = False, _Failing.send_body
    try:
        _, reason = _ask(ll, failing_lane)
    finally:
        _Failing.send_body = original
    assert reason.startswith("HTTP 500: "), reason
    assert "empty body" in reason, reason
    assert reason.strip() != "HTTP 500:", "the cause must never render blank"


# ---------------------------------------------------------------------------
# THE BY-VALUE CONTROL: the pre-fix reader kept only the status.
# ---------------------------------------------------------------------------

def test_control_the_pre_fix_reader_kept_only_the_status(pre_fix_tool,
                                                         failing_lane):
    """Pre-fix, the same 500 yielded exactly "HTTP 500" with the cause absent.

    If this arm ever stops finding an eight-byte body, the guards above are
    vacuous rather than the defect being repaired.
    """
    status, reason = _ask(pre_fix_tool, failing_lane)
    assert status == 500
    assert reason == "HTTP 500", (
        "the pre-fix reader no longer returns the bare code, so this control "
        "measures nothing: %r" % reason)
    assert "Vulkan0" not in reason, (
        "the pre-fix reader already carried the cause, so this commit added no "
        "information where there was none")
    assert len(reason) == 8, len(reason)


def test_control_the_pre_fix_module_has_no_cause_helper(pre_fix_tool):
    """The helper is new. If it already existed, the arms above bound nothing."""
    assert not hasattr(pre_fix_tool, "_error_cause"), (
        "the pre-fix blob already defines _error_cause, so the by-value control "
        "is not measuring a change")
    assert hasattr(ll, "_error_cause")


def test_the_stub_is_answering_the_endpoint_the_probe_dials(failing_lane):
    """One arm that fails if the fixture stops serving, so no arm passes hollow.

    A stub that 404s would make every "the reason is not X" assertion above
    true for the wrong reason.
    """
    status, _ = _ask(ll, failing_lane)
    assert status == 500, (
        "the fixture stopped answering 500, so every arm above is measuring a "
        "healthy lane or a dead host rather than the defect")
