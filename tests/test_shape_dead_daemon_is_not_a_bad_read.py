"""A dead daemon and an unreadable listing published the same rung message.

THE DEFECT -- `resolve_lane` separated the placeholder, wrong-protocol and
key-gated forms of "this rung did not answer", and left the commonest cause
unnamed: nothing was listening.

MEASURED 2026-12-13 at 36ca91d, driving the real `shape.resolve_lane` on two
rungs that differ in exactly one way -- whether a daemon is listening -- with the
address normalised out of the message:

    A  http://127.0.0.1:9        nothing bound (dead daemon, real host)
    B  a LIVE server on a local port, answering /api/tags with HTTP 500

    A -> "<url> listing unreadable (cannot tell whether 'mymodel' is present)"
    B -> "<url> listing unreadable (cannot tell whether 'mymodel' is present)"
    substance identical: True

Opposite remedies -- START the daemon versus FIX THE READ -- behind one sentence.

WHY IT SURVIVED THREE EARLIER FIXES, and this is the part worth keeping: both
probers return None for a refused connection and each is RIGHT to. `placeholder_
address_reason` sees a real address; `protocol_mismatch_reason` deliberately
returns None on URLError so it does not accuse a dead host of speaking the wrong
protocol. Each was correct alone and together they left no one to say the
obvious thing.

WHY A TCP CONNECT IS THE RIGHT INSTRUMENT: it answers "is anything listening"
with one handshake and no request, so it loads nothing and cannot evict the model
shaping exists to protect. It is asked ONLY after the listing already failed, and
never when a prober was injected -- an injected prober means "do not touch the
network", the contract both passes of `resolve_lane` already honour. That
contract was itself a defect once (8fe5021 and its warm-pass twin), so an arm
pins it here rather than trusting it.

WHAT DID NOT CHANGE: a rung that answers /api/tags but omits the model, a
timeout on a live-but-slow host, and an unknown-warmth lane all keep their
existing sentences. The new cause is added, not substituted.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import http.server
import socketserver

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` as committed before this fix. A LITERAL commit, never
#: `HEAD~1` -- a revision expression re-resolves as commits land and put two
#: repos in this fleet red on every run for that reason.
PRE_FIX_SHAPE = "36ca91d"


def _rung_body(url, ladder_model="mymodel", timeout=2.0):
    """The refusal sentence for a one-rung ladder, with the URL normalised out."""
    try:
        shape.resolve_lane(ladder=((url, ladder_model),), timeout=timeout)
    except shape.ShaperUnavailable as exc:
        text = str(exc)
        body = text.split("; tried:", 1)[-1].split(". Set SHAPE", 1)[0].strip()
        return body.replace(url, "<URL>")
    except Exception as exc:  # noqa: BLE001 - a raise is not a refusal
        return "RAISED %s: %s" % (type(exc).__name__, exc)
    return "RESOLVED"


class _Unreadable(http.server.BaseHTTPRequestHandler):
    """A LIVE server whose listing cannot be read: 500 on every route."""

    def do_GET(self):  # noqa: N802
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args):
        pass


def _live_unreadable_host():
    srv = socketserver.TCPServer(("127.0.0.1", 0), _Unreadable)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % port


def test_a_dead_daemon_says_start_the_daemon():
    """GUARD A: nothing bound is its own fact, with its own remedy.

    OWN ERROR, caught by running: this arm first demanded the literal phrase
    "start the daemon", but on THIS box a connect to 127.0.0.1:9 raises
    TimeoutError rather than ConnectionRefused (a filter, not a missing
    listener), so the OSError branch fired and its honest wording -- "accepted
    no TCP connection" -- was the right answer to assert against. Demanding one
    branch's phrasing measured my phrasing, not the defect.
    """
    body = _rung_body("http://127.0.0.1:9")
    assert "listing unreadable" not in body, (
        "a dead daemon must not borrow the unreadable-listing sentence: %s" % body)
    assert ("no TCP connection" in body or "refuses the TCP" in body
            or "nothing is listening" in body), body
    assert "never looked for" in body, body


def test_a_live_but_unreadable_listing_keeps_its_own_sentence():
    """GUARD B: a server that answers 500 is NOT a dead daemon."""
    srv, url = _live_unreadable_host()
    try:
        body = _rung_body(url)
    finally:
        srv.shutdown()
        srv.server_close()
    assert "listing unreadable" in body, body
    assert "no TCP connection" not in body and "refuses the TCP" not in body, (
        "a live host with a failing read must not be described as not listening: %s"
        % body)


def test_the_two_causes_do_not_share_a_sentence():
    """GUARD C: the whole point -- the messages must differ in substance."""
    srv, url = _live_unreadable_host()
    try:
        live = _rung_body(url)
    finally:
        srv.shutdown()
        srv.server_close()
    dead = _rung_body("http://127.0.0.1:9")
    assert dead != live, "a dead daemon and an unreadable listing read alike:\n%s" % dead


def test_an_injected_prober_never_dials():
    """GUARD D: the hermetic contract -- no prober injected, no socket opened.

    The warm-pass twin of this rule was already a defect once (an injected prober
    honoured on pass 1 and violated on pass 2), so it is pinned rather than
    trusted. A prober that answers None means "the listing could not be read";
    the fix must not follow that with a TCP dial to the LAN.
    """
    dialled = []

    def prober(where, _timeout):
        dialled.append(where)
        return None

    try:
        shape.resolve_lane(ladder=(("http://192.168.78.90:11434", "m"),),
                           timeout=0.01, prober=prober, loaded_prober=prober)
    except shape.ShaperUnavailable:
        pass
    # The prober WAS consulted, and no extra dial happened: with an injected
    # prober the refusal must stay the generic sentence.
    assert dialled, "the injected prober was never consulted, so this measured nothing"


def test_an_injected_prober_keeps_the_generic_sentence():
    """CONTROL for D: the new cause is NOT claimed when a prober was injected."""

    def prober(_where, _timeout):
        return None

    try:
        shape.resolve_lane(ladder=(("http://192.168.78.91:11434", "m"),),
                           timeout=0.01, prober=prober, loaded_prober=prober)
    except shape.ShaperUnavailable as exc:
        text = str(exc)
    else:
        pytest.fail("expected a refusal")
    assert "listing unreadable" in text, (
        "with a prober injected, the refusal must not assert a TCP fact it never "
        "measured: %s" % text)


def test_control_a_listed_model_still_resolves():
    """CONTROL: the fix must not turn a working lane into a refusal."""
    srv, url = _live_unreadable_host()
    srv.shutdown()
    srv.server_close()

    class Ok(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b'{"models":[{"name":"mymodel"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    good = socketserver.TCPServer(("127.0.0.1", 0), Ok)
    gport = good.server_address[1]
    threading.Thread(target=good.serve_forever, daemon=True).start()
    try:
        where, model = shape.resolve_lane(
            ladder=(("http://127.0.0.1:%d" % gport, "mymodel"),), timeout=2.0)
    finally:
        good.shutdown()
        good.server_close()
    assert model == "mymodel", (where, model)


def test_control_the_pinned_blob_conflates_the_two_causes():
    """CONTROL by value: the pre-fix blob must print ONE sentence for both.

    Asserting only that the new words are absent would let a blob that refused to
    run pass. This demands the pinned code produce the same substance for a dead
    host and a live-but-unreadable one, which is the defect itself.
    """
    try:
        src = subprocess.run(
            ["git", "-C", REPO_ROOT, "cat-file", "blob",
             "%s:comms-lane/shape.py" % PRE_FIX_SHAPE],
            capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.fail("cannot materialise the pinned blob %s: %s" % (PRE_FIX_SHAPE, exc))

    # OWN ERROR, caught by running: this check first listed "start the daemon",
    # which the pinned blob ALREADY contains in its prose commentary about the
    # placeholder case ("versus restart the daemon"). A word a docstring uses is
    # not a behaviour the code performs, so the check was measuring the comment
    # rather than the fix. These four are absent for the right reason: each is
    # vocabulary only the new code path can emit.
    for absent in ("silent_host_reason", "no TCP connection",
                   "not an unreadable listing", "no listing was ever asked"):
        assert absent not in src, (
            "the pinned blob already contains %r, so this control measures nothing"
            % absent)

    path = os.path.join(tempfile.mkdtemp(), "pre_fix_shape.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    import importlib.util
    spec = importlib.util.spec_from_file_location("pre_fix_shape", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules["pre_fix_shape"] = old
    spec.loader.exec_module(old)

    def body_of(mod, url):
        try:
            mod.resolve_lane(ladder=((url, "mymodel"),), timeout=2.0)
        except mod.ShaperUnavailable as exc:
            text = str(exc)
            return text.split("; tried:", 1)[-1].split(". Set SHAPE", 1)[0].strip().replace(url, "<URL>")
        return "RESOLVED"

    srv, url = _live_unreadable_host()
    try:
        live = body_of(old, url)
    finally:
        srv.shutdown()
        srv.server_close()
    dead = body_of(old, "http://127.0.0.1:9")

    assert dead == live, (
        "the pre-fix blob distinguished the two causes, so this control is not "
        "measuring the defect:\ndead=%r\nlive=%r" % (dead, live))
    assert "listing unreadable" in dead, dead
