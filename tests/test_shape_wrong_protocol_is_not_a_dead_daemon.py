"""A host that is UP and serving another API is not a host whose daemon died.

MEASURED 2026-12-10 on this fleet, pre-fix blob 551b9215
-------------------------------------------------------
`_installed_models` reads `/api/tags` and returns None for both an HTTPError and
a URLError, and `resolve_lane` published one sentence for both:

    http://192.168.1.124:8082 listing unreadable (cannot tell whether
        'q27b-fast' is present)

That host is a LIVE vLLM server. Measured in the same run, one dial apart:

    http://192.168.1.124:8082/api/tags     404       (not an ollama)
    http://192.168.1.124:8082/v1/models   200       (serving)
    http://127.0.0.1:8000/api/tags        URLError  (nothing bound at all)
    http://127.0.0.1:9/api/tags           URLError  (nothing bound at all)

The two have opposite remedies -- point the rung at a lane that speaks this
protocol, versus restart a daemon -- and "listing unreadable" served both. This
is the same collapse this file already separates for placeholder addresses one
function over, and the same class this repo keeps meeting.

THE DISCRIMINATOR IS A 404, NOT A 200, AND MY FIRST DRAFT GOT IT WRONG.
---------------------------------------------------------------
The first version of `protocol_mismatch_reason` asked only "does /v1/models
answer 200". Measured immediately afterwards, it FLAGGED A GENUINE OLLAMA:
`http://192.168.1.124:11434/v1/models` answers 200 because ollama serves an
OpenAI-compatible surface beside /api/tags. So a 200 on /v1/models is not
evidence of anything; the fact that separates the two remedies is that
`/api/tags` returned HTTP 404 -- a live HTTP server with no such route -- while
a dead daemon refuses the CONNECTION and returns no status at all.

WHAT THIS PINS
--------------
1. A live server that 404s /api/tags and serves /v1/models is named as a
   protocol mismatch, with the 404 stated.
2. A genuine ollama is NEVER flagged. This is the arm that caught my own false
   positive, and it matters more than arm 1: blaming a healthy lane would make
   every shaped call skip a working shaper.
3. A dead daemon (connection refused) is NOT a protocol mismatch, and still
   says "listing unreadable" -- the remedy there really is to restart it.
4. An auth failure (401/403) is not a protocol mismatch either: a gated lane is
   a third cause with a third remedy.
5. An injected prober means "do not touch the network", on every path.
6. The control: the pre-fix tree calls the live server unreadable, by value.
"""
import os
import subprocess
import sys
import types
import urllib.error

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` as committed at ddd15ea, before this fix. A LITERAL
#: blob, never `HEAD:` -- `HEAD:` becomes the fix the moment this is committed.
PRE_FIX_SHAPE = "551b9215ec59ce24942aa0215a120d2d14564409"

#: Fixture hosts are PRIVATE addresses on purpose, NOT RFC 5737 documentation
#: ranges. MEASURED the hard way while writing this file: the first draft used
#: 198.51.100.x, and `placeholder_address_reason` correctly classified every one
#: of them as "never dialled", so the refusal under test said "is never dialled:
#: documentation address" and the control measured the PLACEHOLDER path instead
#: of the unreadable path. A fixture that trips a different guard than the one
#: under test measures nothing.
LIVE_VLLM = "http://192.168.77.24:8082"     # answers /v1/models, 404s /api/tags
DEAD_HOST = "http://192.168.77.25:11434"    # nothing bound
GATED_HOST = "http://192.168.77.26:11434"   # 401 on every route
OLLAMA_HOST = "http://192.168.77.27:11434"  # a real ollama


class _Resp:
    """The minimum a urlopen() result has to offer these two call sites."""

    def __init__(self, status, body=b"{}"):
        self.status = status
        self._body = body

    def read(self):
        return self._body

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _routing_urlopen(calls=None):
    """A urlopen() that answers per (host, path) exactly as the fleet does."""

    def fake(url, timeout=None, *a, **kw):
        if calls is not None:
            calls.append(url)
        rest = url.partition("://")[2]
        host, _, path = rest.partition("/")
        path = "/" + path
        if host == LIVE_VLLM.split("://")[1]:
            if path == "/api/tags":
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            if path == "/v1/models":
                return _Resp(200, b'{"data":[{"id":"q27b-fast"}]}')
        elif host == DEAD_HOST.split("://")[1]:
            raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        elif host == GATED_HOST.split("://")[1]:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        elif host == OLLAMA_HOST.split("://")[1]:
            if path == "/api/tags":
                return _Resp(200, b'{"models":[{"name":"qwen3.5:27b"}]}')
            if path == "/v1/models":
                return _Resp(200, b'{"data":[{"id":"qwen3.5:27b"}]}')
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))

    return fake


@pytest.fixture()
def faked(monkeypatch):
    """Route every urllib dial through the fleet-shaped fake, offline."""
    monkeypatch.setattr(shape.urllib.request, "urlopen", _routing_urlopen())
    return None


# --------------------------------------------------------------------------- #
# 1. the live server is named, with its 404
# --------------------------------------------------------------------------- #

def test_a_live_vllm_host_is_named_as_a_protocol_mismatch(faked):
    why = shape.protocol_mismatch_reason(LIVE_VLLM, 1.0)
    assert why, "a host that serves /v1/models and 404s /api/tags went unnamed"
    assert "404" in why, (
        "the reason must state the 404 that distinguishes a live server from a "
        "dead one; got %r" % why)
    assert "/v1/models" in why and "/api/tags" in why, why


def test_the_refusal_says_UP_and_does_not_only_say_unreadable(faked):
    ladder = ((LIVE_VLLM, "q27b-fast"), (DEAD_HOST, "qwen3.5:27b"))
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, ladder=ladder)
    text = str(ei.value)
    assert "is UP but not an ollama" in text, (
        "the refusal did not name the live-but-wrong-protocol cause: %r" % text)
    assert "q27b-fast" in text, "the refusal dropped which model was wanted"
    # And the dead rung keeps a remedy that actually applies to it.
    #
    # CORRECTED 2026-12-13, and the correction is the point: this arm used to
    # demand the phrase "listing unreadable" for DEAD_HOST, which made it pin
    # the very collision the sibling fix removes -- a host with nothing bound
    # and a live host with a bad read are opposite remedies, and this test's own
    # subject (the wrong-protocol lane) never needed the ambiguous wording. The
    # assertion now demands the dead rung be named as not listening, so the arm
    # still proves what it was written to prove -- that naming one cause does not
    # swallow another -- without freezing the defect.
    assert "listing unreadable" not in text, (
        "a genuinely dead daemon must not borrow the unreadable-listing "
        "sentence: %r" % text)
    assert ("refuses the TCP connection" in text or "no TCP connection" in text), (
        "the dead rung lost its own cause and remedy: %r" % text)


# --------------------------------------------------------------------------- #
# 2. the arms that caught my own false positive
# --------------------------------------------------------------------------- #

def test_a_genuine_ollama_is_never_flagged_even_though_it_serves_v1_models(faked):
    """THE ARM THAT CAUGHT ME. ollama answers /v1/models with 200 too."""
    assert shape.protocol_mismatch_reason(OLLAMA_HOST, 1.0) is None, (
        "a healthy ollama was called a protocol mismatch because it also "
        "serves an OpenAI-compatible surface -- that would skip a working lane "
        "on every shaped call")


def test_a_genuine_ollama_still_resolves_as_a_lane(faked):
    host, model = shape.resolve_lane(timeout=1.0,
                                     ladder=((OLLAMA_HOST, "qwen3.5:27b"),))
    assert (host, model) == (OLLAMA_HOST, "qwen3.5:27b")


def test_a_dead_daemon_is_not_a_protocol_mismatch(faked):
    assert shape.protocol_mismatch_reason(DEAD_HOST, 1.0) is None, (
        "a connection-refused host was called a protocol mismatch; its remedy "
        "is to restart the daemon, not to repoint the rung")


def test_a_gated_lane_is_a_third_cause_and_not_a_mismatch(faked):
    assert shape.protocol_mismatch_reason(GATED_HOST, 1.0) is None, (
        "a 401 lane was folded into 'wrong protocol'; a key-gated server is a "
        "third cause with a third remedy")


# --------------------------------------------------------------------------- #
# 3. hermetic stays hermetic
# --------------------------------------------------------------------------- #

def test_an_injected_prober_never_asks_the_protocol_question(monkeypatch):
    dialled = []
    monkeypatch.setattr(shape.urllib.request, "urlopen",
                        _routing_urlopen(calls=dialled))

    def prober(host, timeout):
        return None

    ladder = ((LIVE_VLLM, "q27b-fast"),)
    with pytest.raises(shape.ShaperUnavailable):
        shape.resolve_lane(timeout=1.0, prober=prober, ladder=ladder)
    assert dialled == [], (
        "an injected prober means 'do not touch the network', but the protocol "
        "question dialled anyway: %r" % dialled)


# --------------------------------------------------------------------------- #
# 4. the control, by value
# --------------------------------------------------------------------------- #

def _blob(sha):
    return subprocess.run(["git", "cat-file", "blob", sha],
                          cwd=REPO_ROOT, capture_output=True, check=True).stdout


def _load_pre_fix():
    src = _blob(PRE_FIX_SHAPE).decode("utf-8")
    assert "protocol_mismatch_reason" not in src, (
        "the pinned blob already contains the fix, so this control would "
        "measure nothing -- re-pin it to a blob from before the change")
    mod = types.ModuleType("shape_pre_fix_wrong_protocol")
    mod.__file__ = os.path.join(REPO_ROOT, "comms-lane", "shape.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


class _UrllibShim:
    """A urllib look-alike so the pre-fix module dials the same fake fleet."""

    def __init__(self, fake_open):
        self.request = types.SimpleNamespace(urlopen=fake_open)
        self.error = urllib.error
        self.parse = urllib.parse


def test_control_the_pre_fix_tree_calls_a_live_server_unreadable():
    pre = _load_pre_fix()
    pre.urllib = _UrllibShim(_routing_urlopen())

    ladder = ((LIVE_VLLM, "q27b-fast"), (DEAD_HOST, "qwen3.5:27b"))
    with pytest.raises(pre.ShaperUnavailable) as ei:
        pre.resolve_lane(timeout=1.0, ladder=ladder)
    text = str(ei.value)

    assert "listing unreadable" in text, (
        "the control expected the pre-fix tree to call the live server "
        "unreadable; it said: %r" % text)
    assert "is UP but not an ollama" not in text, (
        "the pre-fix blob already separates these causes, so this pin proves "
        "nothing")
    # The exact collapse: the SAME sentence for a serving host and a dead one.
    assert text.count("listing unreadable") == 2, (
        "the control must show the pre-fix tree giving one sentence for both "
        "causes; got %d: %r" % (text.count("listing unreadable"), text))
