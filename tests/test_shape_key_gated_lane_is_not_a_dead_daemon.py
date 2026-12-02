"""A key-gated lane published the dead-daemon sentence. Fourth case, same class.

MEASURED 2026-12-10 on this fleet, on the shipped module:

    http://192.168.1.232:8081   /api/tags   404    /v1/models   401 keyed
    http://127.0.0.1:8000       /api/tags   refused /v1/models  refused
    http://192.168.1.124:8082   /api/tags   404    /v1/models   200
    http://192.168.1.124:11434  /api/tags   200    /v1/models   200

`:232:8081` is the 5090's production vLLM: UP, alive, and refusing us for lack of
a key. `protocol_mismatch_reason` returned None for it, so `resolve_lane` printed

    http://192.168.1.232:8081 listing unreadable (cannot tell whether
    'q27b-int4' is present)

which is the IDENTICAL sentence a host with nothing bound prints. So a server that
is running and merely wants credentials was reported as a server that is not
running -- and the remedies are opposite: supply a key (or leave that lane alone),
versus restart the daemon.

This file is the fourth case in the same class, after the placeholder rung, the
wrong-protocol lane and the genuinely dead daemon. Each earlier fix narrowed the
collapse and left one more shape behind it.

WHY 401 IS NAMED AND NOT FOLDED INTO THE MISMATCH: a protocol mismatch means the
host answers a DIFFERENT API, so repointing the rung at a lane that speaks
ollama's protocol fixes it. A key-gated host answers the RIGHT routes and refuses
the caller, so repointing fixes nothing and adding a key is a decision about
someone else's service. Distinct cause, distinct remedy, distinct sentence.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
import urllib.error

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` as committed before this fix. A LITERAL blob, never
#: `HEAD:` -- `HEAD:` becomes the fix the moment this is committed.
PRE_FIX_SHAPE = "5cd6722ae0974e0927763166e885311b176314df"

#: Fixture hosts are PRIVATE addresses on purpose, NOT RFC 5737 documentation
#: ranges -- a documentation address trips `placeholder_address_reason` and the
#: refusal under test would then be the PLACEHOLDER path, measuring nothing. That
#: mistake was already made once while writing the sibling pin.
GATED = "http://192.168.78.31:8081"      # /api/tags 404, /v1/models 401 keyed
GATED403 = "http://192.168.78.32:8081"   # same, but 403
DEAD = "http://192.168.78.33:11434"      # nothing bound
LIVE_VLLM = "http://192.168.78.34:8082"  # 404 tags, 200 models: wrong protocol
OLLAMA = "http://192.168.78.35:11434"    # a real ollama
TAGS401 = "http://192.168.78.36:11434"   # 401 on /api/tags itself


class _Resp:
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


def _host(url):
    return url.partition("://")[2]


def _routing_urlopen(calls=None):
    def fake(url, timeout=None, *a, **kw):
        if calls is not None:
            calls.append(url)
        rest = url.partition("://")[2]
        host, _, path = rest.partition("/")
        path = "/" + path
        if host == _host(GATED):
            if path == "/api/tags":
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            if path == "/v1/models":
                raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        elif host == _host(GATED403):
            if path == "/api/tags":
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        elif host == _host(DEAD):
            raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        elif host == _host(LIVE_VLLM):
            if path == "/api/tags":
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return _Resp(200, b'{"data":[{"id":"q27b-fast"}]}')
        elif host == _host(OLLAMA):
            if path == "/api/tags":
                return _Resp(200, b'{"models":[{"name":"qwen3.5:27b"}]}')
            return _Resp(200, b'{"data":[{"id":"qwen3.5:27b"}]}')
        elif host == _host(TAGS401):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))

    return fake


@pytest.fixture()
def faked(monkeypatch):
    monkeypatch.setattr(shape.urllib.request, "urlopen", _routing_urlopen())
    return None


@pytest.fixture(scope="module")
def prefix():
    blob = subprocess.run(["git", "cat-file", "blob", PRE_FIX_SHAPE],
                          cwd=REPO_ROOT, capture_output=True, check=True).stdout
    src = blob.decode("utf-8")
    assert "KEY-GATED" not in src, (
        "the pinned blob already carries the fix, so this control would measure "
        "nothing -- re-pin it to a blob from before the change")
    assert "protocol_mismatch_reason" in src, (
        "the pinned blob predates the function entirely; this pin is about its "
        "missing fourth case, not its existence")
    name = "shape_pre_fix_key_gated"
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(REPO_ROOT, "comms-lane", "shape.py")
    sys.modules[name] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


# -------------------------------------------------------------------- guards -

def test_a_key_gated_lane_is_named_key_gated(faked):
    why = shape.protocol_mismatch_reason(GATED, 1.0)
    assert why is not None, (
        "a lane that is UP but returns 401 on /v1/models was not named at all, "
        "so it publishes the same sentence as a host with nothing bound")
    assert "KEY-GATED" in why, why
    assert "401" in why, (
        "the refusal does not carry the status that makes it a key-gated lane "
        "rather than a forbidden one: %r" % why)


def test_a_key_gated_lane_is_not_called_a_protocol_mismatch(faked):
    """The remedy differs from a wrong-protocol host, so the words must too."""
    why = shape.protocol_mismatch_reason(GATED, 1.0)
    assert "OpenAI API" not in why, (
        "a key-gated lane was described as speaking another protocol, which "
        "would send an operator to repoint a rung at a server that is correctly "
        "configured: %r" % why)


def test_403_is_named_the_same_way(faked):
    why = shape.protocol_mismatch_reason(GATED403, 1.0)
    assert why is not None and "KEY-GATED" in why, why
    assert "403" in why, why


def test_a_genuine_ollama_is_still_untouched(faked):
    assert shape.protocol_mismatch_reason(OLLAMA, 1.0) is None, (
        "a healthy ollama was accused of something; the 404 on /api/tags is the "
        "gate for every question this function asks")


def test_a_wrong_protocol_lane_keeps_its_own_sentence(faked):
    why = shape.protocol_mismatch_reason(LIVE_VLLM, 1.0)
    assert why is not None and "OpenAI API" in why, (
        "the 200-on-/v1/models case regressed while adding the 401 case: %r" % why)


def test_a_dead_daemon_is_still_not_named(faked):
    assert shape.protocol_mismatch_reason(DEAD, 1.0) is None, (
        "a connection-refused host is a dead daemon, not a protocol problem and "
        "not a key-gated one")


def test_a_401_on_api_tags_itself_is_not_a_mismatch(faked):
    """The route is absent or guarded before /v1/models is ever dialled.

    This is the arm that keeps the fix from swallowing every 401: a host whose
    /api/tags itself answers 401 is not an ollama with the wrong protocol, and it
    is not a lane that merely wants a key for its OpenAI surface.
    """
    assert shape.protocol_mismatch_reason(TAGS401, 1.0) is None, (
        "a 401 on /api/tags was folded into the key-gated case, but the /v1/models "
        "question was never asked -- that host does not present the 404 that makes "
        "this the fourth case")


# ------------------------------------------------- the refusal text, end to end

def test_the_ladder_says_gated_not_unreadable(faked):
    ladder = ((GATED, "q27b-int4"),)
    with pytest.raises(shape.ShaperUnavailable) as exc:
        shape.resolve_lane(timeout=1.0, ladder=ladder)
    msg = str(exc.value)
    assert "KEY-GATED" in msg, (
        "the ladder still publishes the dead-daemon sentence for a live, gated "
        "lane: %r" % msg)
    assert "listing unreadable" not in msg, (
        "the collapse is still present in the operator-facing text: %r" % msg)


def test_gated_and_dead_publish_different_sentences(faked):
    """The whole point: two causes, two remedies, two messages."""
    with pytest.raises(shape.ShaperUnavailable) as gated:
        shape.resolve_lane(timeout=1.0, ladder=((GATED, "q27b-int4"),))
    with pytest.raises(shape.ShaperUnavailable) as dead:
        shape.resolve_lane(timeout=1.0, ladder=((DEAD, "qwen3.5:27b"),))
    assert str(gated.value) != str(dead.value), (
        "a key-gated lane and a dead daemon still produce the same refusal, which "
        "is the defect this whole file exists for:\n  gated=%r\n  dead=%r"
        % (str(gated.value), str(dead.value)))


def test_an_injected_prober_never_dials_the_gated_question(monkeypatch):
    dialled = []
    monkeypatch.setattr(shape.urllib.request, "urlopen",
                        _routing_urlopen(calls=dialled))

    with pytest.raises(shape.ShaperUnavailable):
        shape.resolve_lane(timeout=1.0, prober=lambda host, timeout: None,
                           ladder=((GATED, "q27b-int4"),))
    assert dialled == [], (
        "an injected prober means 'do not touch the network', but the gated "
        "question dialled anyway: %r" % dialled)


# ------------------------------------------------------------------ control -

def test_control_the_pre_fix_blob_calls_the_gated_lane_unreadable(prefix):
    """By value: the pre-fix module must FOLD the measured shape.

    `git cat-file` gives the bytes, but the module's own urllib is what dials, so
    the fake is installed on the pinned module exactly as on the live one.
    """
    orig = prefix.urllib.request.urlopen
    prefix.urllib.request.urlopen = _routing_urlopen()
    try:
        why = prefix.protocol_mismatch_reason(GATED, 1.0)
        assert why is None, (
            "the pinned blob already names the key-gated lane, so this control "
            "measures nothing: %r" % why)

        with pytest.raises(prefix.ShaperUnavailable) as exc:
            prefix.resolve_lane(timeout=1.0, ladder=((GATED, "q27b-int4"),))
        msg = str(exc.value)
        assert "listing unreadable" in msg, (
            "the pre-fix ladder no longer publishes the collapsed sentence, so "
            "this control no longer measures the defect: %r" % msg)
        assert "KEY-GATED" not in msg, msg
    finally:
        prefix.urllib.request.urlopen = orig
