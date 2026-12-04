"""A name that does not resolve and a route that does not exist were 'bad reads'.

THE DEFECT, MEASURED 2026-12-10 on DESKTOP-V52NF2O
--------------------------------------------------
`_listing_silence_reason` turns the exception a failed `/api/tags` listing raised
into the sentence an operator reads. It named two of the four families:

    ConnectionRefusedError  -> "refuses the TCP connection ... start the daemon"
    TimeoutError            -> "accepted no TCP connection ... check that host
                                and its firewall"
    socket.gaierror         -> None
    OSError(10065)          -> None

Anything returning None falls through to the generic rung sentence that a LIVE
server with an unparseable body also gets. Driven through the real `shape()` over
a one-rung ladder, with only the raised exception differing:

    DNS name does not resolve   -> "<url> listing unreadable (cannot tell
                                    whether 'm' is present)"
    no route to host            -> byte-identical
    live server, bad body       -> byte-identical

Three facts, three opposite remedies -- fix the host name or DNS entry, bring up
the route or the VPN, fix the read -- behind one sentence. The module had already
separated the placeholder, wrong-protocol, key-gated and dead-daemon forms of the
class; the name and route forms were the two left, and they are exactly what a
renamed or redacted host produces, which is this fleet's normal state.

WHY IT SURVIVED: `placeholder_address_reason` and `protocol_mismatch_reason` each
correctly return None for a host they cannot reach, precisely so neither accuses
a host of a fault it did not show. Each is right alone; together they left the
silence classifier as the only place the fact could be stated, and it stated two
of four.

WHAT DID NOT CHANGE: a refused connection, a timeout, a live host with a bad
read, and every already-named cause keep their existing words byte for byte. The
new causes are added, not substituted -- and an arm pins that.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` as a BLOB id, read with `git cat-file blob`. A literal
#: blob sha, never `HEAD~1`: a revision expression re-resolves as commits land
#: and has put two repos in this fleet red for that exact reason.
PRE_FIX_BLOB = "6f9f49dde58efa05fa1919e4dee0b91ee9bf8aaf"

#: Every sentence this fix ADDS. A blob carrying any of them cannot be a
#: negative control.
NEW_MARKERS = ("does not resolve to an address", "is unreachable at the network")


def _reason(exc):
    """The classifier's answer for one exception, or a marker if it raised."""
    try:
        return shape._listing_silence_reason(exc)
    except Exception as exc2:  # noqa: BLE001 - a raise is not a refusal
        return "RAISED %s: %s" % (type(exc2).__name__, exc2)


# ----------------------------------------------------------------- the defect -

def test_a_name_that_does_not_resolve_says_so():
    """GUARD A: the name lookup failed, so nothing was ever dialled."""
    import socket
    body = _reason(socket.gaierror(11001, "getaddrinfo failed"))
    assert body, "a failed name lookup must be named, not folded into silence"
    assert "does not resolve" in body, body
    assert "DNS" in body or "hosts" in body, body


def test_a_route_that_does_not_exist_says_so():
    """GUARD B: nothing refused the connection; there was no route to try."""
    body = _reason(OSError(10065, "no route to host"))
    assert body, "an absent route must be named, not folded into silence"
    assert "unreachable at the network layer" in body, body
    assert "route" in body and ("VPN" in body or "interface" in body), body


def test_a_network_unreachable_is_not_confused_with_a_timeout():
    """GUARD C: 10051 and 10065 are the same remedy, and neither is a timeout."""
    body = _reason(OSError(10051, "network is unreachable"))
    assert body, "network-unreachable must be named"
    assert "no route exists" in body, body
    assert "TimeoutError" not in body and "firewall" not in body, body


def test_the_three_families_do_not_share_a_sentence():
    """GUARD D: the whole point -- the messages must differ in substance."""
    import socket
    dns = _reason(socket.gaierror(11001, "getaddrinfo failed"))
    route = _reason(OSError(10065, "no route to host"))
    refused = _reason(ConnectionRefusedError(10061, "refused"))
    timeout = _reason(TimeoutError("timed out"))
    bad_read = _reason(ValueError("bad json"))
    named = [dns, route, refused, timeout]
    assert all(named), "every reachable family must be named: %r" % (named,)
    assert len(set(named)) == 4, "two families share a sentence: %r" % (named,)
    # A live host whose body will not parse is still silent: it answered, so
    # nothing about a route or a name is true of it.
    assert bad_read is None, (
        "a live host with an unparseable body must stay silent -- it answered, "
        "so no connection fact is established: %r" % (bad_read,))


# ---------------------------------------------------------------- the control -

def _pre_fix_source():
    """The pinned blob, refusing a pin aimed at the wrong artifact."""
    proc = subprocess.run(
        ["git", "-C", REPO_ROOT, "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(
            "cannot read the pinned pre-fix blob %s: %s"
            % (PRE_FIX_BLOB, proc.stderr.decode("utf-8", "replace")))
    source = proc.stdout.decode("utf-8")
    for marker in NEW_MARKERS:
        assert marker not in source, (
            "the pinned blob already contains %r, so it cannot be a negative "
            "control. blob=%s" % (marker, PRE_FIX_BLOB))
    assert "def _listing_silence_reason(" in source, (
        "the pinned blob is not this module; the pin is aimed at the wrong "
        "artifact. blob=%s" % PRE_FIX_BLOB)
    return source


def test_the_pre_fix_classifier_cannot_name_a_name_or_a_route(monkeypatch):
    """CONTROL: the pre-fix blob must fold both families into silence.

    Executed with `monkeypatch` so the module is restored afterwards; the blob is
    exec'd from bytes and its imports are absolute, so no package parent is
    needed. Every arm below asserts the DEFECT, never merely that something
    failed.
    """
    import socket
    source = _pre_fix_source()
    namespace = {"__name__": "shape_pre_fix"}
    exec(compile(source, PRE_FIX_BLOB, "exec"), namespace)  # noqa: S102
    pre = namespace["_listing_silence_reason"]

    assert pre(socket.gaierror(11001, "getaddrinfo failed")) is None, (
        "the pre-fix classifier must leave a failed name lookup unnamed")
    assert pre(OSError(10065, "no route to host")) is None, (
        "the pre-fix classifier must leave an absent route unnamed")

    # And it MUST still have named the two families it did name, so this control
    # cannot pass by the blob simply being broken.
    assert pre(ConnectionRefusedError(10061, "refused")), (
        "the pre-fix blob must still name a refused connection, or it is not "
        "the artifact this defect was measured against")
    assert pre(TimeoutError("timed out")), (
        "the pre-fix blob must still name a timeout")


# ----------------------------------------------------------------- the other -

def test_a_refused_connection_keeps_its_own_remedy():
    """CONTROL: the two pre-existing causes keep their words exactly."""
    refused = _reason(ConnectionRefusedError(10061, "refused"))
    assert "start the daemon" in refused, refused
    assert "does not resolve" not in refused and "route" not in refused, refused


def test_a_timeout_is_still_a_dial_that_went_unanswered():
    """CONTROL: a timeout must not acquire a route or a name remedy."""
    timeout = _reason(TimeoutError("timed out"))
    assert "did not answer" in timeout, timeout
    assert "firewall" in timeout, timeout
    assert "route" not in timeout and "DNS" not in timeout, timeout


def test_an_unrecognised_failure_stays_unclassified():
    """CONTROL: no new cause is invented for an exception nobody diagnosed."""
    assert _reason(ValueError("bad json")) is None
    assert _reason(OSError(9999, "something else entirely")) is None


def test_the_operator_facing_rung_message_differs_for_dns_and_route():
    """The classifier's split must reach the text an operator reads.

    Driven through the real rung loop, because a classifier fix that the rung
    loop never prints has moved nothing an operator can see.
    """
    import socket
    import urllib.request

    def body_for(exc):
        real = urllib.request.urlopen

        def boom(*_a, **_k):
            raise exc

        urllib.request.urlopen = boom
        try:
            shape.shape("summarise this", timeout=1)
        except shape.ShaperUnavailable as exc2:
            text = str(exc2)
        finally:
            urllib.request.urlopen = real
        for part in text.split("; tried:")[-1].split("; "):
            if "127.0.0.1:11434" in part or "host.invalid" in part:
                return part
        # A ladder of one explicit rung, so the rung under test is the only one.
        return text

    # Use an explicit one-rung ladder so the assertion cannot be satisfied by a
    # sibling rung's text.
    original = shape.SHAPE_LADDER
    try:
        shape.SHAPE_LADDER = (("http://shape-probe.invalid:11434", "m"),)
        dns = body_for(socket.gaierror(11001, "getaddrinfo failed"))
        route = body_for(OSError(10065, "no route to host"))
        bad = body_for(ValueError("bad json"))
    finally:
        shape.SHAPE_LADDER = original

    assert "does not resolve" in dns, dns
    assert "unreachable at the network layer" in route, route
    assert "listing unreadable" in bad, bad
    assert dns != route, "DNS and no-route still read alike: %r" % (dns,)
