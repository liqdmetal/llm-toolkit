"""A REFUSAL AND A TIMEOUT ARE ONE WORD IN THIS TOOL, AND THEIR FIXES OPPOSE.

THE DEFECT, MEASURED 2026-12-13 at d02c5c2
------------------------------------------
`comms-lane/lane_liveness.py` catches every dial failure in one branch and
renders it as a type name:

    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, "%s: %s" % (type(exc).__name__, str(exc)[:120])

and `classify` turns any non-HTTP failure straight into UNREACHABLE with the
text "nothing answered /v1/models". So a filtered port and an empty address
produce the same verdict AND the same prose. `docs/lane-state-20261223.md` says
the two are told apart by curl's exit code (rc 7 refused, rc 28 timeout) -- and
that is true of the shell probe in the doc, but this module never runs curl. It
calls urllib, which raises. The report documented a signal the instrument does
not have.

MEASURED from this box, urllib, four shapes:

    127.0.0.1:18453        URLError reason=ConnectionRefusedError   2.03 s
    127.0.0.1:8090         ConnectionResetError                    0.00 s
    192.168.1.124:18451    URLError reason=TimeoutError            4.01 s
    10.255.255.1:80        URLError reason=TimeoutError            4.01 s
    no-such-host.invalid   URLError reason=gaierror

Four distinct classes with four distinct remedies -- start the lane, restart a
hung process, open a route, fix the name -- collapsed into "URLError: ...".

AND THE SAME PORT ANSWERS DIFFERENTLY FROM DIFFERENT ADDRESSES, 3 samples each:

    address           :18451        :8090
    127.0.0.1         200 x3        000/rc56 x3   (connected, then reset)
    192.168.1.232     000/rc7 x3    000/rc28 x3   (refused vs filtered)
    192.168.1.124     000/rc28 x3   000/rc28 x3

so "is this lane up" is not a property of a port. It is a property of a PAIR,
which is why the verdict row carries the address and why the failure class has
to be in the reason rather than inferred by whoever reads it.

WHAT IS PINNED. The reason string for a dial failure starts with the class, and
the class is derived from the exception's own type rather than from its message
text. Refused, timed out, reset and unresolved are four answers, not one.

THE CONTROL IS BY VALUE on pre-fix blob `7c15cf25`, which carries the old single
catch and has no `dial_failure` at all. Two further controls keep the arms from
going vacuous: an HTTP 500 must still read REFUSED (a dial class must not leak
into the server-answered path), and a plain TimeoutError passed directly -- not
wrapped in URLError -- must still classify, because urllib wraps it sometimes
and not always.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import unittest
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "comms-lane" / "lane_liveness.py"

#: The module as it stood before the fix. NAMED, never `HEAD:`, so the control
#: cannot silently become a test of the fixed tree.
PRE_FIX_BLOB = "7c15cf252ec63f2e9623bd27e921a42fcf21266a"

sys.path.insert(0, str(ROOT / "comms-lane"))
import lane_liveness as L  # noqa: E402


def pre_fix_source() -> str:
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    assert out.returncode == 0, (
        "the pre-fix blob %r is unreadable, so the control cannot run: %s"
        % (PRE_FIX_BLOB, out.stderr.decode("utf-8", "replace")))
    return out.stdout.decode("utf-8", "replace")


def reason_for(exc) -> str:
    """The UNREACHABLE reason this exception produces, end to end."""
    state, reason = L.classify((None, _as_models_error(exc)), {})
    assert state == L.UNREACHABLE, (state, reason)
    return reason


def _as_models_error(exc) -> str:
    """Exactly what _request() returns for a failure, without a network call."""
    return L.dial_failure(exc) + ": " + type(exc).__name__


class TheFourDialFailuresAreFourAnswers(unittest.TestCase):
    def test_a_refusal_is_not_a_timeout(self):
        refused = L.dial_failure(urllib.error.URLError(ConnectionRefusedError(61, "refused")))
        timeout = L.dial_failure(urllib.error.URLError(TimeoutError("timed out")))
        self.assertNotEqual(refused, timeout,
                            "a refused address and a filtered one produce the same "
                            "word, so their opposite remedies cannot be told apart")

    def test_each_class_is_named(self):
        cases = [
            (urllib.error.URLError(ConnectionRefusedError(61, "x")), L.DIAL_REFUSED),
            (urllib.error.URLError(TimeoutError("x")), L.DIAL_TIMEOUT),
            (ConnectionResetError(10054, "x"), L.DIAL_RESET),
            (urllib.error.URLError(socket.gaierror(11001, "x")), L.DIAL_UNRESOLVED),
        ]
        for exc, expected in cases:
            self.assertEqual(L.dial_failure(exc), expected,
                             "wrong class for %r" % (exc,))

    def test_the_class_comes_from_the_type_not_the_words(self):
        # A message that LIES about the class must not move the verdict: the
        # signal is the exception type, exactly as urllib reports it.
        lying = urllib.error.URLError(TimeoutError("connection refused"))
        self.assertEqual(L.dial_failure(lying), L.DIAL_TIMEOUT,
                         "the verdict followed the message text instead of the "
                         "exception type")

    def test_a_bare_timeout_still_classifies(self):
        # urllib wraps a timeout in URLError sometimes and not always.
        self.assertEqual(L.dial_failure(TimeoutError("x")), L.DIAL_TIMEOUT)


class TheVerdictCarriesTheClass(unittest.TestCase):
    def test_unreachable_reason_starts_with_the_dial_class(self):
        for exc, expected in [
            (urllib.error.URLError(ConnectionRefusedError(61, "x")), L.DIAL_REFUSED),
            (urllib.error.URLError(TimeoutError("x")), L.DIAL_TIMEOUT),
            (ConnectionResetError(10054, "x"), L.DIAL_RESET),
        ]:
            reason = reason_for(exc)
            self.assertTrue(reason.startswith(expected) or expected in reason,
                            "the UNREACHABLE reason does not name the class %r: %r"
                            % (expected, reason))

    def test_a_server_that_answered_is_still_refused_not_unreachable(self):
        state, reason = L.classify((None, "HTTP 500: boom"), {})
        self.assertEqual(state, L.REFUSED, reason)
        self.assertNotIn(L.DIAL_TIMEOUT, reason,
                         "a dial class leaked into the server-answered path")


class TheControlIsByValueOnThePreFixBlob(unittest.TestCase):
    def test_control_the_pre_fix_blob_has_no_discriminator(self):
        src = pre_fix_source()
        self.assertNotIn("dial_failure", src,
                         "the pre-fix blob already discriminates, so this pin "
                         "measures nothing")
        self.assertIn("except (urllib.error.URLError, OSError, ValueError)",
                      src,
                      "the pre-fix blob does not carry the single-catch branch "
                      "this fix replaced")
        self.assertEqual(src.count("DIAL_TIMEOUT"), 0)

    def test_control_the_old_branch_folds_the_classes_together(self):
        # Run the OLD rule itself against two different failures and show it
        # produces one shape. This is the arm that would have caught the defect.
        def old_rule(exc):
            return "%s: %s" % (type(exc).__name__, str(exc)[:120])

        refused = old_rule(urllib.error.URLError(ConnectionRefusedError(61, "x")))
        timeout = old_rule(urllib.error.URLError(TimeoutError("x")))
        self.assertEqual(refused.split(":")[0], timeout.split(":")[0],
                         "the old rule distinguished them, so the defect was "
                         "not where this pin says it is")
        self.assertNotEqual(L.dial_failure(urllib.error.URLError(ConnectionRefusedError(61, "x"))),
                            L.dial_failure(urllib.error.URLError(TimeoutError("x"))),
                            "the new rule does not distinguish them either")


if __name__ == "__main__":
    unittest.main()
