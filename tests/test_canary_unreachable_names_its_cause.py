"""One word for three connection failures with opposite remedies.

THE MEASURED DEFECT
-------------------
`vllm_canary.run_one` caught every connection failure with

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"status": "unreachable", "detail": str(exc)[:400], ...}

and the summary printed `state` -- the flat word -- for every non-measured row:

    print("  %-20s %-8s run%d  UNMEASURED %s" % (..., state))

MEASURED 2026-12-04 with the 5080 stopped, driving `run_one` directly:

    refused port       status=unreachable
                       detail='<urlopen error [WinError 10061] No connection
                               could be made ...>'
    unresolvable host  status=unreachable
                       detail='<urlopen error [Errno 11001] getaddrinfo failed>'

Both printed as exactly `UNMEASURED unreachable`. The true cause WAS in `detail`,
which the summary never printed -- so the fact was captured and then not shown,
which is the same reading an operator gets from a fact never captured at all.

WHY THE REMEDIES ARE OPPOSITE
-----------------------------
    connection_refused  the daemon is not running  -> start it
    dns_resolution_failed  the NAME is wrong       -> fix the address; restarting
                                                      anything cannot help
    connect_timed_out   route or load              -> check the path first

Telling someone to restart a daemon whose hostname is misspelled wastes the run
and leaves the real fault in place. This is the exact collapse
`vllm_metrics_history.failure_cause` was written to remove from the sampler next
door (commit da43b23); the canary was left behind.

WHAT CHANGED, AND WHAT DELIBERATELY DID NOT
-------------------------------------------
`status` keeps the string `unreachable`, because every stored record and every
consumer already speaks it -- renaming it would break the append-only history
this tool's drift comparison reads. A new `cause` field carries the distinction,
and the summary line states it as `unreachable (connection_refused)`.

A record with NO `cause` -- every fixture and every replay predating this field
-- prints the bare word exactly as before. Absent is not "unknown cause"; it is
"this status has no sub-cause", and inventing one would be the same defect
inverted.

NEGATIVE CONTROL is by value on blob 894c3955: the pre-fix module is materialised
and driven against the same two endpoints, and must (a) produce an identical
`status` for both and (b) carry no `cause` key at all.
"""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMS = ROOT / "comms-lane"
PRE_FIX_BLOB = "894c395507bc354950940acc42f71b691b2b9745"

sys.path.insert(0, str(COMMS))

import vllm_canary as canary  # noqa: E402

#: Two endpoints whose failures are genuinely different: port 9 has nothing
#: listening (refused), and `.invalid` is reserved by RFC 2606 so it can never
#: resolve. A timeout is deliberately NOT faked here -- a real one costs a
#: 3-second socket wait and is exercised by the unit table below instead.
REFUSED_URL = "http://127.0.0.1:9"
UNRESOLVABLE_URL = "http://no-such-host.invalid:8000"


def _load_pre_fix():
    proc = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB],
        cwd=str(ROOT), capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "cannot read pre-fix blob %s: %s"
            % (PRE_FIX_BLOB, proc.stderr.decode("utf-8", "replace")[:200]))
    src = proc.stdout.decode("utf-8")
    if "def run_one(" not in src:
        raise AssertionError(
            "blob %s holds no run_one(); it is not the module under test"
            % PRE_FIX_BLOB)
    spec = importlib.util.spec_from_loader("pre_fix_canary", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__name__"] = "pre_fix_canary"
    exec(compile(src, "<pre-fix canary>", "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------
# THE FIX ARMS
# ---------------------------------------------------------------------------


class ADistinctFailureIsNotOneWord(unittest.TestCase):
    def test_refused_and_unresolvable_get_different_causes(self):
        refused = canary.run_one(REFUSED_URL, "m", "hi", {}, None, 3.0)
        dns = canary.run_one(UNRESOLVABLE_URL, "m", "hi", {}, None, 3.0)

        self.assertEqual(refused["status"], "unreachable")
        self.assertEqual(dns["status"], "unreachable")
        self.assertEqual(refused["cause"], "connection_refused")
        self.assertEqual(dns["cause"], "dns_resolution_failed")
        self.assertNotEqual(
            refused["cause"], dns["cause"],
            "two failures whose fixes are mutually exclusive still carry one "
            "cause -- start-the-daemon and wrong-hostname are not the same act")

    def test_the_summary_line_states_the_cause(self):
        refused = canary.run_one(REFUSED_URL, "m", "hi", {}, None, 3.0)
        self.assertEqual(canary._stated(refused),
                         "unreachable (connection_refused)")

    def test_the_cause_table_names_the_causes_it_claims(self):
        """A lookup table nobody can resolve is a comment with punctuation."""
        import socket
        import urllib.error

        cases = [
            (urllib.error.URLError(ConnectionRefusedError(10061, "refused")),
             "connection_refused"),
            (urllib.error.URLError(ConnectionResetError(10054, "reset")),
             "connection_reset"),
            (urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
             "dns_resolution_failed"),
            (urllib.error.URLError(TimeoutError("timed out")),
             "connect_timed_out"),
            (urllib.error.URLError(socket.timeout("timed out")),
             "connect_timed_out"),
        ]
        for exc, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(canary.connect_cause(exc), expected)


# ---------------------------------------------------------------------------
# CONTROLS: green on BOTH trees -- they stop the fix over-reaching
# ---------------------------------------------------------------------------


class TheFixDidNotRenameWhatAlreadyWorked(unittest.TestCase):
    def test_status_string_is_unchanged(self):
        """The append-only history is keyed on `status`; it must not move."""
        refused = canary.run_one(REFUSED_URL, "m", "hi", {}, None, 3.0)
        self.assertEqual(refused["status"], "unreachable")
        self.assertIn("detail", refused, "detail must survive the change")

    def test_a_record_without_a_cause_renders_the_bare_word(self):
        """Every fixture and replay predating this field must read as before."""
        self.assertEqual(canary._stated({"status": "unreachable"}),
                         "unreachable")
        self.assertEqual(canary._stated({"status": "measured"}), "measured")

    def test_an_unknown_inner_type_is_named_not_folded(self):
        """An unrecognised failure reports itself rather than borrowing a cause."""
        class WeirdError(Exception):
            pass

        import urllib.error

        self.assertEqual(
            canary.connect_cause(urllib.error.URLError(WeirdError("odd"))),
            "WeirdError")


# ---------------------------------------------------------------------------
# THE NEGATIVE CONTROL -- by value, on the pre-fix source
# ---------------------------------------------------------------------------


class ThePreFixModuleIndeedCollapsedThem(unittest.TestCase):
    """Without this, the arms above could pass vacuously."""

    def test_pre_fix_blob_is_a_blob_object(self):
        proc = subprocess.run(
            ["git", "cat-file", "-t", PRE_FIX_BLOB],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        self.assertEqual(proc.returncode, 0,
                         "pre-fix %s is not addressable: %s"
                         % (PRE_FIX_BLOB, proc.stderr.strip()[:200]))
        self.assertEqual(proc.stdout.strip(), "blob",
                         "PRE_FIX_BLOB must be a blob sha, never a commit")

    def test_pre_fix_carries_no_cause_for_either_failure(self):
        module = _load_pre_fix()
        for label, url in (("refused", REFUSED_URL),
                           ("unresolvable", UNRESOLVABLE_URL)):
            with self.subTest(cause=label):
                record = module.run_one(url, "m", "hi", {}, None, 3.0)
                self.assertEqual(record["status"], "unreachable")
                self.assertNotIn(
                    "cause", record,
                    "the pre-fix record already carried a cause for the %s "
                    "failure -- if so, these arms prove nothing" % label)

    def test_pre_fix_gives_both_failures_the_identical_record(self):
        """The defect itself, stated as an assertion."""
        module = _load_pre_fix()
        refused = module.run_one(REFUSED_URL, "m", "hi", {}, None, 3.0)
        dns = module.run_one(UNRESOLVABLE_URL, "m", "hi", {}, None, 3.0)
        self.assertEqual(
            refused["status"], dns["status"],
            "the pre-fix module distinguished the two failures at the STATUS "
            "level, so the collapse this change removes did not exist")


if __name__ == "__main__":
    unittest.main()
