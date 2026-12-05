"""The owner's own "keep it off" instruction reached the hourly report as an outage.

THE MEASURED DEFECT
-------------------
`shape.SHAPE_NOT_LANES` records three hosts the owner has taken out of service,
with their words attached. `fleet_probe.not_lane_reason()` reads it. The two
instruments that run on a schedule did NOT, so both published a connection
failure for an endpoint the owner had deliberately stopped:

    MEASURED 2026-12-13 on DESKTOP-V52NF2O, 5080 stopped by the owner's own
    instruction ("clear off the 5080 for testing and don't let vllm auto come
    back"), with the table entry live in shape.py:

        vllm_canary.py           measured 0 / unmeasured 12 / tagged 0
                                 every row  unreachable (connection_refused)
        vllm_metrics_history.py  sampled 0, unreachable 2
                                 2.0s UNREACHABLE (connection_refused)

    Not one line said the endpoint was DOWN ON PURPOSE. And
    `connection_refused` is the identical word a CRASHED daemon produces, while
    the two remedies are opposite:

        crashed daemon        -> start it
        declared offline      -> start NOTHING; the owner is using the card

An operator reading either instrument was pointed at the expensive direction:
restart a service that was killed mid-bench, which is exactly the failure
`SHAPE_NOT_LANES` exists to prevent.

WHY IT SURVIVED
---------------
The canary and the sampler each had a careful cause vocabulary -- `connect_cause`
and `failure_cause` were both written to split one word into its members. Those
fixes distinguished six ways of FAILING TO CONNECT from each other. None of them
could report "this host was never supposed to answer", because that fact lives
in a different table and no code path joined the two.

WHAT CHANGED
------------
`shape.declared_offline_reason(url)` reads the table (never copies it, for the
reason fleet_probe states: a second copy drifts). Both instruments consult it and
print, when the host is declared and nothing measured:

    DECLARED OFFLINE (not a fault, do not restart): <the owner's reason>

and, when the host is declared but DID answer -- both facts true, and a reader
needs both:

    [!] this endpoint is DECLARED OFFLINE yet N ... -- it was started against
        the exclusion

WHAT DID NOT CHANGE. Every existing status string and cause name. `unreachable`,
`connection_refused`, `measured 0 / unmeasured 12`, `sampled 0` all still print.
This adds a sentence; it removes no measurement. A run with no connection failure
prints exactly what it printed before.

ONE REAL BUG IN MY OWN FIRST CUT, caught by running it: the lookup compared the
URL literally, and the table is keyed by ORIGIN. The canary dials
`http://127.0.0.1:8000` and named the stop on its first run; the sampler dials
`http://127.0.0.1:8000/metrics`, compared unequal, and still printed the bare
`connection_refused`. The same run proved it -- `sampled 0, unreachable 2` with no
DECLARED line beside the canary's. `_origin()` now compares scheme://host:port.
A path is a route on a host, not a different host.
"""

import contextlib
import importlib.util
import io
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMS = ROOT / "comms-lane"

#: Pre-fix blobs as LITERALS, never `HEAD~1` (a revision expression moves).
PRE_FIX_SHAPE = "6285584bb673a7b2ead7ba1637a9c98c7d639c84"
PRE_FIX_CANARY = "f3e02022f57990acb377f19c2755b17ef71fb036"

sys.path.insert(0, str(COMMS))

import shape  # noqa: E402
import vllm_canary as canary  # noqa: E402
import vllm_metrics_history as metrics  # noqa: E402

#: The stopped 5080 -- the entry this whole file is about.
DECLARED = "http://127.0.0.1:8000"
#: The live nous portal: a host that is NOT in the table.
UNDECLARED = "http://127.0.0.1:8099"


def _blob(sha):
    proc = subprocess.run(["git", "cat-file", "blob", sha],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0:
        raise unittest.SkipTest(
            "cannot read pinned blob %s: %s"
            % (sha, proc.stderr.decode("utf-8", "replace")[:200]))
    return proc.stdout.decode("utf-8")


def _load_pinned(sha, name):
    src = _blob(sha)
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__name__"] = name
    exec(compile(src, "<pinned %s>" % name, "exec"), module.__dict__)
    return module


def _run_main(module, argv):
    """Drive a real main() and return (rc, stdout). Never raises on failure."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = module.main(argv)
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# THE LOOKUP
# ---------------------------------------------------------------------------


class TheTableIsReadNotCopied(unittest.TestCase):
    def test_the_stopped_5080_is_declared_offline_with_the_owners_words(self):
        reason = shape.declared_offline_reason(DECLARED)
        self.assertIsNotNone(reason, "the 5080's exclusion entry was not read")
        self.assertIn("OWNER", reason.upper())
        self.assertIn("STOPPED", reason.upper())

    def test_the_lookup_is_by_origin_so_a_metrics_path_still_matches(self):
        """THE BUG MY FIRST CUT SHIPPED. The sampler dials `/metrics`."""
        for url in (DECLARED, DECLARED + "/", DECLARED + "/metrics"):
            self.assertIsNotNone(
                shape.declared_offline_reason(url),
                "%r is the same host as %r and must match it" % (url, DECLARED))

    def test_control_a_host_not_in_the_table_is_not_declared_offline(self):
        """Without this, every host would print "do not restart"."""
        self.assertIsNone(shape.declared_offline_reason(UNDECLARED))
        self.assertIsNone(shape.declared_offline_reason(UNDECLARED + "/metrics"))

    def test_control_an_empty_url_is_not_a_match(self):
        self.assertIsNone(shape.declared_offline_reason(""))
        self.assertIsNone(shape.declared_offline_reason(None))

    def test_control_removing_the_entry_stops_the_claim(self):
        """The guard is data-driven: the owner un-excluding a host must work.

        Asserted on the FUNCTION against a mutated table, so it cannot pass by
        the entry being hardcoded somewhere else.
        """
        saved = dict(shape.SHAPE_NOT_LANES)
        try:
            shape.SHAPE_NOT_LANES.pop(DECLARED, None)
            self.assertIsNone(shape.declared_offline_reason(DECLARED))
        finally:
            shape.SHAPE_NOT_LANES.clear()
            shape.SHAPE_NOT_LANES.update(saved)
        self.assertIsNotNone(shape.declared_offline_reason(DECLARED))


# ---------------------------------------------------------------------------
# THE TWO SURFACES
# ---------------------------------------------------------------------------


class TheCanaryNamesTheDeclaredStop(unittest.TestCase):
    def _run(self):
        return _run_main(canary, [
            "--model", "m", "--base-url", DECLARED, "--concurrency", "1",
            "--timeout", "2", "--jsonl", ""])

    def test_it_prints_the_declared_stop_beside_zero_measured(self):
        rc, out = self._run()
        self.assertIn("measured   0", out, out)
        self.assertIn("DECLARED OFFLINE", out,
                      "the owner's stop was not named; output was:\n%s" % out)
        self.assertIn("not a fault, do not restart", out.lower())

    def test_control_it_still_reports_the_connection_cause(self):
        """The declared sentence is an ADDITION, not a replacement.

        THE SUBJECT IS THE CAUSE LINE, NOT ONE MEMBER OF IT. An earlier draft
        asserted the literal word `connection_refused` and went red on a correct
        run: with no listener on :8000 the box reported `connect_timed_out`
        (2.02 s, the firewall dropping rather than refusing). Which member
        appears depends on host state, so pinning one would make this arm a
        test of the machine's network stack rather than of the fix.
        """
        _rc, out = self._run()
        self.assertRegex(
            out, r"unreachable \(\w+\)",
            "the measured connection cause was lost; output was:\n%s" % out)

    def test_control_an_undeclared_host_is_not_called_a_declared_stop(self):
        _rc, out = _run_main(canary, [
            "--model", "m", "--base-url", "http://127.0.0.1:9",
            "--concurrency", "1", "--timeout", "2", "--jsonl", ""])
        self.assertIn("measured   0", out, "fixture did not fail as intended")
        self.assertNotIn("DECLARED OFFLINE", out,
                         "a host outside the table was called deliberately "
                         "stopped:\n%s" % out)


class TheSamplerNamesTheDeclaredStop(unittest.TestCase):
    def _run(self):
        return _run_main(metrics, [
            "--metrics-url", DECLARED + "/metrics", "--samples", "1",
            "--interval", "1", "--timeout", "2",
            "--out", "C:/testingtemp/pin-metrics-out.jsonl"])

    def test_it_prints_the_declared_stop_beside_zero_sampled(self):
        _rc, out = self._run()
        self.assertIn("sampled 0", out, out)
        self.assertIn("DECLARED OFFLINE", out,
                      "the sampler did not name the owner's stop:\n%s" % out)

    def test_control_it_still_says_the_window_was_unmeasured(self):
        _rc, out = self._run()
        self.assertIn("UNMEASURED", out,
                      "an unread window must still be labelled:\n%s" % out)


# ---------------------------------------------------------------------------
# NEGATIVE CONTROL BY VALUE
# ---------------------------------------------------------------------------


class ThePreFixCouldNotSayIt(unittest.TestCase):
    """Both arms must fail on the pre-fix code, or the fix is not load-bearing."""

    def test_the_pre_fix_shape_has_no_such_lookup(self):
        pre = _load_pinned(PRE_FIX_SHAPE, "pinned_shape_pre")
        self.assertFalse(
            hasattr(pre, "declared_offline_reason"),
            "blob %s already carries the helper, so it is not the pre-fix "
            "source" % PRE_FIX_SHAPE)
        # The table itself WAS there -- that is the point: the fact existed and
        # no scheduled instrument read it.
        self.assertIn(DECLARED, getattr(pre, "SHAPE_NOT_LANES", {}))

    def test_the_pre_fix_canary_prints_no_declared_line(self):
        pre = _load_pinned(PRE_FIX_CANARY, "pinned_canary_pre")
        # The pre-fix module imports `shape` lazily by path; give it the LIVE
        # table so the only difference measured is the missing code path.
        rc, out = _run_main(pre, [
            "--model", "m", "--base-url", DECLARED, "--concurrency", "1",
            "--timeout", "2", "--jsonl", ""])
        self.assertIn("measured   0", out,
                      "the control did not reach the refusing path:\n%s" % out)
        self.assertNotIn(
            "DECLARED OFFLINE", out,
            "the pinned pre-fix blob already names the declared stop, so this "
            "arm measures nothing:\n%s" % out)


if __name__ == "__main__":
    unittest.main()
