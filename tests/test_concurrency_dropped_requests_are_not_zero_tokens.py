"""A dropped request was summed as zero tokens under a label naming the full set.

`concurrency()` in `bench/speed_sweep.py` publishes `conc4_aggregate_tps`, the
aggregate throughput of four requests in flight — the only honest test of
`--slots`. The first version recorded a failed request as `{"ctok": 0}` and
summed whatever came back, so the published number was computed over a PARTIAL
population while the label still said four.

MEASURED 2026-12-10 on the pre-fix blob `c104b489`, by executing the blob's own
`concurrency()` with a `call()` that raises on two of the four threads:

    published  {'reqs': 4, 'tokens': 512, 'aggregate_tps': <tokens/wall>}
    the two failures were written under 'err' and NOTHING in the file read 'err'

Two ways to be wrong live in that line, and the receipt showed neither: the
tokens were half a run's, and `reqs: 4` said four answered. A lane that dropped
half its requests was indistinguishable from a lane that served them slowly —
which is the same shape as `30dbc96` one lane over, where a FAILED probe
rendered as a lane that answered with nothing.

WHAT IS PINNED HERE. When every request answers, the aggregate is published as
before. When any request fails, `aggregate_tps` is None and the failure is
stated in its own field, so "this lane dropped requests" can never read as a
throughput figure and a zero-answer run can never render like a full one.

The control is BY VALUE on the real pre-fix blob: the old source is fetched from
git at `PREFIX_BLOB` and executed, and it must reproduce the collapsed reading.
A pin whose control cannot show the old behaviour is testing the fixture.
"""

import io
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))

import speed_sweep as S  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PREFIX_BLOB = "c104b48975a8fecbcb31833ebcd4d03f7a3c2b9d"


def _prefix_concurrency():
    """The pre-fix `concurrency()` executed from its own blob, or None."""
    try:
        raw = subprocess.run(
            ["git", "cat-file", "blob", PREFIX_BLOB],
            cwd=str(REPO), capture_output=True, check=True,
        ).stdout
    except Exception:
        return None
    src = raw.decode("utf-8", "replace")
    m = re.search(r"^def concurrency\(.*?\n(?=^VARIANTS)", src, re.S | re.M)
    if not m:
        return None
    ns = {"time": time}
    exec(m.group(0).replace("def concurrency", "def _conc"), ns)  # noqa: S102
    return ns["_conc"]


def _swallow(record):
    """Swap the module's `call` for the duration of one measurement."""
    def deco(fn):
        def wrapper(*a, **k):
            saved = S.call
            S.call = record
            try:
                return fn(*a, **k)
            finally:
                S.call = saved
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper
    return deco


def _fails_on(*which):
    state = {"n": 0}

    def call(prompt, mt):
        state["n"] += 1
        if state["n"] in which:
            raise RuntimeError("lane returned 500: gateway timeout")
        return {"wall": 1.0, "ptok": 10, "ctok": 256, "decode_tps": 200.0}
    return call


def _all_ok(prompt, mt):
    return {"wall": 1.0, "ptok": 10, "ctok": 256, "decode_tps": 200.0}


class ADroppedRequestIsNotAZeroTokenRequest(unittest.TestCase):

    @_swallow(_all_ok)
    def test_a_full_run_still_publishes_an_aggregate(self):
        """The fix must not silence the number that is real."""
        r = S.concurrency("x", 4, 128)
        self.assertEqual(r["ok"], 4, r)
        self.assertEqual(r["failed"], 0, r)
        self.assertEqual(r["tokens"], 1024, r)
        self.assertIsNotNone(r["aggregate_tps"], r)
        self.assertGreater(r["aggregate_tps"], 0, r)

    @_swallow(_fails_on(2, 3))
    def test_a_partial_run_publishes_no_aggregate(self):
        """THE GUARD. Half the population must not be published as the whole."""
        r = S.concurrency("x", 4, 128)
        self.assertIsNone(
            r["aggregate_tps"],
            "half the requests failed and an aggregate was still published: %r" % (r,))
        self.assertEqual(r["ok"], 2, r)
        self.assertEqual(r["failed"], 2, r)

    @_swallow(_fails_on(1, 2, 3, 4))
    def test_a_run_where_nothing_answered_is_not_a_fast_lane(self):
        """Zero answers used to give an aggregate of zero, which reads as slow."""
        r = S.concurrency("x", 4, 128)
        self.assertIsNone(r["aggregate_tps"], r)
        self.assertEqual(r["ok"], 0, r)
        self.assertEqual(r["failed"], 4, r)
        self.assertEqual(r["tokens"], 0, r)

    @_swallow(_fails_on(2, 3))
    def test_the_failure_is_stated_rather_than_merely_absent(self):
        """A None aggregate alone cannot say why; the cause is published."""
        r = S.concurrency("x", 4, 128)
        self.assertTrue(r["errors"], r)
        self.assertIn("gateway timeout", r["errors"][0], r)

    @_swallow(_fails_on(2))
    def test_one_failure_out_of_four_is_not_a_full_population(self):
        """Asymmetric arms matter: 3 of 4 is still a partial population."""
        r = S.concurrency("x", 4, 128)
        self.assertEqual(r["failed"], 1, r)
        self.assertIsNone(r["aggregate_tps"], r)

    def test_the_two_readings_do_not_render_identically(self):
        """A partial run and a full run must be distinguishable on the receipt."""
        with_full = S.concurrency.__wrapped__ if hasattr(S.concurrency, "__wrapped__") else None
        saved = S.call
        try:
            S.call = _all_ok
            full = S.concurrency("x", 4, 128)
            S.call = _fails_on(2, 3)
            partial = S.concurrency("x", 4, 128)
        finally:
            S.call = saved
        self.assertNotEqual(
            (full["aggregate_tps"], full["failed"]),
            (partial["aggregate_tps"], partial["failed"]),
            "a full run and a half-failed run rendered the same numbers",
        )
        self.assertEqual(full["reqs"], partial["reqs"], "the fixture changed size")


class TheReceiptCarriesThePopulation(unittest.TestCase):

    def test_the_sweep_publishes_ok_and_failed_beside_the_aggregate(self):
        """Guarding the guard: the receipt line must carry the counts."""
        src = (BENCH / "speed_sweep.py").read_text(encoding="utf-8")
        self.assertIn('"conc4_ok"', src,
                      "the receipt does not publish how many requests answered")
        self.assertIn('"conc4_failed"', src,
                      "the receipt does not publish how many requests failed")

    def test_no_aggregate_is_computed_over_partial_tokens(self):
        """Reading the source: the sum must be over OK requests only."""
        src = (BENCH / "speed_sweep.py").read_text(encoding="utf-8")
        body = re.search(r"^def concurrency\(.*?\n(?=^VARIANTS)", src, re.S | re.M)
        self.assertIsNotNone(body, "concurrency() is gone; this pin is measuring nothing")
        code = body.group(0)
        self.assertIn("failed == 0", code,
                      "the aggregate is not gated on every request having answered")


class ControlThePreFixBlobCollapsedIt(unittest.TestCase):
    """BY VALUE: the old code must reproduce the reading this pin forbids."""

    def test_control_the_pre_fix_blob_published_an_aggregate_over_two_of_four(self):
        pre = _prefix_concurrency()
        if pre is None:
            self.skipTest("pre-fix blob %s unavailable" % PREFIX_BLOB[:8])
        calls = {"n": 0}

        def call(prompt, mt):
            calls["n"] += 1
            if calls["n"] in (2, 3):
                raise RuntimeError("lane returned 500")
            return {"wall": 1.0, "ptok": 10, "ctok": 256, "decode_tps": 200.0}

        pre.__globals__["call"] = call
        r = pre("x", 4, 128)
        self.assertIsNotNone(
            r["aggregate_tps"],
            "the pre-fix blob refused to publish an aggregate, so this pin's "
            "premise is wrong and it is testing the fixture: %r" % (r,))
        self.assertEqual(r["reqs"], 4, r)
        self.assertNotIn("failed", r,
                         "the pre-fix blob stated its failures; it did not")
        self.assertEqual(r["tokens"], 512, r)

    def test_control_the_pre_fix_blob_had_no_ok_or_failed_field(self):
        pre = _prefix_concurrency()
        if pre is None:
            self.skipTest("pre-fix blob %s unavailable" % PREFIX_BLOB[:8])
        pre.__globals__["call"] = _all_ok
        r = pre("x", 4, 128)
        self.assertNotIn("ok", r, "the pre-fix blob already counted answers")
        self.assertNotIn("failed", r, "the pre-fix blob already counted failures")


if __name__ == "__main__":
    unittest.main()
