"""The lane-state doc's served model and :18452 status are measurements, not memory.

WHY THIS EXISTS
---------------
docs/lane-state-20261223.md has now carried the same class of defect three times:
a figure or a status recorded once, then contradicted by the card a week later
while the sentence stayed. The two this pin covers were measured false on
2026-12-14:

  1. The doc names `qwen4-35b-a3b-darkfrost-3090` at 131,072 ctx as what answers
     on the 3090's :18451. Measured 3/3 samples: the id is
     `qwen4-35b-a3b-gsq-iq3xxs-3090-spec4` at 262,144 ctx. A different
     quantisation AND double the context -- so every capacity claim attached to
     the old id describes a lane that no longer exists.

  2. The doc records :18452 as refused / "nothing bound". Measured 3/3: HTTP 401
     authentication_error. Earlier the same port read http=000 rc=7 because the
     forward was DOWN. A table that can only say "refused" cannot distinguish a
     dead forward from a live forward that wants a key, and those have opposite
     remedies.

WHAT THIS PINS, AND WHAT IT DELIBERATELY DOES NOT
-------------------------------------------------
It pins the SHAPE of the correction, not a live reading: it must not call the
network, because a test that dials a card fails when the card is asleep and then
teaches everyone to ignore it. What it checks is that the correction exists, that
it names BOTH contradicted claims, that it states the mechanism (the id must be
read from /v1/models per run), and that it records the throughput attempt as NOT
CLAIMED rather than converting a negative rate into a number.

The negative control runs the same predicates over the pre-fix blob, which must
fail all of them -- otherwise these arms measure nothing.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lane-state-20261223.md"

# The pre-fix blob: the doc as committed before this correction.
PRE_FIX_BLOB = "42f56921"

CORRECTION_HEADING = "## CORRECTION, 2026-12-14"
WRONG_MODEL = "qwen4-35b-a3b-darkfrost-3090"
SERVED_MODEL = "qwen4-35b-a3b-gsq-iq3xxs-3090-spec4"


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def correction_body(text: str) -> str:
    idx = text.index(CORRECTION_HEADING)
    return text[idx:]


def pre_fix_text() -> str:
    proc = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, "pre-fix blob %r does not resolve" % PRE_FIX_BLOB
    return proc.stdout


class TheServedModelDriftIsRecorded(unittest.TestCase):
    def test_the_correction_names_the_id_that_actually_answers(self):
        body = squash(correction_body(read(DOC)))
        self.assertIn(SERVED_MODEL, body)

    def test_the_correction_names_the_id_it_contradicts(self):
        body = squash(correction_body(read(DOC)))
        self.assertIn(WRONG_MODEL, body)

    def test_the_correction_states_the_context_change(self):
        body = squash(correction_body(read(DOC)))
        self.assertIn("262,144", body)
        self.assertIn("131,072", body)

    def test_the_correction_states_the_mechanism_not_just_the_value(self):
        """A corrected number rots the same way the old one did.

        The durable rule is: read the id from /v1/models per run. Without it the
        next reader copies this table's value forward and we are here again.
        """
        body = squash(correction_body(read(DOC)))
        self.assertIn("/v1/models", body)
        self.assertRegex(body, r"(?i)never\s+carried\s+forward|per run")


class TheRefusalIsDistinguishedFromAMissingForward(unittest.TestCase):
    def test_the_correction_records_the_401(self):
        body = squash(correction_body(read(DOC)))
        self.assertIn("401", body)
        self.assertIn("authentication_error", body)

    def test_the_correction_says_the_two_diagnoses_are_opposite(self):
        body = squash(correction_body(read(DOC)))
        self.assertRegex(body, r"(?i)opposite|down from a live")


class TheNegativeRateIsNotBanked(unittest.TestCase):
    """A negative decode rate is queueing, not a measurement."""

    def test_throughput_is_recorded_as_not_claimed(self):
        body = squash(correction_body(read(DOC)))
        self.assertRegex(body, r"(?i)NOT CLAIMED|not claimed")

    def test_the_negative_rate_and_both_arm_means_are_stated(self):
        body = squash(correction_body(read(DOC)))
        for token in ("-20.80", "28.284", "19.051"):
            self.assertIn(token, body, "the measurement that produced no rate "
                                        "must stay legible: %r missing" % token)

    def test_the_sample_scatter_is_stated_so_the_null_is_auditable(self):
        body = squash(correction_body(read(DOC)))
        self.assertIn("49.033", body)
        self.assertIn("1.372", body)


class TheControlFailsOnThePreFixBlob(unittest.TestCase):
    """By value, on the blob -- not by stash, which would measure the fix."""

    def test_pre_fix_lacks_the_correction_entirely(self):
        self.assertNotIn(CORRECTION_HEADING, pre_fix_text())

    def test_pre_fix_carries_the_wrong_id_as_current(self):
        text = squash(pre_fix_text())
        self.assertIn(WRONG_MODEL, text)
        self.assertNotIn(SERVED_MODEL, text)

    def test_pre_fix_cannot_distinguish_401_from_a_refused_port(self):
        """The pre-fix doc must not ALREADY make this distinction anywhere.

        FIRST VERSION OF THIS ARM ASSERTED `"authentication_error" not in
        pre_fix_text()` AND FAILED -- correctly. The pre-fix blob carries that
        string already, from the 2026-12-13 section recording that the 5090's
        `:18451` demands a key. So the token proves nothing about `:18452`, and
        an arm asserting its global absence would have been red forever.

        What must be absent is the LINK between the two: pre-fix, `:18452` is
        recorded as refused with `rc 7` (forward down) and nothing connects that
        row to a 401. The arm asserts the pre-fix text records `:18452` as rc 7
        and does not state a 401 for it, which is the actual pre-fix state.
        """
        text = squash(pre_fix_text())
        self.assertIn("18452", text)
        self.assertRegex(
            text,
            r"18452[^|]*\|[^|]*\|\s*\*\*7\*\*",
            "pre-fix should record :18452 as curl rc 7 (forward down)",
        )
        self.assertNotIn(
            "`:18452` answers **HTTP 401**",
            text,
            "pre-fix must not already state the 401 for :18452",
        )
