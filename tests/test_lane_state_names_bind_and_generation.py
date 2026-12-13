"""A MODEL LIST IS NOT A WORKING LANE, AND A CARD IS NOT THE LAN.

THE DEFECT, MEASURED 2026-12-13 at 69a2836
------------------------------------------
`docs/lane-state-20261223.md` reported lane state as a table of TCP verdicts, and
the verdict it drew was "answers `/v1/models`". Two ways that is wrong, both
measured this run from Windows first and then on each card over ssh:

1. THE LANE THAT ANSWERS CANNOT GENERATE. The 3090's `:11434` lists `qwen3.5:27b`
   and `nomic-embed-text:latest` and returns 200 on `/v1/models`, and the same
   port returns `http=000` with an EMPTY BODY on `/api/generate`. Two non-lane
   tenants hold 16,854 + 7,174 MiB of its 24,576, so there is no room to load a
   model. Every row reading "answers `/v1/models`" was treated as a usable lane,
   and the one lane Windows can actually dial is the one that cannot produce a
   token. A model list is a claim about CONFIGURATION; generation is a claim
   about CAPACITY, and only the second one is the lane.

2. THE TWO UNREACHABLE LANES FAIL FOR OPPOSITE REASONS. Both cards run a lane the
   workstation cannot reach, and the remedy is different on each:

       5090   binds 127.0.0.1:18451   firewalld lists 18451/tcp   -> opens a port nothing binds
       3090   binds 0.0.0.0:18451     firewalld omits 18451       -> lane listens, firewall refuses

   A timeout cannot tell those apart, and the doc had no field for the bind
   address, so both collapsed into "not reachable from here". One is a firewall
   omission, the other a bind-scope mistake, and a reader would apply the wrong
   fix to whichever they picked up first.

3. A CARD-LOCAL CURL TO ITS OWN LAN ADDRESS IS NOT EVIDENCE OF REACHABILITY. On
   the 3090, `curl http://192.168.1.124:18451/v1/models` returns 200 FROM THE CARD
   while the identical address from Windows returns nothing. Traffic to a host's
   own address from that host routes internally and never crosses the INPUT
   chain. Reading that 200 as reachability would have closed the item on a false
   green -- the exact shape this repo keeps paying for.

WHAT IS PINNED, and each arm can fail:

  1. every lane row states a BIND ADDRESS and a FIREWALL verdict, because a
     single "reachable / not reachable" column cannot distinguish the two
     opposite failures above;
  2. the lane that lists models is stated to have failed generation, in the same
     passage, so "answers `/v1/models`" can never stand alone as a verdict;
  3. the card-local-curl trap is written down, so the next reader cannot take a
     local 200 as reachability;
  4. the one decode rate published this run carries its own drift beside it and
     the drift is small enough that the effect is a measurement -- and the
     WITHDRAWN 169.0 tok/s figure stays labelled withdrawn, so a null is not
     re-banked as a win.

NOT PINNED: that any figure equals a fresh run. Lane state changes between runs
(this very file carries an earlier CORRECTION for that reason), and a pin on the
live numbers would redden on the owner's next restart. The pin is on the SHAPE of
what must be stated, not on today's values.

CONTROL IS BY VALUE on the pre-fix blob `039888b2`, because the defect is an
ABSENCE -- no bind column, no generation check, no INPUT-chain sentence. No
historical blob carries those, so a "the pre-fix blob is red" control is the only
honest form, and the arms below assert each pre-fix absence before judging it.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lane-state-20261223.md"

#: The doc as it stood before this correction: the blob the absence was measured
#: on. NAMED, never `HEAD:`, because a control reading HEAD becomes a test of the
#: fixed tree the moment the fix lands.
PRE_FIX_BLOB = "039888b21be63e99eb36b99f8011827ea2e26367"

#: The two lanes Windows cannot reach, and the bind each one actually holds.
BINDS = {"5090": "127.0.0.1:18451", "3090": "0.0.0.0:18451"}


def read_doc(path: Path = DOC) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def pre_fix_doc() -> str:
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    assert out.returncode == 0, (
        "the pre-fix blob %r is not readable from this clone, so the control "
        "cannot run: %s" % (PRE_FIX_BLOB, out.stderr.decode("utf-8", "replace")))
    return out.stdout.decode("utf-8").replace("\r\n", "\n")


def near(text: str, anchor: str, needles, window: int = 400) -> list[str]:
    """Needles found within `window` chars of an anchor occurrence."""
    hits: list[str] = []
    for match in re.finditer(re.escape(anchor), text):
        lo = max(0, match.start() - window)
        hi = min(len(text), match.end() + window)
        chunk = text[lo:hi]
        hits.extend(n for n in needles if n in chunk)
    return sorted(set(hits))


class TheDocDistinguishesBindFromFirewall(unittest.TestCase):
    def setUp(self):
        self.text = read_doc()

    def test_every_unreachable_lane_states_the_bind_it_holds(self):
        """Arm 1: a bind address per card, so the two failures stay distinct."""
        for card, bind in BINDS.items():
            self.assertIn(
                bind, self.text,
                "%s is stated unreachable without the bind it actually holds "
                "(%r), so its failure cannot be told apart from the other "
                "card's -- one is a firewall omission, the other a bind-scope "
                "mistake, and they need opposite remedies" % (card, bind))

    def test_the_firewall_verdict_is_stated_beside_each_bind(self):
        """Arm 1b: the bind alone is half the pair; the other half is fw."""
        for card, bind in BINDS.items():
            found = near(self.text, bind, ("firewalld", "firewall", "INPUT"))
            self.assertNotEqual(
                found, [],
                "the bind %r for %s is stated with no firewall verdict near it, "
                "so a reader cannot tell whether the port was opened and not "
                "bound or bound and not opened" % (bind, card))

    def test_the_two_mismatches_are_named_as_opposite(self):
        """Arm 1c: the doc must say the two cards fail differently."""
        fired = near(self.text, "127.0.0.1:18451",
                     ("18451/tcp", "present", "nothing binds"))
        self.assertEqual(
            len(fired), 3,
            "the 5090's mismatch is not fully stated beside its bind: found %r. "
            "All three parts are needed -- the firewall HAS the port, nothing "
            "binds it -- because the remedy is to bind wider, not to open the "
            "firewall" % (fired,))
        bound = near(self.text, "0.0.0.0:18451", ("18451 absent", "refuses"))
        self.assertEqual(
            len(bound), 2,
            "the 3090's mismatch is not fully stated beside its bind: found "
            "%r. The remedy there is the OPPOSITE one -- the firewall refuses a "
            "port the lane already listens on" % (bound,))


class AModelListIsNotAWorkingLane(unittest.TestCase):
    def setUp(self):
        self.text = read_doc()

    def test_the_listing_lane_is_stated_to_have_failed_generation(self):
        """Arm 2: 200 on /v1/models may never stand alone as a verdict."""
        found = near(self.text, "11434", ("http=000", "cannot generate",
                                          "empty body"))
        self.assertNotEqual(
            found, [],
            "the port that lists models (11434) is described with no generation "
            "result near it. Listing models is a claim about CONFIGURATION; the "
            "lane is the capacity to produce a token, and this table has already "
            "mistaken one for the other once")

    def test_the_tenants_that_starve_it_are_named(self):
        """A 000 with no cause is a symptom; the cause is the VRAM holders."""
        found = near(self.text, "http=000", ("16,854", "7,174", "24,576",
                                             "tenants", "cannot generate"))
        self.assertGreaterEqual(
            len(found), 2,
            "the failed generation is stated without its cause; found %r. A "
            "lane reported dead with no cause sends the next reader to restart "
            "a process that is fine" % (found,))


class ACardLocalCurlIsNotTheLan(unittest.TestCase):
    def setUp(self):
        self.text = read_doc()

    def test_the_input_chain_trap_is_written_down(self):
        """Arm 3: the 200 a card gives itself is not reachability."""
        self.assertTrue(
            "INPUT chain" in self.text or "never crosses" in self.text,
            "the doc does not record that a card-local curl to its own LAN "
            "address bypasses the firewall's INPUT chain. Without that sentence "
            "the 3090's local 200 reads as reachable and the item closes on a "
            "false green")

    def test_the_false_green_is_stated_as_a_measured_pair(self):
        """Both halves of the contradiction must be on the page, with values."""
        self.assertIn("192.168.1.124:18451", self.text,
                      "the address that answers from the card is not named")
        found = near(self.text, "192.168.1.124:18451", ("200", "nothing",
                                                        "from Windows"))
        self.assertNotEqual(
            found, [],
            "the address is named without the contrast that makes it a trap "
            "(200 from the card, nothing from Windows)")


class APublishedRateCarriesItsDrift(unittest.TestCase):
    def setUp(self):
        self.text = read_doc()

    def test_the_published_rate_states_its_drift(self):
        """Arm 4: the number and the band it was taken in, together."""
        match = re.search(r"\*\*([0-9.]+) tok/s\*\*", self.text)
        self.assertIsNotNone(match, "no decode rate is published in this doc")
        rate = float(match.group(1))
        self.assertGreater(rate, 0.0)
        found = near(self.text, "%s tok/s" % match.group(1),
                     ("drift", "%", "DELTA"))
        self.assertNotEqual(
            found, [],
            "the rate %r is published with no drift or method beside it. An "
            "effect the same size as the arm's own drift is not a measurement"
            % rate)

    def test_the_effect_is_large_against_its_drift(self):
        """Arm 4b: the drift must be small, or the rate changes status."""
        drift = re.search(r"drift is\s*\n?\s*\*\*([0-9.]+) ms\*\*", self.text) \
            or re.search(r"drift is\s+([0-9.]+) ms", self.text)
        self.assertIsNotNone(drift,
                             "the published rate states no drift figure, so the "
                             "arm that keeps it honest cannot run")
        effect_ms = 1480.75
        ratio = float(drift.group(1)) / effect_ms
        self.assertLess(
            ratio, 0.10,
            "the drift is %.1f%% of the effect, so this rate is inside its own "
            "noise and must be withdrawn rather than published" % (ratio * 100))

    def test_the_withdrawn_figure_stays_withdrawn(self):
        """Counter-arm: a measured null must not be re-banked as a win."""
        self.assertIn("169.0", self.text,
                      "the withdrawn 169.0 tok/s figure is gone; removing it "
                      "loses the record that it was refused")
        found = near(self.text, "169.0", ("withdraw", "drift", "not"))
        self.assertNotEqual(
            found, [],
            "169.0 appears with no note that it was withdrawn against a 31,482 "
            "ms drift, so a reader could bank it as a real rate")


class TheControlIsByValueOnThePreFixDoc(unittest.TestCase):
    """Proves the arms above can FAIL on the document they were written for."""

    def setUp(self):
        self.old = pre_fix_doc()

    def test_control_the_pre_fix_doc_states_neither_bind(self):
        for bind in BINDS.values():
            self.assertNotIn(
                bind, self.old,
                "the pre-fix doc already names %r, so arm 1 was never exercised "
                "by this control" % bind)

    def test_control_the_pre_fix_doc_has_no_generation_result(self):
        self.assertNotIn(
            "http=000", self.old,
            "the pre-fix doc already records a generation failure, so arm 2's "
            "control tested nothing")
        self.assertEqual(
            near(self.old, "11434", ("cannot generate", "empty body")), [],
            "the pre-fix doc already pairs the model list with a generation "
            "result; the absence this pin closes is not in the blob it names")

    def test_control_the_pre_fix_doc_has_no_input_chain_sentence(self):
        self.assertNotIn(
            "INPUT chain", self.old,
            "the pre-fix doc already warns about the local-curl trap, so arm 3 "
            "was vacuous against it")
        self.assertNotIn("never crosses", self.old,
                         "the trap is already stated in the pre-fix blob")

    def test_control_the_pre_fix_doc_does_carry_the_false_verdict(self):
        """The defect must be PRESENT in the blob, not merely absent from it."""
        self.assertIn(
            "answers `/v1/models`", self.old,
            "the pre-fix doc does not state the verdict this pin corrects, so "
            "the control is aimed at the wrong revision")
        self.assertIn(
            "not reachable from here", self.old,
            "the pre-fix doc does not collapse the two unreachable lanes into "
            "one verdict, so arm 1 has no defect to fix")


if __name__ == "__main__":
    unittest.main()
