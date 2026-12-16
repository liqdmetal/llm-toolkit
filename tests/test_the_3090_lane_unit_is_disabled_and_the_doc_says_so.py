"""THE 3090 LANE WAS DOWN AFTER A REBOOT BECAUSE ITS UNIT IS DISABLED, AND NO DOC SAID SO.

THE DEFECT, MEASURED 2026-12-16 02:45-02:50 UTC (local 19:45 CST, 2026-12-15).

Probed from the workstation and on both cards over ssh. The 3090's LLM lane
`strata-qwen4-3090.service` was **inactive (dead) and disabled** (preset:
disabled) 2 h 11 m after the host rebooted, and the card read 0 % util, 26 of
24,576 MiB. Nothing was bound to 18451 or 18453 (card-local curl http=000);
`:8090` (llama-server, defiant-vision.gguf) and `:8091` (stt-server.py) are
two non-lane tenants, and `:11434` returned http=000.

The lane-state doc's 2026-12-14 correction still said the 3090 `:18451` serves
`qwen4-35b-a3b-gsq-iq3xxs-3090-spec4` at 262,144 ctx. That was true when
measured and false now. The doc also recorded the 5090 lane as active+enabled;
that part still holds (`:18451` answers 200, `qwen4-35b-a3b-stock-cvec-4kxl`,
state idle). Now it carries a CORRECTION, 2026-12-16 section naming both.

Why this is a lane-shape defect and not a card failure: the unit's own
`Restart=always` only acts while the unit is active, and `disabled` means the
reboot leaves it down while nothing on the box brings it back. The remedy is
one call on the 3090 (`systemctl enable --now strata-qwen4-3090.service`),
staged for the owner as review-a9cb6844 and NOT run this turn.

WHAT THIS PINS, AND WHAT IT DELIBERATELY DOES NOT
-------------------------------------------------
The shape of the correction only, not a live reading: a test that dials a card
fails when the card is asleep and teaches everyone to ignore it. The arms check
that the correction exists, names the unit and its disabled state, the measured
card reading, the remedy, and the 5090 side of the same probe. The negative
control runs over the pre-fix blob 871559ba and must fail the same predicates --
otherwise these arms measure nothing.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lane-state-20261223.md"

# The lane-state doc as committed before this correction.
PRE_FIX_BLOB = "871559baf3dd52bed4e12ae517033b3b74495a35"

HEADING = "## CORRECTION, 2026-12-16"
UNIT = "strata-qwen4-3090.service"


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def body(text: str) -> str:
    idx = text.find(HEADING)
    assert idx != -1, "correction heading missing"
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


class The3090UnitIsDisabledAndTheDocSaysSo(unittest.TestCase):

    def test_the_correction_names_the_unit_and_its_month_state(self):
        b = squash(body(read(DOC)))
        self.assertIn("2026-12-16", b)
        self.assertIn(UNIT, b)
        self.assertRegex(b, r"inactive \(dead\) and disabled")

    def test_the_correction_records_the_idle_card_and_the_empty_ports(self):
        b = squash(body(read(DOC)))
        for token in ("0 % util", "26 of 24,576 MiB", "18451 and 18453", "http=000"):
            self.assertIn(token, b, "missing measured token: %r" % token)

    def test_the_correction_names_the_two_non_lane_tenants(self):
        b = squash(body(read(DOC)))
        for token in ("8090", "8091", "defiant-vision.gguf", "stt-server.py", "11434"):
            self.assertIn(token, b, "missing: %r" % token)

    def test_the_correction_states_the_mechanism_and_the_remedy(self):
        b = squash(body(read(DOC)))
        self.assertIn("Restart=always", b)
        self.assertRegex(b, r"enable --now\s+" + re.escape(UNIT))
        self.assertIn("staged", b)
        self.assertRegex(b, r"(?i)not run this turn")

    def test_the_correction_records_the_5090_side_of_the_same_probe(self):
        b = squash(body(read(DOC)))
        self.assertIn("qwen4-35b-a3b-stock-cvec-4kxl", b)
        self.assertIn("strata-qwen4-1m.service", b)
        self.assertRegex(b, r"basalt-lane|llama-5090")

    def test_the_other_sections_still_pass_their_own_pin(self):
        """The 2026-12-14 correction this one sits after must remain intact."""
        full = squash(read(DOC))
        self.assertIn("## CORRECTION, 2026-12-14", full)
        self.assertIn("qwen4-35b-a3b-gsq-iq3xxs-3090-spec4", full)


class TheControlFailsOnThePreFixBlob(unittest.TestCase):

    def test_pre_fix_lacks_the_2026_12_16_correction(self):
        old = pre_fix_text()
        self.assertNotIn(HEADING, old)
        self.assertNotIn("inactive (dead) and disabled", old)
        self.assertNotIn("26 of 24,576 MiB", old)

    def test_pre_fix_states_the_3090_lane_as_serving(self):
        old = pre_fix_text()
        self.assertIn("qwen4-35b-a3b-gsq-iq3xxs-3090-spec4", old)
        self.assertRegex(squash(old), r"serves\s+\*\*`?qwen4-35b-a3b-gsq-iq3xxs-3090-spec4")

    def test_pre_fix_never_names_the_unit_or_its_disabled_state(self):
        old = pre_fix_text()
        self.assertNotIn(UNIT, old, "pre-fix already named the unit; the arm is vacuous")
        self.assertNotIn("disabled", old)


if __name__ == "__main__":
    unittest.main()
