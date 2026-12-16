"""THE 3090 UNIT WAS ENABLED AND STILL DOES NOT SERVE: SELINUX DENIES ITS EXECUTABLE.

THE DEFECT, MEASURED 2026-12-16 06:26-06:36 UTC (the 3090's own clock 00:26-00:36 CST).

The lane-state doc's 2026-12-16 correction said the 3090 lane was down because its
unit was `disabled`, and that the remedy was `systemctl enable --now`. That remedy
was taken. The unit is `enabled` now -- and it still serves nothing:

  * `is-active` reads `activating (auto-restart)`, NRestarts 249, ExecMainStatus 203
    (EXEC);
  * the journal repeats every 15 s: "Failed at step EXEC spawning
    /home/a3090/packvenv/bin/python: Permission denied";
  * the first 203 was 2026-12-15T23:28:18-06:00 (the card's CST clock);
  * the card reads 0 % util, 26 MiB -- the lane never loaded.

Read by value, the denial is on the EXEC symlink and not on the file:

    avc: denied { read } for comm="(python)" name="python"
      scontext=system_u:system_r:init_t:s0
      tcontext=unconfined_u:object_r:user_home_t:s0 tclass=lnk_file permissive=0

`/home/a3090/packvenv/bin/python -> python3` is a link labelled `user_home_t` under
/home/a3090, and systemd's init_t may not read a user_home_t lnk_file. As a3090 the
same path runs fine (`packvenv/bin/python -V` prints Python 3.12.15), so this is a
label defect on the unit's ExecStart path, not a broken venv and not a card.

WHAT THIS PINS, AND WHAT IT DELIBERATELY DOES NOT
-------------------------------------------------
The shape of the correction only, not a live reading -- a test that dials a card
fails when the card is asleep. The arms check the correction exists and names the
enabled-but-crashing state, the 203 status, the SELinux denial context, the labels
measured and the recommended remedy. The negative control runs over the pre-fix
blob f8c07d8e and must fail the same predicates, otherwise the arms measure nothing.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lane-state-20261223.md"

# The lane-state doc as committed before this correction.
PRE_FIX_BLOB = "f8c07d8e99b3df98822b64eb97208594d9adf560"

HEADING = "## CORRECTION, 2026-12-16 06:30 UTC"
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


class The3090UnitIsEnabledAndStillFails(unittest.TestCase):

    def test_the_correction_states_the_enabled_state_and_the_crash_loop(self):
        b = squash(body(read(DOC)))
        self.assertIn(UNIT, b)
        self.assertIn("enabled", b)
        self.assertRegex(b, r"activating \(auto-restart\)")
        self.assertIn("NRestarts 249", b)
        self.assertIn("203", b)

    def test_the_correction_names_the_denied_executable_and_the_first_203(self):
        b = squash(body(read(DOC)))
        self.assertIn("/home/a3090/packvenv/bin/python", b)
        self.assertIn("Permission denied", b)
        self.assertIn("2026-12-15T23:28:18-06:00", b)

    def test_the_correction_records_the_selinux_denial_context(self):
        b = squash(body(read(DOC)))
        for token in (
            "Enforcing",
            "init_t",
            "user_home_t",
            "lnk_file",
            "permissive=0",
        ):
            self.assertIn(token, b, "missing measured token: %r" % token)

    def test_the_correction_records_the_idle_card_and_the_working_venv_as_a3090(self):
        b = squash(body(read(DOC)))
        self.assertIn("0 % util", b)
        self.assertIn("26 MiB", b)
        self.assertIn("Python 3.12.15", b)

    def test_the_correction_records_the_remedy_and_that_it_was_not_run(self):
        b = squash(body(read(DOC)))
        self.assertIn("chcon -h -t bin_t", b)
        self.assertRegex(b, r"(?i)NOT run here")

    def test_the_earlier_corrections_remain_intact(self):
        full = squash(read(DOC))
        self.assertIn("## CORRECTION, 2026-12-16:", full)
        self.assertIn("## CORRECTION, 2026-12-14", full)
        self.assertIn("inactive (dead) and disabled", full)


class TheControlFailsOnThePreFixBlob(unittest.TestCase):

    def test_pre_fix_lacks_the_0630_correction(self):
        old = pre_fix_text()
        self.assertNotIn(HEADING, old)
        self.assertNotIn("NRestarts 249", old)
        self.assertNotIn("lnk_file", old)

    def test_pre_fix_states_the_unit_as_disabled_not_crashing(self):
        old = pre_fix_text()
        self.assertIn("inactive (dead) and disabled", old)
        self.assertNotIn("203", old, "pre-fix already named 203; the arm is vacuous")

    def test_pre_fix_exists_and_differs_from_now(self):
        self.assertNotEqual(squash(pre_fix_text()), squash(read(DOC)))


if __name__ == "__main__":
    unittest.main()
