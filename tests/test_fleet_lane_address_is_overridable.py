"""A lane could be made VISIBLE as unroutable, but never ROUTABLE.

MEASURED 2026-12-08 at 339358a. The roster in ``fleet_probe.LANES`` carries
RFC 5737 TEST-NET addresses on purpose -- this file is published, so a real
LAN-intranet address or private-LAN host does not belong in a commit. The
previous slice made that redaction *nameable*: an operator reading the report
now sees

    [3] lane(s) NOT MEASURED -- configured address is a placeholder, so no real
        machine was dialled: 5090, q38, 3090

which is honest and still useless. There was no supported way to point a lane at
the machine it actually lives on. The only options were (a) edit a published
file, which puts a private-LAN address back into a commit, or (b) build a
throwaway lane list in a REPL and re-derive every other lane's behaviour by
hand. So every routine run of this probe against the real fleet reported three
local machines as unmeasured, and the router it exists to inform got nothing.

THE KEY KNOB ALREADY SOLVED THIS SHAPE, and the asymmetry was the defect: a
gated lane could be given a secret through ``FLEET_LANE_API_KEY_<LANE>`` without
touching the file, and an address -- which is not a secret in the same way and
is strictly more necessary to reach the lane at all -- could not.

THE BAR THESE ARMS ENFORCE:

  * a lane with ``FLEET_LANE_URL_<LANE>`` set is dialled at THAT address, and the
    row says which variable supplied it (never the value in a second place);
  * a lane with nothing set keeps the roster default and says source=None, so an
    unset override is distinguishable from an override that happened to equal
    the default;
  * a malformed override is REFUSED with a named cause rather than silently
    ignored. Falling back to the placeholder while the operator believes they
    fixed it is the same silent substitution this module keeps removing -- and
    it is worse here than a crash, because the report would look correct.

A refusal is deliberately NOT treated as "no override": the distinction between
"nobody configured this" and "somebody configured it wrong" is the whole point.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MODULE_PATH = REPO_ROOT / "comms-lane" / "fleet_probe.py"

# The pre-fix blob of comms-lane/fleet_probe.py, pinned as a literal so the
# control cannot silently follow HEAD into its own fix.
PREFIX_BLOB = "0a1404cfd27358531f3c5c9fca0bc83693558c79"

# Markers this fix introduces. Their ABSENCE from the pinned blob is what makes
# the control a control rather than a second copy of the subject.
FIX_MARKERS = ("FLEET_LANE_URL_", "url_env_name", "url_for",
               "address_source", "address_refusal")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_prefix(tmpdir: Path):
    """Materialise the pinned pre-fix blob and import it from disk."""
    src = subprocess.run(
        ["git", "cat-file", "blob", PREFIX_BLOB],
        cwd=str(REPO_ROOT), capture_output=True, check=True,
    ).stdout.decode("utf-8")
    for marker in FIX_MARKERS:
        if marker in src:
            raise AssertionError(
                "the pinned blob already contains %r -- the pin has gone stale"
                % marker)
    path = tmpdir / "prefix_fleet_probe.py"
    path.write_text(src, encoding="utf-8")
    return _load_module(path, "fleet_probe_prefix_under_test")


class TheAddressOverrideIsHonoured(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_module(MODULE_PATH, "fleet_probe_under_test")

    def test_a_lane_with_no_override_keeps_the_roster_default(self):
        """An unset override must be distinguishable from one equal to default."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLEET_LANE_URL_3090", None)
            url, source, refusal = self.m.url_for(
                "3090", "http://203.0.113.11:11434")
        self.assertEqual(url, "http://203.0.113.11:11434")
        self.assertIsNone(source, "an unset override reported a source variable")
        self.assertIsNone(refusal)

    def test_a_lane_with_an_override_is_dialled_there(self):
        """THE GUARDED BEHAVIOUR."""
        with mock.patch.dict(os.environ,
                             {"FLEET_LANE_URL_3090": "http://10.0.0.5:11434"}):
            url, source, refusal = self.m.url_for(
                "3090", "http://203.0.113.11:11434")
        self.assertEqual(url, "http://10.0.0.5:11434",
                         "the override was not applied -- the lane was dialled "
                         "at the published placeholder instead")
        self.assertEqual(source, "FLEET_LANE_URL_3090")
        self.assertIsNone(refusal)

    def test_the_variable_name_is_derived_like_the_key_knob(self):
        """Same naming convention, so an operator learns one rule not two."""
        for label, expected in (
            ("3090", "FLEET_LANE_URL_3090"),
            ("3090-inkling", "FLEET_LANE_URL_3090_INKLING"),
            ("q38", "FLEET_LANE_URL_Q38"),
        ):
            with self.subTest(label):
                self.assertEqual(self.m.url_env_name(label), expected)

    def test_whitespace_around_an_override_is_not_a_different_address(self):
        with mock.patch.dict(os.environ,
                             {"FLEET_LANE_URL_Q38": "  http://10.0.0.7:8081  "}):
            url, _src, refusal = self.m.url_for("q38", "http://203.0.113.10:8081")
        self.assertEqual(url, "http://10.0.0.7:8081")
        self.assertIsNone(refusal)


class AMalformedOverrideIsRefusedNotIgnored(unittest.TestCase):
    """Silent fallback to the placeholder is the defect, not the remedy."""

    @classmethod
    def setUpClass(cls):
        cls.m = _load_module(MODULE_PATH, "fleet_probe_refusal")

    def _refused(self, value, label="3090", default="http://203.0.113.11:11434"):
        with mock.patch.dict(os.environ, {"FLEET_LANE_URL_" + label.upper()
                                          .replace("-", "_"): value}):
            return self.m.url_for(label, default)

    def test_a_non_http_scheme_is_refused_with_a_named_cause(self):
        for value in ("ftp://10.0.0.5:11434", "10.0.0.5:11434", "tcp://x:1"):
            with self.subTest(value):
                url, source, refusal = self._refused(value)
                self.assertEqual(url, "http://203.0.113.11:11434")
                self.assertIsNotNone(
                    refusal,
                    "a malformed override was silently ignored, so the operator "
                    "would believe the lane was re-pointed when it was not")
                self.assertIn("http", refusal.lower())

    def test_an_address_naming_no_host_is_refused(self):
        url, _src, refusal = self._refused("http://")
        self.assertEqual(url, "http://203.0.113.11:11434")
        self.assertIsNotNone(refusal)

    def test_a_refusal_names_the_variable_that_was_wrong(self):
        _url, source, refusal = self._refused("not-a-url")
        self.assertEqual(source, "FLEET_LANE_URL_3090")
        self.assertIsNotNone(refusal)


class ProbeAllCarriesTheResolvedAddress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_module(MODULE_PATH, "fleet_probe_probe_all")

    def test_every_row_states_its_address_source_even_with_none_set(self):
        """Row SHAPE must not depend on whether an override happened to exist.

        This repo's own parity pin makes the same demand of every other key: a
        key present only when a condition holds gives a consumer a KeyError on
        exactly the rows it most needs to explain.
        """
        with mock.patch.dict(os.environ, {}, clear=False):
            for label in ("5090", "q38", "3090"):
                os.environ.pop("FLEET_LANE_URL_" + label.upper(), None)
            rows = self.m.probe_all(timeout=0.4)
        self.assertTrue(rows)
        for row in rows:
            self.assertIn("address_source", row)
            self.assertIn("address_refusal", row)

    def test_an_override_reaches_the_row_that_was_actually_dialled(self):
        """End to end: the row's url is the override, and its source names it."""
        lane = ("pinned", "http://203.0.113.99:11434", "ollama")
        with mock.patch.dict(os.environ,
                             {"FLEET_LANE_URL_PINNED": "http://127.0.0.1:9"}):
            rows = self.m.probe_all(lanes=[lane], timeout=0.4)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["url"], "http://127.0.0.1:9")
        self.assertEqual(row["address_source"], "FLEET_LANE_URL_PINNED")
        # Port 9 is closed, so the lane is down -- and its address is NOT a
        # placeholder, because an override at a real address that fails to
        # connect IS a measurement about that machine.
        self.assertFalse(row["address_is_placeholder"])


class TheControlIsNotVacuous(unittest.TestCase):
    """Asserts the GAP IS PRESENT in the pinned pre-fix blob.

    It does NOT inherit the arms above: that would make this class red on a
    correct tree, which is a broken control rather than a passing guard.
    """

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.TemporaryDirectory()
        cls.prefix = _load_prefix(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_pre_fix_module_has_no_address_knob_at_all(self):
        """THE GAP, asserted directly: the capability is absent, not buggy."""
        self.assertFalse(hasattr(self.prefix, "url_for"))
        self.assertFalse(hasattr(self.prefix, "url_env_name"))
        self.assertFalse(hasattr(self.prefix, "LANE_URL_ENV_PREFIX"))

    def test_the_pre_fix_module_cannot_be_pointed_at_a_real_host(self):
        """Setting the variable on the pre-fix module changes nothing.

        This is the measurement that makes the fix load-bearing: on the old
        module the override is INERT, so the lane is still dialled at the
        TEST-NET placeholder no matter what the operator sets.
        """
        lane = ("pinned", "http://203.0.113.99:11434", "ollama")
        with mock.patch.dict(os.environ,
                             {"FLEET_LANE_URL_PINNED": "http://127.0.0.1:8099"}):
            rows = self.prefix.probe_all(lanes=[lane], timeout=0.4)
        self.assertEqual(
            rows[0]["url"], "http://203.0.113.99:11434",
            "the pinned pre-fix blob ALREADY honours an address override -- the "
            "control is no longer testing the gap")
        self.assertNotIn("address_source", rows[0])


if __name__ == "__main__":
    unittest.main()
