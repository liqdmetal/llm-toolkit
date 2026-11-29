"""Shaping can SHRINK a prompt, and the doctrine said it always grew one.

THE DEFECT, MEASURED 2026-12-08 AT b2c76e1
------------------------------------------
`shape_with_usage`'s docstring generalised ONE measured row into a law of the
whole mechanism:

    task chars in          199
    shaped chars out       623  ->  a 3.13x expansion

    The rewrite is 3.13x the input's character length, so shaping is not free
    on the prompt side either: it ADDS prompt tokens to save completion tokens.

Both sentences are false as general claims. MEASURED against the same host
(203.0.113.11:11434), same DEFAULT_SYSTEM, three task shapes:

    task chars -> shaped chars   ratio    shape
    ------------------------------------------------------------------
    141           602            4.27x    short, instruction-shaped task
    280           412            1.47x    medium explanatory task
    640           341            0.53x    long, repetitive task -- A SHRINK

So the ratio is a property of the TASK, not a constant of shaping, and it
crosses 1.0 in both directions. The practical cost of the wrong doctrine is that
a caller budgeting frontier tokens by "3.13x" under-charges a short task by more
than double and over-charges a long one by ~6x, and it never anticipates the case
where shaping hands back a prompt roughly HALF the size.

WHY THE CODE IS NOT THE BUG. `usage["expansion_x"] = round(len(shaped) /
len(task), 2)` already reports the honest ratio either side of 1.0. The defect is
the docstring that tells a reader not to expect the shrink, so a reader who SEES
0.53x has been told it cannot happen. This file corrects the doctrine and pins
both the doctrine and the behaviour it now relies on.

WHAT IS ASSERTED, and which arms are load-bearing
-------------------------------------------------
Arm 1 and 2 are the GUARD: they read the shipping docstring and fail on it.
Measured 2 of 2 FAIL at the pinned pre-fix blob 2bf49620, 2 of 2 pass after.

Arm 3 and 4 pin the BEHAVIOUR the corrected doctrine depends on. They pass on
BOTH trees, and that is stated rather than dressed up: they are not the guard,
they are the reason the corrected sentence is true. Arm 4 is the control that
stops arm 3 being satisfied by "always report a shrink".

Arm 5 is the honest control for arm 1: the same predicate, evaluated on the
pre-fix docstring, must say the defect is PRESENT. A predicate that found no
shrink figure in either version would pass arm 1 while measuring nothing.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import shape  # noqa: E402

#: comms-lane/shape.py at b2c76e1, before this correction. A literal blob, so
#: `HEAD:` cannot silently start meaning "the fixed file" once this commits.
PRE_FIX_BLOB = "2bf496204de17d281c52e910e150e661bbfc6370"

#: A ratio below 1.0 written with an explicit "x", as the corrected paragraph
#: states its shrink row ("640 -> 341   0.53x").
SHRINK_FIGURE_RE = re.compile(r"\b0\.\d{1,3}x\b")

#: The pre-fix sentence that stated the ratio as a law.
FLAT_LAW = "The rewrite is 3.13x the input's character length"

STUB_MODEL = "shrink-fixture:1b"


def _source_at(blob: str | None) -> str:
    """The shipping docstring source, or the pinned pre-fix blob's."""
    if blob is None:
        return (ROOT / "comms-lane" / "shape.py").read_text(encoding="utf-8")
    out = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", blob],
                         capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def _docstring_region(src: str) -> str:
    """The shape_with_usage docstring block: the paragraph under test.

    Bounded by the function's own header on the left and its `if not enabled()`
    body on the right, so a figure quoted anywhere else in the file cannot
    satisfy the arms by accident.
    """
    start = src.index("def shape_with_usage(")
    end = src.index("if not enabled():", start)
    return src[start:end]


# ------------------------------------------------------------------- the guard


class TheDoctrineAdmitsAShrinkTests(unittest.TestCase):
    """Arms 1 and 2: these FAIL on the pre-fix docstring."""

    def test_the_docstring_states_a_ratio_below_one(self):
        """ARM 1: a doctrine that omits the shrink case cannot be complete."""
        region = _docstring_region(_source_at(None))
        match = SHRINK_FIGURE_RE.search(region)
        self.assertIsNotNone(match, (
            "the shape_with_usage docstring states no measured ratio below 1.0, "
            "so it still reads as though shaping always enlarges the prompt. "
            "MEASURED 2026-12-08 on three task shapes: a 640-char repetitive "
            "task came back as 341 chars (0.53x) -- a SHRINK. A caller who sees "
            "0.53x and has been told shaping only ever ADDS prompt tokens "
            "concludes the instrument is broken, when the instrument is right."))

    def test_the_docstring_does_not_state_the_ratio_as_a_law(self):
        """ARM 2: the specific sentence that generalised one row."""
        region = _docstring_region(_source_at(None))
        self.assertNotIn(FLAT_LAW, region, (
            "the docstring still states the 3.13x ratio as a property of "
            "shaping. It is a property of ONE task: the same host produced "
            "4.27x, 1.47x and 0.53x on three task shapes in one session."))


# ------------------------------------------------------------------ the control


class TheControlSeesTheDefectInTheOldTextTests(unittest.TestCase):
    """Arm 5: the predicate must FIND the defect where it exists."""

    def test_the_pre_fix_docstring_has_no_shrink_figure(self):
        pre = _docstring_region(_source_at(PRE_FIX_BLOB))
        self.assertIsNone(
            SHRINK_FIGURE_RE.search(pre),
            "the pre-fix docstring ALREADY stated a sub-1.0 ratio, so arm 1 "
            "would pass on the old text too and is measuring nothing")
        self.assertIn(
            FLAT_LAW, pre,
            "the pre-fix docstring does not contain the flat-law sentence, so "
            "arm 2 is not aimed at a defect that existed")

    def test_the_two_versions_disagree_and_the_new_one_is_the_informative_side(self):
        pre = _docstring_region(_source_at(PRE_FIX_BLOB))
        now = _docstring_region(_source_at(None))
        self.assertNotEqual(
            bool(SHRINK_FIGURE_RE.search(pre)), bool(SHRINK_FIGURE_RE.search(now)),
            "both versions answer the shrink question the same way, so the "
            "correction changed nothing measurable")


# --------------------------------------------------------------- the behaviour


class _PayloadStub(BaseHTTPRequestHandler):
    """Serves a caller-set /api/generate payload and an /api/tags listing."""

    payload: dict = {}

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        body = json.dumps({"models": [{"name": STUB_MODEL}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _StubbedHost:
    """Point shape.py at a local stub for the duration of a test.

    A real socket, not a patched `urllib.request.urlopen`: assigning to a stdlib
    attribute is visible process-wide (`trace.subprocess is subprocess`), and this
    suite runs git subprocesses of its own in the arms above.
    """

    def __init__(self, response_text: str):
        _PayloadStub.payload = {
            "model": STUB_MODEL,
            "response": response_text,
            "done": True,
            "prompt_eval_count": 40,
            "eval_count": 12,
            "done_reason": "stop",
        }

    def __enter__(self):
        self.server = HTTPServer(('127.0.0.1', 0), _PayloadStub)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self._saved = shape.OLLAMA
        shape.OLLAMA = 'http://127.0.0.1:%d' % self.server.server_port
        return self

    def __exit__(self, *exc):
        shape.OLLAMA = self._saved
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self):
        return shape.OLLAMA


def _shape_against_stub(task: str, response_text: str):
    with _StubbedHost(response_text) as host:
        return shape.shape_with_usage(task, model=STUB_MODEL, ollama=host.url)


class TheReportedRatioIsHonestBothWaysTests(unittest.TestCase):
    """Arms 3 and 4: the behaviour the corrected doctrine relies on.

    These pass on BOTH trees. They are not the guard; they are why the corrected
    sentence is true, and arm 4 keeps arm 3 from being satisfied by a shaper that
    always reports a shrink.
    """

    def test_a_shrinking_rewrite_is_reported_below_one(self):
        """ARM 3: 640 chars in, 341 out -- the measured shrink case."""
        task = "repeat " * 91          # 637 chars
        rewritten = "brief " * 56      # 336 chars
        back, usage = _shape_against_stub(task, rewritten)

        # The shaper STRIPS its rewrite, so the length that matters is what
        # came back, not what the stub was handed. My first version asserted
        # len(rewritten) and failed 335 != 336 -- the fixture being wrong, not
        # the ratio.
        expected = round(len(back) / len(task), 2)
        self.assertLess(expected, 1.0, 'this fixture must be a SHRINK case')
        self.assertAlmostEqual(
            usage.get('expansion_x', -1), expected, places=2,
            msg=(
                "a rewrite SHORTER than its task was not reported with a ratio "
                "below 1.0 (got %r, want %r). The measured shrink case is 640 "
                "chars in -> 341 out; if this reports 1.0 the ratio is clamped, "
                "and a clamped ratio is a doctrine rather than a measurement."
                % (usage.get('expansion_x'), expected)))
        self.assertEqual(usage.get('task_chars'), len(task))
        self.assertEqual(usage.get('shaped_chars'), len(back))

    def test_control_an_expanding_rewrite_is_still_reported_above_one(self):
        """ARM 4: 'always report a shrink' must not satisfy arm 3."""
        task = "how do we speed up the pearl kernel?"
        rewritten = "1. Analyse the hashrate budget. " * 6
        back, usage = _shape_against_stub(task, rewritten)

        # Stripped by the shaper: measure what came back.
        expected = round(len(back) / len(task), 2)
        self.assertGreater(expected, 1.0, 'this fixture must be an EXPANSION')
        self.assertAlmostEqual(
            usage.get('expansion_x', -1), expected, places=2,
            msg="an expanding rewrite was not reported above 1.0, so arm 3 "
                "could be satisfied by a shaper that reports a shrink always")


if __name__ == '__main__':
    unittest.main(verbosity=2)
