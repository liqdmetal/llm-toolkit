"""An unparseable answer was scored as a wrong answer.

`quality()` in `bench/speed_sweep.py` is the only correctness reading in the speed
sweep. It published ``{"letters": [...], "correct": N, "n": 32}`` and nothing else,
so a model that burned its token budget on preamble and returned no letter at all
recorded ``'?'``, scored zero, and rendered **exactly** like a model that answered
every question wrongly.

The function's own docstring noticed the symptom and answered it with advice:

    mt must be large enough for the letter to land: at 12 tokens the model burns
    the budget on preamble and returns '', which recorded a '?' and faked a drift
    flag.

That is a human being asked to notice a silent collapse and raise a flag by hand,
which is the shape this tree keeps paying for (see `30dbc96` one file over, where
a FAILED probe rendered as a lane that answered with nothing).

MEASURED 2026-12-10 on the pre-fix blob `516c58d3`, by executing the blob's own
`quality()` with a `call()` returning empty text:

    published  {'letters': ['?']*32, 'correct': 0, 'n': 32}
    any field distinguishing "not measured" from "measured and wrong": NONE

WHAT IS PINNED HERE. The reading is split so the two states cannot render alike:
``unanswered`` counts unparseable replies, ``scored`` names the population that
actually answered, and ``correct`` sits beside that denominator. A run where
nothing parsed publishes ``scored: 0, unanswered: 32``; a run that answered and
was wrong publishes ``correct: 0, unanswered: 0, scored: 32``.

The control is BY VALUE on the real pre-fix blob: the old source is fetched from
git at ``PREFIX_BLOB`` and executed against the same fixture, and it must show the
collapsed reading. An anti-vacuity arm requires the old code to still score a
correct run correctly, so the control proves a defect and not merely that the old
function was broken.
"""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))

import speed_sweep as S  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PREFIX_BLOB = "516c58d3f6bf097c9fbb52c6a8592d972663a9e2"

#: four items, answers all "B" so a single reply letter decides every score
ANSWERS = "BBBB"


def _prefix_quality():
    """The pre-fix `quality()` from its own blob, with its own globals, or None.

    The exec'd function resolves ``MMLU`` and ``call`` in ITS OWN namespace, so
    that namespace is returned alongside it. Patching the imported module's
    ``MMLU`` would leave the pre-fix function reading ``None`` and the control
    would fail for a reason unrelated to the defect.
    """
    try:
        raw = subprocess.run(
            ["git", "cat-file", "blob", PREFIX_BLOB],
            cwd=str(REPO), capture_output=True, check=True,
        ).stdout
    except Exception:
        return None, None
    src = raw.decode("utf-8", "replace")
    m = re.search(r"^def quality\(.*?\n(?=^def concurrency)", src, re.S | re.M)
    if not m:
        return None, None
    ns = {"json": json, "re": re, "MMLU": None, "call": None}
    exec(m.group(0), ns)  # noqa: S102
    return ns["quality"], ns


def _fixture(tmpdir):
    """A four-item MMLU-shaped file, written where `quality()` will read it."""
    p = Path(tmpdir) / "mmlu_pro_test.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for i in range(len(ANSWERS)):
            f.write(json.dumps({
                "question": "question %d?" % i,
                "options": ["alpha", "beta", "gamma", "delta"],
                "answer": ANSWERS[i],
            }) + "\n")
    return str(p)


class _Run:
    """Run one `quality()` against a fixture with a scripted model reply.

    `fn`/`ns` select which implementation runs. For the live module they are
    ``(S.quality, S.__dict__)``; for the pre-fix blob they are that blob's own
    function and its own globals, so both read the fixture and the reply.
    """

    def __init__(self, reply, fn=None, ns=None, replies=None):
        self.reply = reply
        self.fn = fn or S.quality
        self.ns = ns if ns is not None else S.__dict__
        self.replies = list(replies) if replies is not None else None

    def __enter__(self):
        self._tmp = tempfile.mkdtemp(prefix="llmtk-quality-")
        self._mmlu = _fixture(self._tmp)
        self._saved = (self.ns["MMLU"], self.ns["call"])

        def fake_call(*a, **k):
            if self.replies is not None:
                return {"text": self.replies.pop(0)}
            return {"text": self.reply}

        self.ns["MMLU"] = self._mmlu
        self.ns["call"] = fake_call
        return self

    def __exit__(self, *exc):
        self.ns["MMLU"], self.ns["call"] = self._saved
        return False

    def __call__(self, n=len(ANSWERS)):
        return self.fn(n=n)


class TestAnUnparseableAnswerIsNotAWrongAnswer(unittest.TestCase):
    def test_a_model_that_answers_nothing_is_not_scored_as_a_population(self):
        """The defect itself: 0 of 4 parsed must not publish correct:0 over 4."""
        with _Run("") as run:
            r = run()
        self.assertEqual(r["unanswered"], len(ANSWERS))
        self.assertEqual(r["scored"], 0)
        self.assertEqual(r["correct"], 0)
        self.assertEqual(r["letters"], ["?"] * len(ANSWERS))

    def test_a_model_that_answers_and_is_wrong_says_so(self):
        """Same score, different state: every item parsed and was wrong."""
        with _Run("A") as run:
            r = run()
        self.assertEqual(r["unanswered"], 0)
        self.assertEqual(r["scored"], len(ANSWERS))
        self.assertEqual(r["correct"], 0)

    def test_the_two_zero_scores_do_not_render_identically(self):
        """The whole point: correct:0 with scored:0 != correct:0 with scored:4."""
        with _Run("") as unanswered:
            a = unanswered()
        with _Run("A") as wrong:
            b = wrong()
        self.assertEqual(a["correct"], b["correct"])
        self.assertNotEqual(
            (a["scored"], a["unanswered"]), (b["scored"], b["unanswered"]),
            "a run that measured nothing and a run that measured four wrong "
            "answers published the same reading",
        )

    def test_a_correct_run_still_scores_correctly(self):
        """The fix must not break the number it was already getting right."""
        with _Run("B") as run:
            r = run()
        self.assertEqual(r["correct"], len(ANSWERS))
        self.assertEqual(r["unanswered"], 0)
        self.assertEqual(r["scored"], len(ANSWERS))

    def test_a_part_measured_population_states_both_halves(self):
        """Two answered right, two did not answer: every side must be stated."""
        with _Run("", replies=["B", "", "B", ""]) as run:
            r = run()
        self.assertEqual(r["scored"], 2)
        self.assertEqual(r["unanswered"], 2)
        self.assertEqual(r["correct"], 2)
        self.assertEqual(r["letters"], ["B", "?", "B", "?"])

    def test_control_by_value_the_pre_fix_blob_collapses_the_two_states(self):
        """BY VALUE on `516c58d3`: the old reading cannot tell the two apart."""
        fn, ns = _prefix_quality()
        if fn is None:
            self.skipTest("pre-fix blob not readable from this checkout")
        with _Run("", fn=fn, ns=ns) as unanswered:
            a = unanswered()
        with _Run("A", fn=fn, ns=ns) as wrong:
            b = wrong()
        # what the old code published
        self.assertEqual(set(a), {"letters", "correct", "n"})
        self.assertNotIn("unanswered", a)
        self.assertNotIn("scored", a)
        # and the collapse, stated as an equality rather than a missing key
        self.assertEqual(a["correct"], b["correct"])
        self.assertEqual(a["n"], b["n"])
        self.assertEqual(a["letters"], ["?"] * len(ANSWERS))

    def test_control_anti_vacuity_the_pre_fix_blob_could_still_score(self):
        """The old function was not simply broken: it scored correct runs."""
        fn, ns = _prefix_quality()
        if fn is None:
            self.skipTest("pre-fix blob not readable from this checkout")
        with _Run("B", fn=fn, ns=ns) as run:
            r = run()
        self.assertEqual(r["correct"], len(ANSWERS))

    def test_the_sweep_publishes_the_whole_quality_record(self):
        """`quality()`'s fields are carried whole; not computed then narrowed."""
        src = (REPO / "bench" / "speed_sweep.py").read_text(encoding="utf-8")
        m = re.search(r'"quality":\s*(\w+)', src)
        self.assertIsNotNone(m, "the sweep no longer records a quality field")
        var = m.group(1)
        # the same variable must be assigned from a quality() call, so the
        # receipt cannot name a record that was never measured
        self.assertRegex(src, r"\b%s\s*=\s*quality\(" % re.escape(var))


if __name__ == "__main__":
    unittest.main()
