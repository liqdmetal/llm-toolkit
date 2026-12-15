"""rag_eval published an accuracy whose denominator included replies that never came.

THE DEFECT, MEASURED 2026-12-15 on `bench/rag_eval.py`
-------------------------------------------------------
`bench/rag_eval.py` scored every generated reply as right or wrong:

    correct = norm(it["gold"]) in norm(txt)
    ...
    "answer_accuracy": round(sum(r["correct"] for r in rows) / n, 4)

A reply that comes back EMPTY because the lane spent its 96-token budget on
reasoning scores `correct: false` and is counted in the denominator. The five
result files already on disk under `bench/rag-work/` are all like this:

    result-dense-k4-n100.json    n=100  accuracy 0.59  empty replies  35
    result-dense-k8-n100.json    n=100  accuracy 0.69  empty replies  27
    result-hybrid-k4-n100.json   n=100  accuracy 0.81  empty replies  18
    result-hybrid-k8-n100.json   n=100  accuracy 0.85  empty replies  14
    result-fullctx-k4-n20.json   n= 20  accuracy 0.85  empty replies   2

Among items that actually answered, dense-k4 is 59/65 = 0.908, not 0.59: the
headline number understated the arm by 32 points and, worse, moved for a prompt
budget reason no reader of the summary could see. The run's own `--max-tokens`
help already admitted the symptom ("24 tokens is all reasoning and an empty
reply, which reads as a wrong answer") and answered it with advice, which is
this tree's recurring shape (see `tests/test_an_unparseable_answer_is_not_a_wrong_answer.py`
one harness over).

WHAT IS PINNED HERE. `outcome()` classifies each reply as answered / empty /
error and `summarize()` publishes the whole reading: `answer_accuracy` over all
items, `answer_accuracy_answered` over the answered population (`None` when
nobody answered), and the three counts so a run that measured nothing cannot
render as a run that answered everything wrongly.

The control is BY VALUE on the pre-fix blob `0f0aea76`: its summary expression
is executed against the same fixture and must show the collapse -- no field
separates "unmeasured" from "measured and wrong".
"""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))

import rag_eval as R  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PREFIX_BLOB = "0f0aea767ce3c712d869a646dee50bd1b0d997bd"


def _prefix_summary():
    """The pre-fix summary expression from its own blob, or None."""
    try:
        raw = subprocess.run(
            ["git", "cat-file", "blob", PREFIX_BLOB],
            cwd=str(REPO), capture_output=True, check=True,
        ).stdout
    except Exception:
        return None
    src = raw.decode("utf-8", "replace")
    m = re.search(r"    n = len\(rows\)\n    summ = (\{.*?\})\n    out = ", src, re.S)
    if not m:
        return None
    return m.group(1)


def _prefix_published(rows, arm="dense", k=4):
    expr = _prefix_summary()
    if expr is None:
        return None

    class _A:
        pass

    a = _A()
    a.arm, a.k = arm, k
    ns = {"rows": rows, "n": len(rows), "args": a}
    exec("summ = " + expr, ns)  # noqa: S102
    return ns["summ"]


def _rows(replies):
    """Rows shaped as rag_eval writes them, one reply per item.

    Correctness is derived from the reply itself (a reply equal to the gold
    token is right), so a fixture cannot assert an accuracy its own `correct`
    flags do not produce.
    """
    out = []
    for i, txt in enumerate(replies):
        out.append({"qid": i, "arm": "dense", "k": 4, "hit": True,
                    "correct": txt == "gold",
                    "state": R.outcome(txt), "gold": "gold",
                    "reply": txt[:80], "ret_s": 0.1, "wall_s": 1.0,
                    "prompt_tokens": 100})
    return out


class TestRagEvalCountsEmptyReplies(unittest.TestCase):
    def test_an_empty_reply_is_not_scored_as_a_wrong_answer(self):
        """The defect: 35 of 100 empty replies must not sit in the denominator."""
        rows = _rows(["gold"] * 59 + ["wrong"] * 6 + [""] * 35)
        s = R.summarize(rows, "dense", 4)
        self.assertEqual(s["items"], 100)
        self.assertEqual(s["empty_reply"], 35)
        self.assertEqual(s["answered"], 65)
        self.assertEqual(s["answer_accuracy"], 0.59)
        self.assertAlmostEqual(s["answer_accuracy_answered"], 59 / 65, places=4)

    def test_a_run_where_nothing_answered_publishes_no_answered_rate(self):
        """0 answered must be None, not 0.0 disguised as an accuracy."""
        rows = _rows([""] * 10)
        s = R.summarize(rows, "dense", 4)
        self.assertIsNone(s["answer_accuracy_answered"])
        self.assertEqual(s["answered"], 0)
        self.assertEqual(s["empty_reply"], 10)
        self.assertEqual(s["answer_accuracy"], 0.0)

    def test_an_error_string_is_a_third_state_not_an_empty_reply(self):
        self.assertEqual(R.outcome("<error timeout>"), "error")
        self.assertEqual(R.outcome(""), "empty")
        self.assertEqual(R.outcome("   "), "empty")
        self.assertEqual(R.outcome("42"), "answered")

    def test_an_answered_and_wrong_run_states_both_halves(self):
        rows = _rows(["wrong"] * 3)
        s = R.summarize(rows, "dense", 4)
        self.assertEqual(s["answered"], 3)
        self.assertEqual(s["answer_accuracy"], 0.0)
        self.assertEqual(s["answer_accuracy_answered"], 0.0)

    def test_the_committed_result_files_show_the_collapse_in_the_wild(self):
        """Measured on the five result files, which are TRACKED in this tree.

        These five files are the evidence the docstring above cites, so they
        must be in git: an arm that skipped when they were absent measured
        nothing on a clean checkout, which is the defect it was written to
        catch.
        """
        expected = {
            "result-dense-k4-n100.json": (100, 35, 59, 0.59),
            "result-dense-k8-n100.json": (100, 27, 69, 0.69),
            "result-hybrid-k4-n100.json": (100, 18, 81, 0.81),
            "result-hybrid-k8-n100.json": (100, 14, 85, 0.85),
            "result-fullctx-k4-n20.json": (20, 2, 17, 0.85),
        }
        tracked = subprocess.run(
            ["git", "ls-files", "bench/rag-work"], cwd=str(REPO),
            capture_output=True, text=True, check=True,
        ).stdout.split()
        for name, (n, empty_n, right_n, acc) in expected.items():
            path = "bench/rag-work/" + name
            self.assertIn(path, tracked, path + " is not tracked in git")
            d = json.loads((REPO / path).read_text(encoding="utf-8"))
            rows = d["rows"]
            empty = sum(1 for r in rows
                        if not (r.get("reply") or "").strip())
            right = sum(1 for r in rows if r["correct"])
            self.assertEqual(len(rows), n, name)
            self.assertEqual(empty, empty_n, name)
            self.assertEqual(right, right_n, name)
            self.assertEqual(d["summary"]["answer_accuracy"], acc, name)
            # the summary written BEFORE this fix carried no split, so the
            # answered rate has to come from the rows, not from the summary
            self.assertNotIn("answer_accuracy_answered", d["summary"], name)
            # the pre-fix rows carry no `state`, so summarize() cannot read
            # them; classify the replies directly and compare the two rates
            answered = [r for r in rows
                        if R.outcome(r.get("reply") or "") == "answered"]
            self.assertEqual(len(answered), n - empty, name)
            right_answered = sum(1 for r in answered if r["correct"])
            self.assertAlmostEqual(right / (n - empty),
                                   right_answered / len(answered),
                                   places=6, msg=name)
            self.assertGreater(right_answered / len(answered), acc, name)

    def test_control_by_value_the_pre_fix_blob_collapses_the_two_states(self):
        """BY VALUE on `0f0aea76`: the old summary has no field for the split."""
        empty_rows = _rows([""] * 4)
        wrong_rows = _rows(["wrong"] * 4)
        a = _prefix_published(empty_rows)
        b = _prefix_published(wrong_rows)
        if a is None or b is None:
            self.skipTest("pre-fix blob not readable from this checkout")
        # what the old code published: no split fields exist
        self.assertNotIn("answered", a)
        self.assertNotIn("empty_reply", a)
        self.assertNotIn("answer_accuracy_answered", a)
        # and the collapse, stated as an equality
        self.assertEqual(a["answer_accuracy"], b["answer_accuracy"])
        self.assertEqual(a["items"], b["items"])

    def test_control_anti_vacuity_the_pre_fix_blob_could_still_score(self):
        """The old summary was not broken: it scored answered runs correctly."""
        rows = _rows(["gold"] * 4)
        s = _prefix_published(rows)
        if s is None:
            self.skipTest("pre-fix blob not readable from this checkout")
        self.assertEqual(s["answer_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
