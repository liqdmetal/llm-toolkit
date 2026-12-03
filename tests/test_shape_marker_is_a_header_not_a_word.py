"""A rewrite that MENTIONS a section header must not be truncated at it.

The defect
----------
`_strip_thinking()` removes the reasoning preamble a model emits before its
answer. It looked for marker phrases with `rfind` and kept everything AFTER the
last one:

    for marker in ("Final Answer:", "FINAL ANSWER:", "Rewritten prompt:",
                   "Here is the rewritten", "Output:"):
        i = text.rfind(marker)
        if i != -1:
            cut = i + len(marker)
            break
    ...
    return text[cut:].strip()

`rfind` finds the phrase ANYWHERE. The model is asked to output only a rewritten
prompt, and a legitimate rewrite that merely *names* one of those phrases was cut
down to the fragment following it.

MEASURED 2026-12-10 against blob 148b500c, calling the shipped function directly:

    "Explain the failure. Output: a JSON object"
        -> "a JSON object"                                  (28 chars lost)

    "Write a parser that emits a JSON object. Output: a summary line per record."
        -> "a summary line per record."                     (49 chars lost)

    "Summarize the failure.\\n\\nOutput:"
        -> ""                                               (all 31 lost)

Why it matters, and why it is a token bug rather than a cosmetic one
-------------------------------------------------------------------
The callers APPLY the returned string as the finished rewrite. `nous_ab.py`:

    s, shaper_usage = shape.shape_with_usage(text)
    if s:
        text = s

so a truncated fragment REPLACES a real prompt. This is the same trade as the
`done_reason` defect pinned by test_shape_truncated_rewrite_is_not_a_finished_one
-- there the model ran out of room, here this module threw the room away.

The empty case is the sharpest: `"Summarize the failure.\\n\\nOutput:"` becomes the
empty string. `if s:` is then False, so the caller silently falls back to the RAW
prompt -- shaping is switched off, and nothing anywhere says so. An operator
measuring "shaping saves frontier tokens" reads that run as a shaping run that
happened to cost nothing.

What is asserted
----------------
A marker counts ONLY where a section header actually starts: at the beginning of
a line, with nothing but whitespace or markdown emphasis before it, and with a
NON-EMPTY answer beneath it. An inline mention is prose, and so is a header with
nothing under it -- and prose is what the model was asked to produce.

Controls, so the fix cannot be "stop stripping anything":
  - a real `Final Answer:` header with an answer under it is still cut back to
    the answer (the feature the function exists for)
  - the same for a line-initial `Output:` header
  - markdown emphasis (`**Final Answer:**`) still counts as a header
  - a numbered reasoning preamble with no marker at all still loses its numbered
    paragraphs, exactly as before
  - prose and numbered lists with no marker pass through unchanged

NEGATIVE CONTROL: the pre-fix blob 148b500c is materialised outside the repo and
executed. It must truncate the inline cases BY VALUE -- the arms above are red
against it, so this pin is load-bearing rather than vacuous.
"""

import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHAPE_DIR = ROOT / "comms-lane"
# THE TREE AT THIS SHA, NOT A BLOB SHA. `148b500c...` is the blob id of
# comms-lane/shape.py AT HEAD, and `git show 148b500c:comms-lane/shape.py` fails
# with "path exists on disk, but not in <blob>" -- a blob has no tree to look a
# path up in. My first draft used it and every control arm errored at setup.
# aee759e is the last commit whose shape.py is the pre-fix text.
PREFIX_SHA = "aee759e"
PREFIX_FILE = "comms-lane/shape.py"

if str(SHAPE_DIR) not in sys.path:
    sys.path.insert(0, str(SHAPE_DIR))
import shape  # noqa: E402


INLINE_HEADER_MID = ("Explain the failure. Output: a JSON object")
INLINE_HEADER_LATE = ("Write a parser that emits a JSON object. "
                      "Output: a summary line per record.")
EMPTY_HEADER = "Summarize the failure.\n\nOutput:"

REAL_HEADER = ("Let me think.\n1. First step\n2. Second step\n\n"
               "Final Answer:\nRewrite the log analysis task neutrally.")
LINE_HEADER = "Thinking about it...\n\nOutput:\nDo the thing carefully."
EMPHATIC_HEADER = "Reasoning here.\n\n**Final Answer:**\nShip the rewrite."
NUMBERED_ONLY = "1. Read the failing run's log\n2. Compare against the previous\n3. Report"
PROSE = "Explain why the miner failed on the second run."


class MarkerIsAHeaderNotAWordTest(unittest.TestCase):
    """The shipped function must not truncate on an inline mention."""

    def test_inline_marker_mid_sentence_survives(self):
        self.assertEqual(shape._strip_thinking(INLINE_HEADER_MID),
                         INLINE_HEADER_MID,
                         "an inline 'Output:' mention was treated as a header, "
                         "so the rewrite lost its opening instruction")

    def test_inline_marker_late_in_sentence_survives(self):
        self.assertEqual(shape._strip_thinking(INLINE_HEADER_LATE),
                         INLINE_HEADER_LATE)

    def test_header_with_nothing_under_it_survives(self):
        """A dangling header has no answer to keep, so keep the text."""
        self.assertEqual(shape._strip_thinking(EMPTY_HEADER), EMPTY_HEADER,
                         "a header with no answer under it produced the empty "
                         "string, which makes `if s:` fall back to the raw task "
                         "and turn shaping off silently")

    def test_prose_with_no_marker_is_unchanged(self):
        self.assertEqual(shape._strip_thinking(PROSE), PROSE)

    def test_numbered_list_with_no_marker_is_unchanged(self):
        self.assertEqual(shape._strip_thinking(NUMBERED_ONLY), NUMBERED_ONLY)

    def test_inline_case_is_not_empty(self):
        """The consequence that matters: an applied rewrite is never empty."""
        for text in (INLINE_HEADER_MID, INLINE_HEADER_LATE, EMPTY_HEADER):
            self.assertTrue(shape._strip_thinking(text).strip(),
                            "shaped output was empty for %r" % (text,))


class RealHeadersAreStillStrippedTest(unittest.TestCase):
    """The feature must keep working; this fix is not 'stop stripping'."""

    def test_final_answer_header_cuts_to_the_answer(self):
        self.assertEqual(shape._strip_thinking(REAL_HEADER),
                         "Rewrite the log analysis task neutrally.")

    def test_line_initial_output_header_cuts_to_the_answer(self):
        self.assertEqual(shape._strip_thinking(LINE_HEADER),
                         "Do the thing carefully.")

    def test_markdown_emphasis_header_still_counts(self):
        self.assertEqual(shape._strip_thinking(EMPHATIC_HEADER),
                         "Ship the rewrite.")

    def test_numbered_preamble_without_marker_still_drops(self):
        """Pre-existing behaviour: a numbered reasoning preamble is removed."""
        text = "1. Consider the log\n\nDo the rewrite."
        self.assertEqual(shape._strip_thinking(text), "Do the rewrite.")


def _prefix_module():
    """Materialise ``shape`` from the PRE-FIX sha into its own directory.

    The copy lives OUTSIDE the repo so ``sys.path`` cannot fall back to the
    fixed module. ``shape`` imports only the stdlib, so one file is a whole
    tree here.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix="shape-prefix-"))
    src = subprocess.run(
        ["git", "-C", str(ROOT), "show", PREFIX_SHA + ":" + PREFIX_FILE],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    p = d / "shape_prefix.py"
    p.write_text(src, encoding="utf-8", newline="")
    # The pinned tree must actually BE the pre-fix tree. If a rewrite, a rebase
    # or a bad sha ever moved it onto the fixed side, every arm below would go
    # red claiming the defect is present -- the failure this whole pin exists to
    # stop being silent. Fail here instead, naming the cause.
    assert "THE CUT MUST BE A SECTION HEADER" not in src, (
        "PREFIX_SHA %s already contains the fix, so it is not the pre-fix tree "
        "and every arm below would fail for the wrong reason" % PREFIX_SHA[:12])
    spec = importlib.util.spec_from_file_location("shape_prefix", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PreFixBlobTruncatesByValueTest(unittest.TestCase):
    """NEGATIVE CONTROL: the defect must be present in the pre-fix blob."""

    @classmethod
    def setUpClass(cls):
        cls.pre = _prefix_module()

    def test_pre_fix_truncates_the_inline_mention(self):
        out = self.pre._strip_thinking(INLINE_HEADER_MID)
        self.assertEqual(out, "a JSON object",
                         "the pre-fix blob no longer reproduces the measured "
                         "truncation, so the control below proves nothing")

    def test_pre_fix_truncates_the_late_mention(self):
        self.assertEqual(self.pre._strip_thinking(INLINE_HEADER_LATE),
                         "a summary line per record.")

    def test_pre_fix_empties_the_dangling_header(self):
        self.assertEqual(self.pre._strip_thinking(EMPTY_HEADER), "",
                         "the empty-string case is the sharp one: it silently "
                         "turns shaping off")

    def test_pre_fix_still_had_the_real_header_feature(self):
        """So the arms are not measuring a function that did nothing at all."""
        self.assertEqual(self.pre._strip_thinking(REAL_HEADER),
                         "Rewrite the log analysis task neutrally.")

    def test_fixed_and_pre_fix_disagree_on_every_inline_case(self):
        """The pin's spine: fixed and pre-fix must differ BY VALUE."""
        diffs = 0
        for text in (INLINE_HEADER_MID, INLINE_HEADER_LATE, EMPTY_HEADER):
            if shape._strip_thinking(text) != self.pre._strip_thinking(text):
                diffs += 1
        self.assertEqual(diffs, 3,
                         "only %d of 3 inline cases differ between the fixed "
                         "tree and the pre-fix blob" % diffs)

    def test_fixed_and_pre_fix_agree_on_real_headers(self):
        """The fix must not have changed the feature it was meant to keep.

        SCOPE NOTE, because my first draft got this arm wrong by assuming too
        much. I initially listed the markdown-emphasis header here and it failed
        with 'Ship the rewrite.' != '**\nShip the rewrite.'. That is not a
        regression to paper over: consuming the closing emphasis run is a small
        DELIBERATE behaviour change, made because a header detected on an
        emphasised line would otherwise ship its own `**` as the first two
        characters of the rewrite. It is pinned separately below rather than
        folded in here, so this arm keeps measuring only what it names.
        """
        for text in (REAL_HEADER, LINE_HEADER):
            self.assertEqual(shape._strip_thinking(text),
                             self.pre._strip_thinking(text),
                             "the fix changed behaviour on a real header: %r"
                             % (text,))

    def test_emphasis_run_is_consumed_with_the_header(self):
        """Deliberate difference from pre-fix: the `**` belongs to the header."""
        self.assertEqual(shape._strip_thinking(EMPHATIC_HEADER), "Ship the rewrite.")
        # ... and the pre-fix blob shipped the emphasis run into the rewrite,
        # which is the reason this is a difference and not a regression.
        self.assertEqual(self.pre._strip_thinking(EMPHATIC_HEADER),
                         "**\nShip the rewrite.")


if __name__ == "__main__":
    unittest.main()
