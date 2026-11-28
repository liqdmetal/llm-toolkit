"""A lane that generated tokens but returned no answer text is not a usable lane.

Standing defect class in this stack: **absent is not zero, and a figure that reads
as a measurement when nothing was measured is a lie with a number attached.**
``bench_local.py`` states the rule for the timing columns and for residency, and
``fleet_probe`` states it for lane reachability. What none of them said anything
about is the ANSWER axis: whether the lane actually produced text a caller can
use.

MEASURED 2026-12-06 against the 3090's llama.cpp lane (127.0.0.1:8090,
defiant-vision.gguf, 4 slots x 4096 ctx):

    max_tokens   content   finish_reason   completion_tokens   wall
    24           ""        length          122                 2.6 s
    32           ""        length          122                 2.6 s
    128          ""        length          122                 2.6 s
    512          "4"       length          122                 25.1 s

The server put the entire budget into ``reasoning_content`` and returned empty
``content``. Those tokens were really generated, so a decode rate computed from
``usage.completion_tokens`` is a REAL measurement of how fast the lane emits
tokens -- and that is exactly why it is dangerous. MEASURED at HEAD
189786d, through the real ``openai_once`` with ``_post`` replaced (no network,
no model, nothing generated):

    payload (choices[0].message)                     decode_tok_s  answer_state
    {"content":"","reasoning_content":"thinking..."}      11789     (absent)
    {"content":"Paris"}                                       ge     (absent)
    {"reasoning_content":"thinking..."}                   12200     (absent)

Every one of those rows carried a number and none of them said whether the lane
answered. A router reading the receipt sees an 11,789 tok/s lane -- by far the
fastest row in the table -- and sends it work it cannot do. That is the same
expensive fall-through to a billed lane this stack exists to prevent, arrived at
THROUGH the receipt, and it is the fourth surface in this repo where the answer
axis was left unnamed while the timing axis was carefully labelled.

The three states, and why they are three and not two
----------------------------------------------------
``empty``                  the server answered, the message carries no text, and
                           no reasoning was reported: nothing to use.
``budget_spent_thinking``  the server answered, ``content`` is empty, and
                           ``reasoning_content`` is non-empty: the budget went
                           to thinking and produced no answer for the caller.
``unreported``             the payload carried no ``content`` key at all: the
                           server never said. NOT the same as an empty answer --
                           inventing ``empty`` here would repeat the defect one
                           layer over, so it says "not reported".

Absence is not zero on this axis either: a missing ``content`` is ``unreported``,
never ``empty``, and never ``answered``.

The control half
----------------
A control that only proves the three states exist would pass on the pre-fix tree
by absence (``row.get('answer_state')`` is ``None`` there, and ``None`` is not
``'empty'``). So every arm here drives the PRE-FIX module, loaded from the
pinned blob, and asserts the CONFLATION by value: on that tree the empty-answer
row and the answered row are indistinguishable on the answer axis, and the
rendered table carries a tok/s figure with no sentence about the missing answer.

Pin, not HEAD
-------------
``PREFIX_SHA`` is a literal blob id for ``comms-lane/bench_local.py`` at the
commit before this fix, read with ``git cat-file blob`` (``git show <blob>:path``
dies "bad object" when the sha already names a blob). The test refuses to run if
the blob no longer contains the pre-fix sentinel, so a pin that quietly acquired
the fix fails loudly instead of silently passing.
"""
import subprocess
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'comms-lane'))

import bench_local  # noqa: E402

assert Path(bench_local.__file__).resolve() == (ROOT / 'comms-lane' / 'bench_local.py').resolve(), \
    'imported the wrong bench_local: %s' % bench_local.__file__

#: comms-lane/bench_local.py at 189786d, the commit before this fix. A literal
#: blob id, never HEAD: -- a pre-fix pin loaded from HEAD: becomes the fix the
#: moment this commit lands.
PREFIX_SHA = '89596b7251f031550cd211a2be0aba79f9c092cb'

#: The read that made an empty answer indistinguishable from a real one.
PREFIX_SENTINEL = 'dec_n = usage.get("completion_tokens")'

EMPTY_THINKING = {
    'choices': [{'message': {'role': 'assistant', 'content': '',
                             'reasoning_content': 'thinking hard about it'},
                 'finish_reason': 'length'}],
    'usage': {'prompt_tokens': 18, 'completion_tokens': 122},
}
ANSWERED = {
    'choices': [{'message': {'role': 'assistant', 'content': 'Paris'},
                 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 18, 'completion_tokens': 122},
}
NO_CONTENT_KEY = {
    'choices': [{'message': {'role': 'assistant'}, 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 18, 'completion_tokens': 122},
}
EMPTY_NO_REASONING = {
    'choices': [{'message': {'role': 'assistant', 'content': ''},
                 'finish_reason': 'length'}],
    'usage': {'prompt_tokens': 18, 'completion_tokens': 122},
}


def _load(module, payload, delay=0.001):
    """Run ``module.openai_once`` with ``_post`` stubbed. No network, no model.

    ``delay`` is not decoration: ``openai_once`` divides by a wall clock it
    measures around the call, and with a stub that returns instantly that clock
    reads 0.0, which the code treats as no measurement at all. A test that did
    not advance the clock would report the rate column as absent for a reason
    that has nothing to do with this fix -- the test failing by ABSENCE, which
    is the exact shape this control exists to rule out.
    """
    import time

    def _slow_post(*a, **kw):
        time.sleep(delay)
        return payload

    real = module._post
    module._post = _slow_post
    try:
        return module.openai_once('http://stub', 'stub-model')
    finally:
        module._post = real


def _pre_fix_module():
    """The module as it was at PREFIX_SHA, executed from the pinned blob.

    ``dataclass`` is not involved here, so a plain module object is enough; the
    namespace is registered in ``sys.modules`` anyway because a module body that
    resolves its own name would otherwise return None.
    """
    src = subprocess.run(
        ['git', '-C', str(ROOT), 'cat-file', 'blob', PREFIX_SHA],
        capture_output=True, check=True,
    ).stdout.decode('utf-8')
    if PREFIX_SENTINEL not in src:
        raise AssertionError(
            'the pinned blob %s no longer carries the pre-fix sentinel %r -- '
            'the pin has drifted and this control would measure the wrong tree'
            % (PREFIX_SHA, PREFIX_SENTINEL))
    mod = types.ModuleType('bench_local_prefix')
    mod.__file__ = str(ROOT / 'comms-lane' / 'bench_local.py')
    sys.modules['bench_local_prefix'] = mod
    exec(compile(src, '<pinned %s>' % PREFIX_SHA, 'exec'), mod.__dict__)
    return mod


class TheRateIsRealAndSaysNothing(unittest.TestCase):
    """The fix: the answer axis exists and names what the lane did."""

    def test_an_empty_answer_is_not_the_same_row_as_a_real_answer(self):
        empty = _load(bench_local, EMPTY_THINKING)
        answered = _load(bench_local, ANSWERED)
        self.assertNotEqual(
            empty.get('answer_state'), answered.get('answer_state'),
            'a lane that spent its budget thinking and returned no text was '
            'recorded identically to a lane that answered -- a router reading '
            'the receipt sees a fast lane and sends it work it cannot do')

    def test_an_empty_answer_is_named_as_budget_spent_thinking(self):
        row = _load(bench_local, EMPTY_THINKING)
        self.assertEqual(row['answer_state'], 'budget_spent_thinking')
        self.assertEqual(row['answer_chars'], 0)
        self.assertEqual(row['reasoning_chars'], len('thinking hard about it'))
        self.assertEqual(row['finish_reason'], 'length')

    def test_a_missing_content_key_is_unreported_not_empty(self):
        """ABSENT != ZERO on the answer axis too."""
        row = _load(bench_local, NO_CONTENT_KEY)
        self.assertEqual(
            row['answer_state'], 'unreported',
            'a payload carrying no content key was recorded as an empty answer '
            '-- the server never said, and inventing "empty" here repeats the '
            'defect one layer over')
        self.assertIsNone(row['answer_chars'])

    def test_the_rate_survives_because_the_tokens_were_really_generated(self):
        """The repair must not delete a real number to make the row look safe."""
        row = _load(bench_local, EMPTY_THINKING)
        self.assertIsNotNone(
            row['decode_tok_s'],
            'the rate was dropped; those 122 tokens were really decoded, so the '
            'honest fix labels the answer axis and leaves the rate alone')
        self.assertEqual(row['decode_tokens'], 122)

    def test_the_table_says_a_rate_with_no_answer_is_not_a_lane(self):
        rows = [
            dict(_load(bench_local, EMPTY_THINKING), lane='3090-llamacpp', model='defiant-vision'),
            dict(_load(bench_local, ANSWERED), lane='3090', model='defiant9b'),
        ]
        table = bench_local.render(rows)
        self.assertIn('NO answer text', table,
                      'the table printed a tok/s figure for a lane that '
                      'answered nothing, with no sentence saying so')
        self.assertIn('3090-llamacpp', table.split('NO answer text')[1],
                      'the sentence naming the silent lane did not name it')
        self.assertNotIn('3090 |', table.split('NO answer text')[1],
                         'an answering lane was named as silent')


class TheControlFailsOnThePreFixTree(unittest.TestCase):
    """Every arm here must FAIL BY VALUE if the fix is absent.

    Run against the module built from ``PREFIX_SHA``, so these are assertions
    about the pre-fix tree, not about the current one.
    """

    @classmethod
    def setUpClass(cls):
        cls.pre = _pre_fix_module()

    def test_pre_fix_carries_no_answer_axis_at_all(self):
        """Calendar check: the pre-fix row has no answer_state key."""
        row = _load(self.pre, EMPTY_THINKING)
        self.assertNotIn('answer_state', row,
                         'the pinned blob already carries answer_state -- the '
                         'pin is not pre-fix and the control below is vacuous')

    def test_pre_fix_prints_a_rate_with_no_answer_and_no_warning(self):
        """The load-bearing arm: the pre-fix table is silent about the empty answer."""
        rows = [
            {'lane': '3090-llamacpp', 'model': 'defiant-vision',
             'decode_tok_s': 11789.4, 'answer_state': None},
        ]
        table = self.pre.render(rows)
        self.assertNotIn(
            'NO answer text', table,
            'the pinned blob already warns about an empty answer -- the pin is '
            'not pre-fix and this control proves nothing')
        self.assertIn('11789.4', table,
                      'the pinned blob did not print the rate; the control is '
                      'measuring the wrong thing')

    def test_pre_fix_cannot_tell_an_empty_answer_from_a_real_one(self):
        """BY VALUE: the two rows agree on the only answer-ish thing on the row."""
        empty = _load(self.pre, EMPTY_THINKING)
        answered = _load(self.pre, ANSWERED)
        # Strip every field that is a TIMING, not an answer. wall_s and the rate
        # are wall-clock samples and differ between any two calls by construction
        # -- comparing those made this arm fail on sampling noise the first time
        # it ran, which is a test bug and not a finding about the pre-fix tree.
        # What is left is everything the pre-fix row says about the ANSWER, and
        # on that axis it says nothing at all.
        for row in (empty, answered):
            for k in ('wall_s', 'decode_tok_s'):
                row.pop(k, None)
        self.assertEqual(
            empty, answered,
            'the pinned blob already distinguished the two rows -- either the '
            'pin drifted or the fix was already present')


class CounterArms(unittest.TestCase):
    """Must pass on BOTH trees: the repair must not make a real answer silent."""

    def test_a_real_answer_is_answered(self):
        row = _load(bench_local, ANSWERED)
        self.assertEqual(row['answer_state'], 'answered')
        self.assertEqual(row['answer_chars'], len('Paris'))

    def test_a_real_answer_is_not_named_in_the_silent_sentence(self):
        rows = [dict(_load(bench_local, ANSWERED), lane='3090', model='defiant9b')]
        table = bench_local.render(rows)
        self.assertNotIn('NO answer text', table,
                         'a lane that answered was named as having returned no '
                         'answer text')
        self.assertIn('| 3090 |', table)

    def test_an_empty_answer_with_no_reasoning_is_still_not_a_lane(self):
        row = _load(bench_local, EMPTY_NO_REASONING)
        self.assertEqual(row['answer_state'], 'empty')
        self.assertIn('NO answer text',
                      bench_local.render([dict(row, lane='L', model='m')]))

    def test_a_named_unreported_answer_is_not_called_measured_empty(self):
        row = _load(bench_local, NO_CONTENT_KEY)
        table = bench_local.render([dict(row, lane='L', model='m')])
        self.assertNotIn('NO answer text', table,
                         'a server that never reported the answer was called '
                         'empty; "not reported" is not "measured empty"')
        self.assertIn('not reported by the server', table)


if __name__ == '__main__':
    unittest.main()
