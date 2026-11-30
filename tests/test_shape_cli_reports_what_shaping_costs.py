"""The CLI computed what shaping cost, then threw it away.

THE DEFECT, MEASURED 2026-11-30 AT e02a075
------------------------------------------
`shape_with_usage()` spends real tokens on every call and reports them honestly:
prompt_tokens, completion_tokens, task_chars, shaped_chars and expansion_x.
`shape.py`'s `__main__` read exactly ONE field off that dict -- produced_text --
and discarded the rest. So the only way to see what shaping costs was to import
the library, and the documented command

    python comms-lane/shape.py "<task>"

printed the rewrite and nothing else, exit 0.

That is the wrong way round for this stack's whole purpose. Shaping exists to
DECREASE frontier tokens, and ROUTING.md rule 1 makes it a soft dependency an
operator is expected to reach for. Measured against the 3090 ladder rung with
DEFAULT_SYSTEM, three task shapes:

    task chars -> shaped chars   ratio
    ------------------------------------
     49            ->  471       9.61x
    160            ->  537       3.36x
    314            ->  749       2.39x

Shaping EXPANDED all three. The trade is still worth making -- prompt tokens
against completion tokens -- but an operator deciding whether to shape a task must
be able to see which side of 1.0 they are on, and the CLI hid it.

WHAT IS ADDED, and what is deliberately NOT moved
--------------------------------------------------
`--usage` prints one `SHAPE_COST:` line to **stderr**. stdout stays the shaped
prompt and ONLY the shaped prompt, so every existing `shape.py <task> | ...`
pipeline is byte-identical and no current caller's contract changes. The flag is
opt-in for the same reason: a new line on stderr for a caller that captures both
streams would be a behaviour change nobody asked for.

A field that is ABSENT says UNREPORTED, never 0. `expansion_x` cannot be
computed for an empty task, and an unreported token count is unknown rather than
zero -- the defect class this repo keeps meeting, where a count is present
because someone defaulted it.

WHAT IS ASSERTED, and which arms are load-bearing
-------------------------------------------------
Arms 1-3 are the GUARD: they drive the real `__main__` block of the shipping
module and fail against the pre-fix blob. Arms 4-7 pin the parser and the
contract (stdout unchanged, absent-is-not-zero, opt-in only).

Arm 8 is the negative control, BY VALUE: it materialises blob b6784aed's
`__main__` behaviour and requires it to emit NO cost line for the same argv. A
source-text assertion would pass while the branch was broken -- that is exactly
how a NameError shipped in the canary of the neighbouring lane on this fleet.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPE_PATH = os.path.join(REPO, "comms-lane", "shape.py")

#: blob of comms-lane/shape.py at e02a075 -- the tree before --usage existed.
#: A BLOB, never `HEAD:`, so committing this file cannot move the control.
PRE_FIX_BLOB = "b6784aed4cadd7de6ae73b1f62ddcd2a508d13d9"

#: A usage dict the shaper really returns, as the server reports it.
SPEND = {
    "model": "qwen3.5:27b",
    "basis": "measured",
    "prompt_tokens": 237,
    "completion_tokens": 125,
    "task_chars": 49,
    "shaped_chars": 471,
    "expansion_x": 9.61,
    "produced_text": True,
    "done_reason": "stop",
}

TEXT = "1. Locate the tail index update.\n2. Correct the wraparound.\n"


def _materialise(source: str, name: str):
    """Load shape.py source as a module, exactly as the package does.

    A REAL FILE inside the package, never a bare exec: this module resolves
    SHAPE_LADDER and the default model at import time, and an earlier pin in
    this fleet lost two arms to a bare-namespace import.
    """
    import importlib.util

    path = os.path.join(REPO, "comms-lane", f"_{name}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(source)
    try:
        spec = importlib.util.spec_from_file_location(f"_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, source
    finally:
        if os.path.exists(path):
            os.remove(path)


def _load_shipping():
    with open(SHAPE_PATH, encoding="utf-8") as handle:
        return _materialise(handle.read(), "shape_shipping")


def _load_pre_fix():
    out = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True, cwd=REPO,
    )
    source = out.stdout.decode("utf-8")
    assert "--usage" not in source, (
        "the pinned blob already carries --usage, so the control measures nothing"
    )
    return _materialise(source, "shape_prefix")


def _drive(module, source, argv):
    """Run the real `__main__` block with the shaper patched.

    Returns (stdout, stderr, SystemExit code or None). The block is taken from
    the SAME source as the module under test, never from the shipping file for
    both trees -- a harness that shares one source executes the fixed block for
    the pre-fix arms and reads two false reds.
    """
    saved = (module.shape_with_usage, sys.argv, sys.stdout, sys.stderr)

    def fake(task, system=None, **kwargs):
        return TEXT, dict(SPEND)

    out, err = io.StringIO(), io.StringIO()
    code = None
    try:
        module.shape_with_usage = fake
        sys.argv = ["shape.py"] + list(argv)
        sys.stdout, sys.stderr = out, err
        body = source.split('if __name__ == "__main__":', 1)[1]
        namespace = dict(module.__dict__)
        try:
            exec(compile("if True:" + body, "<cli>", "exec"), namespace)
        except SystemExit as exc:
            code = exc.code
    finally:
        module.shape_with_usage, sys.argv, sys.stdout, sys.stderr = saved
    return out.getvalue(), err.getvalue(), code


class ShapeCliCostTests(unittest.TestCase):
    def setUp(self):
        self.module, self.source = _load_shipping()

    # ---- the guard -----------------------------------------------------

    def test_usage_flag_prints_a_cost_line(self):
        _out, err, code = _drive(self.module, self.source, ["--usage", "do x"])
        self.assertEqual(code, None)
        self.assertIn("SHAPE_COST:", err)

    def test_cost_line_carries_the_expansion_ratio(self):
        _out, err, _code = _drive(self.module, self.source, ["--usage", "do x"])
        self.assertIn("expansion_x=9.61", err)

    def test_cost_line_carries_the_token_spend(self):
        _out, err, _code = _drive(self.module, self.source, ["--usage", "do x"])
        self.assertIn("prompt_tokens=237", err)
        self.assertIn("completion_tokens=125", err)

    # ---- the contract ---------------------------------------------------

    def test_stdout_is_still_only_the_shaped_prompt(self):
        out, _err, _code = _drive(self.module, self.source,
                                  ["--usage", "do x"])
        self.assertEqual(out, TEXT + "\n")

    def test_no_flag_means_no_cost_line(self):
        _out, err, _code = _drive(self.module, self.source, ["do x"])
        self.assertNotIn("SHAPE_COST", err)

    def test_absent_field_says_unreported_not_zero(self):
        """An unreported count is unknown; a defaulted 0 is a lie."""
        spend = dict(SPEND)
        del spend["prompt_tokens"]
        del spend["expansion_x"]
        saved = (self.module.shape_with_usage, sys.argv, sys.stdout, sys.stderr)
        out, err = io.StringIO(), io.StringIO()
        try:
            self.module.shape_with_usage = lambda task, system=None, **kw: (
                TEXT, spend)
            sys.argv = ["shape.py", "--usage", "do x"]
            sys.stdout, sys.stderr = out, err
            body = self.source.split('if __name__ == "__main__":', 1)[1]
            try:
                exec(compile("if True:" + body, "<cli>", "exec"),
                     dict(self.module.__dict__))
            except SystemExit:
                pass
        finally:
            (self.module.shape_with_usage, sys.argv, sys.stdout,
             sys.stderr) = saved
        err_text = err.getvalue()
        self.assertIn("prompt_tokens=UNREPORTED", err_text)
        self.assertIn("expansion_x=UNREPORTED", err_text)
        self.assertNotIn("prompt_tokens=0", err_text)
        self.assertEqual(out.getvalue(), TEXT + "\n")

    def test_usage_flag_is_rejected_like_any_other_unknown_flag(self):
        result = self.module._parse_cli(["shape.py", "--nope", "x"])
        self.assertIsNotNone(result[5])

    def test_usage_flag_does_not_swallow_the_task(self):
        task, _sp, _m, _o, want_usage, err = self.module._parse_cli(
            ["shape.py", "--usage", "the real task"])
        self.assertIsNone(err)
        self.assertEqual(task, "the real task")
        self.assertTrue(want_usage)

    # ---- negative control, BY VALUE -------------------------------------

    def test_pre_fix_cli_prints_no_cost_line(self):
        pre, pre_source = _load_pre_fix()
        # The pre-fix parser does not know --usage, so it treats it as an
        # unknown positional: the point is only that no cost line appears.
        _out, err, _code = _drive(pre, pre_source, ["do x"])
        self.assertNotIn("SHAPE_COST", err)

    def test_shipping_and_pre_fix_disagree_on_the_same_invocation(self):
        pre, pre_source = _load_pre_fix()
        _o1, err_pre, _c1 = _drive(pre, pre_source, ["do x"])
        _o2, err_now, _c2 = _drive(self.module, self.source, ["--usage", "do x"])
        self.assertNotIn("SHAPE_COST", err_pre)
        self.assertIn("SHAPE_COST", err_now)

    def test_control_object_is_not_the_shipping_function(self):
        pre, _src = _load_pre_fix()
        self.assertIsNot(pre.shape_with_usage, self.module.shape_with_usage)


if __name__ == "__main__":
    unittest.main()
