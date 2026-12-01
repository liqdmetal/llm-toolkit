"""THE CLI SHAPED ITS OWN FLAGS AS THE TASK.

THE DEFECT, MEASURED 2026-12-08 AT `0906e53`
-------------------------------------------
`comms-lane/shape.py`'s `__main__` block reads its task with

    if "--system-file" in sys.argv:
        ...
        task = sys.argv[i + 2]
    else:
        task = sys.argv[1]

so it knows exactly ONE flag. Every other argument is positional, and argv[1] is
taken as the task no matter what it is. Driven through the real `__main__` block
with a patched shaper, the task string handed to the model was:

    shape.py "summarize the router rule"                -> 'summarize the router rule'
    shape.py --model qwen3.5:27b --ollama URL "..."     -> '--model'
    shape.py --sytem-file x "summarize the rule"            -> '--sytem-file'

The second line is the one that matters. The LIBRARY has accepted `model=` and
`ollama=` since `test_shape_lane_argument_is_honored.py` (2026-11-28), whose
docstring records why threading them mattered. The CLI never passes either, and
it does not reject them either -- so an operator who writes the obvious command
gets a rewrite of the literal word `--model` from the DEFAULT lane, and the
shaper bills tokens (measured on the 3090: 237 in / 125 out per call) to rewrite
a flag. Exit code 0. ROUTING.md rule 1 says exit 1 means "use the original
prompt", so nothing upstream can see that the shaped text is nonsense.

The third line is worse in kind: a TYPO is not rejected, it becomes the task.
`--sytem-file` is silently a prompt.

WHY THIS IS THE TOKEN GOAL AND NOT A COSMETIC FIX. Shaping exists to spend local
tokens to save frontier tokens. A CLI that spends local tokens producing a
rewrite of `--model` saves nothing and, if the caller applies it (as `nous_ab.py`
does with `if s: text = s`), REPLACES a real prompt with a paraphrase of a flag.
The lever is off in the direction that costs the most.

WHAT IS ASSERTED
----------------
Every arm below drives the module's real `__main__` block with `__name__ =
"__main__"` and a patched `shape_with_usage`, so no network is touched and the
only thing under test is argv handling.

    1. the documented bare form still shapes the bare task
    2. `--model` / `--ollama` are HONOURED (threaded to the lane), not shaped
    3. an unknown `--flag` is REFUSED with a non-zero exit, never shaped
    4. a flag missing its value is refused, not read off the end of argv
    5. a task appearing before a flag is still the task
    CONTROL: the pre-fix blob shapes `--model` as the task, by value

Arm 2's control matters most: a "fix" that dropped the flags silently would pass
arms 1, 3 and 4 while leaving the operator's stated lane ignored -- which is the
defect `test_shape_lane_argument_is_honored.py` was written for on the library
side. The control pins the behavioural difference rather than the presence of a
symbol.
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHAPE_PATH = ROOT / "comms-lane" / "shape.py"

#: comms-lane/shape.py at 0906e53, before this fix. A LITERAL blob: `HEAD:`
#: becomes the fix the moment this is committed.
PRE_FIX_BLOB = "5b6d7be88ad0dd9d0755012ee4241ca25f281cda"

USAGE = "usage: shape.py"


def _load(name="shape_cli_under_test"):
    """The shipping module, imported the way the rest of the suite imports it."""
    if str(ROOT / "comms-lane") not in sys.path:
        sys.path.insert(0, str(ROOT / "comms-lane"))
    spec = importlib.util.spec_from_file_location(name, SHAPE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # The CLI block must come from the SAME source as the module under
    # test. My first harness read it from the shipping file for both
    # trees, so the pre-fix arms executed the FIXED block and died on
    # `_parse_cli` -- an instrument failure that read as two red guards.
    module.cli_source = SHAPE_PATH.read_text(encoding="utf-8")
    return module


def _load_pre_fix():
    """The pinned pre-fix source, materialised as its own module."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True,
    )
    source = out.stdout.decode("utf-8")
    assert "_parse_cli" not in source, (
        "the pinned blob already carries the fix, so the control measures nothing")

    # A REAL FILE inside the package, never `exec` into a bare namespace: this
    # module resolves constants at import time and a bare exec would fail for an
    # instrument reason rather than because of the defect.
    spec = importlib.util.spec_from_loader("shape_pre_fix", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(SHAPE_PATH)
    sys.modules["shape_pre_fix"] = module
    exec(compile(source, f"<prefix {PRE_FIX_BLOB}>", "exec"), module.__dict__)
    module.cli_source = source
    return module


def _drive(module, argv, task_text="summarize the router rule"):
    """Run the module's real `__main__` block; return (rc, task, kwargs, out).

    `__name__` is set to `__main__` because the block is guarded by it. My first
    version of this harness omitted that and all three arms reported "task=None,
    rc=0" -- an instrument that could not run the code under test and read as a
    pass for the pre-fix tree.
    """
    captured: list[tuple] = []

    def fake(task, system=None, timeout=None, **kwargs):
        captured.append((task, kwargs))
        return ("REWRITE(" + str(task) + ")", {"produced_text": True,
                                               "completion_tokens": 1})

    source = module.cli_source
    block = source[source.index('if __name__ == "__main__":'):]

    ns = dict(module.__dict__)
    ns["__name__"] = "__main__"
    ns["shape_with_usage"] = fake
    # Both names, because the pre-fix CLI calls the bare `shape_with_usage`
    # while a fixed one may route through a helper that we must not stub out.
    ns["DEFAULT_SYSTEM"] = module.DEFAULT_SYSTEM

    old = sys.argv[:]
    sys.argv = [argv[0]] + list(argv[1:])
    rc = 0
    try:
        exec(compile(block, "<shape-main>", "exec"), ns)
    except SystemExit as exit_:
        rc = exit_.code if isinstance(exit_.code, int) else 1
    finally:
        sys.argv = old

    task = captured[0][0] if captured else None
    kwargs = captured[0][1] if captured else {}
    return rc, task, kwargs, captured


# ------------------------------------------------------------- the documented form


def test_the_bare_form_still_shapes_the_bare_task():
    """The one form the usage line documents must keep working."""
    rc, task, _kwargs, _c = _drive(_load(), ["shape.py", "summarize the router rule"])
    assert rc == 0, f"the documented bare invocation exited {rc}"
    assert task == "summarize the router rule", (
        "the documented bare form no longer shapes the task; it shaped %r"
        % (task,))


# --------------------------------------------------------------- the flags


def test_the_lane_flags_are_honoured_not_shaped():
    """THE GUARD. `--model`/`--ollama` must reach the lane, never become the task."""
    module = _load()
    rc, task, kwargs, _c = _drive(module, [
        "shape.py", "--model", "qwen3.5:27b", "--ollama",
        "http://203.0.113.11:11434", "summarize the router rule",
    ])

    assert rc == 0, f"the flagged invocation exited {rc}"
    assert task == "summarize the router rule", (
        "the CLI shaped %r instead of the task: a flag is being read as the "
        "prompt, so the model rewrites the word --model from the DEFAULT lane "
        "and the caller never learns its stated lane was ignored" % (task,))
    assert kwargs.get("model") == "qwen3.5:27b", (
        "the CLI accepted --model and did not thread it to the lane "
        "(kwargs=%r); the signature already promises this on the library side"
        % (kwargs,))
    assert kwargs.get("ollama") == "http://203.0.113.11:11434", (
        "the CLI accepted --ollama and did not thread it (kwargs=%r)" % (kwargs,))


def test_an_unknown_flag_is_refused_not_shaped():
    """A typo must be an error, not a prompt."""
    rc, task, _kwargs, _c = _drive(_load(), [
        "shape.py", "--sytem-file", "x", "summarize the rule",
    ])
    assert rc != 0, (
        "an unknown flag exited 0 and shaped %r: a typo became the task, and "
        "ROUTING.md rule 1 makes exit 0 mean 'the rewrite is good, use it'"
        % (task,))
    assert task is None, (
        "an unknown flag still reached the shaper with task=%r; refusing after "
        "billing local tokens is not refusing" % (task,))


def test_a_flag_missing_its_value_is_refused():
    """`--model` at the end of argv must not be read off the end of the list."""
    rc, task, _kwargs, _c = _drive(
        _load(), ["shape.py", "summarize the rule", "--model"])
    assert rc != 0, (
        "a flag with no value exited 0 and shaped %r, so argv ran past its end "
        "or the flag was swallowed" % (task,))


def test_a_task_before_a_flag_is_still_the_task():
    """Argument order must not decide which word is the prompt."""
    rc, task, kwargs, _c = _drive(_load(), [
        "shape.py", "summarize the router rule", "--model", "qwen3.5:27b",
    ])
    assert rc == 0, f"task-then-flag invocation exited {rc}"
    assert task == "summarize the router rule", (
        "with the task first the CLI shaped %r" % (task,))
    assert kwargs.get("model") == "qwen3.5:27b", (
        "the lane flag after the task was dropped (kwargs=%r)" % (kwargs,))


def test_the_usage_line_names_the_flags_it_accepts():
    """A usage string that omits accepted flags is how the flags got ignored."""
    module = _load()
    source = module.cli_source
    block = source[source.index('if __name__ == "__main__":'):]
    assert USAGE in block, "the CLI no longer prints a usage line"
    ns = dict(module.__dict__)
    ns["__name__"] = "__main__"
    old = sys.argv[:]
    sys.argv = ["shape.py"]
    captured = []
    try:
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            try:
                exec(compile(block, "<main>", "exec"), ns)
            except SystemExit:
                pass
        captured.append(buf.getvalue())
    finally:
        sys.argv = old
    text = captured[0] if captured else ""
    assert "--model" in text and "--ollama" in text, (
        "the usage line does not name --model/--ollama, so the accepted "
        "surface is again undiscoverable from the only place an operator looks: "
        "%r" % (text,))


# ------------------------------------------------------------------- the control


def test_control_the_pre_fix_cli_shapes_the_flag_as_the_task():
    """THE NEGATIVE CONTROL, by VALUE: old source, same argv, flag becomes task."""
    rc, task, _kwargs, _c = _drive(_load_pre_fix(), [
        "shape.py", "--model", "qwen3.5:27b", "--ollama",
        "http://203.0.113.11:11434", "summarize the router rule",
    ])
    # 1. the old instrument still runs to completion, so this is not a crash.
    assert rc == 0, (
        "the pre-fix CLI did not exit 0 on the flagged invocation, so this "
        "control measures a broken instrument rather than the defect")
    # 2. and it exhibits the defect by value.
    assert task == "--model", (
        "the pre-fix CLI shaped %r rather than '--model', so this file's "
        "premise is wrong" % (task,))


def test_counter_control_both_trees_shape_the_bare_form_identically():
    """The fix must ADD flag handling, never change the documented invocation.

    Without this, the control above could be satisfied by a CLI that refuses or
    mangles every input, which would be a different defect rather than a fix.
    """
    argv = ["shape.py", "summarize the router rule"]
    rc_now, task_now, _k_now, _c = _drive(_load(), argv)
    rc_pre, task_pre, _k_pre, _c2 = _drive(_load_pre_fix(), argv)

    assert (rc_now, task_now) == (rc_pre, task_pre), (
        "the bare form behaves differently between trees (%r vs %r), so the "
        "added flag handling came at the cost of the documented invocation"
        % ((rc_pre, task_pre), (rc_now, task_now)))


def test_counter_control_the_shipping_cli_still_reports_empty_output():
    """A fix that swallowed the produced_text guard would pass every arm above.

    That guard is the one that stops an empty rewrite from being piped to the
    frontier model and billed as a successful shaping; re-parsing argv must not
    lose it.
    """
    module = _load()
    source = module.cli_source
    block = source[source.index('if __name__ == "__main__":'):]

    emitted = []

    def empty(task, system=None, timeout=None, **kwargs):
        emitted.append(task)
        return ("", {"produced_text": False, "done_reason": "length",
                     "completion_tokens": 40})

    ns = dict(module.__dict__)
    ns["__name__"] = "__main__"
    ns["shape_with_usage"] = empty
    old = sys.argv[:]
    sys.argv = ["shape.py", "summarize the router rule"]
    rc = 0
    try:
        exec(compile(block, "<main>", "exec"), ns)
    except SystemExit as exit_:
        rc = exit_.code if isinstance(exit_.code, int) else 1
    finally:
        sys.argv = old

    assert emitted, "the shaper was never called, so this control is vacuous"
    assert rc != 0, (
        "an empty rewrite exited 0: a caller obeying ROUTING.md rule 1 would "
        "pipe an empty prompt to the frontier model")
