"""A numeric operator setting must not take the module down at import.

THE MEASURED DEFECT
-------------------
`shape.py` read its two numeric settings with bare conversions at module scope:

    TIMEOUT = int(os.environ.get("SHAPE_TIMEOUT", "180"))
    PROBE_TIMEOUT = float(os.environ.get("SHAPE_PROBE_TIMEOUT", "2.0"))

while their sibling `SHAPE_LADDER`, two hundred lines down, refuses every
malformed value with a message naming the variable, what was expected, and the
fact that the built-in was not substituted silently. The asymmetry is the defect.

MEASURED 2026-12-04 at blob 0f656e0d:

    SHAPE_TIMEOUT=180s        -> ValueError: invalid literal for int()
    SHAPE_TIMEOUT=            -> ValueError: invalid literal for int()
    SHAPE_PROBE_TIMEOUT=fast  -> ValueError: could not convert to float
    SHAPE_TIMEOUT=0           -> accepted: a zero-second generation timeout

Three costs, in order:

1. It fires at IMPORT. `shape` is imported by `comms-lane/fleet_probe.py` (three
   sites) and `comms-lane/nous_ab.py`, so one typo in a timeout makes the
   shaper, the fleet probe and the A/B harness unimportable -- including every
   test module that imports them. A numeric setting may not take down a module.
2. The traceback names `int()` and a line number, never the variable or a legal
   range: the operator is told a Python builtin failed, not which setting is
   wrong. `SHAPE_TIMEOUT=` (empty) is the case a shell produces from an unset
   variable and reads identically to a typo.
3. It dies BEFORE the CLI's own degrade path. ROUTING.md rule 1 is that a call
   exiting 1 uses its original prompt; a traceback is not that statement, and an
   operator cannot tell an unreadable config from a down box.

THE REPAIR, AND WHAT IT MAY NOT DO
----------------------------------
A malformed value is NAMED and the default stands for it, recorded in
`CONFIG_PROBLEMS` rather than warned into a stderr nobody reads. The caller
decides whether that is fatal: the CLI treats it as an input error (exit 2, the
code it already uses for a bad argument) and names the setting, while an
importing module keeps working.

It must NOT silently accept a value it cannot honour, and it must NOT silently
substitute the default either -- both are the one-silence-two-causes class this
repo keeps meeting. A valid value is still honoured exactly, and a
non-positive one is refused rather than treated as "no timeout".

MEASURED AFTER THE FIX (same commands):

    SHAPE_TIMEOUT=180s        -> imports; TIMEOUT 180; problem names SHAPE_TIMEOUT
    SHAPE_TIMEOUT=            -> imports; problem says it is set but empty
    SHAPE_PROBE_TIMEOUT=fast  -> imports; problem names SHAPE_PROBE_TIMEOUT
    SHAPE_TIMEOUT=0           -> imports; problem says it must be > 0
    SHAPE_TIMEOUT=600 SHAPE_PROBE_TIMEOUT=0.5 -> 600 / 0.5, no problem
    CLI with SHAPE_TIMEOUT=180s -> SHAPE_CONFIG line + exit 2 (was a traceback)
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LANE = HERE.parent / "comms-lane"
SHAPE = LANE / "shape.py"

if str(LANE) not in sys.path:
    sys.path.insert(0, str(LANE))


def _reimport(monkeypatch, **env):
    """Import shape under `env`, from scratch, and hand back the module."""
    for key in ("SHAPE_TIMEOUT", "SHAPE_PROBE_TIMEOUT", "SHAPE_OLLAMA",
                "SHAPE_MODEL", "SHAPE_LADDER"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delitem(sys.modules, "shape", raising=False)
    import shape
    return shape


# --------------------------------------------------------------------- guards

def test_a_malformed_timeout_does_not_break_the_import(monkeypatch):
    """The defect itself: this raised ValueError at import."""
    shape = _reimport(monkeypatch, SHAPE_TIMEOUT="180s")
    assert shape.TIMEOUT == 180, "the default must stand while the value is named"
    assert shape.CONFIG_PROBLEMS, "a malformed value must be recorded, not swallowed"
    assert "SHAPE_TIMEOUT" in shape.CONFIG_PROBLEMS[0]
    assert "180s" in shape.CONFIG_PROBLEMS[0], (
        "the message must quote what the operator actually wrote")


def test_an_empty_timeout_is_not_the_same_sentence_as_a_typo(monkeypatch):
    """`SHAPE_TIMEOUT=` is what a shell produces from an unset variable.

    It is a different mistake from `180s`, so it gets a different sentence; one
    message for both is the class this repo keeps closing.
    """
    empty = _reimport(monkeypatch, SHAPE_TIMEOUT="").CONFIG_PROBLEMS[0]
    typo = _reimport(monkeypatch, SHAPE_TIMEOUT="180s").CONFIG_PROBLEMS[0]
    assert empty != typo
    assert "empty" in empty.lower()
    assert "not a number" in typo.lower()


def test_a_malformed_probe_timeout_is_named_too(monkeypatch):
    shape = _reimport(monkeypatch, SHAPE_PROBE_TIMEOUT="fast")
    assert shape.PROBE_TIMEOUT == 2.0
    assert any("SHAPE_PROBE_TIMEOUT" in p for p in shape.CONFIG_PROBLEMS)


def test_a_valid_value_is_honoured_exactly(monkeypatch):
    """The earn-it arm: a fix that ignored real settings would be a new bug."""
    shape = _reimport(monkeypatch, SHAPE_TIMEOUT="600",
                      SHAPE_PROBE_TIMEOUT="0.5")
    assert shape.TIMEOUT == 600
    assert shape.PROBE_TIMEOUT == 0.5
    assert shape.CONFIG_PROBLEMS == ()


def test_a_non_positive_timeout_is_refused_not_accepted(monkeypatch):
    """The pre-fix code accepted 0 -- a zero-second generation timeout."""
    shape = _reimport(monkeypatch, SHAPE_TIMEOUT="0")
    assert shape.TIMEOUT == 180
    assert any("greater than zero" in p for p in shape.CONFIG_PROBLEMS)


def test_the_cli_names_the_setting_and_exits_2(tmp_path):
    """A bad config is the caller's mistake, not a down box.

    ROUTING.md rule 1 reserves exit 1 for "use your original prompt". A
    traceback satisfied neither statement; exit 2 is the code this CLI already
    uses for a bad argument.
    """
    env = dict(os.environ)
    env["SHAPE_TIMEOUT"] = "180s"
    run = subprocess.run(
        [sys.executable, str(SHAPE), "hello"],
        capture_output=True, text=True, env=env, cwd=str(LANE),
        stdin=subprocess.DEVNULL, timeout=120)
    assert run.returncode == 2, (
        f"expected the input-error exit, got {run.returncode}: "
        f"{(run.stderr or '')[:300]}")
    assert "SHAPE_CONFIG" in (run.stderr or ""), (
        "the cause must be named on stderr, not left as a traceback")
    assert "SHAPE_TIMEOUT" in (run.stderr or "")
    assert "ValueError" not in (run.stderr or ""), (
        "a Python builtin's name is not a message about the operator's setting")


# ----------------------------------------------------------- negative controls

def test_control_the_pre_fix_blob_dies_at_import(monkeypatch):
    """By value on the pre-fix source: it must still raise at import.

    A control that only greps for `int(` would measure prose. This writes the
    pre-fix two lines to a module, imports them under a malformed value, and
    requires the ValueError the fix removed.
    """
    blob = "TIMEOUT = int(os.environ.get('SHAPE_TIMEOUT', '180'))\n"
    path = tmp_path_file = HERE / "_prefix_numeric_env_control_tmp.py"
    path.write_text("import os\n" + blob, encoding="utf-8", newline="")
    try:
        monkeypatch.setenv("SHAPE_TIMEOUT", "180s")
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_prefix_numeric_env_control_tmp", path)
        mod = importlib.util.module_from_spec(spec)
        with pytest.raises(ValueError):
            spec.loader.exec_module(mod)
    finally:
        path.unlink(missing_ok=True)
        sys.modules.pop("_prefix_numeric_env_control_tmp", None)


def test_control_the_fixed_module_lacks_the_bare_conversion():
    """And the fix must not still be doing it: no bare conversion at module scope."""
    source = SHAPE.read_text(encoding="utf-8")
    assert "int(os.environ.get(\"SHAPE_TIMEOUT\"" not in source, (
        "the bare int() the fix replaced is still present")
    assert "float(os.environ.get(\"SHAPE_PROBE_TIMEOUT\"" not in source, (
        "the bare float() the fix replaced is still present")
    # The guard that proves the check above can see a difference.
    assert "_read_number(" in source
