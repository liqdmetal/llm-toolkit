"""A probe that FAILED is not a lane that answered with nothing.

WHY THIS EXISTS
---------------
``bench_local.render`` prints one row per lane. Two cells in that table are the
expensive ones: the decode rate and the on-GPU residency. The file already
carries two separate docstring-level fixes for collapsing absent into zero on
those axes, and this is the third, on the ERROR axis.

The pre-fix source did state the rule in a comment -- a 401 means "Not FAILED
and not down: the port answered and refused us" -- and then inserted its
``continue`` BEFORE the neighbouring ``FAILED`` arm, so the ``FAILED`` arm was
unreachable code. Every genuine failure fell through the loop, skipped both
arms, and landed in the residency block.

MEASURED 2026-12-09 at bec12cd2a2f4f3406f895f7b6ffa516fbeef0866, through the
real ``render()`` with rows shaped exactly as ``measure()`` builds them
(residency probed before the samples, so an error row always carries a
``residency_state``):

    lane          probe                rendered on-GPU cell
    l3090-vllm    connection refused   engine reports no weights
    ollama-3090   timed out            none loaded

and the error text appeared NOWHERE in the table.

WHY THAT IS THE STANDING DEFECT CLASS AND NOT COSMETIC. ``engine reports no
weights`` is the cell a HEALTHY vLLM lane renders as -- it is a fact about the
engine, not about the lane's health. ``none loaded`` is the cell an ollama lane
that answered with an empty ``/api/ps`` renders as. So a lane that was never
reachable was rendered identically to a lane that was reached and found idle,
and the two have opposite remedies: retry the lane versus dispatch nowhere.

It is also the same sentence the table's own footer would have contradicted had
it fired: the renderer prints a "not measurable" note for lanes whose answer
text was unreported, and an error row's answer axis is unreported for the same
reason. The row silently claimed a measurement instead.

The control is by value on the pre-fix blob: it executes the real pre-fix
``render`` and asserts it produced the misleading cell, so the guard cannot be
satisfied by a reader that refuses every payload.
"""
import importlib.util
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "comms-lane" / "bench_local.py"

#: A literal BLOB id of comms-lane/bench_local.py at HEAD before the fix --
#: never HEAD~1, which slides.
PRE_FIX_BLOB = "bec12cd2a2f4f3406f895f7b6ffa516fbeef0866"


def _load_module(source, name):
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture(scope="module")
def live_module():
    spec = importlib.util.spec_from_file_location("bench_local_live", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pre_fix_module():
    """The real pre-fix renderer, executed, not described."""
    got = subprocess.run(
        ["git", "cat-file", "-p", PRE_FIX_BLOB],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert got.returncode == 0, got.stderr
    return _load_module(got.stdout, "bench_local_pre_fix")


def _error_row(lane, model, error, residency_state, residency, **kw):
    """Shaped exactly as ``measure()`` returns it on the error path."""
    row = {"lane": lane, "model": model, "kind": kw.pop("kind", "openai"),
           "base_url": "http://127.0.0.1:0", "auth": "none",
           "residency": residency, "residency_state": residency_state,
           "error": error}
    row.update(kw)
    return row


# ---------------------------------------------------------------- the defect


def test_a_refused_probe_is_named_failed_and_not_a_weights_report(live_module):
    row = _error_row("l3090-vllm", "q27b-fast",
                     "URLError: <urlopen error [WinError 10061] "
                     "No connection could be made>",
                     "engine_reports_no_weights", None)
    table = live_module.render([row])
    assert "**FAILED**" in table, table
    assert "10061" in table, "the cause must reach the operator: " + table
    assert "engine reports no weights" not in table, (
        "a lane that never answered rendered as a fact about the engine: "
        + table)


def test_a_timed_out_ollama_lane_is_not_reported_as_none_loaded(live_module):
    row = _error_row("ollama-3090", "defiant", "TimeoutError: timed out",
                     "empty", [], kind="ollama")
    table = live_module.render([row])
    assert "**FAILED**" in table, table
    assert "timed out" in table, table
    assert "none loaded" not in table, table


def test_the_error_text_is_in_the_row_a_reader_scans(live_module):
    """The cause must be in the lane's own line, not only in the footer."""
    row = _error_row("nous", "solar-mini", "HTTP 503: upstream unavailable",
                     "unprobed", None)
    table = live_module.render([row])
    line = [ln for ln in table.splitlines() if ln.startswith("| nous ")]
    assert len(line) == 1, table
    assert "503" in line[0], line[0]


# ------------------------------------------------- the state that must NOT move


def test_a_keyed_lane_still_reads_as_up_and_not_failed(live_module):
    """The fix must not swallow the 401 distinction it sits beside."""
    row = _error_row("l5090-vllm", "q27b-int4", "HTTP 401: no key",
                     "engine_reports_no_weights", None, unauthorized=True)
    table = live_module.render([row])
    assert "**needs a key**" in table, table
    assert "**FAILED**" not in table, table


def test_a_healthy_lane_publishes_no_weights_unchanged(live_module):
    """The control for the cell itself: a real healthy lane keeps its wording."""
    row = {"lane": "l3090-vllm", "model": "q27b-fast", "kind": "openai",
           "base_url": "http://127.0.0.1:0", "auth": "none",
           "residency": None, "residency_state": "engine_reports_no_weights",
           "decode_tok_s": 41.2, "prefill_tok_s": 900.0}
    table = live_module.render([row])
    assert "engine reports no weights" in table, table
    assert "**FAILED**" not in table, table
    assert "41.2" in table, table


def test_a_measured_zero_rate_is_still_a_measurement(live_module):
    """Zero and absent must stay apart on the rate axis after this change."""
    zero = {"lane": "a", "model": "m", "residency": [], "residency_state": "empty",
            "decode_tok_s": 0.0}
    absent = {"lane": "b", "model": "m", "residency": [], "residency_state": "empty"}
    table = live_module.render([zero, absent])
    a = [ln for ln in table.splitlines() if ln.startswith("| a ")][0]
    b = [ln for ln in table.splitlines() if ln.startswith("| b ")][0]
    assert "| 0.0 |" in a, a
    assert "| \u2014 |" in b, b


# --------------------------------------------------- control, by value, pre-fix


def test_control_the_pre_fix_renderer_called_a_refused_probe_a_weights_report(
        pre_fix_module):
    """Asserts what the pre-fix code ACTUALLY did, on its own blob."""
    row = _error_row("l3090-vllm", "q27b-fast",
                     "URLError: <urlopen error [WinError 10061] "
                     "No connection could be made>",
                     "engine_reports_no_weights", None)
    table = pre_fix_module.render([row])
    assert "**FAILED**" not in table, (
        "the pre-fix blob already rendered FAILED, so this pin is not testing "
        "the fix: " + table)
    assert "engine reports no weights" in table, table
    assert "10061" not in table, (
        "the pre-fix blob already surfaced the cause, so the arm is vacuous: "
        + table)


def test_control_the_pre_fix_renderer_dropped_the_error_entirely(
        pre_fix_module):
    """A 503 from a lane that is otherwise idle: pre-fix said 'unmeasured'."""
    row = _error_row("nous", "solar-mini", "HTTP 503: upstream unavailable",
                     "unprobed", None)
    table = pre_fix_module.render([row])
    assert "503" not in table, table
    assert "**FAILED**" not in table, table


def test_control_the_pre_fix_401_arm_still_worked(pre_fix_module):
    """The fix must be scoped to the dead arm, not to the 401 arm beside it."""
    row = _error_row("l5090-vllm", "q27b-int4", "HTTP 401: no key",
                     "engine_reports_no_weights", None, unauthorized=True)
    table = pre_fix_module.render([row])
    assert "**needs a key**" in table, table
