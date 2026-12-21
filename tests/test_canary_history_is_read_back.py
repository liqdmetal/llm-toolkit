"""A canary that appends history must be able to READ it back.

THE DEFECT (measured 2026-12-13, llm-toolkit ce8fc46)
----------------------------------------------------
`vllm_canary.py --jsonl PATH` appends one run-level row per run, behind a comment
explaining that opening "w" would leave exactly one run in the file and make
drift undetectable by construction. Nothing ever read the file back. `summary()`
was computed from THIS run's records alone, so the printed verdict was:

    measured 0 | unmeasured 12 | tagged 0  rate=None

and "tagged 0" could not say whether it was the first clean run or the
two-hundredth. The append existed so a comparison could be made, and the
comparison was left to whoever read the file by hand -- which is why the routine's
own step ("compare this run's tagged count against the file's history rather than
against nothing") could be skipped without anything noticing.

MEASURED state of C:/testingtemp/canary-rolling.jsonl at 2026-12-13 01:0x, taken
with an ad-hoc script because the tool could not say it: 283 lines, 19 run-level
summary rows, 264 per-turn rows, tagged ever 0, 144 measured and 120 unreachable
across those runs. After the fix the tool prints that itself:

    history    19 prior run(s): tagged 0 / measured 144; with this run tagged 0 / measured 144

FOUR STATES, KEPT APART, because their remedies are opposite (this lane's standing
class): first run / prior runs present / file predates the summary row / history
unreadable or never named. Only the SECOND can produce a rate across runs.

CRLF: the module is CRLF throughout; the patch normalised its own writes and an
arm asserts no bare CR or lone LF survives, because a mixed-endings source is how
this repo's `\\n`-split edits have bitten before.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANARY = ROOT / "comms-lane" / "vllm_canary.py"

sys.path.insert(0, str(CANARY.parent))
import vllm_canary as canary  # noqa: E402


# --------------------------------------------------------------- the reading


def _write(tmp_path: Path, rows: list) -> Path:
    path = tmp_path / "rolling.jsonl"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _run_row(measured: int, tagged: int, unmeasured: int, tags=None) -> dict:
    return {"summary": {"measured": measured, "tagged": tagged,
                        "unmeasured": unmeasured,
                        "tag_counts": tags or {}}}


def test_history_counts_only_run_level_rows(tmp_path):
    """Summing per-turn rows too would count each turn against its own run AND as a turn."""
    path = _write(tmp_path, [
        _run_row(12, 1, 0, {"replacement_char": 1}),
        {"status": "measured", "tags": []},
        {"status": "measured", "tags": ["mixed_script_word"]},
        _run_row(5, 0, 2),
    ])
    history = canary.history_summary(str(path))
    assert history["prior_runs"] == 2, "two run-level rows, not four lines"
    assert history["prior_measured"] == 17
    assert history["prior_tagged"] == 1
    assert history["prior_unmeasured"] == 2
    assert history["turn_rows"] == 2
    assert history["tag_counts_ever"] == {"replacement_char": 1}, (
        "tags come from run-level tag_counts only, so a per-turn tag is not "
        "double-counted into the across-run total")


def test_first_run_in_a_new_file_is_named_not_zeroed(tmp_path):
    """An absent file is a FACT with a remedy (nothing to compare yet)."""
    history = canary.history_summary(str(tmp_path / "never-written.jsonl"))
    assert history["readable"] is True
    assert history["prior_runs"] == 0
    assert "first" in history["note"]
    assert history["note"], "a zero must say WHY it is zero"


def test_a_named_empty_path_is_not_an_absent_file():
    """'never named a history' and 'the named file is not there yet' are opposite facts."""
    history = canary.history_summary("")
    assert history["readable"] is False, (
        "no path was read, so the history was NOT compared -- reporting it as a "
        "successful read of zero runs is the absent-as-zero class")
    assert "NOT MADE" in history["note"]
    assert history["prior_runs"] == 0


def test_unreadable_history_is_not_a_zero(tmp_path):
    """A directory named as the path must not read as 'zero prior runs'."""
    history = canary.history_summary(str(tmp_path))
    assert history["readable"] is False
    assert "NOT MADE" in history["note"]


def test_a_file_predating_the_summary_row_says_so(tmp_path):
    """Prior counts are NOT RECOVERABLE from per-turn rows; the field is not zero-by-absence."""
    path = _write(tmp_path, [{"status": "measured", "tags": []} for _ in range(3)])
    history = canary.history_summary(str(path))
    assert history["readable"] is True
    assert history["prior_runs"] == 0
    assert history["turn_rows"] == 3
    assert "NOT RECOVERABLE" in history["note"], (
        "zero run rows beside three turn rows must name the legacy shape, not "
        "read as a file with no garbles")


def test_malformed_lines_are_counted_not_swallowed(tmp_path):
    path = tmp_path / "rolling.jsonl"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(_run_row(4, 0, 0)) + "\n")
        handle.write("{not json\n")
    history = canary.history_summary(str(path))
    assert history["prior_runs"] == 1
    assert history["malformed_rows"] == 1


# --------------------------------------------------- the surface, not the helper


def _main_with_refused_endpoint(monkeypatch, argv):
    """Run the tool's real main() against an endpoint that answers nothing.

    NOT a subprocess: on Windows a child process spawned under pytest's output
    capture can deadlock on inherited handles. That is a harness problem, so the
    arm calls the same entry point in-process and refuses at the socket.
    """
    def _refused(url, payload, timeout):
        raise OSError("connection refused (fixture)")

    monkeypatch.setattr(canary, "_post", _refused)
    return canary.main(argv)


def test_the_tool_prints_the_history_line(tmp_path, monkeypatch, capsys):
    """The helper existing is not the fix; the printed verdict has to carry it."""
    path = _write(tmp_path, [_run_row(12, 0, 0)])
    rc = _main_with_refused_endpoint(
        monkeypatch,
        ["--model", "qwen2.5-0.5b", "--timeout", "1", "--jsonl", str(path)],
    )
    combined = capsys.readouterr().out
    assert rc == 1, "no readable reply means the run is untrustworthy"
    assert "history" in combined, combined[-800:]
    assert "1 prior run(s)" in combined, (
        "the prior run recorded above must be named in this run's verdict")
    assert "tagged 0 / measured 12" in combined, (
        "the across-run totals must be printed, not just this run's")


def test_no_jsonl_means_not_compared_not_first_run(monkeypatch, capsys):
    _main_with_refused_endpoint(monkeypatch, ["--model", "qwen2.5-0.5b",
                                              "--timeout", "1"])
    combined = capsys.readouterr().out
    assert "NOT COMPARED" in combined, (
        "without --jsonl no history was read; saying 'first run' would assert a "
        "file state the tool never looked at")


# ------------------------------------------------------------------- the bytes


def test_the_patched_source_has_one_line_ending_kind():
    """A mixed-ending source is how this repo's edits have bitten before."""
    body = CANARY.read_bytes()
    crlf = body.count(b"\r\n")
    lone_lf = body.count(b"\n") - crlf
    bare_cr = body.replace(b"\r\n", b"").count(b"\r")
    # one kind, whichever the checkout uses: all CRLF (Windows, autocrlf) or
    # all LF (Linux, CI). Mixed is the defect.
    assert crlf == 0 or lone_lf == 0, (
        "mixed endings: %d CRLF and %d lone LF" % (crlf, lone_lf))
    assert bare_cr == 0, "%d bare CR line ending(s)" % bare_cr
