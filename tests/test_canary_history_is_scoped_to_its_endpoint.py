"""The canary's history was a sum over every machine it had ever probed.

THE DEFECT (measured 2026-12-19, llm-toolkit 7c4400f, blob 8fca85fe)
-------------------------------------------------------------------
`--jsonl PATH` appends a run-level row per run, and `history_summary()` sums the
prior rows to answer "has this endpoint ever produced a garble". Nothing in that
sum read WHICH endpoint the rows came from; the rows carried `endpoint` and
`model` and no code consulted either. Handing the function three rows measured
against a different serving stack returned:

    history_summary(path) -> prior_runs 3, prior_measured 36, prior_tagged 15,
                             tag_counts_ever {'replacement_char': 15}

while the run asking the question was a DIFFERENT endpoint and model. Those
figures were then printed beside this run's own counts as a baseline, under
"with this run tagged N / measured M".

WHY IT MATTERS IN BOTH DIRECTIONS. The question the canary exists to answer is
"does THIS serving stack corrupt text". A prior total borrowed from another
machine can:
  * HIDE this endpoint's first fault behind a cleaner history, so a fresh garble
    reads as a regression from someone else's clean run; or
  * send an operator to debug a 5080 with a 3090's evidence, which is an
    expensive trap of exactly the kind this file has been burnt by before.

THE FIX IS A SPLIT, NOT A RELABEL. `prior_runs` keeps its existing meaning (run
rows in the file), because that fact is true and worth keeping. Beside it:
`prior_runs_same_endpoint`, `prior_runs_other_endpoint`, `other_endpoints` (the
labels, so the output can name them) and `prior_runs_scope_unknown` for rows that
recorded no endpoint at all -- which cannot be placed on either side and must not
be silently folded into "same". `scope_stated` says whether a scope was asked
for, so an unscoped total cannot be read as a scoped one.

NEGATIVE CONTROL, by value: PRE_FIX_BLOB is the literal blob of
comms-lane/vllm_canary.py at 7c4400f -- never HEAD or HEAD~1, since a pin that
reads the file it pins proves nothing and a revision expression re-resolves as
commits land. It must answer the same total for a foreign history AND lack every
one of the new keys.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANARY_REL = "comms-lane/vllm_canary.py"
sys.path.insert(0, str(ROOT / "comms-lane"))

import vllm_canary as canary  # noqa: E402

# The blob of CANARY_REL at commit 7c4400f, before this change.
PRE_FIX_BLOB = "8fca85fee49360f66c4b435f1f4b4726dc9ef527"

HERE = "http://127.0.0.1:8000"
HERE_MODEL = "qwen2.5-0.5b"
THERE = "http://192.168.1.124:11434"
THERE_MODEL = "qwen3.5:27b"


def _row(endpoint, model, measured=12, tagged=0, tags=None):
    run = {"measured": measured, "tagged": tagged,
           "tag_counts": tags or {}}
    if endpoint is not None:
        run["endpoint"] = endpoint
    if model is not None:
        run["model"] = model
    return json.dumps({"summary": run})


def _write(tmp_path, rows, name="hist.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


# --- guards: RED on the pre-fix tree --------------------------------------


def test_a_foreign_history_is_not_counted_as_a_baseline(tmp_path):
    """The measured defect: three runs from another stack, reported as prior."""
    path = _write(tmp_path, [_row(THERE, THERE_MODEL, tagged=5,
                                  tags={"replacement_char": 5})] * 3)

    h = canary.history_summary(path, endpoint=HERE, model=HERE_MODEL)

    assert h["prior_runs"] == 3, "the file holds three run rows"
    assert h["prior_runs_same_endpoint"] == 0, (
        "a run measured against another serving stack was counted as a prior "
        "run for this one")
    assert h["prior_runs_other_endpoint"] == 3
    assert h["prior_runs_scope_unknown"] == 0


def test_the_other_endpoints_are_named_not_just_counted(tmp_path):
    """A count of foreign runs cannot tell the operator WHICH stack they were."""
    path = _write(tmp_path, [_row(THERE, THERE_MODEL)] * 2)

    h = canary.history_summary(path, endpoint=HERE, model=HERE_MODEL)

    assert h["other_endpoints"] == {"%s / %s" % (THERE, THERE_MODEL): 2}, (
        "the foreign runs were counted but not attributed, so the operator "
        "cannot tell which stack the totals came from")


def test_a_run_row_with_no_endpoint_is_unknown_not_same(tmp_path):
    """A row predating the field cannot be placed; guessing is the defect."""
    path = _write(tmp_path, [_row(None, None), _row(HERE, HERE_MODEL)])

    h = canary.history_summary(path, endpoint=HERE, model=HERE_MODEL)

    assert h["prior_runs_scope_unknown"] == 1, (
        "a row that recorded no endpoint was folded into one side of the split")
    assert h["prior_runs_same_endpoint"] == 1


def test_an_unscoped_call_says_it_was_unscoped(tmp_path):
    """The one-argument call is still allowed, but must not look scoped."""
    path = _write(tmp_path, [_row(THERE, THERE_MODEL)])

    h = canary.history_summary(path)

    assert h["scope_stated"] is False, (
        "an unscoped total reported itself as scoped, which is the reading "
        "this change exists to stop")
    assert h["prior_runs_same_endpoint"] == 0
    assert h["prior_runs_other_endpoint"] == 0
    assert h["prior_runs"] == 1, "the plain total must survive an unscoped call"


# --- controls: must pass on BOTH trees ------------------------------------


def test_a_same_endpoint_history_still_counts_as_prior(tmp_path):
    """The split must not empty a history that IS this endpoint's."""
    path = _write(tmp_path, [_row(HERE, HERE_MODEL)] * 2)

    h = canary.history_summary(path, endpoint=HERE, model=HERE_MODEL)

    assert h["prior_runs_same_endpoint"] == 2
    assert h["prior_runs_other_endpoint"] == 0
    assert h["prior_tagged"] == 0


def test_an_absent_file_is_still_first_run_not_zero_foreign(tmp_path):
    h = canary.history_summary(str(tmp_path / "nope.jsonl"),
                              endpoint=HERE, model=HERE_MODEL)
    assert h["prior_runs"] == 0
    assert h["prior_runs_other_endpoint"] == 0
    assert h["readable"] is True, "an absent file is a readable empty history"


def test_a_named_empty_path_is_still_not_compared():
    h = canary.history_summary("", endpoint=HERE, model=HERE_MODEL)
    assert h["readable"] is False, "an unnamed path is not a clean history"
    assert "NOT MADE" in h["note"]


def test_scoping_by_model_alone_still_splits(tmp_path):
    """Endpoint-only and model-only scoping are both legitimate."""
    path = _write(tmp_path, [_row(THERE, THERE_MODEL), _row(HERE, HERE_MODEL)])
    h = canary.history_summary(path, model=HERE_MODEL)
    assert h["prior_runs_same_endpoint"] == 1
    assert h["prior_runs_other_endpoint"] == 1


# --- negative control: by value, on the pinned pre-fix blob ---------------


def _load_pre_fix(tmp_path):
    """Materialise the pre-fix module from its blob and import it."""
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True, check=False)
    if out.returncode != 0 or not out.stdout:
        # A control that cannot load its subject measures nothing, so this
        # fails rather than skipping.
        raise AssertionError(
            "the pinned pre-fix blob %s is not obtainable from git (rc=%s, "
            "stderr=%r)"
            % (PRE_FIX_BLOB, out.returncode,
               out.stderr.decode("utf-8", "replace")[:200]))

    target = ROOT / "comms-lane" / "_pre_fix_vllm_canary.py"
    target.write_bytes(out.stdout)
    try:
        import importlib
        sys.path.insert(0, str(ROOT / "comms-lane"))
        mod = importlib.import_module("_pre_fix_vllm_canary")
    finally:
        target.unlink()
    return mod


def test_control_the_pre_fix_blob_could_not_scope_its_history(tmp_path):
    """The control must reproduce the defect, or the guards above prove nothing."""
    pre = _load_pre_fix(tmp_path)
    path = _write(tmp_path, [_row(THERE, THERE_MODEL, tagged=5,
                                  tags={"replacement_char": 5})] * 3)

    plain = pre.history_summary(path)
    assert plain["prior_runs"] == 3
    assert plain["prior_measured"] == 36, (
        "the pre-fix blob does not total the history at all, so this control "
        "is measuring something other than the endpoint-scoping defect")

    # Every new key must be ABSENT on the pre-fix tree.
    for key in ("prior_runs_same_endpoint", "prior_runs_other_endpoint",
                "other_endpoints", "prior_runs_scope_unknown", "scope_stated"):
        assert key not in plain, (
            "the pre-fix blob already publishes %r, so it is not the tree "
            "this change is measured against" % key)

    # And the real function must refuse the signature the pre-fix blob lacks.
    with pytest.raises(TypeError):
        pre.history_summary(path, endpoint=HERE, model=HERE_MODEL)
