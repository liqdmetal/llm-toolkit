"""An outage printed a byte-identity verdict over zero comparisons.

THE DEFECT, MEASURED 2026-12-09 at b7c6d85e
------------------------------------------
`greedy_drift()` has three returns -- (drift, unmeasurable, compared) -- and it
returns `({}, [], [])` when NO greedy case produced a measured record at all,
which is exactly what a refused endpoint produces. `main()` then chose its print
with:

    if drift and drift_expected:  ...
    elif drift:                   ...
    elif drift_unmeasurable:      NOT COMPUTABLE ...
    else:                         "greedy drift: none (%d case(s) compared over
                                   >=2 trials each; temperature 0 was
                                   byte-identical)"

`drift_unmeasurable` is empty in an outage, so the run fell through to the LAST
branch and printed:

    greedy drift: none (0 case(s) compared over >=2 trials each;
    temperature 0 was byte-identical)

over an endpoint that answered NOTHING. Measured verbatim this run against a
refused 127.0.0.1:8000 (measured 0, unmeasured 12, tagged 0, garble_rate None).

The parenthesis carried the truth -- 0 cases -- while the sentence asserted a
byte-identity VERDICT, and the clause after the semicolon claimed temperature-0
determinism on a run containing no temperature-0 reply. That is the lane's own
standing class (a tool reporting 0 total is a broken tool, not empty data) on
the determinism axis, one state beyond the fix that introduced `--runs` at
a1e8c6a: that change separated "one trial" from "two or more" and left "no
records at all" falling through to the word "none".

WHY IT MATTERS MORE THAN A PRINT
--------------------------------
This is the standing garble/reliability duty on the 5080. An operator skimming
one line out of a total outage read "deterministic" -- and determinism is the
strongest signal this tool can produce, so the false reading was the reassuring
one. The jsonl consumer had the same gap: `greedy_drift_computable: false`
cannot distinguish an outage from a one-trial run.

THE FOURTH STATE
----------------
`greedy_drift_state` now names which of the reasons applies, in both the printed
line and the appended summary record:

    not_measured       zero greedy cases measured      (endpoint/outage)
    single_trial_only  cases measured, none twice      (pass --runs 2)
    partial            some compared, some not
    computed           at least one case compared, all measurable
"""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comms-lane"))

import vllm_canary as canary  # noqa: E402

#: The module as committed before this change.
PRE_FIX_BLOB = "b7c6d85ed5dabebfaa1c6f9ec99c6d061f15489b"


# --------------------------------------------------------------------------
# greedy_drift's own contract: an outage is empty on all three returns
# --------------------------------------------------------------------------

def _outage_records():
    """What a refused endpoint produces: records that are never 'measured'."""
    return [{"arm": arm, "case": case, "status": "unreachable"}
            for arm in ("greedy", "sampled")
            for case in ("long_english", "long_system")]


def test_an_outage_is_empty_on_all_three_returns():
    """The premise the fix rests on, asserted rather than assumed.

    If this ever stops holding, the fixture no longer models an outage and the
    arms below would pass for the wrong reason.
    """
    drift, unmeasurable, compared = canary.greedy_drift(_outage_records())
    assert (drift, unmeasurable, compared) == ({}, [], [])


def test_one_trial_is_distinguishable_from_an_outage():
    """The two states must not collapse into the same tuple.

    They do NOT: an outage has no case key at all, one trial has the case in
    `unmeasurable`. This arm exists because the print path was what collapsed
    them, and the fix moved the distinction into the summary as well.
    """
    one_trial = [{"arm": "greedy", "case": "long_english",
                  "status": "measured", "text": "same bytes"}]
    drift, unmeasurable, compared = canary.greedy_drift(one_trial)
    assert (drift, unmeasurable, compared) == ({}, ["long_english"], [])
    assert canary.greedy_drift(_outage_records()) != (drift, unmeasurable, compared)


# --------------------------------------------------------------------------
# The summary must not publish a determinism field over an empty run
# --------------------------------------------------------------------------

def test_the_summary_names_not_measured_instead_of_computable_false():
    records = _outage_records()
    result = canary.summary(records)
    result["measured"] = 0
    # Build only the fields the new block reads, then apply the same rule the
    # CLI applies, so this arm pins the RULE and not a copy of the code.
    drift, unmeasurable, compared = canary.greedy_drift(records)
    assert drift == {} and unmeasurable == [] and compared == []
    # The classifier is READ from the module, never restated: an arm that copies
    # the rule asserts a duplicate of the code and drifts from it silently.
    assert canary.drift_state(result["measured"], compared, unmeasurable) == (
        "not_measured")
    one = [{"arm": "greedy", "case": "c", "status": "measured", "text": "x"}]
    _d2, u2, c2 = canary.greedy_drift(one)
    assert canary.drift_state(1, c2, u2) == "single_trial_only"
    two = one + one
    _d3, u3, c3 = canary.greedy_drift(two)
    assert canary.drift_state(2, c3, u3) == "computed"
    # both-true must not fall through to "computed": a half-measured run is not
    # a verdict.
    assert canary.drift_state(2, c3, u2) == "partial"


def test_garble_rate_stays_none_on_an_outage():
    """Guard the neighbouring field this change must not disturb."""
    result = canary.summary(_outage_records())
    assert result["measured"] == 0
    assert result["garble_rate"] is None, (
        "a garble_rate of 0.0 over zero measured turns would read as clean")
    assert result["tagged"] == 0


# --------------------------------------------------------------------------
# The printed line, end to end against a dead endpoint
# --------------------------------------------------------------------------

def test_the_cli_prints_not_measured_against_a_dead_endpoint(tmp_path, capsys):
    """Run the real CLI at a port nothing is listening on.

    Deliberately not a mock of the drift function: the defect lived in the
    BRANCH that chose the sentence, so only the whole path proves it is gone.
    """
    jsonl = tmp_path / "canary.jsonl"
    rc = canary.main(["--model", "qwen2.5-0.5b", "--concurrency", "8",
                      "--base-url", "http://127.0.0.1:9",
                      "--jsonl", str(jsonl)])
    out = capsys.readouterr().out
    assert "greedy drift: NOT MEASURED" in out, (
        "the outage run did not say NOT MEASURED:\n" + out)
    assert "byte-identical" not in out, (
        "a byte-identity verdict was printed over a run that measured nothing")
    assert rc == 1, "an unmeasured run must not exit successfully"

    summaries = [json.loads(ln)["summary"]
                 for ln in jsonl.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and "summary" in ln]
    assert summaries, "no summary record was appended"
    assert summaries[-1]["greedy_drift_state"] == "not_measured"
    assert summaries[-1]["greedy_drift_computable"] is False


# --------------------------------------------------------------------------
# Negative control: by value on the pre-fix blob
# --------------------------------------------------------------------------

def _pre_fix_module(tmp_path):
    import importlib.util

    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout with the pre-fix blob")
    path = tmp_path / "canary_pre_fix.py"
    path.write_bytes(out.stdout)
    name = "canary_pre_fix"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def test_negative_control_the_pre_fix_printed_byte_identical(tmp_path, capsys):
    """The control asserts what the OLD code actually did.

    Not "it lacked a state field" -- it PRINTED a determinism verdict over a run
    with no measured reply, which is the reading that made an outage look fine.
    """
    pre = _pre_fix_module(tmp_path)
    pre.main(["--model", "qwen2.5-0.5b", "--concurrency", "8",
              "--base-url", "http://127.0.0.1:9"])
    out = capsys.readouterr().out
    assert "byte-identical" in out, (
        "the pre-fix blob no longer prints a byte-identity verdict on an "
        "outage, so this fixture is not measuring the defect:\n" + out)
    assert "NOT MEASURED" not in out

    # And the fixed module must disagree with it on the same endpoint.
    canary.main(["--model", "qwen2.5-0.5b", "--concurrency", "8",
                 "--base-url", "http://127.0.0.1:9"])
    fixed = capsys.readouterr().out
    assert "NOT MEASURED" in fixed and "byte-identical" not in fixed
