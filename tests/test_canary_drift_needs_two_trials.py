"""The canary published a byte-identity claim it never compared.

THE MEASURED DEFECT
-------------------
MEASURED 2026-12-08 at a1e8c6a, both tools against the same endpoint in the same
session:

    vllm_canary.py --concurrency 8            (default --runs 1)
        -> "greedy drift: none (temperature 0 was byte-identical)"

    vllm_batch_invariance.py --levels 1,8
        -> c=1 INVARIANT
           c=8 DIVERGENT, 3 distinct outputs of 8
           first departure: ' ensuring' -> ' several' at token 5, gap 0.0334 nats

The canary said "identical" and the fleet said "divergent", and the canary was the
one with no measurement behind the word.

WHY IT HAPPENS
--------------
Drift was computed by collecting the greedy record for each case into a SET and
reporting cases whose set had more than one element. With the default `--runs 1`
each case contributes exactly ONE record, so every set holds one element,
`len(texts) > 1` is never true, and `drift` is `{}` BY CONSTRUCTION -- not because
the bytes matched, but because nothing was ever compared.

The report then printed "none (temperature 0 was byte-identical)", which is this
lane's own standing defect on the determinism axis: **a tool reporting 0 total is a
broken tool, not empty data.** Here the zero is a drift count, and the tool read it
as a clean bill of health for batch determinism.

`--runs` exists precisely to make the comparison possible; the print did not
require that it be used.

THE FIX IS THREE STATES, NOT TWO
--------------------------------
    drift non-empty                   a case really did produce different bytes
    drift empty, some case at <2      NOT COMPUTABLE -- nothing was compared
    drift empty, all cases at >=2     a real "none"

Collapsing the middle into either neighbour is the defect. "None" would repeat the
false claim; "finding" would report an anomaly nobody measured.

MEASURED after the fix, through the real CLI:

    --runs 1  -> "greedy drift: NOT COMPUTABLE -- 6 of 6 greedy case(s) had ONE
                 trial; pass --runs 2 to compare bytes"
    --runs 2  -> "greedy drift: {'long_english': 2, 'overlong': 2} -- EXPECTED at
                 concurrency 8 (batch numerics, not a fault)"

The 2-of-8 divergence the standing fact records is now VISIBLE through the canary
instead of being denied by it.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANARY = ROOT / "comms-lane" / "vllm_canary.py"

#: The pre-fix source, pinned as a LITERAL blob sha. Never `HEAD:` -- once this
#: commit lands, HEAD IS the fix and the control would measure nothing.
PRE_FIX_BLOB = "b8d6bcb598a84dbf9aff2f6686de1d9a68b842b4"

sys.path.insert(0, str(ROOT / "comms-lane"))

import vllm_canary as C  # noqa: E402


def _rec(case, text, arm="greedy", status="measured"):
    return {"case": case, "arm": arm, "status": status, "text": text}


# --------------------------------------------------------------- the guard


def test_one_trial_per_case_is_not_computable_not_clean():
    """THE GUARD. This is the default invocation, and it claimed byte-identity."""
    records = [_rec("long_english", "abc")]
    drift, unmeasurable, compared = C.greedy_drift(records)
    assert drift == {}, "one trial cannot produce drift"
    assert unmeasurable == ["long_english"], (
        "a case with ONE trial must be reported as unmeasurable; without this the "
        "empty drift below is indistinguishable from a real 'none'")
    assert compared == [], compared


def test_two_trials_that_differ_are_drift():
    records = [_rec("long_english", "abc"), _rec("long_english", "abd")]
    drift, unmeasurable, compared = C.greedy_drift(records)
    assert drift == {"long_english": 2}, drift
    assert unmeasurable == []
    assert compared == ["long_english"]


def test_two_trials_that_match_are_a_real_none():
    """Counter-arm: the guard must not fire on a genuine invariance result."""
    records = [_rec("long_english", "abc"), _rec("long_english", "abc")]
    drift, unmeasurable, compared = C.greedy_drift(records)
    assert drift == {}
    assert unmeasurable == [], (
        "a case with two identical trials IS measurable; calling it unmeasurable "
        "would make a legitimate 'none' look like a tool failure")
    assert compared == ["long_english"]


def test_a_mixed_run_separates_the_cases():
    """One case compared, one not: the run is neither clean nor computable."""
    records = [
        _rec("long_english", "abc"), _rec("long_english", "abc"),
        _rec("overlong", "xyz"),
    ]
    drift, unmeasurable, compared = C.greedy_drift(records)
    assert drift == {}
    assert unmeasurable == ["overlong"]
    assert compared == ["long_english"]


def test_only_greedy_measured_records_count():
    records = [
        _rec("a", "x", arm="sampled"),
        _rec("a", "y", status="unmeasured"),
    ]
    drift, unmeasurable, compared = C.greedy_drift(records)
    assert drift == {} and unmeasurable == [] and compared == [], (
        "a sampled arm or an unmeasured turn must not enter the drift comparison")


def test_drift_requires_differing_text_not_differing_records():
    """Three records that share two distinct texts are drift count 2, not 3."""
    records = [
        _rec("a", "x"), _rec("a", "y"), _rec("a", "x"),
    ]
    drift, _u, compared = C.greedy_drift(records)
    assert drift == {"a": 2}, (
        "drift counts DISTINCT TEXTS; counting records would report 3 and make a "
        "two-armed outcome look like three")


def test_the_report_cannot_say_none_without_a_comparison():
    """Source-level, and stated as the weaker thing it is.

    It proves the ORDER of the three branches: a run with unmeasurable cases takes
    the NOT COMPUTABLE branch before the `none` branch is reachable. The runtime
    half is covered by the arms above and by the CLI measurement in the docstring.
    """
    text = CANARY.read_text(encoding="utf-8")
    # Anchor on the PRINT statements. My first version used text.index() over the
    # whole file and matched this module's own docstring and the source comment
    # ABOVE the prints, so it "found" the old phrase at line 280 and failed while
    # the code was correct. Cost two red arms; the fixture was wrong.
    prints = [ln for ln in text.splitlines() if "print(" in ln and "drift" in ln]
    joined = chr(10).join(prints)
    assert '"  greedy drift: NOT COMPUTABLE' in joined, prints
    not_computable = joined.index("NOT COMPUTABLE")
    none_branch = joined.index('greedy drift: none (')
    assert not_computable < none_branch, (
        "the not-computable branch must be tested before the 'none' branch, or a "
        "single-trial run reaches 'none' again")


def test_the_none_branch_states_how_many_were_compared():
    """A 'none' with no denominator is the same defect one layer down.

    THE ANCHOR MUST NAME print(). My first version searched for the phrase alone,
    so it matched this module's own DOCSTRING (line 280) and the source COMMENT
    above the branch (line 427) instead of the print at 482 -- and failed against
    correct code twice. Reading source by substring is how that happens; the arm
    now requires the statement to be a print.
    """
    lines = CANARY.read_text(encoding="utf-8").splitlines()
    idx = [i for i, ln in enumerate(lines)
           if "print(" in ln and "greedy drift: none (" in ln]
    assert idx, "no print() statement emits the 'none' line"
    # The print is a MULTI-LINE CONCATENATION; join its continuation lines up to
    # the line that closes via the % interpolation.
    chunk = []
    for ln in lines[idx[0]:idx[0] + 6]:
        chunk.append(ln.strip())
        if ln.rstrip().endswith(")"):
            break
    joined = " ".join(chunk)
    assert "compared" in joined, (
        "the 'none' line must state how many cases were compared; a bare 'none' "
        f"is a claim without a denominator. Read: {joined!r}")
    assert "%d" in joined, (
        f"the count must be interpolated, not hard-coded. Read: {joined!r}")
    assert "trials" in joined, (
        "the 'none' line must say the comparison had >=2 trials each, which is "
        f"what makes 'none' answerable at all. Read: {joined!r}")


def test_the_result_carries_the_basis_fields():
    """Downstream readers need the three states in the JSON, not only on stdout."""
    text = CANARY.read_text(encoding="utf-8")
    for key in ("greedy_drift_cases_compared", "greedy_drift_unmeasurable",
                "greedy_drift_computable"):
        assert key in text, f"result is missing {key}"


# ------------------------------------------- negative control, by value


def _pre_fix_source():
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    if out.returncode != 0:
        pytest.skip(f"not a git checkout, cannot read {PRE_FIX_BLOB}")
    return out.stdout.decode("utf-8")


def test_negative_control_the_pre_fix_canary_had_no_such_distinction():
    """CONTROL: pre-fix, the capability is ABSENT, not merely different.

    Absent is the honest statement: there was no way for any caller -- output or
    JSON -- to learn that the drift question had not been asked.
    """
    src = _pre_fix_source()
    assert "greedy_drift_unmeasurable" not in src
    assert "greedy_drift_computable" not in src
    assert "NOT COMPUTABLE" not in src
    # ...and it is the real canary, so the control reads the right file.
    assert "greedy drift: none (temperature 0 was byte-identical)" in src, (
        "the pre-fix blob does not carry the claim this change replaces, so it is "
        "not the tree the guard was written about")
    assert "def summary(records" in src


def test_negative_control_is_not_vacuous():
    src = CANARY.read_text(encoding="utf-8")
    assert hasattr(C, "greedy_drift")
    assert "NOT COMPUTABLE" in src
    assert PRE_FIX_BLOB != "", "a placeholder blob would make the control vacuous"
    # The extraction must not have left a duplicate inline copy behind.
    assert src.count("drift, drift_unmeasurable, drift_compared = greedy_drift(") == 1
