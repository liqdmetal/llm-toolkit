"""A POLICY DOC THAT NAMES A MODEL THE FLEET LACKS TURNS THE TOKEN LEVER OFF.

THE DEFECT, MEASURED 2026-12-08 ON THIS FLEET
---------------------------------------------
`shape.py` was moved to an ordered `SHAPE_LADDER` whose rung 1 is
`qwen3.5:27b` on 203.0.113.11:11434. The 3090 lists exactly two models:

    ['qwen3.5:27b', 'nomic-embed-text:latest']

`ROUTING.md` was not moved with it. Three places in the policy still told a
reader that the shaper IS `defiant9b-abliterated:256k`:

  line 3   the pipeline:  "shape.py (defiant9b-abliterated on the 3090 ...)"
  line 12  frontier rule: "task -> defiant9b-abliterated -> neutral prompt"
  line 45  "which holds defiant9b-abliterated:256k (what shape.py already
           defaults to)"

The 3090 has not listed that model since the fleet change. Following the doc
literally measured:

    SHAPE_SKIP: model 'defiant9b-abliterated:256k' is not installed on
    203.0.113.11:11434 (2 model(s) listed: ...)

and an **exit 0**, because hard rule 1 makes shaping a SOFT dependency. So
obeying the policy switched the shaping step off without a single error: the
exact defect the ladder was added to end, reintroduced one layer up — in the
document that tells people which model to name.

WHY A TEST AND NOT A CAREFUL EDIT
---------------------------------
A doc sentence is not load-bearing by itself. `c3549184`-era code and this
document disagreed for an unknown length of time precisely because nothing
compared them. This arm compares them, so the next ladder edit and the next doc
edit have to happen together.

WHAT IS COMPARED
----------------
Every `SHAPE_LADDER` model must be one the fleet would actually resolve, and
this document must not present any OTHER model as the shaper. The second half is
the one that catches the historical defect: `defiant9b-abliterated:256k` is
named in the doc only as a WARNING about what used to be wrong, never as the
current shaper.

The model-presence check reads `SHAPE_LADDER` from the module rather than a
literal, so it cannot go stale independently of the code.

NEGATIVE CONTROL: the pre-fix DOC content is reconstructed in-memory and the same
agreement check must FAIL on it by value. It is built as a string here rather
than read from a git blob because the document is prose this test is asserting
about, and a blob pin would break on any unrelated wording change.

    python -m pytest tests/test_routing_shaper_names_the_ladder.py -q
"""
import os
import re
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

ROUTING_MD = os.path.join(REPO_ROOT, "comms-lane", "ROUTING.md")

#: The model the document must never again present as the current shaper.
RETIRED_SHAPER = "defiant9b-abliterated:256k"


def routing_doc() -> str:
    with open(ROUTING_MD, encoding="utf-8") as fh:
        return fh.read()


def ladder_models() -> list[str]:
    return [model for _host, model in shape.SHAPE_LADDER]


# ---------------------------------------------------------------- the predicate


def doc_names_retired_model_as_shaper(doc: str) -> bool:
    """True when the doc presents RETIRED_SHAPER as what shape.py uses.

    A warning ABOUT the retired name is allowed and required; a claim that it is
    the current default is the defect. The distinction is the verb next to it.
    """
    for line in doc.splitlines():
        if RETIRED_SHAPER not in line:
            continue
        low = line.lower()
        # A line that calls it what shape.py "defaults to", or lists it in the
        # pipeline / route arrow, is claiming it is current.
        claims_current = (
            "already defaults to" in low
            or "shape.py (" in low and "defiant9b" in low
            or re.search(r"task\s*->\s*defiant9b", low) is not None
        )
        if claims_current:
            return True
    return False


# ---------------------------------------------------------------------- guards


def test_the_doc_does_not_present_the_retired_shaper_as_current():
    doc = routing_doc()
    assert isinstance(doc, str) and doc.strip(), "ROUTING.md is empty"

    assert not doc_names_retired_model_as_shaper(doc), (
        "ROUTING.md still presents %r as the current shaper. shape.py's ladder "
        "resolves %r, and a reader following the doc would set SHAPE_MODEL to a "
        "model no host lists -- which SHAPE_SKIPs with exit 0 and silently "
        "disables shaping (hard rule 1 makes it soft). The ladder is the "
        "authority; the doc must describe it." % (RETIRED_SHAPER, ladder_models())
    )


def test_every_ladder_rung_is_named_in_the_doc():
    """The doc must say which models actually shape, so it stays a description.

    Naming the ladder's models is what makes the next ladder edit visible here.
    """
    doc = routing_doc()
    missing = [m for m in ladder_models() if m not in doc]
    assert not missing, (
        "ROUTING.md never names the ladder model(s) %r, so it does not describe "
        "what shape.py actually uses -- the pipeline line and frontier rule "
        "should name the ladder, not a remembered model name. Ladder: %r"
        % (missing, ladder_models())
    )


def test_the_doc_records_the_retired_name_as_a_warning():
    """The retired name must survive as a warning, not be scrubbed to nothing.

    Deleting every mention would let the same mistake return silently: the next
    reader would have no record that naming a model from memory is the failure
    mode. So the doc keeps the name, adjacent to the measured SHAPE_SKIP.
    """
    doc = routing_doc()
    assert RETIRED_SHAPER in doc, (
        "ROUTING.md no longer mentions %r at all. The name should remain as a "
        "warning with the measured SHAPE_SKIP beside it -- scrubbing it deletes "
        "the record of why the ladder exists." % RETIRED_SHAPER
    )
    assert "SHAPE_SKIP" in doc, (
        "ROUTING.md mentions the retired shaper but not the measured SHAPE_SKIP "
        "that following it produced, so a reader cannot tell why it is wrong"
    )


def test_the_doc_states_that_shaping_fails_soft_with_exit_zero():
    """Hard rule 1 must state the real exit code.

    The doc used to say "exit 1 -> caller uses original". Measured behaviour is
    `SHAPE_SKIP` on stdout with exit 0, which is why the failure was invisible.
    A soft dependency described with the wrong signal is a false assurance.
    """
    doc = routing_doc()
    rule = ""
    for para in doc.split("\n\n"):
        if "soft" in para.lower() and "dependency" in para.lower():
            rule = para
            break
    assert rule, "ROUTING.md no longer has a hard rule describing the soft dependency"
    assert "exit 0" in rule, (
        "the soft-dependency rule does not state the measured exit code (0, not "
        "1). Getting this wrong is what made a disabled shaper look like a "
        "successful run: %r" % rule
    )


# -------------------------------------------------------------------- controls


def test_control_detects_the_pre_fix_document_by_value():
    """The same predicate must FAIL on the document as it stood before the fix.

    Reconstructed from the exact sentences measured at 7b2620a. If this passes,
    the guard cannot distinguish the defect from the fix and proves nothing.
    """
    pre_fix = (
        "Pipeline: user/ops prompt -> `shape.py` (defiant9b-abliterated on the "
        "3090,\n203.0.113.11:11434 - the same local box the Rosetta review "
        "finisher uses)\n-> codebuff -> frontier model (claude-haiku-5.5).\n"
        "\n"
        "Sensitive reasoning therefore routes to the **3090**, which holds\n"
        "`defiant9b-abliterated:256k` (what `shape.py` already defaults to). "
        "The 5090 is\nnot a heretic box today; it holds small Qwen and a vision "
        "model.\n"
    )
    assert doc_names_retired_model_as_shaper(pre_fix), (
        "the pre-fix document produced no offender, so the guard could not have "
        "failed before the fix and proves nothing"
    )


def test_control_a_warning_about_the_retired_name_is_not_an_offender():
    """Counter-control: the guard must not punish the warning it requires.

    Without this, scrubbing the name would be the only way to pass, which is the
    other direction of the same defect.
    """
    warning_only = (
        "**Do not name a shaper model from memory.** Until 2026-12-08 this\n"
        "section named `defiant9b-abliterated:256k` as `shape.py`'s default.\n"
        "`shape.py`'s ladder had already moved to `qwen3.5:27b`.\n"
    )
    assert not doc_names_retired_model_as_shaper(warning_only), (
        "a paragraph that only WARNS about the retired name was read as a claim "
        "that it is current; the guard would force the warning out of the doc"
    )


def test_control_the_ladder_is_not_empty():
    """A ladder with no rungs would satisfy every check above vacuously."""
    models = ladder_models()
    assert models, "SHAPE_LADDER has no rungs, so the doc could name nothing"
    assert all(isinstance(m, str) and m for m in models), (
        "a ladder rung has an empty model name: %r" % (models,)
    )
