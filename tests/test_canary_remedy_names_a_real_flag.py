"""The canary's own remedy named a flag the tool did not accept.

`summarize()` prints, when turns spend their whole budget before emitting
content:

    NOTE 6 turn(s) spent the whole max_tokens before emitting content and were
    NOT scored -- raise --max-tokens or this run measured no answer on them

MEASURED 2026-12-14 at blob 2cf3d98e, running that exact recommendation:

    $ python comms-lane/vllm_canary.py --model q27b-fast \\
          --base-url http://192.168.1.124:8082 --max-tokens 256
    vllm_canary.py: error: unrecognized arguments: --max-tokens 256
    rc=2

The parser's whole option set was --base-url, --model, --runs, --jsonl,
--timeout, --repeat-long, --concurrency. So the one action the tool recommended
for the one fault it had just diagnosed was the action it refused to accept, and
the operator's only route was to edit LONG_FORM_BUDGET in the source.

WHY THIS IS THE LANE'S STANDING CLASS, NOT A TYPO
-------------------------------------------------
`no_text_cause` was already fixed (a15248c) to stop scoring a spent budget as
garble, and the NOTE exists precisely to name that third state out loud. Naming
a state and then naming an impossible remedy is the same failure one level up:
the report told the truth about the fault and lied about the fix. A reader who
trusted it would conclude the harness could not be reconfigured.

THE FLOOR, NOT A CAP
--------------------
`--max-tokens` raises each case's budget and never lowers it. That asymmetry is
load-bearing: the overlong arm carries 700 tokens because the failure this lab
actually suffered was a coherent HEAD with a degraded TAIL, and at 96 tokens
that arm never reaches a tail worth scoring. An operator passing 256 to unstick
a reasoning model must not silently cut that arm to 256 and lose the very
property it measures -- which a naive `dict(params, max_tokens=args.max_tokens)`
would have done while looking correct.

A value at or below the 96-token default is REFUSED rather than ignored, because
it cannot raise anything: accepting it would produce a run the operator believes
was reconfigured and was not.
"""
from pathlib import Path
import ast
import json
import re
import subprocess
import sys

import pytest

_LANE = Path(__file__).resolve().parents[1] / "comms-lane"
_CANARY = _LANE / "vllm_canary.py"

#: Literal pre-fix blob, never `HEAD:` -- HEAD: becomes the fix on commit.
PREFIX_SHA = "2cf3d98e4a6e3fbcdf235741697a58424e8424d7"

sys.path.insert(0, str(_LANE))
try:
    import vllm_canary as canary  # noqa: E402
finally:
    sys.path.pop(0)


def _parser_options() -> set[str]:
    """Every option string the CLI's own parser accepts."""
    parser = canary.main.__globals__["argparse"].ArgumentParser()
    # Build it the way main() does, without calling main(): main() parses argv
    # and runs a live endpoint, which is not what this arm is about.
    import argparse

    parser = argparse.ArgumentParser()
    # Re-derive from main's source instead of duplicating the flag list, so a
    # new flag cannot drift out of this arm's idea of what exists.
    source = _CANARY.read_text(encoding="utf-8", errors="replace")
    body = source[source.index("def main("):]
    return set(re.findall(r'"(--[a-z][a-z-]*)"', body))


def _remedy_flags(text: str) -> list[str]:
    """Flags named in operator-facing prose. Comments and docstrings excluded."""
    return re.findall(r"--[a-z][a-z-]+", text)


def _pre_fix_source() -> str:
    repo = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        ["git", "cat-file", "blob", PREFIX_SHA],
        cwd=str(repo), capture_output=True, text=True)
    assert out.returncode == 0, (
        "cannot materialise the pinned pre-fix blob: %s" % out.stderr)
    return out.stdout


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_CANARY)] + args,
        capture_output=True, text=True, timeout=120)


# --------------------------------------------------------------------------
# The budget floor
# --------------------------------------------------------------------------

def test_no_override_leaves_every_case_exactly_as_it_was():
    """A default run must be byte-for-byte the run it was before the flag."""
    for params in (canary.GREEDY, canary.SAMPLED):
        for case, _prompt in canary.GOLDEN_PROMPTS:
            if case in canary.LONG_FORM_BUDGET:
                continue
            got = canary.budget_for(case, params)
            assert got is params, (
                "case %r: an unflagged run returned a copy, so the request "
                "changed without anyone asking" % case)
            assert got["max_tokens"] == params["max_tokens"]


def test_the_long_form_arm_keeps_its_own_budget_without_an_override():
    assert canary.budget_for("overlong", canary.GREEDY)["max_tokens"] == 700


def test_an_override_raises_a_short_case():
    got = canary.budget_for("short_ascii", canary.GREEDY, 256)
    assert got["max_tokens"] == 256
    assert canary.GREEDY["max_tokens"] == 96, "the shared dict was mutated"


def test_an_override_never_cuts_the_long_form_arm():
    """THE ASYMMETRY THAT MATTERS: a raise for one arm must not shrink another."""
    got = canary.budget_for("overlong", canary.GREEDY, 256)
    assert got["max_tokens"] == 700, (
        "an override of 256 cut the 700-token arm to 256, destroying the tail "
        "it exists to score")


def test_an_override_above_the_long_form_budget_raises_it_too():
    assert canary.budget_for("overlong", canary.GREEDY, 800)["max_tokens"] == 800


def test_an_override_does_not_mutate_the_shared_param_dicts():
    canary.budget_for("short_ascii", canary.GREEDY, 512)
    canary.budget_for("short_ascii", canary.SAMPLED, 512)
    assert canary.GREEDY["max_tokens"] == 96
    assert canary.SAMPLED["max_tokens"] == 96


def test_the_floor_is_derived_from_the_param_dicts_not_restated():
    """A second literal is how two readers of one rule come to disagree."""
    assert canary.BASE_BUDGET == min(
        int(p["max_tokens"]) for p in (canary.GREEDY, canary.SAMPLED))


# --------------------------------------------------------------------------
# The CLI accepts what the remedy tells the operator to type
# --------------------------------------------------------------------------

def test_the_remedy_names_a_flag_the_parser_accepts():
    """THE GUARD THAT WOULD HAVE CAUGHT THIS.

    Its subject is the set of flags in the remedy BLOCK, checked against the
    parser's own option strings. Not the wording of the sentence, which can be
    rephrased freely, and not a substring of the whole file, which would pick up
    every comment that mentions a flag.
    """
    source = _CANARY.read_text(encoding="utf-8", errors="replace")
    start = source.index('if result["budget_exhausted"]:')
    # The block ends at the next statement at the same indent level. Slicing on
    # a trailing format-string fragment broke as soon as that line wrapped, so
    # the end is found structurally instead of by text.
    rest = source[start:]
    end = rest.index("\n    history = result[\"history\"]")
    remedy = rest[:end]
    named = set(_remedy_flags(remedy))
    assert named, "the remedy block names no flag at all; this arm is vacuous"
    accepted = _parser_options()
    missing = named - accepted
    assert not missing, (
        "the NOTE tells the operator to use %s and the parser does not accept "
        "it; accepted: %s" % (sorted(missing), sorted(accepted)))


def test_the_help_lists_the_flag():
    out = _run_cli(["--help"])
    assert out.returncode == 0
    assert "--max-tokens" in out.stdout


def test_the_cli_accepts_a_raising_value():
    """rc is 2 for a parse error; anything else means the flag was taken."""
    out = _run_cli(["--model", "unused", "--max-tokens", "256",
                    "--base-url", "http://127.0.0.1:9"])
    assert "unrecognized arguments" not in (out.stderr + out.stdout)


@pytest.mark.parametrize("value", [96, 64, 0, -5])
def test_a_value_that_cannot_raise_anything_is_refused(value):
    out = _run_cli(["--model", "unused", "--max-tokens", str(value)])
    assert out.returncode == 2, (
        "accepted --max-tokens %d, which leaves every case unchanged, so the "
        "operator would believe a run was reconfigured when it was not"
        % value)
    assert "cannot raise anything" in out.stderr


# --------------------------------------------------------------------------
# Negative control, by value, on the pre-fix blob
# --------------------------------------------------------------------------

def test_the_pinned_pre_fix_canary_rejects_the_flag_its_remedy_names(tmp_path):
    """CONTROL BY VALUE: pre-fix source refuses the remedy it prescribes."""
    blob = tmp_path / "vllm_canary_prefix.py"
    blob.write_text(_pre_fix_source(), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(blob), "--model", "unused", "--max-tokens", "256"],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 2, (
        "the pre-fix blob accepted --max-tokens, so this control measures "
        "nothing and the defect was never there")
    assert "unrecognized arguments" in out.stderr


def test_the_pinned_pre_fix_source_has_no_floor_logic():
    """Second half of the control: the CONCEPT is absent, not just the flag.

    The subject is `budget_for`'s PARAMETER LIST, read from the AST. An earlier
    draft searched the source for the word "override" and matched the module's
    pre-existing comment "Default vLLM sampling parameters have been overridden"
    -- a guard whose subject was a topic rather than the code, satisfied by
    prose. A signature cannot be rephrased.
    """
    src = _pre_fix_source()
    tree = ast.parse(src)
    functions = {n.name: n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)}
    assert "budget_for" in functions, "the pinned blob has no budget_for"
    args = [a.arg for a in functions["budget_for"].args.args]
    assert args == ["case", "params"], (
        "the pre-fix budget_for already took a third parameter (%r), so it had "
        "the floor concept and this control measures nothing" % (args,))
