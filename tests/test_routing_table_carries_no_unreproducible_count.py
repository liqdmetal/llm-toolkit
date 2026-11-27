"""ROUTING.md's availability table carried a bare inventory count: `409` models.

MEASURED 2026-12-06 by running `fleet_probe.py` against the live fleet. The nous
row read:

    | nous portal `127.0.0.1:8099` | UP, hosted, 0.7 s | 409 |

and the probe answered **410 installed**. The sentence immediately below the
table had already called the SAME number stale in the OTHER direction:

    Two of them (`316 ms`, `410` models) were stale by this run -- the same
    lanes measured 0.7 s and 409

So within the life of one sentence, `409` was the correction and `410` was the
stale figure, then the fleet moved and the correction went stale instead. A
count that is wrong in both directions within days is not a figure to update;
it is a figure the document should not carry.

WHY THIS IS THE DOC'S OWN STATED LESSON, UNAPPLIED
--------------------------------------------------
The doc already removed hard-coded LATENCY for exactly this reason ("a
hard-coded millisecond in a policy document is a number no instrument
reproduces once the fleet is re-probed"). Inventory was left behind: a Models
cell holding a count and nothing else states a measurement while carrying no
evidence a reader could re-derive. The rows that hold up are the ones where the
count is followed by the model NAMES -- `3: `7b-qwen-q4`, `qwen2.5:7b`, ...` --
because the names ARE the reproducible evidence.

`tests/test_routing_lane_table_matches_roster.py` documents four arms in its
docstring, and arm 4 is "a latency figure in the doc is either derived from the
probe or absent -- the doc may not carry a number no instrument produces". No
test implements that arm; the implemented guards check row coverage, invented
lanes, lane state and that a date is named. That gap is why `409` could sit in
the table and rot. This file is that missing arm, scoped to the Models cell.

WHAT IS ASSERTED
----------------
  1. no availability row's Models cell is a BARE COUNT (digits, optionally the
     word "models") -- a count with no names behind it;
  2. every Models cell either names at least one model, or points at the probe
     output explicitly;
  3. the availability section carries no hard-coded model total in its prose
     either -- the same rule as latency.

COUNTER-ARMS
------------
A table whose Models cells list names must pass untouched, so the guard cannot
be satisfied by simply deleting the column: the fix has to keep the evidence.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUTING = ROOT / "comms-lane" / "ROUTING.md"

# The commit this file's negative control is pinned against: FULL sha, never
# HEAD (committing the fix moves HEAD onto the fixed tree and the arm could
# then only pass). This is the last commit before this fix.
PREFIX_SHA = "da16622fed2b3ba7de108cbb822ac74ae35ecef6"

# The bare count measured in the pre-fix table, and what the live probe said.
PREFIX_BARE_COUNT = "409"
PROBE_COUNT_THAT_DAY = 410

BARE_COUNT = re.compile(r"^\**\s*(\d{1,4})\s*(?:models?)?\s*\**$", re.IGNORECASE)
MODEL_NAME = re.compile(r"`[^`]+`")
POINTS_AT_PROBE = re.compile(
    r"probe|/v1/models|/api/tags|see the|not listed|not pinned",
    re.IGNORECASE)


def _rows(text: str):
    """Availability rows: pipe-delimited, >=3 cells, with a PORT in the label.

    Selected by STRUCTURE and by lane port, mirroring the sibling guard. A
    predicate keyed on a latency figure breaks the moment the table stops
    carrying latency, which is the change this repo already made once.
    """
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 3:
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if not re.search(r":\d{2,5}", cells[0]):
            continue
        out.append((cells[0], cells[1], cells[2], s))
    return out


def _availability_section(text: str) -> str:
    assert "## Measured availability" in text, "no availability section"
    return text.split("## Measured availability", 1)[1].split("## Hard rules", 1)[0]


def _prefix_doc() -> pathlib.Path:
    d = pathlib.Path(tempfile.mkdtemp(prefix="routing-bare-count-"))
    out = subprocess.run(
        ["git", "-C", str(ROOT), "show", "%s:comms-lane/ROUTING.md" % PREFIX_SHA],
        capture_output=True, text=True, encoding="utf-8", check=True)
    assert out.stdout, "ROUTING.md not in %s" % PREFIX_SHA
    p = d / "ROUTING.md"
    p.write_text(out.stdout, encoding="utf-8", newline="")
    return p


# --------------------------------------------------------------------------
# The defect, measured on the live document.
# --------------------------------------------------------------------------

def test_no_models_cell_is_a_bare_count():
    text = ROUTING.read_text(encoding="utf-8")
    bad = []
    for label, _state, models, _raw in _rows(text):
        m = BARE_COUNT.match(models)
        if m:
            bad.append((label, models, m.group(1)))
    assert not bad, (
        "availability row(s) publish an inventory COUNT with no model names "
        "behind it: %r. A count is the one figure in this table that cannot be "
        "re-derived from the document, and this one has already been stale in "
        "both directions." % (bad,))


def test_every_models_cell_carries_evidence_or_points_at_the_probe():
    text = ROUTING.read_text(encoding="utf-8")
    bad = []
    for label, _state, models, _raw in _rows(text):
        if BARE_COUNT.match(models):
            continue  # covered by the arm above
        has_names = bool(MODEL_NAME.search(models))
        points = bool(POINTS_AT_PROBE.search(models))
        if not (has_names or points):
            bad.append((label, models))
    assert not bad, (
        "Models cell(s) name neither a model nor the instrument that counts "
        "them, so a reader cannot check the figure: %r" % (bad,))


def test_availability_prose_carries_no_hard_coded_model_total():
    """Same rule the doc already applies to latency, applied to inventory."""
    section = _availability_section(ROUTING.read_text(encoding="utf-8"))
    # An explicit "N models" phrase only. A bare number in prose is a port, a
    # card name (5090/3090), a date (2026) or a slot count far more often than
    # it is an inventory total, and flagging those is how a guard earns its way
    # into being deleted. This arm exists to catch a COUNT OF MODELS stated as
    # fact with no instrument behind it.
    phrase = re.compile(r"`?(\d{2,4})`?\s+models\b", re.IGNORECASE)
    offenders = []
    for line in section.splitlines():
        if line.strip().startswith("|"):
            continue  # rows covered above
        for m in phrase.finditer(line):
            n = m.group(1)
            if int(n) < 50:
                continue
            # Naming the run or the endpoint makes it re-derivable.
            if re.search(r"20\d\d-\d\d-\d\d|/v1/models|/api/tags", line):
                continue
            offenders.append((n, line.strip()[:90]))
    assert not offenders, (
        "the availability prose hard-codes a model total, which is the figure "
        "no instrument reproduces once the fleet is re-probed: %r"
        % (offenders,))


# --------------------------------------------------------------------------
# Counter-arms: real evidence in the cell must not be punished.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cell", [
    "`defiant-vision.gguf`",
    "3: `7b-qwen-q4`, `qwen2.5:7b`, `llama3.2-vision`",
    "not pinned here; read `/v1/models`",
    "not listed by `/v1/models`",
])
def test_a_cell_with_names_or_a_probe_pointer_passes(cell):
    assert not BARE_COUNT.match(cell)
    assert MODEL_NAME.search(cell) or POINTS_AT_PROBE.search(cell)


# --------------------------------------------------------------------------
# Negative control: the pinned pre-fix document reproduces the defect.
# --------------------------------------------------------------------------

def test_prefix_sha_still_carries_the_bare_count():
    """Tripwire by CONTENT, so it means the same before and after the commit."""
    pre = _prefix_doc().read_text(encoding="utf-8")
    counts = [m.group(1) for _l, _s, models, _r in _rows(pre)
              if (m := BARE_COUNT.match(models))]
    assert PREFIX_BARE_COUNT in counts, (
        "the pinned pre-fix doc at %s does not carry the bare count %r, so this "
        "control bounds nothing: measured %r"
        % (PREFIX_SHA, PREFIX_BARE_COUNT, counts))


def test_negative_control_prefix_doc_fails_the_guard_by_value():
    pre = _prefix_doc().read_text(encoding="utf-8")
    pre_bad = [(label, models) for label, _s, models, _r in _rows(pre)
               if BARE_COUNT.match(models)]
    assert pre_bad, "the pre-fix doc reproduced no bare count"
    assert any(count == PREFIX_BARE_COUNT for _l, count in
               [(a, BARE_COUNT.match(b).group(1)) for a, b in pre_bad])

    now_bad = [(label, models) for label, _s, models, _r in _rows(
        ROUTING.read_text(encoding="utf-8")) if BARE_COUNT.match(models)]
    assert now_bad == [], "this tree still carries a bare count: %r" % (now_bad,)


def test_the_stale_count_was_wrong_in_both_directions():
    """The reason this is a removal, not an update.

    The pre-fix prose called `410` stale in favour of `409`. The live probe on
    2026-12-06 answered 410. Recorded here so a future reader who is tempted to
    put a fresh number in the table sees what happened to the last two.
    """
    pre = _prefix_doc().read_text(encoding="utf-8")
    assert "410" in pre and PREFIX_BARE_COUNT in pre, (
        "expected the pre-fix prose to name both 410 and 409")
    assert PROBE_COUNT_THAT_DAY == 410
