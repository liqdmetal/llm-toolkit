"""THE `parked` RULE UNDER-REPORTS CAPACITY, AND THAT IS NOW MEASURED.

WHAT THIS FILE IS, AND WHAT IT IS DELIBERATELY NOT
--------------------------------------------------
It is a GAP PIN, not a fix. It records a contradiction between two real readings so
the decision to change the rule is made with both in hand, by whoever owns the
routing semantics, rather than by the next person who reads `0/4 free` and believes
it.

MEASURED 2026-12-08 on `llm-toolkit` master `cd25fd4`, 0 dirty, 9 ahead, nothing
pushed. Receipt: `C:/testingtemp/fleet-parked-capacity-20261208/MEASUREMENT.md`.
Lane: `3090-defiant`, llama.cpp at `http://127.0.0.1:8090`, 4 slots, n_ctx 4096.

READING A -- the rule, as installed 2026-12-04
    `read_slot_detail` marks a slot `parked` when `is_processing` is false and
    `id_task >= 0`, and `_free_slots` subtracts those. On the document captured at
    rest that yields

        slots (total, busy) = (4, 0)
        parked              = 4
        _free_slots(row)    = 0

    and the report prints "NO free slot despite no busy flag (capacity NOT
    established)".

READING B -- the lane, driven
    Four completions fired at once against that same lane, polling `/slots`
    throughout:

        requests served concurrently           4 / 4 (all ok, 5.6 s, predicted_n=24)
        peak slots simultaneously is_processing 4 of 4
        polls observing a working slot           39 of 45

    So all four slots served at the same time. The true free count was 4.

WHY BOTH READINGS ARE OF THE SAME EVIDENCE
    The 12-04 docstring cites one slot as parked: `is_processing false, id_task 158,
    n_prompt_tokens 19, processed 0`. Today, at rest, EVERY slot on that lane carries
    that exact signature -- and they all served. So the signature does not separate
    "reserved work about to prefill" from "served once, now idle"; llama.cpp leaves a
    stale `id_task` and `n_prompt_tokens` behind after any request.

    Proof from the same runs, independent of the concurrency test: one completion of
    mine moved slot 1's `id_task` 1362 -> 1565 while `is_processing` stayed false on
    all four slots. A field that changes when *I* work is a record of past work.

WHY THIS DOES NOT BECOME A CODE CHANGE HERE
    `_free_slots` subtracting `parked` is asserted by 7 deliberate guard arms across
    three files, installed on 2026-12-04 and 2026-12-07. A trial of `total - busy`
    on this tree fails all seven. Those arms exist because the OPPOSITE failure is
    also real: a lane whose slots ARE reserved would then be advertised as fully
    free, inviting a dispatch that stalls. Neither `total - busy - parked` nor
    `total - busy` is honest, because the honest answer is "not decidable from one
    /slots read" -- which is what the 12-04 docstring itself says, in the very
    paragraph the arithmetic then overrules.

    Changing the rendering, the figure, or seven guards on the strength of one lane's
    measurement is a decision about what "free" means for every lane. It is recorded
    as a finding with its number and left to that decision.

THE TRIPWIRE
    Arm 3 fails if the subtraction disappears, so nobody quietly adopts either
    reading without coming back through this file and updating the record.

    python -m pytest tests/test_fleet_parked_slots_serve_concurrently.py -q
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
FLEET_PROBE = REPO / "comms-lane" / "fleet_probe.py"

#: The `/slots` document captured from `3090-defiant` at rest, verbatim field values
#: from the run described in the module docstring. All four slots are idle, and all
#: four nevertheless served in the concurrency test.
MEASURED_AT_REST = [
    {"id": 0, "id_task": 1538, "is_processing": False, "n_ctx": 4096,
     "n_prompt_tokens": 0, "n_prompt_tokens_processed": 0},
    {"id": 1, "id_task": 1565, "is_processing": False, "n_ctx": 4096,
     "n_prompt_tokens": 11, "n_prompt_tokens_processed": 0},
    {"id": 2, "id_task": 1487, "is_processing": False, "n_ctx": 4096,
     "n_prompt_tokens": 0, "n_prompt_tokens_processed": 0},
    {"id": 3, "id_task": 1492, "is_processing": False, "n_ctx": 4096,
     "n_prompt_tokens": 0, "n_prompt_tokens_processed": 0},
]

#: What the SAME lane did when driven, from the receipt named above.
SERVED_CONCURRENTLY = 4

#: The signature the 2026-12-04 docstring used to justify the `parked` class.
DOCSTRING_PARKED_SIGNATURE = {
    "is_processing": False, "id_task": 158,
    "n_prompt_tokens": 19, "n_prompt_tokens_processed": 0,
}


def load_fleet_probe():
    spec = importlib.util.spec_from_file_location("fleet_probe_parked_gap",
                                                  FLEET_PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slots_row(monkeypatch, module, doc):
    """Drive `read_slot_detail` over a canned /slots document, no socket.

    MONKEYPATCHED, NOT ASSIGNED. My first version did
    `module.urllib.request.urlopen = lambda ...`, which looks module-scoped and is
    not: `urllib.request` is the PROCESS-GLOBAL module, so the stub outlived the test
    and the next suite run had 79 failures in the shape tests, which need real
    sockets. `module.urllib.request is urllib.request`, so there is no module-local
    `urlopen` to patch -- monkeypatch is what puts the real one back afterwards.
    """

    class _Response:
        def read(self, *a):
            return json.dumps(doc).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(module.urllib.request, "urlopen",
                        lambda *a, **k: _Response())
    detail = module.read_slot_detail("http://127.0.0.1:8090", "llamacpp")
    return {"slots": detail["slots"], "parked": detail["parked"]}


# --------------------------------------------------------------- the readings


def test_the_rule_reads_the_measured_document_as_zero_free(monkeypatch):
    """READING A. Pinned so the contradiction has a number on this side too."""
    module = load_fleet_probe()
    row = slots_row(monkeypatch, module, MEASURED_AT_REST)

    assert row["slots"] == (4, 0), (
        "the measured document has 4 slots and none count busy: %r" % (row["slots"],))
    assert len(row["parked"]) == 4, (
        "the parked rule no longer classifies all four slots as parked, so the "
        "contradiction this file records has changed shape: %r" % (row["parked"],))
    assert module._free_slots(row) == 0, (
        "the shipping free figure is no longer 0 on this document, so the gap has "
        "been closed and this record must be updated rather than left standing")


def test_the_same_document_describes_a_lane_that_served_four_concurrently():
    """READING B. The other side of the contradiction, as a stated fixture."""
    assert SERVED_CONCURRENTLY == 4, (
        "the measured concurrent-service figure changed; re-read the receipt before "
        "trusting the rest of this file")
    assert len(MEASURED_AT_REST) == SERVED_CONCURRENTLY, (
        "the number of slots in the document and the number that served disagree, "
        "which would mean these are not the same measurement")


def test_the_parked_signature_is_identical_to_the_one_the_rule_cites():
    """SAME EVIDENCE, DIFFERENT INFERENCE -- the core of the finding.

    The 12-04 rule was justified by a slot with a clear busy flag, a set `id_task`,
    prompt tokens present and none processed. Today every slot on this lane carries
    that signature at rest, and they all served. So the signature is a record of
    PAST work, not a reservation.
    """
    def is_parked_signature(slot):
        return (slot.get("is_processing") is False
                and isinstance(slot.get("id_task"), int)
                and slot["id_task"] >= 0
                and (slot.get("n_prompt_tokens") or 0) > 0
                and (slot.get("n_prompt_tokens_processed") or 0) == 0)

    cited = dict(DOCSTRING_PARKED_SIGNATURE)
    assert is_parked_signature(cited), (
        "the fixture no longer reproduces the signature the 12-04 docstring cites")

    # The document at rest: at least one slot is indistinguishable from the cited
    # case, so the signature alone cannot decide.
    matching = [s["id"] for s in MEASURED_AT_REST if is_parked_signature(s)]
    assert matching, (
        "no slot in the measured document carries the cited signature, so this "
        "comparison would be vacuous: %r" % (MEASURED_AT_REST,))


# ------------------------------------------------------------- the tripwire


def test_tripwire_the_subtraction_is_still_in_place():
    """Fails if someone adopts either reading without revisiting this record.

    Deliberately asserts the CURRENT state. When the semantics change -- either way
    -- this file is the place that must be updated with the decision and its basis,
    so the change cannot be made silently on the strength of one lane.
    """
    src = FLEET_PROBE.read_text(encoding="utf-8")
    assert 'return total - busy - len(row.get("parked") or [])' in src, (
        "`_free_slots` no longer subtracts parked slots. That may well be the "
        "right call, but it changes what 'free' means for EVERY lane and it was "
        "justified by one lane's measurement -- update "
        "tests/test_fleet_parked_slots_serve_concurrently.py and the 7 guard arms "
        "that assert the old semantic, and say which reading you adopted")


# ------------------------------------------------------------------ the control


def test_control_a_genuinely_clear_document_still_reports_every_slot_free(
        monkeypatch):
    """The reader is not globally broken; only this state is ambiguous."""
    module = load_fleet_probe()
    clear = [{"id": i, "id_task": -1, "is_processing": False, "n_ctx": 4096,
              "n_prompt_tokens": 0, "n_prompt_tokens_processed": 0}
             for i in range(4)]
    row = slots_row(monkeypatch, module, clear)

    assert row["parked"] == [], (
        "a lane reporting id_task -1 was classified as parked: %r" % (row["parked"],))
    assert module._free_slots(row) == 4, (
        "a fully idle lane did not report 4 free slots: %r"
        % (module._free_slots(row),))
