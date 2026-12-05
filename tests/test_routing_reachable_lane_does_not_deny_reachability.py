"""A lane this box dials successfully was documented as unreachable from it.

THE MEASURED DEFECT, 2026-12-21
-------------------------------
ROUTING.md's availability row for `3090-defiant 127.0.0.1:8090` opened:

    **UP ON THE CARD, UNREACHABLE FROM THIS BOX**

date-stamped 2026-12-01, when the dial really did fail. On 2026-12-21 the same
surface was measured twice in one run and both agreed against that sentence:

    $ netstat -ano | grep :8090
      TCP  127.0.0.1:8090  LISTENING  10808
    $ (Get-CimInstance Win32_Process -Filter 'ProcessId=10808').CommandLine
      ssh -fN -i ...\a3090_ed25519 -L 8090:127.0.0.1:8090 a3090@<the card>

    /health     200 {"status":"ok"}
    /v1/models  200 -> /home/<user>/mm/defiant-vision.gguf
    /slots      200 -> 4 slots, none processing, n_ctx 4096 each

    fleet_probe  3090-defiant  UP  1 installed, serving 1, 0/4 slots busy

So the same repo, in the same hour, published "UNREACHABLE FROM THIS BOX" in the
policy document and "serving 1, 0/4 slots busy" from the probe the policy tells
readers to trust.

WHY THIS IS THE EXPENSIVE DIRECTION
-----------------------------------
This file's own loop already fixed the same class three times on this card --
an idle daemon read as the box's state while another daemon served. A row that
denies reachability does not merely under-report capacity: it removes a LOCAL
lane with measured free slots from the router's options, and the router falls
through to a billed one. `shape.py` then reports SHAPE_SKIP for want of a model
while that lane sits holding one.

WHAT IS ASSERTED
----------------
  1. The row does not deny reachability from this box while the roster carries
     the lane at all.
  2. The row names the dial path that works (the tunnel, by pid and forward).
  3. The row states the capacity fact it can now read: the busy count.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUTING = ROOT / "comms-lane" / "ROUTING.md"

#: The pre-fix ROUTING.md, pinned as a LITERAL sha. A revision expression would
#: become this fix the moment the commit lands. `git show <sha>:path` is right
#: for a COMMIT sha; a bare blob sha needs `cat-file blob`.
PREFIX_SHA = "c185d00130ccc56f9b9c27970922a57b8742dcef"
PREFIX_IS_BLOB = True


def _doc() -> str:
    with open(ROUTING, encoding="utf-8", newline="") as fh:
        return fh.read()


def _prefix_doc() -> str:
    cmd = ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_SHA]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return proc.stdout


def _row_for(text: str, port: str):
    """The availability ROW whose label carries ``port``, or None.

    Row-scoped, never a substring search over the file: this doc's prose
    discusses these lanes by name, so a whole-file grep reports a lane as
    documented while no row exists for it.
    """
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 3:
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if port in cells[0]:
            return cells, s
    return None, None


def test_the_row_does_not_deny_reachability_from_this_box():
    """The lane answers from this box, so the row may not say it does not."""
    cells, row = _row_for(_doc(), "8090")
    assert row is not None, "no availability row carries the 8090 lane"
    assert "UNREACHABLE FROM THIS BOX" not in row.upper(), (
        "the row still denies reachability from this box while fleet_probe "
        "measures the lane serving: " + row[:200])


def test_the_row_names_the_tunnel_that_actually_carries_it():
    """A reachable lane's row must say HOW, or the next reader re-invents it."""
    cells, row = _row_for(_doc(), "8090")
    assert row is not None
    assert "-L 8090" in row, (
        "the row does not name the ssh forward that carries the lane, so a "
        "reader cannot reproduce the dial: " + row[:200])
    assert "/slots" in row, (
        "the row does not name the instrument that reads this lane's busy "
        "count, which is the whole reason the lane is usable: " + row[:200])


def test_the_row_states_the_busy_count_it_can_now_read():
    """0/4 slots busy is a CAPACITY FACT; the old row reported 'not listed'."""
    cells, row = _row_for(_doc(), "8090")
    assert row is not None
    assert "0/4" in row, (
        "the row does not publish the busy count its own /slots answers, so "
        "the lane reads as unestablished when it is measured free: " + row[:200])


def test_the_pre_fix_row_denied_reachability_by_value():
    """NEGATIVE CONTROL: the pinned pre-fix row really did deny it."""
    cells, pre_row = _row_for(_prefix_doc(), "8090")
    assert pre_row is not None, (
        "the pinned pre-fix blob has no 8090 row, so this control cannot "
        "distinguish a wording change from a structural one")
    assert "UNREACHABLE FROM THIS BOX" in pre_row.upper(), (
        "the pinned pre-fix row ALREADY granted reachability, so it is not the "
        "pre-fix tree and this control measures nothing: " + pre_row[:200])
    # SUBJECT IS THE CAPACITY CELL, NOT THE WHOLE ROW. My first version of this
    # arm asserted "0/4" not in pre_row and it FAILED on the pinned blob -- the
    # pre-fix row does carry "0/4", but only inside a HISTORICAL QUOTE of the row
    # it was itself replacing ("The row this replaces reported it UP SERVING 1
    # with 0/4 slots busy, which was the pre-vLLM state ... and is no longer
    # true"), while its own capacity cell said "not listed". So a whole-row
    # substring matches a fact the row is explicitly DENYING. The claim is about
    # what the row states AS ITS OWN STATE, which is cell 3.
    cells, _ = _row_for(_prefix_doc(), "8090")
    assert "0/4" not in cells[2], (
        "the pinned pre-fix row's own capacity cell already carried the busy "
        "count, so it is not the pre-fix tree: " + cells[2][:200])
    assert "not listed" in cells[2].lower(), (
        "the pinned pre-fix row did not state its capacity as unestablished, so "
        "this control is not measuring the pre-fix wording: " + cells[2][:200])
