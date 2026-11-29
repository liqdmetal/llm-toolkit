"""A lane that LISTS a model is not a lane that can serve it now.

THE DEFECT, MEASURED 2026-12-08
-------------------------------
`resolve_lane`'s default path chose a rung from `/api/tags` alone -- the set of
models the host has on disk. The owner's 3090 reported, in the same minute:

    /api/tags -> ['qwen3.5:27b', 'nomic-embed-text:latest']    (files intact)
    /api/ps   -> {'models': []}                                 (nothing resident)

So the ladder's first rung was a **cold** 17.4 GB model on a CPU-only host, and
selecting it means paying that load on the request path, against
`SHAPE_TIMEOUT` (180 s default). The failure mode is a shaped call that blocks
for minutes or times out, on a lane the ladder reported as healthy.

A lane's readiness is not its installed set. `/api/ps` is the endpoint that
answers "is it resident right now", and it is read-only like `/api/tags`, so
asking cannot evict the model this is meant to protect.

WHAT IS PINNED
--------------
  - when one rung is warm and an earlier one is cold, the WARM rung is chosen
    (the guard; red pre-change, where declaration order decided)
  - when nothing is warm, declaration order is kept -- a cold start beats
    refusing to shape, and that was the pre-existing behaviour
  - an unreadable `/api/ps` is NOT read as "nothing is loaded": that would
    demote a warm lane on a box whose ps endpoint is merely unhealthy, the
    ABSENT != ZERO trap this repo keeps meeting. Unknown warmth falls back to
    declaration order.
  - the residency probe is asked ONLY for rungs that already listed the model,
    so a two-rung healthy fleet costs one extra probe per shaped call, not one
    per rung
  - an explicit `model=`/`ollama=` or a `SHAPE_*` env pair still overrides
    everything and is never displaced by warmth

CONTROLS, so none of the above is vacuous:
  - the same fleet with the cold/warm assignment swapped picks the other lane,
    which proves the guard is reading residency rather than a constant
  - a fleet where every rung is warm still returns the FIRST rung, so the
    two-pass ranking did not become an arbitrary reorder
  - the pre-change module (`shape.py` at 4031532, literal blob 09974a62) has no
    residency prober at all and is driven to pick the cold lane by value

    python -m pytest tests/test_shape_ladder_prefers_a_warm_lane.py -q
"""
import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` at 4031532, before the warm-first ladder. A LITERAL
#: blob, never `HEAD:` -- `HEAD:` becomes the fix the moment this is committed.
PRE_FIX_SHAPE = "09974a62b4220e9423b5f4b57866cb854732b9dd"

HOST_COLD = "http://203.0.113.11:11434"     # ladder rung 1
HOST_WARM = "http://127.0.0.1:11434"         # ladder rung 2

#: Both hosts LIST their model, exactly as the 3090 did while nothing was
#: resident. This is the shape of the fleet that exposed the defect.
TAGS = {
    HOST_COLD: {"qwen3.5:27b", "nomic-embed-text:latest"},
    HOST_WARM: {"qwen2.5:0.5b"},
}

LADDER = (
    (HOST_COLD, "qwen3.5:27b"),
    (HOST_WARM, "qwen2.5:0.5b"),
)


def _tags(host, timeout):
    return TAGS.get(host)


@pytest.fixture(autouse=True)
def _no_lane_is_ever_contacted(monkeypatch):
    """Stub `shape.preflight` for EVERY test in this file.

    MEASURED 2026-12-08, and this is a defect I shipped in the first version of
    this file: `resolve_lane`'s stated-configuration branch (an explicit
    model=/ollama=, or SHAPE_* in the environment) calls `preflight(...)`, and
    preflight is the ONE network call in that path -- it fetches `/api/tags` from
    the host. So two arms here

        test_an_explicit_choice_is_never_displaced_by_warmth
        test_a_shape_env_pair_is_never_displaced_by_warmth

    reached `preflight` for real. A socket spy recorded the attempt:

        connect -> ('203.0.113.11', 11434)   # the 3090

    That is a unit test opening a connection to a live inference lane -- the
    owner had a request hold on that host at the time, and a test that touches a
    lane is a test that can be slow, flaky, or wrong for reasons that have
    nothing to do with the code under test.

    Stubbing it here rather than in the two arms is deliberate: an autouse
    fixture cannot be forgotten by the NEXT arm someone adds, which is how this
    one got in. The probe used by every other arm (`prober=_tags`) was already a
    pure dict lookup, so no test in this file needs a socket.
    """
    monkeypatch.setattr(
        shape, "preflight",
        lambda where, model=None, timeout=None: None)


def test_the_no_network_fixture_is_actually_installed():
    """GUARD. The fixture above is the only thing standing between this file and
    a live lane, so its presence is itself pinned.

    MEASURED 2026-12-08: without it, two arms in this very file reached real
    `preflight` and a socket spy recorded `connect -> ('203.0.113.11', 11434)`
    -- the 3090, while the owner had a request hold on that host. Deleting the
    fixture (or a refactor that stops applying it) would silently restore that
    behaviour, and every other arm here would still pass.
    """
    assert shape.preflight.__name__ == "<lambda>", (
        "shape.preflight is %r, not the stub: the no-network fixture is not "
        "applied, so an arm in this file can reach a live inference lane"
        % (shape.preflight,))
    assert shape.preflight("http://203.0.113.11:11434") is None, (
        "the stub must answer without doing I/O; returning anything else means "
        "it is not the stub")


def _resolve(**kw):
    kw.setdefault("timeout", 1.0)
    kw.setdefault("prober", _tags)
    kw.setdefault("ladder", LADDER)
    return shape.resolve_lane(**kw)


# ------------------------------------------------------------------ guards


def test_a_warm_later_rung_beats_a_cold_first_rung():
    """GUARD. Red before the change: declaration order returned the cold lane."""
    warm = {HOST_WARM: {"qwen2.5:0.5b"}}          # 3090 cold, desktop warm
    host, model = _resolve(loaded_prober=lambda h, t: warm.get(h, set()))
    assert (host, model) == (HOST_WARM, "qwen2.5:0.5b"), (
        "picked %r on %s, which is COLD. The 3090 lists qwen3.5:27b while "
        "/api/ps is empty, and selecting it pays a 17.4 GB CPU load on the "
        "request path against SHAPE_TIMEOUT=%s s."
        % (model, host, shape.TIMEOUT))


def test_nothing_warm_keeps_declaration_order():
    """GUARD. A cold start beats refusing to shape."""
    host, model = _resolve(loaded_prober=lambda h, t: set())
    assert (host, model) == (HOST_COLD, "qwen3.5:27b"), (
        "with every lane cold the ladder must keep its declared order rather "
        "than inventing a new one; got %s/%r" % (host, model))


def test_an_unreadable_residency_is_not_read_as_cold():
    """GUARD. ABSENT != ZERO on the residency axis.

    An unreadable /api/ps cannot answer "is it resident", so it must not be
    treated as an empty set -- that would demote a warm lane on a box whose ps
    endpoint is unhealthy.
    """
    host, model = _resolve(loaded_prober=lambda h, t: None)
    assert (host, model) == (HOST_COLD, "qwen3.5:27b"), (
        "an unreadable /api/ps changed the chosen lane; unknown warmth must "
        "fall back to declaration order, got %s/%r" % (host, model))


def test_residency_is_asked_only_for_listed_rungs():
    """GUARD. A two-rung healthy fleet pays one extra probe, not one per rung."""
    asked = []

    def loaded(host, timeout):
        asked.append(host)
        return {HOST_WARM: {"qwen2.5:0.5b"}}.get(host, set())

    _resolve(loaded_prober=loaded)
    assert asked == [HOST_COLD, HOST_WARM], (
        "the residency probe was asked about %r; it must be asked only for "
        "rungs that already listed their model, in ladder order" % (asked,))


def test_an_explicit_choice_is_never_displaced_by_warmth():
    """GUARD. A stated pair is a contract, warmth does not override it."""
    host, model = shape.resolve_lane(
        model="qwen3.5:27b", ollama=HOST_COLD, timeout=1.0,
        prober=_tags, loaded_prober=lambda h, t: {HOST_WARM: {"qwen2.5:0.5b"}})
    assert (host, model) == (HOST_COLD, "qwen3.5:27b"), (
        "an explicit lane was reordered by residency, which would hand back a "
        "rewrite from a model the caller did not choose")
def test_a_shape_env_pair_is_never_displaced_by_warmth(monkeypatch):
    """GUARD. SHAPE_* is configuration, not a hint."""
    monkeypatch.setenv("SHAPE_OLLAMA", HOST_COLD)
    monkeypatch.setenv("SHAPE_MODEL", "qwen3.5:27b")
    host, model = shape.resolve_lane(
        timeout=1.0, prober=_tags,
        loaded_prober=lambda h, t: {HOST_WARM: {"qwen2.5:0.5b"}})
    assert (host, model) == (HOST_COLD, "qwen3.5:27b")


# ---------------------------------------------------------------- controls


def test_control_the_assignment_swapped_picks_the_other_lane():
    """CONTROL. Proves the guard reads residency, not a constant."""
    warm = {HOST_COLD: {"qwen3.5:27b"}}          # now the FIRST rung is warm
    host, model = _resolve(loaded_prober=lambda h, t: warm.get(h, set()))
    assert (host, model) == (HOST_COLD, "qwen3.5:27b")


def test_control_when_every_rung_is_warm_the_first_still_wins():
    """CONTROL. Two-pass ranking must not become an arbitrary reorder."""
    warm = {HOST_COLD: {"qwen3.5:27b"}, HOST_WARM: {"qwen2.5:0.5b"}}
    host, model = _resolve(loaded_prober=lambda h, t: warm.get(h, set()))
    assert (host, model) == (HOST_COLD, "qwen3.5:27b")


def test_control_a_lane_that_does_not_list_its_model_is_still_skipped():
    """CONTROL. The installed-set check still runs first."""
    tags = {HOST_COLD: {"nomic-embed-text:latest"}, HOST_WARM: {"qwen2.5:0.5b"}}
    host, model = shape.resolve_lane(
        timeout=1.0, prober=lambda h, t: tags.get(h), ladder=LADDER,
        loaded_prober=lambda h, t: set())
    assert (host, model) == (HOST_WARM, "qwen2.5:0.5b")


# --------------------------------------------------------- negative control


class ReboundModuleGlobalsAreAStatedConfiguration(unittest.TestCase):
    """`shape.OLLAMA` / `shape.MODEL` are configuration, not just a default.

    THE REGRESSION THIS PINS, MEASURED 2026-12-08. These two module globals are
    the documented way to point shape.py at a lane: every pre-existing test wires
    its stub server with `monkeypatch.setattr(shape, "OLLAMA", ...)` and
    `setattr(shape, "MODEL", ...)`. When `resolve_lane` was introduced at
    4031532 it read `os.environ` ONLY, so a rebound global was invisible: the
    stated-configuration branch saw nothing, fell through to the default ladder,
    and refused a pair that had been handed to it explicitly.

    MEASURED cost of that: 22 tests went red on 4031532 and again on this tree
    before the fix ("22 failed, 92 passed" with the change stashed). The failure
    texts were misleading -- they read `assert '' == 'rewritten prompt'`, i.e. a
    shaper returning nothing, because a stubbed server was never consulted.

    The rule these arms pin: a global that still EQUALS its import-time value is
    not a statement (nobody configured it); a global that has been REBOUND is.
    """

    def setUp(self):
        self._saved = (shape.OLLAMA, shape.MODEL, shape.SHAPE_LADDER)
        shape.preflight = lambda where, model=None, timeout=None: None
        shape.SHAPE_LADDER = ()

    def tearDown(self):
        shape.OLLAMA, shape.MODEL, shape.SHAPE_LADDER = self._saved

    def test_a_rebound_pair_is_honoured_exactly(self):
        """GUARD. Red on 4031532, where the ladder was consulted instead."""
        shape.OLLAMA = "http://127.0.0.1:59999"
        shape.MODEL = "stub-model"
        host, model = shape.resolve_lane(timeout=0.01,
                                         prober=lambda h, t: None)
        self.assertEqual((host, model),
                         ("http://127.0.0.1:59999", "stub-model"),
                         "a rebound module global was ignored, so an explicit "
                         "lane fell through to the default ladder")

    def test_a_rebound_model_uses_the_module_default_host(self):
        """GUARD. Partial configuration is still configuration."""
        shape.OLLAMA = shape._OLLAMA_DEFAULT
        shape.MODEL = "stub-model"
        host, model = shape.resolve_lane(timeout=0.01,
                                         prober=lambda h, t: None)
        self.assertEqual((host, model), (shape._OLLAMA_DEFAULT, "stub-model"))

    def test_untouched_globals_are_not_a_statement(self):
        """GUARD. Import defaults must still mean "unconfigured".

        Without this arm the fix could be "always treat the globals as stated",
        which would pin every call to the import-time default and make the
        ladder unreachable -- the opposite defect.
        """
        shape.OLLAMA = shape._OLLAMA_DEFAULT
        shape.MODEL = shape._MODEL_DEFAULT
        with pytest.raises(shape.ShaperUnavailable):
            shape.resolve_lane(timeout=0.01, prober=lambda h, t: None)

    def test_an_explicit_argument_still_beats_a_rebound_global(self):
        """GUARD. Precedence: argument, then environment, then global."""
        shape.OLLAMA = "http://127.0.0.1:59990"
        shape.MODEL = "global-model"
        host, model = shape.resolve_lane(
            model="explicit", ollama="http://127.0.0.1:59991", timeout=0.01,
            prober=lambda h, t: None)
        self.assertEqual((host, model),
                         ("http://127.0.0.1:59991", "explicit"))


def _prefix_module():
    """Materialise shape.py at 4031532 as its own module."""
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_SHAPE],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert src, "PRE_FIX_SHAPE holds no text"
    assert "def resolve_lane" in src, "the pinned blob is not comms-lane/shape.py"
    assert "_loaded_models" not in src, (
        "the pinned blob already carries the residency probe, so it is not the "
        "pre-fix tree and this control bounds nothing")

    path = REPO_ROOT / "comms-lane" / "_prefix_shape_warm.py"
    try:
        path.write_text(src, encoding="utf-8", newline="")
        spec = importlib.util.spec_from_file_location(
            "_prefix_shape_warm", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_prefix_shape_warm"] = mod
        spec.loader.exec_module(mod)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    return mod


def test_control_the_pre_fix_ladder_picks_the_cold_lane():
    """CONTROL. The defect, by value, on the tree before the fix."""
    pre = _prefix_module()
    assert not hasattr(pre, "_loaded_models"), (
        "the pre-fix module already knew about /api/ps")
    host, model = pre.resolve_lane(
        timeout=1.0, prober=_tags, ladder=LADDER)
    assert (host, model) == (HOST_COLD, "qwen3.5:27b"), (
        "the pre-fix ladder did not pick the cold first rung, so the defect "
        "this file pins did not exist; got %s/%r" % (host, model))
