"""A DEFAULT THAT RESOLVES NOWHERE IS A LEVER THAT IS SILENTLY OFF.

THE DEFECT, MEASURED 2026-12-08 ON THIS FLEET
---------------------------------------------
`shape.py` carried ONE hard-coded default pair:

    OLLAMA = http://203.0.113.11:11434
    MODEL  = defiant9b-abliterated:256k

and that pair resolved on NO host. The 3090 listed only `qwen3.5:27b` and
`nomic-embed-text:latest`, so every call without an explicit override raised

    ShaperUnavailable: model 'defiant9b-abliterated:256k' is not installed on
    203.0.113.11:11434

ROUTING.md rule 1 makes shaping a SOFT dependency, so that refusal was not an
error anyone saw -- it became "use the caller's own prompt". Shaping therefore
cost nothing and SAVED nothing: the token lever was off, and because it failed
softly nothing counted what its absence cost. Measured directly: the default
invocation printed `SHAPE_SKIP: model ... is not installed` and exited 0.

WHY THE LADDER IS NOT A LIST OF EVERY BOX
-----------------------------------------
A fallback list that names a machine the owner has reserved is worse than no
list, because it turns a silent skip into a silent interruption. Two hosts are
excluded by name, as data, and the reasons are fleet facts rather than taste:

* `203.0.113.10:11434` -- the 5090's ollama is STOPPED AND DISABLED by the
  owner. Starting it would compete for VRAM with the production 40B model, which
  is exactly why the owner shut it down.
* `203.0.113.10:8081` -- production `vllm-q3tensor-5090.service` serving
  `q40b-q3k` (40B Q3_K_S, 65,536 ctx). The owner requires coordination before
  any interruption or added load, and it speaks the OpenAI API rather than
  ollama's `/api/generate`, so it is a code change rather than a table row.

The ladder is ordered by what was measured: the 3090's 27B first (it answers,
though on CPU), the desktop 5080's 0.5B second (fully resident, but that card is
the owner's to reserve).

WHAT THIS PINS
--------------
1. The default path resolves on a fleet shaped like this one.
2. NO ladder host is a forbidden host, checked against the exclusions themselves
   so a future edit has to delete a reason to re-add a box.
3. An explicitly named `model=`/`ollama=`, or a `SHAPE_*` environment pair, is
   honoured EXACTLY and is never displaced by the ladder -- the mirror of the
   defect 8fe5021 fixed.
4. A listing that cannot be read is NOT read as "model absent". That is the
   ABSENT != ZERO trap: a host with an unhealthy `/api/tags` would otherwise be
   refused even though it carries the model.
5. Exhausting the ladder raises ONE error naming every attempt, so an operator
   can tell "not installed" from "could not ask".

The negative control materialises `comms-lane/shape.py` at 095b87d (literal blob
c3549184, never `HEAD:`) and requires it to FAIL the same question by value: the
pre-fix module has no ladder at all and its single default pair resolves on a
fleet where that model is absent.

    python -m pytest tests/test_shape_default_lane_resolves.py -q
"""
import os
import subprocess
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `comms-lane/shape.py` at 095b87d, before the ladder. A LITERAL blob, never
#: `HEAD:` -- `HEAD:` becomes the fix the moment this is committed.
PRE_FIX_SHAPE = "116cc6f0940b72c3272ef5de689c14304b921182"

#: The fleet as measured this run. Deliberately includes the 5090 ollama host
#: LISTING NOTHING, because that is the state the owner put it in.
FLEET = {
    "http://203.0.113.11:11434": {"qwen3.5:27b", "nomic-embed-text:latest"},
    "http://127.0.0.1:11434": {"qwen2.5:0.5b"},
    "http://203.0.113.10:11434": set(),          # ollama stopped and disabled
}


def _fake_sock():
    """A context manager standing in for a live TCP connection.

    Preflight asks two questions: is the host listening, then does it list the
    model. A test that only stubs the listing still answers question one by
    opening a socket, so it needs a real lane and fails for an unrelated reason
    when that lane is busy or held.
    """
    class _S:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    return _S()


def _prober(fleet):
    return lambda host, timeout: fleet.get(host)


def _blob(sha):
    return subprocess.run(
        ["git", "-C", REPO_ROOT, "cat-file", "blob", sha],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout


def _module_from(source, name):
    """Materialise the pre-fix module, registered so dataclasses can resolve."""
    mod = types.ModuleType(name)
    mod.__dict__["__file__"] = os.path.join(REPO_ROOT, "comms-lane", "shape.py")
    previous = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        exec(compile(source, "<" + name + ">", "exec"), mod.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return mod


# --------------------------------------------------------------- the ladder


def test_the_default_path_resolves_on_this_fleet():
    """Guard. Red at 095b87d, where the one default pair resolved nowhere."""
    host, model = shape.resolve_lane(timeout=1.0, prober=_prober(FLEET))
    assert host in FLEET, "resolved to a host that is not in the fleet"
    assert model in FLEET[host], (
        "the ladder chose %r on %s, which does not list it (%s)"
        % (model, host, sorted(FLEET[host])))


def test_the_ladder_names_no_forbidden_host():
    """A reserved or disabled box must never be a fallback rung.

    Checked against SHAPE_NOT_LANES itself, so re-adding a box means deleting
    the reason it was removed.
    """
    forbidden = set(shape.SHAPE_NOT_LANES)
    assert forbidden, "SHAPE_NOT_LANES is empty, so this guard bounds nothing"
    rungs = {host for host, _ in shape.SHAPE_LADDER}
    overlap = sorted(rungs & forbidden)
    assert not overlap, (
        "these hosts are both a ladder rung and a recorded not-a-lane: %r. "
        "The 5090's ollama is stopped and disabled, and 8081 is the owner's "
        "production 40B service." % (overlap,))


def test_the_5090_is_absent_from_the_ladder_entirely():
    """The specific box the owner reserved, named explicitly.

    A generic exclusion test would pass if someone swapped one .232 port for
    another, so this pins the HOST.
    """
    for host, model in shape.SHAPE_LADDER:
        assert "203.0.113.10" not in host, (
            "the ladder reaches %s (%r). That box runs the production 40B vLLM "
            "on 8081 and its ollama is stopped and disabled; shaping traffic "
            "must not be pointed at either without the owner's word."
            % (host, model))


def test_the_ladder_falls_through_when_the_first_rung_lacks_its_model():
    """A rung that answers but lacks the model must not stop the search."""
    fleet = dict(FLEET)
    fleet["http://203.0.113.11:11434"] = {"nomic-embed-text:latest"}
    host, model = shape.resolve_lane(timeout=1.0, prober=_prober(fleet))
    assert (host, model) != ("http://203.0.113.11:11434", "qwen3.5:27b")
    assert model in fleet[host], "chose a model the host does not list"


def test_exhausting_the_ladder_names_every_attempt():
    """One error, and it says what was asked and what each host answered."""
    empty = {host: set() for host in FLEET}
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=_prober(empty))
    text = str(ei.value)
    for host, _model in shape.SHAPE_LADDER:
        assert host in text, (
            "the refusal did not name %s, so an operator cannot tell which "
            "lanes were tried: %r" % (host, text))


# ------------------------------------------------- an explicit choice wins


def test_an_explicit_model_is_honoured_and_not_displaced():
    """The mirror of 8fe5021: a stated pair is a contract, not a suggestion."""
    host, model = shape.resolve_lane(
        model="qwen3.5:27b", ollama="http://203.0.113.11:11434",
        timeout=1.0, prober=_prober(FLEET))
    assert (host, model) == ("http://203.0.113.11:11434", "qwen3.5:27b")


def test_an_explicit_pair_is_refused_rather_than_remapped():
    """If the stated model is absent, say so -- do not silently substitute.

    A ladder that "helpfully" picked another lane here would hand the caller a
    rewrite from a model they did not choose and could not audit.
    """
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(
            model="defiant9b-abliterated:256k",
            ollama="http://203.0.113.11:11434",
            timeout=1.0, prober=_prober(FLEET))
    assert "defiant9b-abliterated:256k" in str(ei.value)


def test_a_shape_env_pair_is_honoured_monkeypatch(monkeypatch):
    """SHAPE_OLLAMA/SHAPE_MODEL are configuration, not a hint."""
    monkeypatch.setenv("SHAPE_OLLAMA", "http://203.0.113.11:11434")
    monkeypatch.setenv("SHAPE_MODEL", "qwen3.5:27b")
    host, model = shape.resolve_lane(timeout=1.0, prober=_prober(FLEET))
    assert (host, model) == ("http://203.0.113.11:11434", "qwen3.5:27b")


# ------------------------------------------------------ ABSENT != ZERO


def test_an_unreadable_listing_is_not_read_as_model_absent():
    """A host whose /api/tags is unhealthy must not be called "missing it"."""
    seen = []

    def prober(host, timeout):
        seen.append(host)
        if host == "http://203.0.113.11:11434":
            return None                      # UNREADABLE, not empty
        return FLEET.get(host)

    host, model = shape.resolve_lane(timeout=1.0, prober=prober)
    # It must not claim the first host lacks the model; it may only move on.
    assert "http://203.0.113.11:11434" in seen
    assert host == "http://127.0.0.1:11434", (
        "an unreadable listing should fall through to the next rung, got %s"
        % host)


def test_an_unreadable_rung_is_reported_as_unanswered_not_as_absent():
    """The refusal must distinguish "could not ask" from "asked, not there".

    CORRECTED 2026-12-09. This arm used to answer `None` for the ladder's own
    rung `203.0.113.11:11434` -- a documentation address -- to stand for "an
    unreadable listing". Those are two different facts with opposite remedies,
    and shape.py now separates them: a TEST-NET rung says "is never dialled",
    while a routable address whose listing failed says "listing unreadable".
    So the fixture is a REAL address that cannot be read, which is the situation
    the phrase this arm asserts actually describes.
    """
    unreadable = "http://192.168.1.124:11434"   # routable, genuinely unreadable
    ladder = ((unreadable, "counted-nowhere"), (shape.SHAPE_LADDER[-1]))

    def prober(host, timeout):
        return None if host == unreadable else set()

    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=prober, ladder=ladder)
    text = str(ei.value)
    assert "unreadable" in text, (
        "the refusal folded an unreadable listing into 'not installed': %r"
        % text)


# ------------------------------------------------------------ negative control


def test_control_the_pre_fix_module_resolves_nowhere():
    """CONTROL: the guard fails BY VALUE on the tree before the ladder."""
    src = _blob(PRE_FIX_SHAPE)
    assert src, "PRE_FIX_SHAPE holds no text"
    assert "def resolve_lane" in src or "OLLAMA = " in src, (
        "the pinned blob is not comms-lane/shape.py")
    assert "SHAPE_LADDER" not in src, (
        "the pinned blob already carries a ladder, so it is not the pre-fix "
        "tree and this control bounds nothing")

    pre = _module_from(src, "shape_prefix")
    assert not hasattr(pre, "SHAPE_LADDER"), (
        "the pre-fix module already had a ladder; the control is vacuous")

    # Its single default pair, against this fleet, resolves on no host.
    assert pre.MODEL not in FLEET.get(pre.OLLAMA, set()), (
        "the pre-fix default pair DOES resolve on this fleet, so the defect "
        "this file pins would not have existed")


def test_control_the_pre_fix_default_really_skips(monkeypatch):
    """CONTROL 2: drive the pre-fix default path and require the skip."""
    src = _blob(PRE_FIX_SHAPE)
    pre = _module_from(src, "shape_prefix2")

    # Point the module's own preflight at the measured fleet, no sockets.
    pre._installed_models = lambda ollama, timeout: FLEET.get(
        (ollama or pre.OLLAMA).rstrip("/"))
    # AND STUB THE CONNECT, because that comment was false. MEASURED
    # 2026-12-08: `preflight` opens a TCP connection FIRST ("is the host
    # listening?") and only then asks `_installed_models` ("does it list the
    # model?"). Stubbing the listing alone still dialled the host, so this arm
    # passed only while a real 3090 was reachable and failed with
    # "unreachable (OSError)" the moment the line was blocked -- the assertion
    # below wants "not installed", a CONTRACT answer, and never got to ask the
    # contract question at all.
    monkeypatch.setattr(pre.socket, "create_connection",
                        lambda *a, **k: _fake_sock())
    with pytest.raises(pre.ShaperUnavailable) as ei:
        pre.preflight(model=pre.MODEL)
    assert "not installed" in str(ei.value).lower()
