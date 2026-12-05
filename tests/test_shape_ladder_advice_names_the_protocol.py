"""The ladder advice sent an operator to find a pair it had no way to accept.

WHY THIS EXISTS
---------------
``_ladder_advice()`` is the whole of what an operator learns when the shaping
ladder resolves nothing -- ROUTING.md rule 1 turns that refusal into "use the
caller's own prompt", so the token lever is simply OFF and this sentence is the
only diagnosis.

The previous fix (``05c9445``) added the missing DISCOVERY step: run
``fleet_probe.py --json``, set the per-lane override, take that host and one of
its listed models back into ``SHAPE_LADDER``. That step is correct as far as it
goes and this pin keeps it. What it still omitted is that the destination has a
PROTOCOL requirement the discovery tool does not filter on.

MEASURED 2026-12-16 on DESKTOP-V52NF2O, with the fleet in the state the advice
is actually printed for:

    5080 vLLM 127.0.0.1:8000     -> 000   (owner's own stop, not a fault)
    3090 ollama 192.168.1.124:11434 -> /api/tags 200 listing qwen3.5:27b,
                                       but every /api/generate answers HTTP 500
                                       "cudaMemGetInfo failed (out of memory)"
    loopback 8090               -> /health 200, /v1/models 200, /api/tags 404,
                                   4 free slots, 0/4 busy
    loopback 18082              -> /health 200, /v1/models 200, /api/tags 404

So the ONLY local lanes with free capacity were the two llama.cpp servers, and
the advice's own recipe points straight at them: ``fleet_probe --json`` reports
them as ``reachable True, serving True`` with a model name. Following the advice
to the letter produces

    ShaperUnavailable: no shaping lane in the default ladder resolves; tried:
      http://127.0.0.1:8090 is UP but not an ollama: answers /v1/models with 200
      but /api/tags with 404, so this lane speaks the OpenAI API rather than
      ollama's /api/tags

-- a refusal that names a DIFFERENT problem than the one the advice just told
the operator to fix. The advice was not wrong about how to find a host; it was
silent about the fact that this ladder asks every rung ONE question
(/api/tags), so a real serving lane can be discovered and still be unusable.

A NOTE ON THE DISCRIMINATOR, because my first control was wrong: the pre-fix
advice ALREADY contains the literal string "/api/tags" -- it appears in the
caveat added by 05c9445 ("that card answered /api/tags 200 listing
qwen3.5:27b"). So "/api/tags not in advice" cannot be the negative control;
it would have failed on a correct pre-fix tree and I would have read that as
the blob being wrong. The string that is unique to THIS fix is the requirement
sentence itself ("OLLAMA-SHAPED"), which is what the controls assert.

WHAT IS PINNED
--------------
 1. The advice states the ``/api/tags`` requirement, so a discovered llama.cpp
    or OpenAI-shaped lane is visibly not a rung.
 2. The previous discovery step survives (fleet_probe, --json, the per-lane
    override, the NOT DIALLED caveat, the 500 out-of-memory caveat). A later
    edit must not buy this clause by deleting those.
 3. The refusal really is what the advice's recipe hits: a stub lane that
    answers /v1/models 200 and /api/tags 404 is REFUSED by resolve_lane with
    "is UP but not an ollama" -- measured here through a loopback stub, so the
    arm needs no LAN.
 4. The stated-ladder and malformed-ladder advice paths do NOT gain this text:
    a stated ladder is the operator's own rungs and a malformed one is refused
    before any rung is dialled, so the discovery paragraph is wrong there.

NEGATIVE CONTROL, by value on the pre-fix blob, materialised in a temp dir and
never in the repo tree: it must produce its advice for the same clean-env state
(the subject is the right function) and that advice must NOT contain the
``/api/tags`` clause. Both halves are required -- an arm that only demanded the
word would pass on a tree that mentioned it by accident.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHAPE = ROOT / "comms-lane" / "shape.py"

#: A BLOB id, read with `git cat-file blob`. Never `HEAD~1` and never `HEAD`:
#: the subject is this file at the commit before this fix, so any later commit
#: that does not touch it must leave the control green.
PRE_FIX_BLOB = "f3a44f95fc236a65d286642deda38605a2d02056"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pre_fix():
    """The pre-fix module, materialised OUTSIDE the repo tree."""
    proc = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob",
                           PRE_FIX_BLOB], capture_output=True)
    if proc.returncode != 0:
        pytest.fail("cannot read pinned pre-fix blob %s: %s"
                    % (PRE_FIX_BLOB,
                       proc.stderr.decode("utf-8", "replace")[:200]))
    source = proc.stdout.decode("utf-8", "replace")
    if "def _ladder_advice" not in source:
        pytest.fail("pinned blob %s is not shape.py with _ladder_advice"
                    % PRE_FIX_BLOB)
    tmp = tempfile.mkdtemp(prefix="prefix_shape_advice_%s_" % PRE_FIX_BLOB[:12])
    path = Path(tmp) / "shape_pre_fix.py"
    path.write_text(source, encoding="utf-8")
    return _load(path, "shape_pre_fix_advice")


@pytest.fixture()
def live(monkeypatch):
    """The live module with NO stated ladder, so the built-in path is taken."""
    for var in ("SHAPE_LADDER", "SHAPE_OLLAMA", "SHAPE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return _load(SHAPE, "shape_advice_tagname")


# --------------------------------------------------------------------------
# 1. the requirement this fix adds
# --------------------------------------------------------------------------

def test_the_advice_states_the_api_tags_requirement(live):
    """A discovered lane that answers /v1/models still may not be a rung."""
    advice = live._ladder_advice()
    assert "/api/tags" in advice, advice[-900:]
    assert "OLLAMA-SHAPED" in advice.upper(), advice[-900:]


def test_the_advice_names_the_measurement_that_forced_it(live):
    """A clause with no reason in it is the next removal candidate."""
    advice = live._ladder_advice()
    assert "MEASURED" in advice, advice[-900:]
    low = advice.lower()
    assert "serving" in low and ("llama.cpp" in low or "openai" in low), \
        advice[-900:]


def test_the_advice_says_capacity_may_still_be_callable_directly(live):
    """Do not tell an operator their working lane is useless -- it is not a rung."""
    advice = live._ladder_advice()
    assert "directly" in advice.lower() or "call " in advice.lower(), \
        advice[-900:]


# --------------------------------------------------------------------------
# 2. the previous discovery step must survive this clause
# --------------------------------------------------------------------------

def test_the_advice_keeps_the_discovery_step_it_already_had(live):
    advice = live._ladder_advice()
    assert "fleet_probe" in advice, advice
    assert "--json" in advice, advice
    assert "FLEET_LANE_URL" in advice, advice
    assert "NOT DIALLED" in advice.upper(), advice
    assert "500" in advice or "out of memory" in advice, advice


# --------------------------------------------------------------------------
# 3. the refusal the advice's own recipe reaches, through a loopback stub
# --------------------------------------------------------------------------

class _OpenAIShapedLane(BaseHTTPRequestHandler):
    """A REAL serving lane this ladder cannot use: /v1/models 200, /api/tags 404."""

    def do_GET(self):  # noqa: N802 - http.server's spelling
        if self.path.startswith("/v1/models"):
            body = json.dumps({"data": [{"id": "stub-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args):
        pass


@pytest.fixture()
def openai_shaped_lane():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIShapedLane)
    server.timeout = 5
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def test_a_discovered_serving_lane_is_refused_by_protocol(live,
                                                         openai_shaped_lane):
    """The advice's recipe lands HERE, so the advice has to say so."""
    with pytest.raises(live.ShaperUnavailable) as exc:
        live.resolve_lane(ladder=[(openai_shaped_lane, "stub-model")],
                          timeout=5)
    message = str(exc.value)
    assert "is UP but not an ollama" in message, message
    assert "/api/tags" in message, message


# --------------------------------------------------------------------------
# 4. the other advice paths must NOT gain this paragraph
# --------------------------------------------------------------------------

def test_a_stated_ladder_does_not_get_the_discovery_paragraph(live,
                                                              monkeypatch):
    monkeypatch.setenv("SHAPE_LADDER",
                       '[["http://127.0.0.1:11434","m"]]')
    stated = _load(SHAPE, "shape_advice_stated")
    advice = stated._ladder_advice()
    assert "came from SHAPE_LADDER" in advice, advice
    assert "fleet_probe" not in advice, advice
    assert "OLLAMA-SHAPED" not in advice.upper(), advice


def test_a_malformed_ladder_reports_the_value_not_the_discovery(live,
                                                                monkeypatch):
    monkeypatch.setenv("SHAPE_LADDER", "not json at all")
    broken = _load(SHAPE, "shape_advice_broken")
    assert broken.SHAPE_LADDER_PROBLEM, "a malformed value was accepted"
    advice = broken._ladder_advice()
    assert "not valid JSON" in advice, advice
    assert "OLLAMA-SHAPED" not in advice.upper(), advice


# --------------------------------------------------------------------------
# 5. NEGATIVE CONTROL by value on the pre-fix blob
# --------------------------------------------------------------------------

def test_control_the_pre_fix_advice_omits_the_protocol_requirement(monkeypatch):
    """By value on the pre-fix blob: same function, same state, clause absent.

    THE DISCRIMINATOR IS "OLLAMA-SHAPED", NOT "/api/tags". The pre-fix advice
    already mentions /api/tags inside its 05c9445 caveat, so asserting that
    string's absence failed on a CORRECT pre-fix tree -- my own measurement
    error, caught by running. What this fix actually added is the REQUIREMENT:
    the statement that a rung must SPEAK that endpoint, not merely that a lane
    was once observed answering it.
    """
    for var in ("SHAPE_LADDER", "SHAPE_OLLAMA", "SHAPE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    pre = _pre_fix()
    advice = pre._ladder_advice()
    # The subject is the same function in the same state -- not a stub, not a
    # different branch of the ladder.
    assert "no ladder was stated" in advice.lower(), advice
    assert "fleet_probe" in advice, (
        "the pinned blob predates 05c9445 as well, so it is not the commit "
        "before THIS fix: " + advice)
    # ...and the requirement this fix added is exactly what it lacks. The
    # literal /api/tags is NOT a usable discriminator here: 05c9445 put it in
    # the advice already, as an observation rather than a condition.
    assert "/api/tags" in advice, (
        "if the blob lacks /api/tags entirely it is older than 05c9445, so "
        "this control would be measuring a different commit: " + advice)
    assert "OLLAMA-SHAPED" not in advice.upper(), (
        "the pre-fix advice already stated the protocol requirement, so this "
        "pin measures nothing: " + advice)


def test_control_the_pre_fix_advice_is_the_one_an_operator_got(monkeypatch,
                                                              openai_shaped_lane):
    """The omission is not academic: the pre-fix advice's recipe is refused."""
    for var in ("SHAPE_LADDER", "SHAPE_OLLAMA", "SHAPE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    pre = _pre_fix()
    assert "OLLAMA-SHAPED" not in pre._ladder_advice().upper()
    spec = importlib.util.spec_from_file_location("shape_pre_refuse", SHAPE)
    live = importlib.util.module_from_spec(spec)
    sys.modules["shape_pre_refuse"] = live
    spec.loader.exec_module(live)
    with pytest.raises(live.ShaperUnavailable) as exc:
        live.resolve_lane(ladder=[(openai_shaped_lane, "stub-model")], timeout=5)
    assert "not an ollama" in str(exc.value)
