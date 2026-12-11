"""A LANE THAT ANSWERS /v1/models IS NOT A LANE THAT CAN GENERATE.

WHY THIS EXISTS
---------------
MEASURED 2026-12-11 from this box, through the real endpoints:

    lane             /v1/models                     14-token generation
    loop :18451      200, 1 model                   OK, 0.27 s, finish=stop
    3090 :11434      200, 2 models                  TIMEOUT after 90 s

So on the day this was written, the two lanes that answered the availability
probe were one working lane and one that could not complete a fourteen-token
reply. The only readiness check this repo has -- ``bench/strata_sweep.py:110``
polls ``/v1/models`` and returns ``None`` (ready) on a 200 -- scores both as
capacity.

That is this repository's standing defect class on a new axis: a probe that
answers a DIFFERENT question than the verdict it issues. ``dtype_preflight``
already records the same sentence one layer down -- "the server answers 200 and
reports the model name, so every liveness probe passes".

THE CONTROL IS BY VALUE, NOT BY STASH. The pre-fix state is "no such tool", so
there is no blob to redden. Instead ``test_control_the_old_readiness_check_...``
executes the OLD readiness rule itself -- the exact poll strata_sweep performs --
against a server that lists models and never generates, and asserts it reports
READY. If that control ever stops reading READY, the arm has become vacuous
rather than the defect having been fixed.

WHAT IS NOT CLAIMED. MODELS_ONLY is not "broken". It is "not proved able to
answer", and the reason string carries the measured outcome so a timeout and an
HTTP error never collapse into one word.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOL = REPO / "comms-lane" / "lane_liveness.py"


def _load():
    spec = importlib.util.spec_from_file_location("lane_liveness_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ll = _load()


# ---------------------------------------------------------------------------
# A server that answers exactly as much as each defect needs, and no more.
# ---------------------------------------------------------------------------

class _Lane(BaseHTTPRequestHandler):
    """Behaviour is set per-server through class attributes."""

    models = ["m-one", "m-two"]
    models_status = 200
    models_body = None
    gen_behaviour = "ok"          # ok | hang | 401 | empty | 500 | unparseable
    gen_content = "OK"
    gen_delay = 0.0

    def log_message(self, *args):  # keep pytest output clean
        pass

    def _send(self, status, payload, content_type="application/json"):
        body = payload.encode() if isinstance(payload, str) else payload
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            if self.models_body is not None:
                return self._send(self.models_status, self.models_body)
            return self._send(self.models_status,
                              json.dumps({"data": [{"id": m} for m in self.models]}))
        self._send(404, '{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if not self.path.endswith("/v1/chat/completions"):
            return self._send(404, '{"error":"not found"}')
        if self.gen_behaviour == "401":
            return self._send(401, '{"error":"unauthorized"}')
        if self.gen_behaviour == "500":
            return self._send(500, '{"error":"boom"}')
        if self.gen_behaviour == "hang":
            # Answer /v1/models and never complete a generation: this is the
            # 3090 lane's measured shape. Long enough that the probe's own
            # timeout must fire, short enough not to slow the suite.
            time.sleep(3.0)
            return self._send(200, json.dumps({
                "model": "m-one",
                "choices": [{"message": {"content": "late"},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1}}))
        if self.gen_behaviour == "unparseable":
            return self._send(200, "{not json")
        if self.gen_delay:
            time.sleep(self.gen_delay)
        if self.gen_behaviour == "empty":
            return self._send(200, json.dumps({
                "model": "m-one",
                "choices": [{"message": {"content": ""},
                             "finish_reason": "length"}],
                "usage": {"completion_tokens": 122}}))
        return self._send(200, json.dumps({
            "model": "m-one",
            "choices": [{"message": {"content": self.gen_content},
                         "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3}}))


class Lane:
    """A live HTTP server with the behaviour attributes you asked for."""

    def __init__(self, **behaviour):
        handler = type("H", (_Lane,), dict(behaviour))
        self.server = HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_port
        self.base = "http://127.0.0.1:%d" % self.port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def dead_port():
    """A port nothing listens on: refused, not merely slow."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return "http://127.0.0.1:%d" % port


# ---------------------------------------------------------------------------
# The arms.
# ---------------------------------------------------------------------------

def test_a_lane_that_lists_models_and_never_generates_is_not_available():
    """The measured 3090 shape: /v1/models answers, generation never comes back."""
    lane = Lane(gen_behaviour="hang")
    try:
        row = ll.probe(lane.base, gen_timeout=1.0)
    finally:
        lane.close()
    assert row["state"] == ll.MODELS_ONLY, row
    assert row["models"] == ["m-one", "m-two"], (
        "the model list must still be reported; the defect is the verdict, not "
        "hiding the evidence: %r" % (row["models"],))
    assert "not" in row["reason"] or "never" in row["reason"], row["reason"]


def test_a_lane_that_generates_is_available():
    """The same server with generation working must read AVAILABLE, so the arm
    above fails for the right reason rather than a lane that is simply down."""
    lane = Lane()
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert row["state"] == ll.AVAILABLE, row


def test_unreachable_is_a_different_state_than_models_only():
    """Nothing answered at all is not the same fact as 'answered without
    generating'. Their remedies are opposite: fix the route versus start the
    model. Folding them would be the absent-vs-zero rule broken again."""
    row = ll.probe(dead_port(), gen_timeout=2.0)
    assert row["state"] == ll.UNREACHABLE, row
    assert row["models"] is None, "an unanswered probe must not report []"
    assert row["models_error"], "the cause must be carried, not the bare word"


def test_an_http_refusal_is_named_not_collapsed_into_unreachable():
    lane = Lane(models_status=401, models_body='{"error":"unauthorized"}')
    try:
        row = ll.probe(lane.base, gen_timeout=2.0)
    finally:
        lane.close()
    assert row["state"] == ll.REFUSED, row
    assert "401" in row["reason"], row["reason"]


def test_a_lane_with_zero_models_is_not_a_healthy_lane():
    """An empty model list is a lane that answered and has nothing to serve."""
    lane = Lane(models=[])
    try:
        row = ll.probe(lane.base, gen_timeout=2.0)
    finally:
        lane.close()
    assert row["state"] == ll.MODELS_ONLY, row
    assert row["models"] == [], "zero models is a measurement, not an absence"


def test_a_generation_with_no_answer_text_is_not_an_answer():
    """finish_reason=length with 122 completion tokens is tokens, not an answer.

    Measured 2026-12-06 on the 3090's 8090 lane: max_tokens 24/32/128 returned
    content '' with finish_reason 'length'. The tokens were real, the reply was
    not. That is ANSWERLESS, and it is distinct from MODELS_ONLY because the
    generation DID run.
    """
    lane = Lane(gen_behaviour="empty")
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert row["state"] == ll.ANSWERLESS, row
    assert "122" in row["reason"], (
        "the billed token count is the evidence that the generation ran; a "
        "reason without it cannot tell ANSWERLESS from MODELS_ONLY: %r"
        % (row["reason"],))


def test_absent_completion_tokens_stays_none_not_zero():
    """A reply with no usage block reported nothing; it did not bill zero."""
    lane = Lane(gen_behaviour="unparseable")
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert row["generation"]["completion_tokens"] is None, row["generation"]


def test_control_the_old_readiness_check_called_the_dead_lane_ready():
    """BY VALUE on the pre-fix rule: poll /v1/models, 200 means ready.

    This is the exact check ``bench/strata_sweep.py:110`` performs. It is
    reproduced here rather than stashed, because the pre-fix state is "no such
    tool". If this arm ever stops reading READY against a lane that cannot
    generate, the arms above have become vacuous rather than the defect having
    been fixed.
    """
    import urllib.request

    def old_readiness(base):
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as answer:
                if answer.status == 200:
                    return "READY"
        except Exception:
            pass
        return "not ready"

    lane = Lane(gen_behaviour="hang")
    try:
        assert old_readiness(lane.base) == "READY", (
            "the control lane must answer /v1/models, otherwise the pre-fix "
            "rule was not fooled and this control proves nothing")
        assert ll.probe(lane.base, gen_timeout=1.0)["state"] == ll.MODELS_ONLY
    finally:
        lane.close()


def test_the_verdict_states_its_generation_timeout_bound():
    """A liveness probe that inherits a 300 s decode budget is a probe that
    hangs. The default must be small, and --gen-timeout must be bounded."""
    assert ll.GEN_TIMEOUT <= 60, ll.GEN_TIMEOUT
    with pytest.raises(SystemExit):
        ll.main(["--base", "http://127.0.0.1:1", "--gen-timeout", "0.5"])
    with pytest.raises(SystemExit):
        ll.main(["--base", "http://127.0.0.1:1", "--gen-timeout", "999"])


def test_the_render_prints_available_over_total():
    """A table that renders only failing lanes cannot tell 'no lane was probed'
    from 'every lane passed'."""
    rows = [
        {"base": "a", "state": ll.AVAILABLE, "reason": "ok"},
        {"base": "b", "state": ll.MODELS_ONLY, "reason": "no generation"},
    ]
    out = ll.render(rows)
    assert "1 of 2 lane(s) AVAILABLE" in out, out
    assert "MODELS_ONLY" in out and "AVAILABLE" in out
