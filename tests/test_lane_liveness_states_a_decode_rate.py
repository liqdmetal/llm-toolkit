"""A LANE THAT ANSWERS IS NOT A LANE WHOSE SPEED IS KNOWN -- and elapsed time is not speed.

THE MEASURED DEFECT
-------------------
``comms-lane/lane_liveness.py`` classified the 3090's ollama lane ``AVAILABLE``
and stated, as its whole reason::

    listed 2 model(s) and answered in 10.560s

MEASURED 2026-12-12 from this box against ``192.168.1.124:11434``, with the
DELTA method (two generations, only ``num_predict`` differing::

    arm A  2 tokens   wall 1.68 s
    arm B 34 tokens   wall 10.21 s
    delta 32 tokens in 8.52 s  =  3.75 tok/s
    ollama's own eval_duration agrees: 3.47 tok/s

A lane decoding at 3.4 tok/s and a lane decoding at 300 tok/s print the SAME
``AVAILABLE`` line, because the only number on it is a wall time whose length is
set by the token cap the probe chose. The 3090 case is why this matters: 16,836
MiB of a 24,576 MiB card is held by ``/opt/llama86/llama-server`` (pid 1341921),
a non-lane tenant, and ollama's model spills -- so the card is nearly idle
capacity from the router's point of view and near-unusable in practice. The
census that decides where work goes could not see the difference.

WHY THE RATE IS A DELTA AND NOT ``tokens / wall``
-------------------------------------------------
One generation carries prefill, queueing and a fixed per-request cost beside the
decode. For a 16-token completion those dominate: the quotient moves with the
cap rather than with the lane. Two arms that differ ONLY in the cap cancel every
constant term, so ``(tokens_b - tokens_a) / (seconds_b - seconds_a)`` is the
marginal cost of one token -- and that is the only figure this module calls a
rate. ``test_the_delta_method_cancels_the_fixed_per_request_cost`` proves the
reported number is not the quotient: the fixture's fixed cost is large enough
that ``tokens/wall`` on the large arm reads well below the true rate.

EVERY FAILURE IS A STATED REASON, NEVER 0.0
-------------------------------------------
A lane that answers with no ``usage`` block and a lane capped below both arms
both divide by zero. Rendering either as ``0.0 tok/s`` would make "unmeasured"
and "infinitely slow" the same reading.

THE CONTROL IS BY VALUE ON BLOB 3dd9735
---------------------------------------
``test_control_the_prefix_tool_had_no_rate_at_all`` materialises
``3dd9735:comms-lane/lane_liveness.py`` out of git, probes the same fixture and
asserts its row carries no ``decode`` key and its reason states only seconds --
so the pre-fix tool could not have distinguished the 3.4 tok/s lane from a fast
one. If that arm ever stops finding elapsed-time-instead-of-rate, the arms above
have gone vacuous rather than the defect being fixed.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOL = REPO / "comms-lane" / "lane_liveness.py"

#: The commit whose blob this defect was measured against. Named rather than
#: reached for via HEAD, so the control does not rot the moment it becomes useful.
PREFIX_COMMIT = "3dd9735"
PREFIX_PATH = "comms-lane/lane_liveness.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ll = _load(TOOL, "lane_liveness_after")


@pytest.fixture(scope="module")
def prefix_tool(tmp_path_factory):
    """The pre-fix module, read out of git. Fails loudly, never skips."""
    blob = subprocess.run(
        ["git", "-C", str(REPO), "show",
         "%s:%s" % (PREFIX_COMMIT, PREFIX_PATH)],
        capture_output=True, check=True)
    assert blob.stdout, "git show returned nothing for the pre-fix blob"
    out = tmp_path_factory.mktemp("prefix") / "lane_liveness_prefix.py"
    out.write_bytes(blob.stdout)
    return _load(out, "lane_liveness_prefix")


# ---------------------------------------------------------------------------
# A lane whose speed is arithmetic: it sleeps a known time per completion token
# and a known fixed time per request.
# ---------------------------------------------------------------------------

PER_TOKEN_SECONDS = 0.01
FIXED_OVERHEAD_SECONDS = 0.20


class _Timed(BaseHTTPRequestHandler):
    per_token = PER_TOKEN_SECONDS
    overhead = FIXED_OVERHEAD_SECONDS
    cap = None            # hard ceiling on completion tokens, per model
    report_usage = True

    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = payload.encode() if isinstance(payload, str) else payload
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            return self._send(200, json.dumps({"data": [{"id": "chat-m"}]}))
        self._send(404, '{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            asked = json.loads(self.rfile.read(length)) or {}
        except ValueError:
            asked = {}
        if not self.path.endswith("/v1/chat/completions"):
            return self._send(404, '{"error":"not found"}')
        wanted = int(asked.get("max_tokens") or 16)
        produced = wanted if self.cap is None else min(wanted, self.cap)
        time.sleep(self.overhead + produced * self.per_token)
        payload = {
            "model": asked.get("model"),
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
        }
        if self.report_usage:
            payload["usage"] = {"completion_tokens": produced}
        self._send(200, json.dumps(payload))


class Lane:
    def __init__(self, **behaviour):
        handler = type("H", (_Timed,), dict(behaviour))
        self.server = HTTPServer(("127.0.0.1", 0), handler)
        self.base = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


TRUE_RATE = 1.0 / PER_TOKEN_SECONDS          # 100 tok/s by construction


# ---------------------------------------------------------------------------
# The arms.
# ---------------------------------------------------------------------------

def test_the_delta_method_cancels_the_fixed_per_request_cost():
    """The reported rate is the marginal cost of a token, not tokens/wall.

    The fixture charges FIXED_OVERHEAD_SECONDS on every request, so the large
    arm's own quotient reads well below the true rate. If the tool reported
    that quotient this arm fails, which is the whole point of the measurement.
    """
    lane = Lane()
    try:
        decode = ll.measure_decode(lane.base, "chat-m", timeout=30.0)
        row = ll.probe(lane.base, gen_timeout=30.0, measure_decode_rate=True)
    finally:
        lane.close()
    assert decode["reason"] is None, decode
    assert decode["tps"] is not None, decode
    naive = decode["large_tokens"] / decode["large_seconds"]
    assert naive < TRUE_RATE * 0.85, (
        "the fixture's fixed overhead must be big enough to separate the two "
        "methods, or this arm proves nothing: naive=%.2f true=%.2f"
        % (naive, TRUE_RATE))
    assert abs(decode["tps"] - TRUE_RATE) < TRUE_RATE * 0.25, decode
    assert decode["tps"] > naive * 1.20, (
        "the reported rate is not distinguishable from tokens/wall: "
        "reported=%.2f naive=%.2f" % (decode["tps"], naive))
    assert "by delta" in row["reason"], row["reason"]
    assert "not tokens/wall" in row["reason"], row["reason"]


def test_the_available_reason_offers_no_rate_when_none_was_measured():
    """An AVAILABLE lane without --decode-rate must say the seconds are not a rate."""
    lane = Lane()
    try:
        row = ll.probe(lane.base, gen_timeout=30.0)
    finally:
        lane.close()
    assert row["state"] == ll.AVAILABLE, row
    assert row["decode"] is None, row
    assert "not a decode rate" in row["reason"], row["reason"]
    assert "tok/s" not in row["reason"], (
        "a rate was printed by a run that measured none: %r" % (row["reason"],))


def test_an_absent_usage_block_is_not_zero_tokens_per_second():
    """No usage.completion_tokens is unmeasured, never 0.0 tok/s."""
    lane = Lane(report_usage=False)
    try:
        row = ll.probe(lane.base, gen_timeout=30.0, measure_decode_rate=True)
    finally:
        lane.close()
    assert row["state"] == ll.AVAILABLE, row
    assert row["decode"]["tps"] is None, row["decode"]
    assert "no usage" in row["decode"]["reason"], row["decode"]
    assert "tok/s" not in row["reason"], row["reason"]
    assert "decode NOT measured" in row["reason"], row["reason"]


def test_a_lane_capped_below_both_arms_has_no_rate():
    """Both arms stop at the lane's own cap, so the difference carries no time."""
    lane = Lane(cap=1)
    try:
        row = ll.probe(lane.base, gen_timeout=30.0, measure_decode_rate=True)
    finally:
        lane.close()
    assert row["decode"]["tps"] is None, row["decode"]
    assert row["decode"]["tokens_delta"] == 0, row["decode"]
    assert "cap" in row["decode"]["reason"], row["decode"]
    assert "tok/s" not in row["reason"], row["reason"]


def test_a_fast_lane_and_a_slow_lane_do_not_read_the_same():
    """The defect, stated as the discrimination the tool now makes."""
    fast = Lane()
    slow = Lane(per_token=PER_TOKEN_SECONDS * 20, overhead=0.0)
    try:
        a = ll.probe(fast.base, gen_timeout=60.0, measure_decode_rate=True)
        b = ll.probe(slow.base, gen_timeout=60.0, measure_decode_rate=True)
    finally:
        fast.close()
        slow.close()
    assert a["state"] == b["state"] == ll.AVAILABLE, (a["state"], b["state"])
    assert a["decode"]["tps"] > b["decode"]["tps"] * 5, (
        "a 20x slower lane must not read like a fast one: %r vs %r"
        % (a["decode"]["tps"], b["decode"]["tps"]))
    assert a["reason"] != b["reason"], (
        "two lanes 20x apart in speed printed the same reason: %r" % (a["reason"],))


def test_control_the_prefix_tool_had_no_rate_at_all(prefix_tool):
    """BY VALUE on blob 3dd9735: the pre-fix tool could not see speed.

    Same live fixture, same two lanes that differ 20x. The pre-fix module has no
    ``decode`` key anywhere in its row and its reason is a wall time, so it
    prints one interchangeable sentence for both.
    """
    fast = Lane()
    slow = Lane(per_token=PER_TOKEN_SECONDS * 20, overhead=0.0)
    try:
        a = prefix_tool.probe(fast.base, gen_timeout=60.0)
        b = prefix_tool.probe(slow.base, gen_timeout=60.0)
    finally:
        fast.close()
        slow.close()
    assert "decode" not in a, (
        "the pre-fix module grew a decode field, so this control measured the "
        "wrong blob: %r" % (sorted(a),))
    assert a["state"] == b["state"] == prefix_tool.AVAILABLE
    assert "tok/s" not in a["reason"] and "tok/s" not in b["reason"], a["reason"]
    assert a["reason"].split("listed")[0] == b["reason"].split("listed")[0], (
        "the pre-fix reasons differ in something other than the seconds, which "
        "would mean it was not blind to speed for the reason claimed")
    assert " in " in a["reason"] and "s" == a["reason"].strip()[-1], (
        "the pre-fix reason is expected to end in a seconds figure: %r"
        % (a["reason"],))
