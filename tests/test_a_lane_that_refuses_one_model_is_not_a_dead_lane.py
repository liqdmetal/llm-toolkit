"""A LANE THAT REFUSES ONE MODEL IS NOT A LANE THAT CANNOT GENERATE.

THE DEFECT, MEASURED 2026-12-12 FROM THIS BOX
---------------------------------------------
The only reachable lane on the network was the 3090's ollama at ``:11434``:

    /v1/models -> 200, ["qwen3.5:27b", "nomic-embed-text:latest"]

Asked to generate against the embedder, the pre-fix tool answered:

    state   MODELS_ONLY
    reason  /v1/models lists 2 model(s) but the generation never came back
            (HTTP 400) -- the availability probe answers a different question
    gen.seconds  0.024

Two separate falsehoods in one sentence. The lane had answered in 24 ms, so
"never came back" is the opposite of what happened; and the 4xx was folded into
the same word as silence. Worse, ``probe()`` asked ``ids[0]`` and stopped, so a
lane whose list order puts an embedding model first reads MODELS_ONLY while the
chat model beside it loads and serves: capacity condemned by a choice the probe
made, not by anything the lane did.

This is the repository's standing defect class again -- a verdict that answers a
different question than the one its words assert -- one layer below the earlier
fix. ``lane_liveness`` already refuses to call ``/v1/models`` capacity; it was
still willing to call a refused model id a dead lane.

THE RULE, STATED SO IT CANNOT DRIFT
-----------------------------------
A 4xx/5xx split is not decoration: 4xx means the lane answered and will not
serve this id as a chat completion (ask another id, or fix the id), while no
answer at all means the lane is not serving (fix the route or start it). Those
remedies are opposite, so they are two states: MODEL_REFUSED and MODELS_ONLY.
A timeout and a 5xx stay MODELS_ONLY, because a lane that cannot answer in the
budget is not proved able to answer.

THE CONTROL IS BY VALUE ON BLOB cd9208e
---------------------------------------
``test_control_the_prefix_tool_condemned_the_same_lane`` materialises
``cd9208e:comms-lane/lane_liveness.py`` out of git and runs it against the same
fixture, asserting it reads MODELS_ONLY and that its generation record carries no
status key at all -- the 4xx was invisible to it. If that arm ever stops failing
to see the refusal, the arms above have become vacuous rather than the defect
having been fixed. The fixture is a live HTTP server, so nothing here is skipped:
a control that skips is not a control.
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

#: The commit whose blob this defect was measured against.
PREFIX_COMMIT = "cd9208e"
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
# One server that can list several models and refuse chat for some of them.
# ---------------------------------------------------------------------------

class _Mixed(BaseHTTPRequestHandler):
    """``models`` is the advertised list; ``refuse``/``hang`` set behaviour."""

    models = ["embed-m", "chat-m"]
    refuse = frozenset({"embed-m"})
    hang = frozenset()
    gen_content = "OK"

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
            return self._send(200, json.dumps(
                {"data": [{"id": m} for m in self.models]}))
        self._send(404, '{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            asked = (json.loads(self.rfile.read(length)) or {}).get("model")
        except ValueError:
            asked = None
        if not self.path.endswith("/v1/chat/completions"):
            return self._send(404, '{"error":"not found"}')
        if asked in self.refuse:
            # What ollama actually said for the embedder: 400, in 24 ms.
            return self._send(400, json.dumps(
                {"error": '"%s" does not support chat' % asked}))
        if asked in self.hang:
            time.sleep(3.0)
        self._send(200, json.dumps({
            "model": asked,
            "choices": [{"message": {"content": self.gen_content},
                         "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3}}))


class Lane:
    def __init__(self, **behaviour):
        handler = type("H", (_Mixed,), dict(behaviour))
        self.server = HTTPServer(("127.0.0.1", 0), handler)
        self.base = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------------------
# The arms.
# ---------------------------------------------------------------------------

def test_a_lane_whose_first_advertised_model_refuses_chat_is_available():
    """The measured list order: the embedder is first, the chat model works."""
    lane = Lane()
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert row["state"] == ll.AVAILABLE, row
    assert row["model"] == "chat-m", (
        "the probe must move past an id the lane refuses rather than stopping "
        "on the first one it listed: %r" % (row["model"],))


def test_a_refused_model_id_is_named_as_refused_not_as_silence():
    """One model, refused in 24 ms. 'Never came back' is the opposite fact."""
    lane = Lane(models=["embed-m"], refuse=frozenset({"embed-m"}))
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert row["state"] == ll.MODEL_REFUSED, row
    assert "400" in row["reason"], (
        "the status is the evidence that the lane answered; a reason without "
        "it cannot be told from a timeout: %r" % (row["reason"],))
    assert "never came back" not in row["reason"], (
        "the lane answered in milliseconds and the reason claims it did not: "
        "%r" % (row["reason"],))


def test_a_timeout_is_still_models_only():
    """The new state must not swallow the original defect."""
    lane = Lane(models=["chat-m"], refuse=frozenset(), hang=frozenset({"chat-m"}))
    try:
        row = ll.probe(lane.base, gen_timeout=1.0)
    finally:
        lane.close()
    assert row["state"] == ll.MODELS_ONLY, row


def test_every_attempt_is_reported():
    """The report says which ids were asked, not only which one survived."""
    lane = Lane()
    try:
        row = ll.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert [a["model"] for a in row["attempts"]] == ["embed-m", "chat-m"], (
        row["attempts"],)
    assert row["attempts"][0]["status"] == 400, row["attempts"]
    assert row["attempts"][1]["status"] == 200, row["attempts"]


def test_an_explicitly_named_model_is_not_replaced():
    """--model names one id; quietly asking another would misreport it."""
    lane = Lane()
    try:
        row = ll.probe(lane.base, model="embed-m", gen_timeout=5.0)
    finally:
        lane.close()
    assert row["model"] == "embed-m", row
    assert len(row["attempts"]) == 1, row["attempts"]
    assert row["state"] == ll.MODEL_REFUSED, row


def test_control_the_prefix_tool_condemned_the_same_lane(prefix_tool):
    """BY VALUE on blob cd9208e: same fixture, the pre-fix verdict is wrong.

    Two assertions, both load-bearing: the old tool read MODELS_ONLY for a lane
    that serves, and its generation record had no status field, which is how
    the 4xx became the phrase "never came back".
    """
    lane = Lane()
    try:
        old = prefix_tool.probe(lane.base, gen_timeout=5.0)
    finally:
        lane.close()
    assert old["state"] == "MODELS_ONLY", (
        "the pre-fix tool must condemn this lane, otherwise the arms above "
        "prove nothing: %r" % (old["state"],))
    assert "never came back" in old["reason"], old["reason"]
    assert "status" not in old["generation"], (
        "the pre-fix record must carry no status, which is why a 400 and a "
        "silence were one word: %r" % (old["generation"],))
