"""A shaped call that reported no token count must not label that a measurement.

`shape_with_usage()` exists because `shape()` threw away the ollama response,
and that response carries the real cost of shaping. Its own docstring states
the bar: "keys are absent when the server did not report them, never
zero-filled -- an absent count is not a measured zero."

The keys obeyed that. The LABEL did not: `usage = {..., "basis": "measured"}`
was a literal, so it said "measured" on every call, including one whose
response carried no prompt_eval_count, no eval_count and none of the four
duration fields. MEASURED 2026-12-09 on pre-fix blob 882e5eb4:

    {"response": "x"}  ->  {"basis": "measured", "task_chars": 18,
                            "shaped_chars": 1, "produced_text": true}

Zero token numbers, and a basis asserting every number it reported had been
measured. That is the figure "shaping saves frontier tokens" rests on: a caller
totalling prompt_tokens + completion_tokens across shaped calls banks an absent
count as a measured zero, and the total then under-reports the lever it is
supposed to justify. A `/api/generate` behind a proxy that strips the counters
is enough to produce it.

The basis now states what was received: "measured" when the server reported at
least one token or duration count, otherwise "nothing-reported". It is
deliberately NOT "estimated" -- nothing here is estimated, and an estimate
would need the len()//4 arithmetic llm_client.py uses, which this module does
not do.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMMS = REPO / "comms-lane"
# Literal pre-fix blob id: `HEAD:comms-lane/shape.py` would resolve to the FIX
# once committed, and every arm below would then compare the fix to itself.
PREFIX_SHA = "882e5eb466644b4c0ee0f84a184228b5f624b22c"

if str(COMMS) not in sys.path:
    sys.path.insert(0, str(COMMS))

import shape  # noqa: E402

TASK = "summarize the routing rule"


class _Stub(BaseHTTPRequestHandler):
    """One /api/generate answer, set per call by _answer()."""

    payload: dict = {}

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _Host:
    """Point shape at a local stub for the duration of one measurement."""

    def __init__(self, payload):
        _Stub.payload = payload

    def __enter__(self):
        self.server = HTTPServer(("127.0.0.1", 0), _Stub)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self._saved = (shape.OLLAMA, shape.PROBE_TIMEOUT)
        shape.OLLAMA = "http://127.0.0.1:%d" % self.server.server_port
        return self

    def __exit__(self, *exc):
        shape.OLLAMA, shape.PROBE_TIMEOUT = self._saved
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _usage(payload, model="qwen3.5:27b"):
    """Shape against a stub that answers `payload` for the chosen model.

    `model=` is passed explicitly so resolve_lane is never consulted: the
    default ladder dials documentation addresses, and an arm that depended on
    it would measure this box's network instead of the label.
    """
    with _Host(payload):
        _text, usage = shape.shape_with_usage(TASK, model=model,
                                              ollama=shape.OLLAMA)
    return usage


COUNTS_PRESENT = {"response": "shaped ok", "model": "qwen3.5:27b",
                  "prompt_eval_count": 29, "eval_count": 14,
                  "done_reason": "stop"}
NOTHING = {"response": "shaped ok", "model": "qwen3.5:27b",
           "done_reason": "stop"}


# --- guards: the label follows what arrived --------------------------------


class BasisFollowsWhatTheServerReported(unittest.TestCase):

    def test_a_response_with_no_counts_is_not_labelled_measured(self):
        usage = _usage(NOTHING)

        self.assertEqual(usage["basis"], "nothing-reported",
                         "a response carrying no token count was labelled a "
                         "measurement")
        self.assertFalse([k for k in usage
                          if k in ("prompt_tokens", "completion_tokens")],
                         "no count was reported, so none may be published")

    def test_a_minimal_body_is_not_labelled_measured(self):
        usage = _usage({"response": "x"})

        self.assertEqual(usage["basis"], "nothing-reported")
        self.assertEqual(usage["prompt_tokens"] if "prompt_tokens" in usage
                         else None, None)

    # --- controls: the fix must not degrade into "never measured" ---------

    def test_a_response_with_counts_is_still_measured(self):
        usage = _usage(COUNTS_PRESENT)

        self.assertEqual(usage["basis"], "measured")
        self.assertEqual(usage["prompt_tokens"], 29)
        self.assertEqual(usage["completion_tokens"], 14)

    def test_a_reported_ZERO_is_a_measurement_not_an_absence(self):
        """ABSENT != ZERO in the other direction: a server that says 0 was
        measured, and calling that "nothing-reported" would discard a real
        number."""
        usage = _usage({"response": "ok", "prompt_eval_count": 0,
                        "eval_count": 0})

        self.assertEqual(usage["basis"], "measured")
        self.assertEqual(usage["prompt_tokens"], 0)
        self.assertEqual(usage["completion_tokens"], 0)

    def test_a_duration_only_response_counts_as_measured(self):
        usage = _usage({"response": "ok", "total_duration": 123})

        self.assertEqual(usage["basis"], "measured")
        self.assertEqual(usage["total_ns"], 123)


# --- negative control: the pre-fix module cannot make this distinction -----


def _load_prefix():
    """Execute the PRE-FIX source by value.

    Read with `git cat-file -p`: a blob has no tree, so `git show` fails on it.
    """
    try:
        src = subprocess.run(["git", "cat-file", "-p", PREFIX_SHA], cwd=REPO,
                             capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise unittest.SkipTest(f"pre-fix blob unreadable: {exc}")

    import tempfile
    tmp = Path(tempfile.mkdtemp()) / "shape_prefix.py"
    tmp.write_bytes(src)
    spec = importlib.util.spec_from_file_location("shape_prefix_control", tmp)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ThePreFixModuleCannotSayThis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.prefix = _load_prefix()

    def test_control_the_pre_fix_basis_is_a_literal(self):
        """If the pre-fix module already reasoned about counts, this pin is
        measuring nothing."""
        source = Path(self.prefix.__file__).read_text(encoding="utf-8")
        self.assertIn('"basis": "measured"', source,
                      "the pre-fix basis was not a literal; this control is "
                      "vacuous")
        self.assertNotIn("nothing-reported", source,
                         "the pre-fix module already knew the honest label")

    def test_control_the_pre_fix_module_labels_a_bare_response_measured(self):
        """Driven by value: the same body that is `nothing-reported` now was
        `measured` then, so the guards above fail on the old code."""
        saved = (shape.OLLAMA, shape.PROBE_TIMEOUT)
        with _Host(NOTHING):
            self.prefix.OLLAMA = shape.OLLAMA
            self.prefix.PROBE_TIMEOUT = shape.PROBE_TIMEOUT
            try:
                _t, usage = self.prefix.shape_with_usage(
                    TASK, model="qwen3.5:27b", ollama=shape.OLLAMA)
            finally:
                shape.OLLAMA, shape.PROBE_TIMEOUT = saved

        self.assertEqual(usage["basis"], "measured",
                         "the pre-fix module did not label a bare response "
                         "measured; the defect is not where this pin says")
        self.assertNotIn("prompt_tokens", usage,
                         "the pre-fix module published a count it never got")


if __name__ == "__main__":
    unittest.main()
