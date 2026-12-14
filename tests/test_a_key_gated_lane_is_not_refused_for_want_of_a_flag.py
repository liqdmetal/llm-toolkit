"""A KEY-GATED LANE COULD NEVER BE MEASURED THROUGH THE CLI.

MEASURED 2026-12-14 on DESKTOP-V52NF2O, pre-fix blob c2b7291d of
comms-lane/lane_liveness.py.

The 5090's serving lane answers `/v1/models` with

    HTTP 401: {"error": {"type": "authentication_error",
                         "message": "missing or wrong API key"}}

and every function below main() already took ``api_key`` -- ``_request``,
``list_models``, ``generate``, ``measure_decode``, ``probe`` -- so the plumbing
was complete EXCEPT at the one place an operator actually enters:

    ap.add_argument("--base", ...)
    ap.add_argument("--model", ...)
    ap.add_argument("--gen-timeout", ...)
    ap.add_argument("--decode-rate", ...)
    ap.add_argument("--json", ...)
    rows = [probe(base, ..., measure_decode_rate=args.decode_rate)
            for base in args.base]

No flag, no environment variable, no file. `probe(...)` was called without
``api_key``, so the key-gated lane was measured as REFUSED -- "the endpoint
answered 401; a key is required" -- on every invocation, forever. That verdict
is about the credential and says nothing about whether the lane can generate:
the same lane with a key is a working 131,072-context lane, and a router reading
REFUSED writes it off.

THE FIX. ``--api-key-env NAME`` reads the key from that environment variable and
``--api-key-file PATH`` reads the first non-comment line of a file (the shape
``vllm_kv_probe.py`` already uses). A named env var that is unset, or a file
that cannot be read, is a named refusal -- not a silent probe without a key,
which would report the lane REFUSED for a reason nobody can see. The key is
never printed and never lands in the --json receipt.

WHAT IS ASSERTED
----------------
A key-gated fake lane (401 on /v1/models and /v1/chat/completions without a
Bearer header, 200 with the right one) is driven through the REAL ``main()``:

  * without a key            -> REFUSED (the measured pre-fix state, still true)
  * --api-key-env set right  -> AVAILABLE (the lane is measured, not written off)
  * --api-key-file           -> AVAILABLE (first non-comment line is the key)
  * --api-key-env unset      -> SystemExit naming the variable, no probe
  * --api-key-file missing   -> SystemExit naming the path, no probe
  * the key never appears in --json output or the rendered table
  * BY-VALUE CONTROL on the pre-fix blob: its source has no key flag, and its
    real main() against the same key-gated lane returns REFUSED.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "comms-lane" / "lane_liveness.py"

#: The module as it stood before this fix. NAMED, never `HEAD:`.
PRE_FIX_BLOB = "c2b7291d9d61fca1ee3a143dda378afeb7cb3206"

sys.path.insert(0, str(ROOT / "comms-lane"))
import lane_liveness as L  # noqa: E402

THE_KEY = "test-key-not-a-real-credential"


class _KeyGatedLane(BaseHTTPRequestHandler):
    """A lane that answers 401 without a Bearer header, 200 with the key."""

    key = THE_KEY

    def log_message(self, *a):
        pass

    def _send(self, status, payload):
        body = payload.encode() if isinstance(payload, str) else payload
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self):
        return self.headers.get("Authorization") == "Bearer " + self.key

    def do_GET(self):  # noqa: N802
        if not self._authorised():
            return self._send(401, '{"error": {"type": "authentication_error",'
                                   ' "message": "missing or wrong API key"}}')
        if self.path.endswith("/v1/models"):
            return self._send(200, json.dumps({"data": [{"id": "m-one"}]}))
        self._send(404, '{"error":"not found"}')

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if not self._authorised():
            return self._send(401, '{"error": {"type": "authentication_error",'
                                   ' "message": "missing or wrong API key"}}')
        return self._send(200, json.dumps({
            "model": "m-one",
            "choices": [{"message": {"content": "OK"},
                         "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}}))


def _lane():
    srv = HTTPServer(("127.0.0.1", 0), _KeyGatedLane)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port


def _run_main(argv):
    """The real main(), with stdout captured. Returns (rc, text)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = L.main(argv)
    return rc, buf.getvalue()


def pre_fix_source() -> str:
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    assert out.returncode == 0, (
        "the pre-fix blob %r is unreadable, so the control cannot run: %s"
        % (PRE_FIX_BLOB, out.stderr.decode("utf-8", "replace")))
    return out.stdout.decode("utf-8", "replace")


def pre_fix_module():
    """The pre-fix module, exec'd from its blob into its own namespace."""
    ns = {"__name__": "lane_liveness_pre_fix", "__file__": str(MODULE)}
    exec(compile(pre_fix_source(), "<pre-fix lane_liveness>", "exec"), ns)
    return ns


class TheKeyGateIsMeasurableThroughTheCli(unittest.TestCase):
    def setUp(self):
        self.srv, self.base = _lane()

    def tearDown(self):
        self.srv.shutdown()

    def test_a_key_gated_lane_without_a_key_is_refused(self):
        """The measured pre-fix state: still true, and still says why."""
        rc, text = _run_main(["--base", self.base, "--json"])
        row = json.loads(text)["lanes"][0]
        self.assertEqual(row["state"], "REFUSED")
        self.assertIn("401", row["reason"])
        self.assertEqual(rc, 1)

    def test_api_key_env_measures_the_lane_instead_of_writing_it_off(self):
        os.environ["LANE_LIVENESS_TEST_KEY"] = THE_KEY
        try:
            rc, text = _run_main(["--base", self.base, "--json",
                                  "--api-key-env", "LANE_LIVENESS_TEST_KEY"])
        finally:
            os.environ.pop("LANE_LIVENESS_TEST_KEY", None)
        row = json.loads(text)["lanes"][0]
        self.assertEqual(row["state"], "AVAILABLE",
                         "a key-gated lane with its key supplied is the "
                         "capacity it is; measured %r" % (row,))
        self.assertEqual(rc, 0)

    def test_api_key_file_measures_the_lane(self):
        path = Path(self._tmpdir()) / "key.txt"
        path.write_text("# comment line is skipped\n%s\n" % THE_KEY,
                        encoding="utf-8")
        rc, text = _run_main(["--base", self.base, "--json",
                              "--api-key-file", str(path)])
        row = json.loads(text)["lanes"][0]
        self.assertEqual(row["state"], "AVAILABLE")
        self.assertEqual(rc, 0)

    def _tmpdir(self):
        import tempfile
        d = tempfile.mkdtemp(prefix="lane-liveness-key-")
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        return d

    def test_an_unset_key_env_is_a_named_refusal_not_a_silent_probe(self):
        os.environ.pop("LANE_LIVENESS_TEST_KEY_UNSET", None)
        with self.assertRaises(SystemExit) as cm:
            _run_main(["--base", self.base, "--json",
                       "--api-key-env", "LANE_LIVENESS_TEST_KEY_UNSET"])
        self.assertIn("LANE_LIVENESS_TEST_KEY_UNSET", str(cm.exception))

    def test_a_missing_key_file_is_a_named_refusal(self):
        with self.assertRaises(SystemExit) as cm:
            _run_main(["--base", self.base, "--json",
                       "--api-key-file", str(Path(self._tmpdir()) / "nope.txt")])
        self.assertIn("nope.txt", str(cm.exception))

    def test_the_key_never_appears_in_the_json_or_the_table(self):
        os.environ["LANE_LIVENESS_TEST_KEY"] = THE_KEY
        try:
            _rc, text_json = _run_main(["--base", self.base, "--json",
                                        "--api-key-env", "LANE_LIVENESS_TEST_KEY"])
            _rc2, text_table = _run_main(["--base", self.base,
                                          "--api-key-env", "LANE_LIVENESS_TEST_KEY"])
        finally:
            os.environ.pop("LANE_LIVENESS_TEST_KEY", None)
        self.assertNotIn(THE_KEY, text_json,
                         "the key leaked into the --json receipt")
        self.assertNotIn(THE_KEY, text_table,
                         "the key leaked into the rendered table")


class TheControlIsByValueOnThePreFixBlob(unittest.TestCase):
    def test_control_the_pre_fix_blob_has_no_key_flag(self):
        src = pre_fix_source()
        self.assertNotIn("--api-key-env", src,
                         "the pre-fix blob already takes a key env var, so this "
                         "pin measures nothing")
        self.assertNotIn("--api-key-file", src)
        self.assertIn('"--json"', src,
                      "the pre-fix blob is not the CLI this pin replaced")

    def test_control_the_pre_fix_main_refuses_the_key_gated_lane(self):
        """Run the pre-fix main() against the same lane; it must say REFUSED."""
        srv, base = _lane()
        try:
            ns = pre_fix_module()
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ns["main"](["--base", base, "--json"])
            row = json.loads(buf.getvalue())["lanes"][0]
            self.assertEqual(row["state"], "REFUSED",
                             "the pre-fix main() measured the key-gated lane "
                             "as %r; the control no longer reproduces the "
                             "defect" % (row["state"],))
            self.assertEqual(rc, 1)
        finally:
            srv.shutdown()

    def test_control_the_key_flag_is_passed_to_probe(self):
        """A key supplied to main() reaches probe(); the old call dropped it."""
        src = MODULE.read_text(encoding="utf-8")
        self.assertIn("api_key=api_key", src.split("def main(")[1],
                      "main() no longer threads api_key into probe()")


if __name__ == "__main__":
    import unittest
    unittest.main()
