"""A REJECTED KEY AND A MISSING KEY READ AS ONE SENTENCE.

DEFECT, MEASURED 2026-12-14 at 337aa42 (blob ed3f2219 of comms-lane/lane_liveness.py)
--------------------------------------------------------------------------------
`classify()` turned every HTTP 401 on /v1/models into one reason:

    return REFUSED, "the endpoint answered 401; a key is required"

That sentence is true when no key was supplied and FALSE when one was. The CLI
now takes --api-key-file / --api-key-env (630c2c8), and the measured 5090 lane
at 127.0.0.1:18452 answers 401 to a request that CARRIES a bearer key -- the
stale C:/testingtemp/.secrets/5090.key was sent and refused. Before this fix
the report for that run said "a key is required", which sends the operator to
look for a key they already passed, rather than to the card for the current
one.

MEASURED 2026-12-14:
    lane_liveness.py --base http://127.0.0.1:18452 --api-key-file .../5090.key
    -> state REFUSED, reason "the endpoint answered 401; a key is required"
    (same sentence as with no key at all)

FIX. `classify(..., key_supplied=False)` and `probe()` passes
`key_supplied=bool(api_key)`. A 401 with a key reads "the endpoint answered 401
to a request that carried a bearer key -- the key was rejected; a different key
is required". Without a key the old sentence stands. HTTP 500 and dial failures
are untouched.

WHAT IS ASSERTED
----------------
  * classify(401, key_supplied=False) -> "a key is required"
  * classify(401, key_supplied=True)  -> "rejected", and NOT "a key is required"
  * a key-gated fake lane that rejects even the supplied key, driven through
    the real main() with --api-key-file -> REFUSED naming the rejection
  * the same lane with no key -> the old "a key is required" sentence
  * HTTP 500 still reads REFUSED without either 401 sentence
  * BY-VALUE CONTROL on pre-fix blob ed3f2219: its classify has no
    key_supplied parameter and its 401 branch carries only the old sentence.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE_FIX_BLOB = "ed3f22195f8afccef87b4c55dab65b3eb3de4e8a"

sys.path.insert(0, str(ROOT / "comms-lane"))
import lane_liveness as L  # noqa: E402

THE_KEY = "test-key-not-a-real-credential"


class _Always401(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, body):
        raw = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        self._send(401, '{"error": {"type": "authentication_error",'
                        ' "message": "missing or wrong API key"}}')

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(401, '{"error": {"type": "authentication_error",'
                        ' "message": "missing or wrong API key"}}')


class _Always500(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):  # noqa: N802
        raw = b"boom"
        self.send_response(500)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port


def pre_fix_source() -> str:
    out = subprocess.run(["git", "cat-file", "blob", PRE_FIX_BLOB],
                         cwd=str(ROOT), capture_output=True)
    assert out.returncode == 0, (
        "the pre-fix blob %r is unreadable, so the control cannot run: %s"
        % (PRE_FIX_BLOB, out.stderr.decode("utf-8", "replace")))
    return out.stdout.decode("utf-8", "replace")


class The401ReasonNamesWhetherAKeyWasSupplied(unittest.TestCase):
    def setUp(self):
        self.srv, self.base = _serve(_Always401)

    def tearDown(self):
        self.srv.shutdown()

    def test_no_key_says_a_key_is_required(self):
        state, reason = L.classify((None, "HTTP 401: nope"), {}, key_supplied=False)
        self.assertEqual(state, L.REFUSED)
        self.assertIn("a key is required", reason)

    def test_a_rejected_key_does_not_say_a_key_is_required(self):
        state, reason = L.classify((None, "HTTP 401: nope"), {}, key_supplied=True)
        self.assertEqual(state, L.REFUSED)
        self.assertIn("rejected", reason)
        self.assertNotIn("a key is required", reason)

    def test_probe_passes_the_key_flag_through(self):
        row = L.probe(self.base, gen_timeout=2.0)
        self.assertEqual(row["state"], L.REFUSED)
        self.assertIn("a key is required", row["reason"])
        row = L.probe(self.base, gen_timeout=2.0, api_key=THE_KEY)
        self.assertEqual(row["state"], L.REFUSED)
        self.assertIn("rejected", row["reason"])

    def test_main_with_a_rejected_key_file_says_rejected(self):
        keyfile = Path(self._tmp_key())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = L.main(["--base", self.base, "--json",
                         "--api-key-file", str(keyfile)])
        row = json.loads(buf.getvalue())["lanes"][0]
        self.assertEqual(rc, 1)
        self.assertEqual(row["state"], L.REFUSED)
        self.assertIn("rejected", row["reason"])
        self.assertNotIn("a key is required", row["reason"])

    def _tmp_key(self):
        import tempfile
        fh = tempfile.NamedTemporaryFile("w", suffix=".key", delete=False)
        fh.write(THE_KEY + "\n")
        fh.close()
        return fh.name

    def test_http_500_is_neither_sentence(self):
        srv, base = _serve(_Always500)
        try:
            row = L.probe(base, gen_timeout=2.0, api_key=THE_KEY)
            self.assertEqual(row["state"], L.REFUSED)
            self.assertNotIn("rejected", row["reason"])
            self.assertNotIn("a key is required", row["reason"])
        finally:
            srv.shutdown()

    def test_pre_fix_blob_has_no_key_supplied_parameter(self):
        src = pre_fix_source()
        self.assertNotIn("key_supplied", src,
                         "the pre-fix blob already distinguishes the two 401s")
        ns = {"__name__": "lane_liveness_pre_fix", "__file__": str(
            ROOT / "comms-lane" / "lane_liveness.py")}
        exec(compile(src, "<pre-fix>", "exec"), ns)
        state, reason = ns["classify"]((None, "HTTP 401: nope"), {})
        self.assertEqual(state, "REFUSED")
        self.assertIn("a key is required", reason)
        with self.assertRaises(TypeError):
            ns["classify"]((None, "HTTP 401: nope"), {}, key_supplied=True)


if __name__ == "__main__":
    unittest.main()
