"""strata_sweep.py against a stand-in server: a real process, a real port, real SSE."""
import json
import os
import socket
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import strata_sweep as S  # noqa: E402

FAKE = textwrap.dedent('''
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1])
    if "--die" in args:
        print("geometry is not whole blocks"); sys.exit(3)
    gap = float(args[args.index("--gap") + 1]) if "--gap" in args else 0.01
    silent = "--silent" in args
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            n = 0 if silent else 11
            time.sleep(0.05)
            for i in range(n):
                self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": "t"}}]}) + "\\n\\n").encode())
                self.wfile.flush(); time.sleep(gap)
            usage = {"prompt_tokens": len(body["messages"][0]["content"].split()), "completion_tokens": n}
            self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\\n\\ndata: [DONE]\\n\\n").encode())
    print("args", " ".join(args), flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Sweep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "fake.py").write_text(FAKE)
        self.plan = {"cwd": str(self.dir), "port": free_port(), "model": "m", "ready_timeout_s": 20,
                     "command": [sys.executable, "fake.py", "--port", "{port}", "--expert-cache", "10240",
                                 "--cvec-mode", "project", "--verbose"],
                     "short": {"prompt": "hello there", "max_tokens": 16, "runs": 2},
                     "long": {"prompt": "word " * 500, "max_tokens": 16, "runs": 1},
                     "variants": [{"name": "baseline"}]}

    def test_flags_replace_append_and_drop(self):
        variant = {"flags": {"--expert-cache": "14336", "--prefill": "auto"}, "drop": ["--cvec-mode", "--verbose"]}
        command = S.build_command(self.plan, variant)
        self.assertEqual(command[2:], ["--port", str(self.plan["port"]), "--expert-cache", "14336", "--prefill", "auto"])
        self.assertEqual(S.build_command(self.plan, {})[-3:], ["--cvec-mode", "project", "--verbose"])
        ranged = dict(self.plan, command=self.plan["command"] + ["--layer-range", "1", "39", "--kv", "int8"])
        self.assertEqual(S.build_command(ranged, {"drop": ["--layer-range"]})[-2:], ["--kv", "int8"])
        self.assertNotIn("39", S.build_command(ranged, {"drop": ["--layer-range"]}))

    def test_a_variant_is_started_measured_and_stopped(self):
        row = S.run_variant(self.plan, {"name": "cache", "flags": {"--expert-cache": "14336"}}, self.dir)
        self.assertNotIn("failed", row)
        self.assertEqual(row["short"]["ok"], 2)
        self.assertEqual(row["short"]["runs"][0]["completion_tokens"], 11)
        self.assertEqual(row["long"]["prompt_tokens"], 500)
        self.assertGreater(row["long"]["prefill_tps"], 0)
        self.assertIn("--expert-cache 14336", (self.dir / "log-cache.txt").read_text())
        self.assertFalse(S.port_answers(self.plan["port"]))          # stopped, port free for the next variant

    def test_decode_rate_leaves_out_the_wait_before_the_first_token(self):
        self.plan["command"] += ["--gap", "0.05"]
        row = S.run_variant(self.plan, {"name": "slow"}, self.dir)
        run = row["short"]["runs"][0]
        self.assertGreaterEqual(run["ttft_s"], 0.05)
        # 11 tokens, 10 gaps of 50 ms between the first and the last: 20 tok/s. Dividing
        # all 11 by the whole request (with its 50 ms wait) would give a different number.
        self.assertLess(run["decode_tps"], 20.5)
        self.assertGreater(run["decode_tps"], 12)

    def test_a_server_that_dies_is_a_row_with_its_reason_and_its_log(self):
        row = S.run_variant(self.plan, {"name": "dead", "flags": {"--die": "1"}}, self.dir)
        self.assertIn("exited with code 3", row["failed"])
        self.assertIn("geometry is not whole blocks", "\n".join(row["log_tail"]))
        self.assertIn("exited with code 3", S.render([row]))

    def test_a_stream_with_no_tokens_is_an_error_not_a_zero(self):
        row = S.run_variant(self.plan, {"name": "mute", "flags": {"--silent": "1"}}, self.dir)
        self.assertEqual(row["short"]["error"], "the stream carried no tokens")
        self.assertIn("no tokens", S.render([row]))

    def test_it_never_touches_a_server_it_did_not_start(self):
        with socket.socket() as squatter:
            squatter.bind(("127.0.0.1", self.plan["port"])); squatter.listen(1)
            row = S.run_variant(self.plan, {"name": "busy"}, self.dir)
        self.assertIn("already answers", row["failed"])
        self.assertNotIn("command", row)

    def test_config_patch_writes_a_copy_and_leaves_the_original(self):
        (self.dir / "engine.json").write_text(json.dumps({"prefill": 512, "kv": "int8"}))
        self.plan["config_file"] = "engine.json"
        self.plan["command"] += ["--config", "{config}"]
        path = S.variant_config(self.plan, {"name": "p", "config": {"prefill": "auto"}}, self.dir)
        self.assertEqual(json.loads(path.read_text()), {"prefill": "auto", "kv": "int8"})
        self.assertEqual(json.loads((self.dir / "engine.json").read_text())["prefill"], 512)
        self.assertEqual(S.build_command(self.plan, {"name": "p"}, path)[-1], str(path))
        del self.plan["config_file"]
        with self.assertRaises(S.PlanError):
            S.variant_config(self.plan, {"name": "p", "config": {"x": 1}}, self.dir)

    def test_the_whole_run_repeats_the_baseline_and_exits_1_on_a_failed_variant(self):
        self.plan["variants"] = [{"name": "baseline"}, {"name": "dead", "flags": {"--die": "1"}}]
        del self.plan["long"]
        plan_path = self.dir / "plan.json"
        plan_path.write_text(json.dumps(self.plan))
        out = self.dir / "out"
        self.assertEqual(S.main([str(plan_path), "--out", str(out), "--dry-run"]), 0)
        self.assertFalse((out / "rows.jsonl").exists())
        self.assertEqual(S.main([str(plan_path), "--out", str(out)]), 1)
        names = [json.loads(l)["name"] for l in (out / "rows.jsonl").read_text().splitlines()]
        self.assertEqual(names, ["baseline", "dead", "baseline-again"])
        self.assertIn("| baseline-again |", (out / "table.md").read_text())


if __name__ == "__main__":
    unittest.main()
