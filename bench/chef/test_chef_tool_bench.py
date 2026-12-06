"""Run with python -B -m unittest discover -s PATH_TO_BENCH. No network needed."""

import argparse
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import chef_tool_bench as bench


class FakeResponse(io.BytesIO):
    status = 200


class FixtureServer:
    def __init__(self, cases):
        self.cases = {case["messages"][-1]["content"]: case for case in cases}
        self.calls = []

    def open(self, request, timeout):
        payload = json.loads(request.data)
        arm = request.full_url.split("/")[2]
        case = self.cases[payload["messages"][-1]["content"]]
        self.calls.append((case["id"], arm, payload))
        if arm == "suffix" and case["id"] == "unit_conversion":
            raise TimeoutError()
        expected = case["expected"]
        message = {"role": "assistant", "content": expected.get("stripped_content")}
        reason = "stop"
        if expected["tool_calls"]:
            reason = "tool_calls"
            message["tool_calls"] = []
            for target in expected["tool_calls"]:
                args = json.dumps(target["arguments"])
                if arm == "suffix" and case["id"] == "corrected_ticket":
                    args = '{"id":"wrong","id":"4124"}'
                message["tool_calls"].append({"type": "function", "function":
                                              {"name": target["name"], "arguments": args}})
        response = {"model": payload["model"], "choices": [{"message": message, "finish_reason": reason}]}
        if arm == "suffix":
            response["metrics"] = {"speculative_decoding": {"num_draft_tokens": 4,
                                   "num_accepted_draft_tokens": 2, "num_spec_steps": 1}}
        return FakeResponse(json.dumps(response).encode())


class ChefBenchTests(unittest.TestCase):
    def setUp(self):
        self.doc, _ = bench.document(bench.FIXTURE)
        self.server = FixtureServer(self.doc["cases"])

    def run_arm(self, name, arms, model="q27b-ultra-q6"):
        path = Path(__file__).with_name(f"{uuid4().hex}-{name}")
        self.addCleanup(path.unlink, missing_ok=True)
        args = argparse.Namespace(out=path, fixture=bench.FIXTURE, model=model, checkpoint_id="abc",
                                  timeout=15, blocks=2,
                                  baseline_url="http://baseline/v1" if "baseline" in arms else None,
                                  suffix_url="http://suffix/v1" if "suffix" in arms else None)
        # Each measured request, including exceptions, consumes exactly one second.
        with patch.object(bench.urllib.request, "build_opener", return_value=self.server), \
             patch.object(bench.time, "perf_counter", side_effect=range(1000)):
            bench.run(args)
        return path

    def test_live_shape_and_offline_replay_with_failures(self):
        path = self.run_arm("paired.jsonl", bench.ARMS)
        report = bench.report([path], bench.FIXTURE)
        self.assertEqual(report["pairing"], "interleaved")
        baseline, suffix = (report["summary"][a] for a in bench.ARMS)
        self.assertEqual((baseline["correct"], baseline["correct_per_min"]), (8, 60))
        self.assertEqual((suffix["correct"], suffix["request_wall_s"], suffix["correct_per_min"]), (4, 8, 30))
        self.assertEqual(suffix["verdict_counts"], {"correct": 4, "argument_parse_error": 2, "TimeoutError": 2})
        self.assertIsNone(baseline["observed_draft_totals"])
        self.assertEqual(suffix["requests_with_draft_counts"], 6)
        self.assertEqual(suffix["observed_draft_totals"]["num_accepted_draft_tokens"], 12)
        for (case1, arm1, payload1), (case2, arm2, payload2) in zip(self.server.calls[::2], self.server.calls[1::2]):
            self.assertEqual(case1, case2)
            self.assertNotEqual(arm1, arm2)
            self.assertEqual(payload1, payload2)
            self.assertIs(payload1["chat_template_kwargs"]["enable_thinking"], False)
        pairs = [a for case, a, _ in self.server.calls if case == "corrected_ticket"]
        self.assertEqual(pairs, ["baseline", "suffix", "suffix", "baseline"])
        self.assertIn(r'\"id\":\"wrong\"', json.loads(path.read_text().splitlines()[2])["body"])

    def test_separate_receipts_and_incomplete_or_mismatched_plans(self):
        base = self.run_arm("off.jsonl", ["baseline"])
        suffix = self.run_arm("on.jsonl", ["suffix"])
        self.assertEqual(bench.report([base, suffix], bench.FIXTURE)["pairing"], "sequential")
        other = self.run_arm("other.jsonl", ["suffix"], model="other-weights")
        with self.assertRaisesRegex(ValueError, "different models"):
            bench.report([base, other], bench.FIXTURE)
        with self.assertRaisesRegex(ValueError, "both arms"):
            bench.report([base], bench.FIXTURE)
        lines = suffix.read_text().splitlines()
        suffix.write_text("\n".join(lines[:-1]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench.report([base, suffix], bench.FIXTURE)

    def test_original_arguments_and_quoted_intent(self):
        expected = self.doc["cases"][0]["expected"]
        required = expected["tool_calls"][0]
        call = {"type": "function", "function": {"name": required["name"], "arguments": "{}"}}
        message = {"role": "assistant", "tool_calls": [call]}
        choice = {"finish_reason": "tool_calls", "message": message}
        response = {"model": "m", "choices": [choice]}
        def score(y):
            row = {"http_status": 200, "body": json.dumps(response), "error": None}
            return bench.grade(row, y, "m")
        self.assertEqual(score(expected), "wrong_tool_or_arguments")
        call["function"]["arguments"] = '{"id":"4124","extra":true}'
        self.assertEqual(score(expected), "wrong_tool_or_arguments")
        call["function"]["arguments"] = '{"id":"4124"}'
        self.assertEqual(score(expected), "correct")
        self.assertFalse(bench.exact(bench.strict_json('{"x":true}'), {"x": 1}))
        self.assertFalse(bench.exact(bench.strict_json('{"x":"7"}'), {"x": 7}))
        self.assertEqual(score(self.doc["cases"][-1]["expected"]), "unexpected_call_count")
        choice["finish_reason"] = "length"
        self.assertEqual(score(expected), "truncated")
        response["model"] = "other"
        self.assertEqual(score(expected), "wrong_or_missing_model")


if __name__ == "__main__":
    unittest.main()
