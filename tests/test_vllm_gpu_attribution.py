"""GPU host attribution must never accept a different machine's telemetry."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comms-lane"))
import vllm_baseline as bench


class AttributionTests(unittest.TestCase):
    def test_matching_ssh_argument_still_checks_effective_hostname(self):
        url = urlsplit("http://203.0.113.10:8081")
        def ssh(cmd, **_kwargs):
            if "-G" in cmd:
                return SimpleNamespace(stdout="hostname 203.0.113.11\n")
            # The wrong host has an apparently valid matching GPU process.
            return SimpleNamespace(stdout='{"gpu_uuid":"GPU-wrong","residency":{"measured":true,"vram_bytes":4096,"source":"wrong host"}}')
        with mock.patch.object(bench.subprocess, "run", side_effect=ssh) as run:
            with self.assertRaises(bench.BenchmarkError):
                bench.gpu_probe(url, "203.0.113.10", 0, 2)
        self.assertEqual(len(run.call_args_list), 1)
        self.assertIn("-G", run.call_args.args[0])

    def test_matching_ssh_config_allows_normal_read_only_probe(self):
        url = urlsplit("http://203.0.113.10:8081")
        results = [SimpleNamespace(stdout="hostname 203.0.113.10\n"),
                   SimpleNamespace(stdout='{"gpu_uuid":"GPU-synthetic"}')]
        with mock.patch.object(bench.subprocess, "run", side_effect=results) as run:
            result = bench.gpu_probe(url, "5090", 0, 2)
        self.assertEqual(result["gpu_uuid"], "GPU-synthetic")
        self.assertEqual(len(run.call_args_list), 2)

    def test_remote_guard_requires_endpoint_ip_on_gpu_host(self):
        prefix = bench.REMOTE_GPU_PROBE.split("gpu=query(", 1)[0]
        for addresses, accepted in [(["203.0.113.11"], False),
                                    (["127.0.0.1", "203.0.113.10"], True)]:
            data = json.dumps([{"addr_info": [{"local": ip} for ip in addresses]}])
            with self.subTest(addresses=addresses), \
                 mock.patch.object(sys, "argv", ["probe", "8081", "0", "203.0.113.10"]), \
                 mock.patch.object(bench.subprocess, "check_output", return_value=data):
                if accepted:
                    exec(prefix, {})
                else:
                    with self.assertRaisesRegex(RuntimeError, "endpoint IP is not assigned"):
                        exec(prefix, {})

    def test_local_telemetry_rejects_hostname_aliases_before_probe(self):
        with mock.patch.object(bench.subprocess, "run", side_effect=AssertionError("must not probe")):
            with self.assertRaisesRegex(bench.BenchmarkError, "numeric loopback"):
                bench.gpu_probe(urlsplit("http://localhost:11434"), "local", 0, 2)


if __name__ == "__main__":
    unittest.main()
