"""Synthetic checks for token-count and multi-GPU attribution guards."""
import io
import json
import sys
import time
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comms-lane"))
import vllm_baseline as bench


def _args():
    return Namespace(base_url="http://127.0.0.1:12345", engine="vllm",
                     model="synthetic", allow_load=True, concurrency=1,
                     requests=1, max_tokens=8, interval=0.01, timeout=3,
                     gpu_host="local", gpu_index=0, api_key_env=None,
                     prompt="synthetic")


def _gpu(count):
    return {"device_count": count, "gpu_index": 0, "gpu_uuid": "GPU-0",
            "residency": {"measured": True, "source": "synthetic process",
                          "model": "synthetic", "vram_bytes": 1000,
                          "listener_pids": [42],
                          "gpu_processes": [{"pid": 43, "vram_bytes": 1000}]}}


def _sse(tokens):
    first = {"id": "one", "model": "synthetic", "choices": [
        {"index": 0, "delta": {"content": "word"}, "finish_reason": "stop"}]}
    usage = {"id": "one", "model": "synthetic", "choices": [],
             "usage": {"prompt_tokens": 5, "completion_tokens": tokens}}
    body = "".join("data: " + json.dumps(x) + "\n\n" for x in (first, usage))
    return io.BytesIO((body + "data: [DONE]\n\n").encode())


@pytest.mark.parametrize("tokens", [0, 9])
def test_invalid_output_count_cannot_be_accepted(tokens):
    with mock.patch.object(bench, "request", return_value=_sse(tokens)):
        with pytest.raises(bench.BenchmarkError):
            bench.read_stream("http://stub", "synthetic", "p", 8, None, 3)


@pytest.mark.parametrize("tokens", [1, 8])
def test_valid_output_count_is_accepted(tokens):
    with mock.patch.object(bench, "request", return_value=_sse(tokens)):
        result = bench.read_stream("http://stub", "synthetic", "p", 8, None, 3)
    assert result["output_tokens"] == tokens


@pytest.mark.parametrize("count", [2, None, True])
def test_vllm_unknown_or_multiple_device_count_refuses_before_request(count):
    with mock.patch.object(bench, "gpu_probe", return_value=_gpu(count)), \
         mock.patch.object(bench, "read_stream", side_effect=AssertionError("load sent")):
        with pytest.raises(bench.ResidencyUnmeasured):
            bench.run_benchmark(_args())


def test_vllm_device_count_change_during_request_is_refused():
    calls = 0

    def gpu(*_args):
        nonlocal calls
        calls += 1
        return _gpu(1 if calls == 1 else 2)

    def stream(*_args):
        start = time.monotonic()
        time.sleep(0.15)
        end = time.monotonic()
        return {"ttft_seconds": 0.01, "prompt_tokens": 5, "output_tokens": 2,
                "decode_seconds": 0.05, "request_seconds": end - start,
                "response_model_verified": True, "_started": start, "_ended": end}

    with mock.patch.object(bench, "gpu_probe", side_effect=gpu), \
         mock.patch.object(bench, "read_stream", side_effect=stream):
        with pytest.raises(bench.ResidencyUnmeasured):
            bench.run_benchmark(_args())
    assert calls > 2
