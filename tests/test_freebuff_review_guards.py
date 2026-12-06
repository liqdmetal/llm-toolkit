"""Synthetic checks for token-count and multi-GPU attribution guards."""
import concurrent.futures
import importlib
import io
import json
import sys
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

_LANE = Path(__file__).resolve().parents[1] / "comms-lane"
_PATH_AT_IMPORT = list(sys.path)


#: Import the lane module ONCE, as the shared `vllm_baseline` entry, and put
#: ``sys.path`` back afterwards. The original bug was the module-scope
#: ``sys.path.insert`` that was never undone: collection happens once, before
#: any other test runs, so the extra path entry survived the whole session and
#: every later test resolved imports through it.
#:
#: One module object, imported once under its own name. Loading the same source
#: again under a private name would also restore the path, but the object it
#: produces is not the one every other importer reaches, so a patch applied here
#: would leave the module they call untouched.
_saved_path = list(sys.path)
try:
    sys.path.insert(0, str(_LANE))
    import vllm_baseline as bench
finally:
    sys.path[:] = _saved_path

_PATH_AFTER_IMPORT = sys.path[:]


def test_the_module_scope_load_leaves_no_import_state_behind():
    """Importing this file must not change the process for every later test."""
    assert _PATH_AFTER_IMPORT == _PATH_AT_IMPORT, (
        "loading the lane module changed sys.path for later tests: %r"
        % [e for e in _PATH_AFTER_IMPORT if e not in _PATH_AT_IMPORT])


def test_a_patch_here_reaches_the_module_other_importers_get():
    """Later tests patch this module, so it has to be the object they import."""
    marker = object()
    with mock.patch.object(bench, "request", marker):
        assert importlib.import_module("vllm_baseline").request is marker, (
            "a second copy of the lane module would keep this patch to itself "
            "while every other importer still called the unpatched one")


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


def _chunked_sse(chunks, tokens):
    frames = [{"id": "one", "model": "synthetic",
               "choices": [{"index": 0, "delta": {"role": "assistant"},
                            "finish_reason": None}]}]
    frames += [{"id": "one", "model": "synthetic",
                "choices": [{"index": 0, "delta": {"content": "w"},
                             "finish_reason": None}]} for _ in range(chunks)]
    frames.append({"id": "one", "model": "synthetic",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    frames.append({"id": "one", "model": "synthetic", "choices": [],
                   "usage": {"prompt_tokens": 5, "completion_tokens": tokens}})
    body = "".join("data: " + json.dumps(x) + "\n\n" for x in frames)
    return io.BytesIO((body + "data: [DONE]\n\n").encode())


@pytest.mark.parametrize("chunks,tokens", [(1, 8), (4, 8)])
def test_claimed_tokens_are_reported_beside_observed_content_chunks(chunks, tokens):
    """A within-limit claim is accepted but the receipt shows what was observed."""
    with mock.patch.object(bench, "request", return_value=_chunked_sse(chunks, tokens)):
        result = bench.read_stream("http://stub", "synthetic", "p", 8, None, 3)
    assert result["output_tokens"] == tokens
    assert result["content_chunks"] == chunks


def test_receipt_samples_carry_content_chunks():
    def stream(*_args):
        start = time.monotonic()
        time.sleep(0.12)
        end = time.monotonic()
        return {"ttft_seconds": 0.01, "prompt_tokens": 5, "output_tokens": 8,
                "decode_seconds": 0.05, "request_seconds": end - start,
                "finish_reason": "length", "content_chunks": 1,
                "response_model_verified": True, "_started": start, "_ended": end}

    with mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)), \
         mock.patch.object(bench, "read_stream", side_effect=stream):
        receipt = bench.run_benchmark(_args())
    assert receipt["samples"][0]["content_chunks"] == 1
    assert receipt["samples"][0]["output_tokens"] == 8
    assert receipt["max_tokens"] == 8


def _metrics_args(base_url, metrics_url=None, concurrency=4, requests=4):
    return Namespace(base_url=base_url, engine="vllm", model="synthetic",
                     allow_load=True, concurrency=concurrency, requests=requests,
                     max_tokens=8, interval=0.01, timeout=10, gpu_host="local",
                     gpu_index=0, api_key_env=None, prompt="synthetic",
                     metrics_url=metrics_url)


class _MetricsRig:
    """Inference endpoint that accepts 4 concurrent requests; /metrics reports 1 running."""

    def __init__(self, running=1, waiting=3, metrics_status=200,
                 label_metrics=("running", "waiting"), switch_after=None,
                 first_running=None, swap_after=None, split_after=None,
                 include_waiting=True, omit_waiting_after=None):
        self.running, self.waiting = running, waiting
        self.metrics_status = metrics_status
        self.label_metrics = label_metrics
        self.switch_after, self.first_running = switch_after, first_running
        self.swap_after, self.split_after = swap_after, split_after
        self.include_waiting, self.omit_waiting_after = include_waiting, omit_waiting_after
        self.metrics_hits = self.requests = 0
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.finish = threading.Barrier(4)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_args):
                pass

            def do_GET(self):
                if owner.metrics_status != 200:
                    self.send_error(owner.metrics_status)
                    return
                with owner.lock:
                    owner.metrics_hits += 1
                    hit = owner.metrics_hits
                lines = ["# HELP vllm:num_requests_running gauge\n"]
                if owner.swap_after is not None and hit <= owner.swap_after:
                    lines.append("vllm:num_requests_running 100\n")
                    lines.append('vllm:num_requests_waiting{model_name="synthetic",engine="0"} 3\n')
                elif owner.swap_after is not None:
                    lines.append('vllm:num_requests_running{model_name="synthetic",engine="0"} 1\n')
                    lines.append("vllm:num_requests_waiting 3\n")
                else:
                    labels = owner.label_metrics
                    running = owner.running
                    if owner.switch_after is not None and hit <= owner.switch_after:
                        labels, running = (), owner.first_running
                    for key, name in (("running", "vllm:num_requests_running"),
                                      ("waiting", "vllm:num_requests_waiting")):
                        if key == "waiting" and (not owner.include_waiting or
                                                 (owner.omit_waiting_after is not None
                                                  and hit > owner.omit_waiting_after)):
                            continue
                        value = running if key == "running" else getattr(owner, key)
                        if key in labels:
                            lines.append('%s{model_name="synthetic",engine="0"} %s\n' % (name, value))
                            if key == "running" and owner.split_after is not None and hit > owner.split_after:
                                lines.append('%s{model_name="synthetic",engine="1"} 0\n' % name)
                        else:
                            lines.append("%s %s\n" % (name, value))
                payload = "".join(lines).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with owner.lock:
                    owner.requests += 1
                    arrived = owner.requests
                if arrived >= 4:
                    owner.release.set()
                if not owner.release.wait(5):
                    self.send_error(503, "concurrency not reached")
                    return
                frames = [{"id": "r1", "model": "synthetic",
                           "choices": [{"index": 0, "delta": {"content": "t"},
                                        "finish_reason": None}]} for _ in range(4)]
                frames.append({"id": "r1", "model": "synthetic",
                               "choices": [{"index": 0, "delta": {},
                                            "finish_reason": "stop"}]})
                frames.append({"id": "r1", "model": "synthetic", "choices": [],
                               "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for frame in frames:
                    self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(0.04)
                owner.finish.wait(timeout=5)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def test_server_metrics_separate_client_overlap_from_server_concurrency():
    with _MetricsRig(running=1, waiting=3) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))
    assert receipt["peak_client_inflight_requests"] == 4
    metrics = receipt["server_metrics"]
    assert metrics["peak_requests_running_within_batch_window"] == 1
    assert metrics["median_requests_running_within_batch_window"] == 1
    assert metrics["peak_requests_waiting_within_batch_window"] == 3
    assert metrics["peak_requests_running_at_least_declared_client_concurrency"] is False
    assert metrics["proves_this_batch_ran_concurrently"] is False
    assert "other clients" in metrics["scope"]
    assert metrics["url"].endswith("/metrics")
    assert metrics["series"]["vllm:num_requests_running"] == {
        "series_used": 1, "model_name_labeled": True, "models_seen": ["synthetic"]}
    assert metrics["attribution"] == "model-scoped"
    assert metrics["may_include_other_clients"] is True
    assert metrics["sample_count"] >= 1
    assert metrics["samples"][0]["seconds_into_batch"] >= 0
    assert {sample["attribution"] for sample in metrics["samples"]} == {"model-scoped"}


def test_metric_scope_change_mid_run_is_refused():
    """A process-wide 100 followed by a model-scoped 1 must not become 100 model-scoped."""
    with _MetricsRig(switch_after=2, first_running=100) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.MetricsUnmeasured, match="scope changed.*model-scoped"):
            bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))


def test_swapped_metric_scopes_are_refused():
    """Both samples say 'mixed' while running and waiting swap scope: still refused."""
    with _MetricsRig(swap_after=2) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.MetricsUnmeasured,
                           match="scope changed.*vllm:num_requests_running"):
            bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))


def test_metric_series_count_change_is_refused():
    """A second engine series appearing mid-batch changes what the peak covers."""
    with _MetricsRig(split_after=2) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.MetricsUnmeasured,
                           match="scope changed.*series=2"):
            bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))


def test_metric_presence_change_is_refused():
    """A queue gauge that disappears leaves its earlier peak without metadata."""
    with _MetricsRig(omit_waiting_after=2) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.MetricsUnmeasured,
                           match="presence changed.*vllm:num_requests_waiting"):
            bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))


def test_waiting_gauge_absent_throughout_is_reported_as_null():
    with _MetricsRig(include_waiting=False) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))
    metrics = receipt["server_metrics"]
    assert metrics["peak_requests_waiting_within_batch_window"] is None
    assert metrics["series"]["vllm:num_requests_waiting"] == {
        "series_used": 0, "model_name_labeled": False, "models_seen": []}
    assert metrics["attribution"] == "model-scoped"


def test_metrics_are_off_unless_requested():
    with _MetricsRig() as rig, mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url))
        assert receipt["server_metrics"] is None
        assert rig.metrics_hits == 0


def test_metrics_url_must_share_the_endpoint_origin():
    with _MetricsRig() as rig, mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.BenchmarkError):
            bench.run_benchmark(_metrics_args(rig.url, "http://127.0.0.1:9/metrics"))
        assert rig.requests == 0


def test_unavailable_metrics_fail_closed():
    with _MetricsRig(metrics_status=503) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        with pytest.raises(bench.MetricsUnmeasured, match="metrics probe failed.*HTTPError"):
            bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))


def test_metrics_refusal_reaches_cli_stderr_with_exit_5(capsys):
    with _MetricsRig(metrics_status=503) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        code = bench.main(["--base-url", rig.url, "--engine", "vllm", "--model", "synthetic",
                           "--concurrency", "4", "--requests", "4", "--max-tokens", "8",
                           "--allow-load", "--gpu-host", "local", "--gpu-index", "0",
                           "--interval", "0.01", "--metrics-url", rig.url + "/metrics"])
    captured = capsys.readouterr()
    assert code == 5
    assert captured.out == ""
    assert "MetricsUnmeasured: server metrics probe failed" in captured.err
    assert "HTTPError" in captured.err


def test_prometheus_gauges_are_filtered_by_model_name():
    text = ('vllm:num_requests_running{model_name="other",engine="0"} 9\n'
            'vllm:num_requests_running{model_name="synthetic",engine="0"} 2\n'
            'vllm:num_requests_waiting{model_name="synthetic",engine="0"} 4\n'
            '# TYPE vllm:num_requests_running gauge\n')
    parsed = bench.parse_prometheus(text, bench.PROMETHEUS_GAUGES, "synthetic")
    assert parsed["values"]["vllm:num_requests_running"] == 2
    assert parsed["values"]["vllm:num_requests_waiting"] == 4
    assert parsed["provenance"]["vllm:num_requests_running"] == {
        "series_used": 1, "model_name_labeled": True, "models_seen": ["other", "synthetic"]}


def test_prometheus_mixed_labeled_and_unlabeled_series_are_refused():
    text = ('vllm:num_requests_running 3\n'
            'vllm:num_requests_running{model_name="synthetic"} 2\n')
    with pytest.raises(bench.MetricsUnmeasured, match="mix labeled and unlabeled"):
        bench.parse_prometheus(text, bench.PROMETHEUS_GAUGES, "synthetic")


def test_prometheus_several_unlabeled_series_are_refused():
    text = 'vllm:num_requests_running 3\nvllm:num_requests_running 4\n'
    with pytest.raises(bench.MetricsUnmeasured, match="several unlabeled"):
        bench.parse_prometheus(text, bench.PROMETHEUS_GAUGES, "synthetic")


def test_prometheus_single_unlabeled_series_is_attributable():
    parsed = bench.parse_prometheus('vllm:num_requests_running 3\n',
                                    bench.PROMETHEUS_GAUGES, "synthetic")
    assert parsed["values"]["vllm:num_requests_running"] == 3
    assert parsed["values"]["vllm:num_requests_waiting"] is None
    assert parsed["provenance"]["vllm:num_requests_running"] == {
        "series_used": 1, "model_name_labeled": False, "models_seen": []}


def test_prometheus_several_models_without_a_requested_model_are_refused():
    text = ('vllm:num_requests_running{model_name="a"} 1\n'
            'vllm:num_requests_running{model_name="b"} 2\n')
    with pytest.raises(bench.MetricsUnmeasured, match="several models"):
        bench.parse_prometheus(text, bench.PROMETHEUS_GAUGES)


def test_prometheus_same_model_on_two_engines_is_summed_and_recorded():
    text = ('vllm:num_requests_running{model_name="synthetic",engine="0"} 2\n'
            'vllm:num_requests_running{model_name="synthetic",engine="1"} 1\n')
    parsed = bench.parse_prometheus(text, bench.PROMETHEUS_GAUGES, "synthetic")
    assert parsed["values"]["vllm:num_requests_running"] == 3
    assert parsed["provenance"]["vllm:num_requests_running"] == {
        "series_used": 2, "model_name_labeled": True, "models_seen": ["synthetic"]}


def test_process_wide_gauges_are_reported_as_process_wide():
    with _MetricsRig(label_metrics=()) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))
    metrics = receipt["server_metrics"]
    assert metrics["attribution"] == "process-wide"
    assert metrics["may_include_other_clients"] is True
    assert metrics["proves_this_batch_ran_concurrently"] is False
    assert metrics["series"]["vllm:num_requests_running"]["model_name_labeled"] is False
    assert metrics["peak_requests_running_within_batch_window"] == 1


def test_mixed_metric_scope_is_reported_not_summed():
    with _MetricsRig(label_metrics=("running",)) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url, rig.url + "/metrics"))
    metrics = receipt["server_metrics"]
    assert metrics["attribution"] == "mixed"
    assert metrics["peak_requests_running_within_batch_window"] == 1
    assert metrics["peak_requests_waiting_within_batch_window"] == 3
    assert metrics["series"]["vllm:num_requests_running"]["model_name_labeled"] is True
    assert metrics["series"]["vllm:num_requests_waiting"]["model_name_labeled"] is False


class _BurstRig:
    """N fully concurrent requests, each streaming for about 50 ms, finishing together."""

    def __init__(self, concurrency=4, frames=4, frame_delay=0.012):
        self.concurrency, self.frames, self.frame_delay = concurrency, frames, frame_delay
        self.requests = 0
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.finish = threading.Barrier(concurrency)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with owner.lock:
                    owner.requests += 1
                    arrived = owner.requests
                if arrived >= owner.concurrency:
                    owner.release.set()
                if not owner.release.wait(5):
                    self.send_error(503, "concurrency not reached")
                    return
                frames = [{"id": "r1", "model": "synthetic",
                           "choices": [{"index": 0, "delta": {"content": "t"},
                                        "finish_reason": None}]} for _ in range(owner.frames)]
                frames.append({"id": "r1", "model": "synthetic",
                               "choices": [{"index": 0, "delta": {},
                                            "finish_reason": "stop"}]})
                frames.append({"id": "r1", "model": "synthetic", "choices": [],
                               "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for frame in frames:
                    self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(owner.frame_delay)
                owner.finish.wait(5)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def test_short_fully_concurrent_batch_is_accepted():
    with _BurstRig(concurrency=4) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)):
        receipt = bench.run_benchmark(_metrics_args(rig.url, concurrency=4, requests=4))
    assert receipt["peak_client_inflight_requests"] == 4
    assert receipt["fraction_of_client_window_at_declared_client_inflight"] > 0.9
    assert receipt["fraction_of_batch_wall_at_declared_client_inflight"] \
        <= receipt["fraction_of_client_window_at_declared_client_inflight"]
    assert receipt["coverage_gate"]["gated_fraction"] == \
        "fraction_of_client_window_at_declared_client_inflight"
    assert receipt["coverage_gate"]["threshold"] == 0.90
    assert 0 < receipt["client_worker_window_seconds"] <= receipt["wall_seconds"]


class _SlowStartPool(concurrent.futures.ThreadPoolExecutor):
    """Models pool creation that is slow relative to a short batch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        time.sleep(0.010)


def _identity_args(engine="ollama"):
    return Namespace(base_url="http://127.0.0.1:1", engine=engine, model="synthetic",
                     allow_load=True, concurrency=1, requests=1, max_tokens=8,
                     interval=0.01, timeout=3, gpu_host="local", gpu_index=0,
                     api_key_env=None, prompt="synthetic")


def test_stream_without_any_response_id_is_rejected():
    frames = [{"model": "synthetic",
               "choices": [{"index": 0, "delta": {"content": "x"},
                            "finish_reason": "stop"}]},
              {"model": "synthetic", "choices": [],
               "usage": {"prompt_tokens": 5, "completion_tokens": 1}}]
    body = "".join("data: " + json.dumps(f) + "\n\n" for f in frames) + "data: [DONE]\n\n"
    with mock.patch.object(bench, "request", return_value=io.BytesIO(body.encode())):
        with pytest.raises(bench.BenchmarkError, match="response ID"):
            bench.read_stream("http://stub", "synthetic", "p", 8, None, 3)


def test_ollama_unverified_response_model_cannot_emit_throughput():
    residency = {"measured": True, "source": "ollama /api/ps matched model",
                 "model": "synthetic", "vram_bytes": 1}

    def stream(*_args):
        start = time.monotonic()
        time.sleep(0.2)
        end = time.monotonic()
        return {"ttft_seconds": 0.01, "prompt_tokens": 5, "output_tokens": 1,
                "decode_seconds": 0.1, "request_seconds": end - start,
                "response_model_verified": False, "_started": start, "_ended": end}

    with mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)), \
         mock.patch.object(bench, "ollama_residency", return_value=residency), \
         mock.patch.object(bench, "read_stream", side_effect=stream):
        with pytest.raises(bench.ResidencyUnmeasured, match="ollama response did not identify"):
            bench.run_benchmark(_identity_args())


def test_missing_response_id_is_rejected_end_to_end():
    """Same shape as the external audit: no id anywhere, everything else valid."""
    frames = [{"model": "synthetic",
               "choices": [{"index": 0, "delta": {"content": "x"},
                            "finish_reason": "stop"}]},
              {"model": "synthetic", "choices": [],
               "usage": {"prompt_tokens": 5, "completion_tokens": 1}}]
    body = "".join("data: " + json.dumps(f) + "\n\n" for f in frames) + "data: [DONE]\n\n"
    with mock.patch.object(bench, "request", return_value=io.BytesIO(body.encode())):
        with pytest.raises(bench.BenchmarkError, match="omitted a response ID"):
            bench.read_stream("http://stub", "synthetic", "p", 8, None, 3)


def test_pool_startup_is_outside_the_coverage_window():
    with _BurstRig(concurrency=4) as rig, \
         mock.patch.object(bench, "gpu_probe", return_value=_gpu(1)), \
         mock.patch.object(bench.concurrent.futures, "ThreadPoolExecutor", _SlowStartPool):
        receipt = bench.run_benchmark(_metrics_args(rig.url, concurrency=4, requests=4))
    assert receipt["peak_client_inflight_requests"] == 4
    assert receipt["wall_seconds"] > receipt["client_worker_window_seconds"]
    assert receipt["fraction_of_client_window_at_declared_client_inflight"] > 0.9
    assert receipt["fraction_of_batch_wall_at_declared_client_inflight"] < \
        receipt["fraction_of_client_window_at_declared_client_inflight"]
