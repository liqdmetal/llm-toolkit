"""Synthetic regression tests; no live inference hosts are contacted."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

# The test also runs beside the candidate during isolated development.
repo_module_dir = Path(__file__).resolve().parent.parent / 'comms-lane'
if repo_module_dir.is_dir():
    sys.path.insert(0, str(repo_module_dir))
import vllm_baseline as bench


class FakeInference:
    """Minimal OpenAI SSE endpoint with measurable simultaneous requests."""

    def __init__(self, target_concurrency=1, redirect=None, omit_usage=False, omit_done=False):
        self.target_concurrency = target_concurrency
        self.redirect = redirect
        self.omit_usage = omit_usage
        self.omit_done = omit_done
        self.lock = threading.Lock()
        self.active = self.max_active = self.requests = 0
        self.release = threading.Event()
        self.finish = threading.Barrier(target_concurrency) if target_concurrency > 1 else None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', 0))
                json.loads(self.rfile.read(length))
                with owner.lock:
                    owner.requests += 1
                    owner.active += 1
                    owner.max_active = max(owner.max_active, owner.active)
                    if owner.active >= owner.target_concurrency:
                        owner.release.set()
                try:
                    if owner.redirect:
                        self.send_response(307)
                        self.send_header('Location', owner.redirect)
                        self.end_headers()
                        return
                    if not owner.release.wait(5):
                        self.send_error(503, 'declared concurrency was not reached')
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    chunks = [
                        {'id': 'synthetic', 'model': 'synthetic-model', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]},
                        {'id': 'synthetic', 'model': 'synthetic-model', 'choices': [{'index': 0, 'delta': {'content': 'x'}, 'finish_reason': None}]},
                        {'id': 'synthetic', 'model': 'synthetic-model', 'choices': [{'index': 0, 'delta': {'content': 'y'}, 'finish_reason': 'stop'}]},
                    ]
                    if not owner.omit_usage:
                        chunks.append({'id': 'synthetic', 'model': 'synthetic-model', 'choices': [], 'usage': {'prompt_tokens': 7, 'completion_tokens': 2, 'total_tokens': 9}})
                    for chunk in chunks:
                        self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                        self.wfile.flush()
                        # Keep both requests in flight long enough that Windows
                        # thread startup is a small part of the measured batch.
                        time.sleep(0.10 if owner.finish is not None else 0.05)
                    if owner.finish is not None:
                        # Finish the concurrent responses together, avoiding an
                        # artificial serialized tail from fixture scheduling.
                        owner.finish.wait(timeout=5)
                    if not owner.omit_done:
                        self.wfile.write(b'data: [DONE]\n\n')
                finally:
                    with owner.lock:
                        owner.active -= 1

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.base_url = 'http://127.0.0.1:%s' % self.server.server_port
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def args_for(url, *, engine='vllm', allow_load=True, concurrency=2, requests=2):
    from argparse import Namespace
    return Namespace(base_url=url, engine=engine, model='synthetic-model',
                     allow_load=allow_load, concurrency=concurrency, requests=requests,
                     max_tokens=8, interval=0.01, timeout=3, gpu_host='local', gpu_index=0,
                     api_key_env=None, prompt='synthetic')


def measured_gpu(*_args):
    return {'device_count': 1, 'gpu_index': 0, 'gpu_uuid': 'GPU-synthetic', 'gpu_name': 'synthetic',
            'device_used_bytes': 2000, 'power_w': 123.0, 'temperature_c': 45.0,
            'residency': {'measured': True, 'source': 'synthetic matched process',
                          'vram_bytes': 1000, 'model': 'synthetic-model',
                          'listener_pids': [42], 'gpu_processes': [{'pid': 43, 'vram_bytes': 1000}]}}


class BaselineTests(unittest.TestCase):
    def test_short_overlap_cannot_produce_a_throughput_receipt(self):
        with FakeInference(target_concurrency=2) as server:
            with mock.patch.object(bench, 'gpu_probe', side_effect=measured_gpu), \
                 mock.patch.object(bench, 'request_overlap', return_value=(2, 0.001)):
                with self.assertRaisesRegex(bench.BenchmarkError, '90%'):
                    bench.run_benchmark(args_for(server.base_url))

    def test_concurrency_coverage_threshold_boundaries(self):
        self.assertAlmostEqual(bench.concurrency_coverage(0.9, 1.0), 0.9)
        self.assertAlmostEqual(bench.concurrency_coverage(0.901, 1.0), 0.901)
        with self.assertRaises(bench.BenchmarkError):
            bench.concurrency_coverage(0.899, 1.0)

    def test_serialized_requests_do_not_claim_declared_concurrency(self):
        gate = threading.Lock()
        active = 0
        peak = 0
        def stream(*_args):
            nonlocal active, peak
            with gate:
                active += 1
                peak = max(peak, active)
                started = time.monotonic()
                time.sleep(0.10)
                ended = time.monotonic()
                active -= 1
            return {'ttft_seconds': 0.01, 'prompt_tokens': 7, 'output_tokens': 2,
                    'decode_seconds': 0.05, 'request_seconds': ended-started,
                    'response_model_verified': True, '_started': started, '_ended': ended}
        with mock.patch.object(bench, 'gpu_probe', side_effect=measured_gpu), \
             mock.patch.object(bench, 'read_stream', side_effect=stream):
            with self.assertRaises(bench.BenchmarkError):
                bench.run_benchmark(args_for('http://127.0.0.1:12345'))
        self.assertEqual(peak, 1)

    def test_invalid_finish_reasons_are_not_success(self):
        for reason in ('content_filter', 'error', 'unexpected'):
            events = [
                {'id': 'same', 'model': 'synthetic-model', 'choices': [
                    {'index': 0, 'delta': {'content': 'partial'}, 'finish_reason': reason}]},
                {'id': 'same', 'model': 'synthetic-model', 'choices': [],
                 'usage': {'prompt_tokens': 7, 'completion_tokens': 2}},
            ]
            raw = ''.join('data: ' + json.dumps(event) + '\n\n' for event in events)
            raw += 'data: [DONE]\n\n'
            with self.subTest(reason=reason), mock.patch.object(bench, 'request', return_value=io.BytesIO(raw.encode())):
                with self.assertRaises(bench.BenchmarkError):
                    bench.read_stream('http://stub', 'synthetic-model', 'x', 8, None, 3)

    def test_stop_and_length_finish_reasons_are_recorded(self):
        for reason in ('stop', 'length'):
            event = {'id': 'same', 'model': 'synthetic-model', 'choices': [
                {'index': 0, 'delta': {'content': 'x'}, 'finish_reason': reason}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}
            raw = 'data: ' + json.dumps(event) + '\n\ndata: [DONE]\n\n'
            with self.subTest(reason=reason), mock.patch.object(bench, 'request', return_value=io.BytesIO(raw.encode())):
                result = bench.read_stream('http://stub', 'synthetic-model', 'x', 8, None, 3)
                self.assertEqual(result['finish_reason'], reason)

    def test_different_response_ids_and_choice_indexes_are_rejected(self):
        first = {'id': 'one', 'model': 'synthetic-model', 'choices': [
            {'index': 0, 'delta': {'content': 'first'}, 'finish_reason': None}]}
        for second_id, second_index in [('two', 0), ('one', 1), ('one', True)]:
            second = {'id': second_id, 'model': 'synthetic-model', 'choices': [
                {'index': second_index, 'delta': {'content': 'second'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}
            raw = ''.join('data: ' + json.dumps(event) + '\n\n' for event in (first, second)) + 'data: [DONE]\n\n'
            with self.subTest(id=second_id, index=second_index), mock.patch.object(bench, 'request', return_value=io.BytesIO(raw.encode())):
                with self.assertRaises(bench.BenchmarkError):
                    bench.read_stream('http://stub', 'synthetic-model', 'x', 8, None, 3)

    def test_multiple_choices_are_rejected_but_empty_usage_choice_is_valid(self):
        first = {'id': 'one', 'model': 'synthetic-model', 'choices': [
            {'index': 0, 'delta': {'content': 'x'}, 'finish_reason': None}]}
        good = {'id': 'one', 'model': 'synthetic-model', 'choices': [
            {'index': 0, 'delta': {'content': 'y'}, 'finish_reason': 'stop'}]}
        usage = {'id': 'one', 'model': 'synthetic-model', 'choices': [],
                 'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}
        bad = {**good, 'choices': good['choices'] * 2}
        for second, raises in ((good, False), (bad, True)):
            raw = ''.join('data: ' + json.dumps(event) + '\n\n' for event in (first, second, usage)) + 'data: [DONE]\n\n'
            with self.subTest(raises=raises), mock.patch.object(bench, 'request', return_value=io.BytesIO(raw.encode())):
                if raises:
                    with self.assertRaises(bench.BenchmarkError):
                        bench.read_stream('http://stub', 'synthetic-model', 'x', 8, None, 3)
                else:
                    self.assertEqual(bench.read_stream('http://stub', 'synthetic-model', 'x', 8, None, 3)['finish_reason'], 'stop')

    def test_refusal_is_a_distinct_exception_before_any_production_request(self):
        with mock.patch.object(bench, 'request', side_effect=AssertionError('network attempted')), \
             mock.patch.object(bench, 'gpu_probe', side_effect=AssertionError('probe attempted')):
            with self.assertRaises(bench.ProductionLoadRefused):
                bench.run_benchmark(args_for('http://203.0.113.10:8081', allow_load=False))

    def test_loopback_vllm_requires_allow_load_too(self):
        with mock.patch.object(bench, 'request', side_effect=AssertionError('network attempted')), \
             mock.patch.object(bench, 'gpu_probe', side_effect=AssertionError('probe attempted')):
            with self.assertRaises(bench.ProductionLoadRefused):
                bench.run_benchmark(args_for('http://127.0.0.1:8081', allow_load=False))

    def test_production_refusal_has_distinct_cli_exit_and_no_output_receipt(self):
        import io
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(bench, 'request', side_effect=AssertionError('network attempted')), \
             mock.patch.object(bench, 'gpu_probe', side_effect=AssertionError('probe attempted')), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = bench.main(['--base-url', 'http://203.0.113.10:8081', '--engine', 'vllm',
                               '--model', 'synthetic', '--concurrency', '1'])
        self.assertEqual(code, 3)
        self.assertIn('ProductionLoadRefused', stderr.getvalue())
        self.assertEqual(stdout.getvalue(), '')

    def test_local_ollama_requires_explicit_load_permission(self):
        with mock.patch.object(bench, 'request', side_effect=AssertionError('network attempted')):
            with self.assertRaises(bench.ProductionLoadRefused):
                bench.run_benchmark(args_for('http://127.0.0.1:11434', engine='ollama', allow_load=False))

    def test_wrong_model_or_missing_gpu_process_is_unmeasured(self):
        residency = measured_gpu()['residency']
        for bad in ({**residency, 'model': 'other'},
                    {**residency, 'listener_pids': []},
                    {**residency, 'gpu_processes': []}):
            with self.subTest(bad=bad), self.assertRaises(bench.ResidencyUnmeasured):
                bench.validate_residency(bad, 'vllm', 'synthetic-model')

    def test_ollama_has_its_own_measured_residency_and_engine_label(self):
        resident = {'measured': True, 'model': 'synthetic-model',
                    'source': 'ollama /api/ps matched model', 'vram_bytes': 1000,
                    'model_bytes': 1200}
        with FakeInference() as server:
            with mock.patch.object(bench, 'gpu_probe', side_effect=measured_gpu), \
                 mock.patch.object(bench, 'ollama_residency', return_value=resident):
                result = bench.run_benchmark(args_for(server.base_url, engine='ollama', concurrency=1, requests=1))
        self.assertEqual(result['engine'], 'ollama')
        self.assertEqual(result['residency']['source'], 'ollama /api/ps matched model')
        self.assertEqual(result['output_tokens'], 2)
    def test_changed_endpoint_process_never_produces_a_receipt(self):
        calls = 0
        def changed(*args):
            nonlocal calls
            calls += 1
            result = measured_gpu(*args)
            if calls > 1:
                result['residency']['gpu_processes'][0]['pid'] = 99
            return result
        with FakeInference() as server:
            with mock.patch.object(bench, 'gpu_probe', side_effect=changed):
                with self.assertRaises(bench.ResidencyUnmeasured):
                    bench.run_benchmark(args_for(server.base_url, concurrency=1, requests=1))
        self.assertGreaterEqual(calls, 2)
    def test_residency_gate_negative_control_and_matched_positive(self):
        results = [{'ttft_seconds': 0.1, 'prompt_tokens': 7, 'output_tokens': 2,
                    'decode_seconds': 0.2, 'request_seconds': 0.4}]
        def gate(candidate):
            # This assertion intentionally fails if the candidate accepts an
            # unmeasured vLLM result; it is also run against the unsafe mutant.
            with self.assertRaises(bench.ResidencyUnmeasured):
                candidate(results, {'residency': None}, 1, 1.0, 'vllm', 'synthetic-model')
        gate(bench.summarize)
        with self.assertRaises(AssertionError):
            gate(lambda *_args: {'throughput_output_tok_s': 2.0})
        valid = bench.summarize(results, {'residency': measured_gpu()['residency']},
                                1, 1.0, 'vllm', 'synthetic-model')
        self.assertEqual(valid['throughput_output_tok_s'], 2.0)
        self.assertEqual(valid['residency']['vram_bytes'], 1000)

    def test_missing_residency_never_produces_a_vllm_receipt(self):
        with FakeInference() as server:
            with mock.patch.object(bench, 'gpu_probe', return_value={'residency': None}):
                with self.assertRaises(bench.ResidencyUnmeasured):
                    bench.run_benchmark(args_for(server.base_url, concurrency=1, requests=1))
            self.assertEqual(server.requests, 0, 'preflight must fail before inference')

    def test_pool_samples_outside_every_request_do_not_prove_residency(self):
        first_sample = threading.Event()
        request_finished = threading.Event()
        calls = []
        second_probe_started = threading.Event()
        def gpu(*args):
            calls.append(time.monotonic())
            if len(calls) == 1:  # preflight
                return measured_gpu(*args)
            if len(calls) == 2:  # in the pool, before the request
                first_sample.set()
                return measured_gpu(*args)
            # This probe starts before the request and ends after it: its
            # device read cannot be proven to have happened inside the call.
            second_probe_started.set()
            if not request_finished.wait(3):
                raise RuntimeError('synthetic request timed out')
            return measured_gpu(*args)
        def stream(*_args):
            if not first_sample.wait(3) or not second_probe_started.wait(3):
                raise RuntimeError('synthetic telemetry timed out')
            started = time.monotonic()
            time.sleep(0.05)
            ended = time.monotonic()
            request_finished.set()
            return {'ttft_seconds': 0.01, 'prompt_tokens': 7, 'output_tokens': 2,
                    'decode_seconds': 0.01, 'request_seconds': ended-started,
                    'response_model_verified': True, '_started': started, '_ended': ended}
        with mock.patch.object(bench, 'gpu_probe', side_effect=gpu), \
             mock.patch.object(bench, 'read_stream', side_effect=stream):
            with self.assertRaises(bench.ResidencyUnmeasured):
                bench.run_benchmark(args_for('http://127.0.0.1:12345', concurrency=1, requests=1))
        self.assertGreaterEqual(len(calls), 3)
    def test_unmeasured_vllm_cli_emits_no_numeric_rate(self):
        import io
        stdout, stderr = io.StringIO(), io.StringIO()
        with FakeInference() as server:
            with mock.patch.object(bench, 'gpu_probe', return_value={'residency': None}), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = bench.main(['--base-url', server.base_url, '--engine', 'vllm',
                                   '--model', 'synthetic-model', '--concurrency', '1',
                                   '--allow-load', '--gpu-host', 'local', '--gpu-index', '0'])
            self.assertEqual(server.requests, 0)
        self.assertEqual(code, 4)
        self.assertIn('ResidencyUnmeasured', stderr.getvalue())
        self.assertEqual(stdout.getvalue(), '')
    def test_declared_concurrency_is_real_and_total_throughput_is_calculated(self):
        with FakeInference(target_concurrency=2) as server:
            with mock.patch.object(bench, 'gpu_probe', side_effect=measured_gpu):
                result = bench.run_benchmark(args_for(server.base_url))
        self.assertEqual(server.requests, 2)
        self.assertEqual(server.max_active, 2)
        self.assertEqual(result['declared_concurrency'], 2)
        self.assertEqual(result['peak_client_inflight_requests'], 2)
        self.assertGreater(result['seconds_at_declared_client_inflight'], 0)
        self.assertGreater(result['fraction_of_client_window_at_declared_client_inflight'], 0)
        self.assertLessEqual(result['fraction_of_client_window_at_declared_client_inflight'], 1)
        self.assertLessEqual(result['fraction_of_batch_wall_at_declared_client_inflight'],
                             result['fraction_of_client_window_at_declared_client_inflight'])
        self.assertEqual(result['coverage_gate']['threshold'], 0.90)
        self.assertIn('server-reported model alias', result['residency']['model_evidence'])
        self.assertIn('not verified model-weight bytes', result['residency']['model_evidence'])
        self.assertEqual(result['completed_requests'], 2)
        self.assertEqual(result['prompt_tokens'], 14)
        self.assertEqual(result['output_tokens'], 4)
        self.assertAlmostEqual(result['throughput_output_tok_s'], 4 / result['wall_seconds'])
        self.assertGreater(result['ttft_seconds_median'], 0.005)  # role-only frame is not a token
        self.assertEqual(result['gpu']['sampled_peak_device_vram_bytes'], 2000)
        self.assertEqual(result['residency']['sampled_peak_vram_bytes'], 1000)
        self.assertEqual(result['gpu']['sampled_peak_power_w'], 123.0)
        self.assertEqual(result['gpu']['sampled_peak_temperature_c'], 45.0)

    def test_missing_usage_is_an_error_not_zero_token_throughput(self):
        with FakeInference(omit_usage=True) as server:
            with self.assertRaises(bench.BenchmarkError):
                bench.read_stream(server.base_url, 'synthetic-model', 'synthetic', 8, None, 3)

    def test_stream_without_done_is_rejected(self):
        with FakeInference(omit_done=True) as server:
            with self.assertRaises(bench.BenchmarkError):
                bench.read_stream(server.base_url, 'synthetic-model', 'synthetic', 8, None, 3)

    def test_redirect_is_not_followed_to_another_server(self):
        with FakeInference() as destination:
            with FakeInference(redirect=destination.base_url + '/v1/chat/completions') as source:
                with self.assertRaises(Exception):
                    bench.read_stream(source.base_url, 'synthetic-model', 'synthetic', 8, None, 3)
            self.assertEqual(source.requests, 1)
            self.assertEqual(destination.requests, 0)

    def test_absent_residency_bytes_and_nan_are_not_measured_zero(self):
        for bad in ({'measured': True, 'source': 'x'},
                    {'measured': True, 'source': 'x', 'vram_bytes': None},
                    {'measured': True, 'source': 'x', 'vram_bytes': float('nan')}):
            with self.subTest(bad=bad), self.assertRaises(bench.ResidencyUnmeasured):
                bench.validate_residency(bad)
        valid = bench.validate_residency({'measured': True, 'source': 'x', 'vram_bytes': 0})
        self.assertEqual(valid['vram_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
