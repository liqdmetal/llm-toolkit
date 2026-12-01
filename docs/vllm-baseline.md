# OpenAI-compatible inference baseline

> Historical. Kept for the measurements it recorded; the lanes, ports and
> windows have moved on. `docs/lab-map.md` is the current state.


`comms-lane/vllm_baseline.py` measures one engine, model, endpoint, and
declared client concurrency per run. Every request, including localhost,
requires `--allow-load`. Without it the program exits with the distinct
`ProductionLoadRefused` error and status 3 before contacting an endpoint or
telemetry host. Redirects and environment HTTP proxies are disabled.

No llama.cpp measurement is a vLLM baseline, even on the same GPU. Measure
each engine afresh and report its engine, model, workload, concurrency, and
residency together. A difference in model, quantization, hardware, prompt,
output length, or cache state prevents an apples-to-apples engine comparison.

The program requires Python 3 and `nvidia-smi` on the GPU host. For local GPU
telemetry, use a numeric loopback endpoint such as `127.0.0.1`, not `localhost`.
It accepts an
API key from an environment variable named by `--api-key-env`, never a URL or
command-line secret. For the 5090, SSH must be available in batch mode, the
endpoint must be a numeric IP, and the SSH host or alias must resolve to that
IP in SSH configuration. The remote host needs `ip` from iproute2, and the
endpoint IP must actually be assigned there. An endpoint listener must have one unambiguous
ownership chain to the selected GPU's compute process. The process-memory
reading includes GPU allocations such as weights, KV cache, and workspace;
it is not a weight-only measurement and does not prove the model weights are
entirely on the GPU. The model alias is established by the server's response,
while the allocation is associated with the listener's GPU process. The
receipt states both facts in `residency.model_evidence`. It does not identify
other model processes on the device.

For Ollama, the model's `/api/ps` `size_vram` is the residency measurement.
Because that number can aggregate devices, the harness requires exactly one
visible NVIDIA GPU for either engine. Multi-GPU vLLM is unsupported because a
single selected device cannot establish all tensor-parallel residency;
unknown or changing device counts fail closed. `nvidia-smi` cannot exclude accelerators
from other vendors; attribution to the selected GPU also assumes none are used
by Ollama. A measured zero is different from missing data.
If model residency cannot be established during the workload, the program
raises `ResidencyUnmeasured` (exit 4) and emits no throughput receipt.

The JSON receipt reports server-provided prompt and completion token counts,
median time from dispatch to the first generated content/reasoning chunk,
and aggregate output tokens divided by batch wall time. It verifies that the
declared concurrency was reached by overlapping client request intervals and
reports `peak_client_inflight_requests`. It also reports
`seconds_at_declared_client_inflight` and two fractions over different
denominators: `fraction_of_client_window_at_declared_client_inflight`
(`client_worker_window_seconds`, first worker entry to last worker exit) and
`fraction_of_batch_wall_at_declared_client_inflight` (the full
`wall_seconds`). Startup, ramp-up, and a tail when requests finish can reduce
both. Only the client-window fraction is gated: the run is refused unless it
reaches 0.90, so thread-pool creation and result collection are not charged
against coverage, and `coverage_gate` records which fraction was gated and at
what threshold. The accepted throughput still includes any remaining startup
and tail.
Client request overlap is not proof of simultaneous server scheduling or GPU execution. The approximate
decode rate uses `(completion tokens - 1) / (last generated chunk time - first
generated chunk time)` per request, then takes the median. A stream chunk can
contain multiple tokens and network buffering shifts these timestamps, so
this is not server-internal decode speed. Each request in `samples` also records
`content_chunks`, the number of stream frames that carried content, reasoning,
or tool-call output, so a claimed completion-token count can be compared with
output actually observed. A missing usable interval is null.

`--metrics-url` optionally polls `vllm:num_requests_running` and
`vllm:num_requests_waiting` from the endpoint's own Prometheus text once per
sampling interval, with plain GETs only. The URL must share the endpoint's
scheme, host, and port, so an API key is never sent to another origin. When the
flag is set, the receipt's `server_metrics` block reports the peak and median
`peak_requests_running_within_batch_window`, the peak queue depth
(`peak_requests_waiting_within_batch_window`), the sampled URL, and per-metric
`series` provenance. These are process-wide gauges: they can include other
clients of the same endpoint, so the block states its `scope` and carries
`proves_this_batch_ran_concurrently: false`. The comparison field
`peak_requests_running_at_least_declared_client_concurrency` says only that
the gauge was at least as large as the client concurrency at some sample; it
does not show that these requests were the ones running. Gauges also say
nothing about kernel occupancy. A metric's series must be consistently
labeled: labeled and unlabeled series for one metric, or several unlabeled
series, are ambiguous and refused rather than summed, and labeled series must
name the requested model. Series naming several models are refused when no
model was requested, and series for one model on several engines are summed
with the series count recorded. The block also reports `attribution`:
`model-scoped` when every gauge carries a matching model label, `process-wide`
when none does, and `mixed` when the two gauges disagree, so a model-scoped
running count is never silently compared with a global queue depth. Scope must
also hold per metric for the whole batch: every sample records its own
`attribution`, the label state, model names and series count of each metric are
compared across samples, and any change is refused with `MetricsUnmeasured`
instead of aggregating incomparable readings into one peak. A gauge that is
present in some samples and absent in others is refused too, because its peak
would be paired with metadata from a sample that no longer carried it; a gauge
absent from every sample is reported as `null` with zero series. Comparing the
per-metric state matters because a pair-level label stays `mixed` when running
and waiting simply swap scope between samples. Without the flag no metrics request is made. If no
sample lands inside a request, the run fails closed with `MetricsUnmeasured`
(exit 5) and emits no throughput.
Streaming usage is requested with `stream_options.include_usage`, as in the
[vLLM documentation](https://docs.vllm.ai/en/latest/features/per_request_metrics/).

VRAM, watts, and temperature are the maximum **observed samples** during the
batch, not continuous peaks; brief spikes may be missed. Device VRAM includes
other processes and is separate from the engine/model residency evidence.
If the GPU reports a telemetry field as unavailable, its value is `null`,
meaning unmeasured rather than zero.
Every request must contain a complete residency sample. Very short requests
may finish before a complete SSH telemetry probe and are refused even if the
model was actually resident. The sample interval
and cold or warm state should accompany comparisons. The
default prompt and temperature are deterministic settings, not a guarantee of
identical tokens across engines. Partial streams, streams that never carry a
response ID, changing response IDs, multiple or nonzero choice indexes,
unsupported finish reasons, and a response that never names the requested
model (for either engine) fail the run. Each request records whether it ended with `stop` or `length`.

For a local Ollama run on GPU 0 (this will load the chosen model):

```sh
python comms-lane/vllm_baseline.py --base-url http://127.0.0.1:11434 \
  --engine ollama --model qwen2.5:0.5b --gpu-host local --gpu-index 0 \
  --concurrency 1 --requests 3 --max-tokens 256 --interval 0.2 --allow-load
```

For the owner's 5090 vLLM endpoint, the following is a template, not an
authorization to run it. Set the named environment variable to the endpoint's
key without putting the secret in the command:

```sh
python comms-lane/vllm_baseline.py --base-url http://203.0.113.10:8081 \
  --engine vllm --model q40b-q3k --gpu-host 5090 --gpu-index 0 \
  --concurrency 1 --requests 3 --max-tokens 256 \
  --api-key-env VLLM_API_KEY --allow-load
```

This harness never starts, stops, or restarts a model service. In particular,
it does not interrupt `llama-5090.service`. It refuses ambiguous telemetry;
it does not establish that a remote process uses a particular model file or
quantization, so retain those facts separately when comparing runs.

## Measurements

| Engine | GPU | Model | State | Declared concurrency | Prompt / output tokens | Median TTFT | Approx. median decode | Batch throughput | Model VRAM / size | Sampled peak device VRAM | Sampled peak power / temp |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ollama 0.40.19 | RTX 5080 | qwen2.5:0.5b | Warm, provisional | 1 | 120 / 768 | 19.7 ms | 520.4 tok/s | 502.6 output tok/s | 0.936 / 0.936 GB | 3.063 GB | 131.59 W / 57 °C |
| vLLM | RTX 5090 | q40b-q3k 40B | Not measured | — | — | — | — | — | — | — | — |
| vLLM 0.34.0 turbo | RTX 5080 | qwen2.5-0.5b | Warm, streaming | 1 | 86 / 14-23 | 16.0 ms | 368.0 tok/s | 270.68 tok/s | 0.94 GB | 12,449 MiB | 95.4 W / 55 C |

The Ollama row is a fresh run on 2026-11-29: `qwen2.5:0.5b` Q4_K_M,
model digest `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67`,
three requests, 256 output tokens each, temperature 0, default prompt, and
0.2-second sampling interval.
All three requests had at least one in-request residency sample; five GPU
samples were captured. The model was already warm from an earlier run. GPU
totals include the Windows desktop and other processes. Windows reported only
the RTX 5080 display adapter on this host. The full receipt is
[`ollama-5080-qwen2.5-0.5b-2026-11-29.json`](baselines/ollama-5080-qwen2.5-0.5b-2026-11-29.json).
That earlier receipt is provisional: it did not record finish reasons or
response identity, so it cannot establish that the stream passed the current
integrity checks. The three sequential recorded request durations total
1.524299 seconds out of 1.5279285 seconds of batch wall time, about 99.76% at
concurrency 1. This coverage is reconstructed from the receipt, not measured
by the current overlap checker.

The vLLM 5080 row is a fresh run on 2026-12-08 and is the first TTFT this document
carries for a vLLM endpoint. It was produced by `read_stream()` in
`comms-lane/vllm_baseline.py`, which sends `stream=true` and takes TTFT from the
arrival timestamp of the FIRST content chunk — not from per-request wall clock, which
cannot separate prefill from first decode. Eight sequential requests, 86 prompt
tokens, temperature 0, 120 max_tokens, a unique nonce per run so no prefix cache
could shorten the prefill. TTFT median 16.0 ms (min 15.0, max 47.0); decode median
368.0 tok/s; peak power 95.4 W, 55 C, 12,449 MiB during the run. The 270.68 tok/s
batch figure in that cell is the earlier barrier-released concurrency-1 arm and is
kept for comparability, not re-measured here. Receipt:
[`vllm-5080-qwen2.5-0.5b-ttft-2026-12-08.json`](baselines/vllm-5080-qwen2.5-0.5b-ttft-2026-12-08.json).

COLD START IS A SEPARATE, LARGE EFFECT AND MUST NOT BE POOLED WITH WARM RUNS.
Measured on the same endpoint while producing this row: the first request after an
idle period returned 13 tokens in 1.230 s (11 tok/s) against a warm median of
195 tok/s — an order of magnitude. A comparison that does not discard or separately
report the first call will report the wrong engine as faster. Both medians are in the
receipt and the warm one excludes run 1.

No inference load was authorized for the production 5090 vLLM endpoint, so
its TTFT, prompt and output token counts, decode rate, batch throughput,
in-run residency, sampled peak VRAM, power, and temperature remain unmeasured.
The local Ollama row uses a different model and GPU and is not an engine
comparison with that endpoint. No historical llama.cpp number is used here.
