# Mixed-client concurrency on the 5090 (`q27b-int4`), 2026-12-02

## Question

`lane_batch.py` shipped with `DEFAULT_CONCURRENCY = 4`, measured on the 3090
before that lane got CUDA graphs and a higher sequence cap. What width should the
5090 run for bulk work while an interactive chat is sharing the lane?

## Method

* Lane `http://192.168.1.232:8081`, model pinned to `q27b-int4` (CUDA graphs,
  seqs 32, batched 8192, nvfp4 KV, 262,144 window). No restart, no config change.
* 40 distinct sanitized jobs per arm, identical across arms: 10 JSON extraction,
  10 arithmetic, 10 four-thousand-token context recalls, 10 tool calls against a
  `record_event` schema. Thinking disabled per request so both lanes are
  comparable and the token budget is not spent in `reasoning`.
* Arms 4, 8, 16, run in that order, one after another, only after the lane had
  been idle for three consecutive samples (it took 17 minutes to clear).
* The competing interactive client is a **SYNTHETIC streaming probe** — a
  scripted loop of short questions over a ~6k-token shared prefix, not a human
  turn. It runs for the whole arm so latency under load is measured, and it is
  labelled as synthetic wherever it appears.
* Client: `lane_batch.dispatch()` (ordering and failure-slot semantics kept) with
  `one()` instrumented for wall time; validity is checked against each job's
  expected tokens, or for tool jobs against a real `tool_calls` entry.

## Result

| width | valid jobs/min | agg tok/s | p95 bulk | p95 probe TTFT | decode s/token | cache hit |
|---|---|---|---|---|---|---|
| 4 | 140.9 | 51.6 | 4.88 s | 0.81 s | 0.0258 | 39.5% |
| 8 | **301.0** | 109.3 | **2.90 s** | 0.93 s | 0.0353 | 66.7% |
| 16 | 341.6 | 125.2 | 5.79 s | 1.98 s | 0.1704 | 64.0% |

40/40 valid, 0 failed, 0 probe errors at every width.

## Recommendation

**Run at 8.** Going 4 -> 8 doubles throughput and halves p95 latency. Going 8 -> 16
adds only 13.5% throughput while doubling p95 bulk latency and probe TTFT, and
per-stream decode collapses from 35 ms to 170 ms per token — the lane is saturated
and the extra width is paid for by the interactive client. `DEFAULT_CONCURRENCY` is
now 8.

Synthetic probe disclosure: the interactive workload in this test was scripted, not
a real Hermes turn. A real chat that keeps a mostly-stable system prompt should do
better than the probe (66.7% prefix-cache hit rate here), and a chat that changes
its prefix every turn would do worse.

Files: `mixed-client-5090-q27b-int4-raw.json` (per-request rows, probe rows, cache
counter deltas), `mixed-client-5090-q27b-int4-summary.json` (per-arm summary).
