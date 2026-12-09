# Which engine: llama.cpp or vLLM

Decision record for this lab. One line: **llama.cpp for a lane a person waits on, vLLM for a lane many
requests hit.** Everything below is why.

## The measured basis

| fact | value | where |
|---|---|---|
| llama.cpp decode, 4B Q4_K_M, single stream | **153.3 tok/s** | `docs/roofline-5080.md` |
| llama.cpp prefill, same model | **6,576 tok/s** | same |
| vLLM `opt-125m`, prefix cache on | 7.1 ms shared vs 10.7 ms unique | `docs/roofline-5080.md` |
| vLLM concurrency at 512-token requests | **369x** on a 189k-token KV pool | vLLM smoke run |

Single-stream, llama.cpp reads at 424 GB/s effective — it is already at the card's real bandwidth ceiling,
so there is no headroom for a scheduler to recover. What vLLM buys is not speed per request; it is
*not recomputing* prefix blocks and *keeping the card busy* across requests.

## The rule

| your lane looks like | engine | why |
|---|---|---|
| one user, waits on the answer | **llama.cpp** | ~2 s start/stop, VRAM returned on exit, no daemon |
| a box that also games or hosts other work | **llama.cpp** | WSL2 holds VRAM while resident and dies with the launching shell |
| shared prefix across many calls | **vLLM** | `--kv-cache-metrics` makes the saving visible; 95.8 % block hit on a stable prompt |
| batch, queue, or >1 concurrent request | **vLLM** | continuous batching is the entire point |
| needs `nvfp4` KV or paged attention | **vLLM** | llama.cpp has quantised KV, not paged blocks |
| on-device / no daemon / offline | **llama.cpp** | one static binary, mmap the weights |

## The two traps that make this decision look different than it is

1. **Comparing a warmed llama.cpp against a cold vLLM.** llama.cpp pays nothing to keep a process resident;
   vLLM pays ~150 s of load, compile and KV profiling. Benchmark both warm or the comparison is a startup
   test, not an engine test.
2. **Quoting a vLLM number for a one-user lane.** Without concurrency the batching scheduler is idle and
   you are paying vLLM's complexity for llama.cpp's throughput. The 2.3x gap between spec-sheet bandwidth
   and effective bandwidth bites both engines identically; it is not an engine difference.

## Where the flags live

The concrete serving flags — flash attention, quantised KV, `-b/-ub`, `--cache-reuse`, `--parallel`,
`--jinja` — are tabulated with their reasons in `docs/plan-5080-gemma-ocr.md`. They apply to any
llama.cpp lane, not just the OCR one.

## What would change this decision

If a second concurrent user ever appears on the 5080, the arithmetic does not change but the answer does:
at 2 concurrent sequences the M0 measurements say you are still memory-bound, and at 32 the batched GEMM
reaches compute-bound and vLLM's scheduler stops being overhead. That crossover is measured in
`perf/m0_gemv.py`'s batch curve — 91.7 tok/s at batch 1, 1,493.7 at batch 16, 603.9 GB/s at batch 32.
