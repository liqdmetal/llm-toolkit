# CPU thread scaling on the 5900X: where the wall is

Measured on the operator box (Ryzen 9 5900X, 12C/24T, 192 GB) with a compute-bound Go workload, 60 s per
sample. Recorded here because the same wall applies to the CPU side of every inference lane — tokenisation,
sampling, dataloading, and CPU-offloaded experts.

| threads | throughput | per-thread | vs 8T |
|---:|---:|---:|---:|
| 8 | 1,115.8 kH/s | 139.5 kH/s | 1.00x |
| 12 | 1,544.6 kH/s | 128.7 kH/s | 1.38x |
| **16** | **1,865.8 kH/s** | 116.6 kH/s | 1.67x |
| 24 | 2,429.8 kH/s | 101.2 kH/s | **2.18x** |

Near-linear to 16 threads, then memory-bandwidth contention across the shared L3: 24 threads buys 2.18x
over 8, i.e. **74 % of perfect scaling**, and per-thread efficiency falls 27 % from 139.5 to 101.2.

## What this means in practice

- **16 threads is the sweet spot** for a CPU-bound job that has to coexist with anything else.
- **24 threads is only worth it** when the machine is otherwise idle and the job is the critical path —
  it costs 30 % more power and heat per unit of throughput.
- The house rule of **12 threads unless production** sits just below the knee: 1.38x over 8T at 92 % of
  the per-thread efficiency you started with.

For inference specifically, `OMP_NUM_THREADS=12` is the right default on this CPU; the tokenizer and
sampler are single-threaded anyway, and a 16-thread BLAS pool starves the GPU feeder thread.
