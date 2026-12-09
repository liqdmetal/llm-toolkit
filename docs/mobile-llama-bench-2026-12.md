# On-device llama.cpp on a Pixel 9 Pro: the numbers and why not to trust them

Measured 2026-12-03/04 on a Pixel 9 Pro (`caiman`, Tensor G4), GrapheneOS, llama.cpp build 12973,
CPU backend only (no GPU offload). The question was how small a model the phone can serve as a local
router before the UI notices.

## The clean matrix (`llama-bench`, one run per cell)

| model | test | threads | t/s |
|---|---|---:|---:|
| gemma3 1B Q4_K_M | pp512 | 2 | 50.4 |
| gemma3 1B Q4_K_M | pp512 | 4 | **79.8** |
| gemma3 1B Q4_K_M | pp512 | 6 | 70.2 |
| gemma3 1B Q4_K_M | pp512 | 8 | 61.0 |
| gemma3 1B Q4_K_M | tg128 | 2 | 23.3 |
| gemma3 1B Q4_K_M | tg128 | 4 | **28.5** |
| gemma3 1B Q4_K_M | tg128 | 6 | 22.0 |
| gemma3 1B Q4_K_M | tg128 | 8 | 15.4 |
| gemma3 270M Q4_K_M | pp512 | 4 | 134.5 |
| gemma3 270M Q4_K_M | tg512 | 4 | 48.5 |

Four threads is the peak on both tests; six and eight are worse. The big cluster does not want more
warps, it wants to stay out of the little cores' way.

## The matrix is not the answer, because the matrix does not repeat

Re-running the same 1B `tg128` at 4 threads five times, same command, back to back:

| metric | value |
|---|---|
| best | 28.5 t/s |
| median | 15.2 t/s |
| worst | **1.9 t/s** |
| spread | **15x** |

Device state during those five runs: thermal status 1 (light throttle), LITTLE cores at 53 °C,
**761 % idle** — so it was not CPU contention, and `taskset` on that build has no `-c` to pin the big
cluster. Memory pressure was real: **13.2 GB used of 15.1 GB with 4.3 GB swap**.

Prefill spread the same way: 1B pp512 ranged 31.7-79.8 t/s (2.5x); 270M tg256 ranged 24.6-50.3 t/s (2x).

## What to actually take from it

1. **~15-28 t/s for a 1B is the honest band** on this phone — roughly 45-85 words per minute. Fine for a
   two-sentence answer, not for prose.
2. **270M at ~50 t/s decode / 134-260 t/s prefill is the reliable tier** — it answers before the UI settles.
3. **Do not ship the 2.58 GB 4B tier on this handset.** The phone has ~1.9 GB free before anything loads;
   a 2.6 GB bundle lands you in swap and swap is where the 1.9 t/s runs come from.
4. **An `adb shell` benchmark is not a product number.** The variance is the scheduler and thermal state,
   not the model. The number that matters is "model resident in a foreground app, 200-token generation",
   and that has to come from the integration harness.

That last point is the same rule as everywhere else in this repo, with the volume turned up: quote a
median and a band, never a best-of. A single `llama-bench` cell here is off by up to 15x.

Raw CSV (thread-scaling matrix) lives in the operator box's `llamacpp/android-bench/` working directory;
binaries were pushed to `/data/local/tmp/bench/` on the device.
