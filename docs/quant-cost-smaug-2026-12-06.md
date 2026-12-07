# What IQ4_XS costs the 5090 lane — 2026-12-06

The 5090 lane serves `Smaug-Qwen4-35B-A3B-Uncensored-Dial` at IQ4_XS. This measures what that
quant gives up against the same model at Q8_0, so later quants (1-bit included) have a yardstick.

## Result

| | Q8_0 (reference) | IQ4_XS (served quant) |
|---|---|---|
| bits per weight (whole file, `gguf_geometry.weights`) | 8.558 | 4.468 |
| file size | 59.40 GB | 31.02 GB |
| perplexity | 4.967 ± 0.096 | 5.063 ± 0.099 |

| quant cost of IQ4_XS | value |
|---|---|
| PPL ratio | **1.0194 ± 0.0036** (+1.94 %) |
| mean KL divergence | **0.0652 ± 0.0011** (median 0.0253, 99th pct 0.580, max 5.86) |
| same top-1 token | **89.46 ± 0.25 %** |
| RMS Δp | 6.85 % |
| PPL cost per bit saved | **0.47 % per bit** (1.94 % over 4.09 bits) |

Read: about one position in ten picks a different top token than Q8_0, and a 1-bit quant now has a
bar to clear. Saving another ~3.3 bits (4.47 → 1.125 for Q1_0_G128) at this rate would cost ~1.6 %
PPL; nobody expects the rate to hold that far down, so measure it rather than extrapolate.

## Method

- `llama-perplexity` from llama.cpp release b13004 (`/home/opt/llama-b13004`). The 2026-10-22 build in
  `/opt/llama.cpp` and b12675 refuse the file: `unknown pre-tokenizer type: 'qwen4'`.
- Text: `bench/corpus/corpus-v2.jsonl` with duplicate segments removed (36 unique, ~61k tokens);
  60 chunks of 512 tokens scored. The corpus repeats segments on purpose for `ppl_kl`; left in, a
  repeat inside one window is copied, not predicted (a 1-chunk trial read PPL 1.15).
- Q8_0 run first with `--kl-divergence-base`, experts of the first 22 layers on the CPU (`-ncmoe 22`);
  IQ4_XS then with `--kl-divergence` against it, fully on the GPU. 67 s and 13 s.
- The lane (`strata-qwen4-1m.service`) was stopped for the run, 19:02:09 to 19:03:37, and came back
  serving.

## What this does not cover

This is the published IQ4_XS file under llama.cpp, not the lane as served. Strata serves a repacked
trunk (`trunk40-smaug-q8b.gguf`, 4.465 bpw, some trunk tensors at higher precision), with a control
vector and MTP speculation on top. Those change outputs on purpose, so a served-lane KL would mix the
quant's cost with the control vector's effect.

Reference weights stay at `5090:/home/basalt/Smaug-Q8_0.gguf` (59.4 GB); logs and the `.kld` file at
`5090:/home/basalt/pplkl/`.
