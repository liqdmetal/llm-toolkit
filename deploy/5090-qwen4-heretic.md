# Qwen4-35B-A3B on the 5090: two profiles, one toggle

December 4, 2026. The 5090's production lane is vLLM on `:8081` (`q27b-ultra-q6`).
Qwen4-35B-A3B is served instead on `:8090` by llama.cpp, because the checkpoint is
GGUF and the whole point of the exercise is a 262,144-token window on one 32 GB
card. The toggle stops whichever server holds the GPU and starts the other.

    /home/qwen4-serve.sh heretic   # Heretic IQ3_XXS, all layers on GPU
    /home/qwen4-serve.sh base      # UD-Q4_K_M, MoE experts on CPU
    /home/restore-vllm-5090.sh     # back to the production vLLM lane

Both profiles run `-c 262144 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 12 -b 2048 -ub 512 --jinja`.

## Measured

A 4 h 27 min session, 478 timed requests, `q4-heretic-serve.log`:

| profile | weights | attention | decode median | decode at 240k ctx | prefill at 255k ctx |
|---|---|---:|---:|---:|---:|
| heretic, IQ3_XXS | 25.9 GB | GPU (`-ngl 99`) | **195.1 tok/s** (n=50, p90 197.3, max 202.0) | 92.8 tok/s | 7,575 tok/s, 33.6 s |
| base, UD-Q4_K_M | 23.7 GB | `--cpu-moe` | ~45 tok/s | — | — |

Long-context prefill is the number that decides usability here: 255,042 prompt
tokens in 33.6 s. Decode halves once the cache is full — 195 tok/s at short
context, 90.7 tok/s at 255k — which is the KV read, not the model.

The heretic profile is the only one worth running interactively. `--cpu-moe`
keeps 4-bit experts in RAM and costs roughly three quarters of the decode rate.

## Notes

- The script kills whatever listens on `:8081` **and** `:8090` before starting.
  That is deliberate: two servers cannot share the card, and a half-stopped vLLM
  looks like a driver fault.
- No API key is set and CORS allows all origins (llama.cpp warns about this at
  startup). Keep the port on the LAN.
- `--jinja` is required — the checkpoint's chat template carries the reasoning
  and mode switching.
- Q8_0 KV is what makes 262,144 tokens fit. At f16 that window does not fit
  beside 25.9 GB of weights on a 32 GB card.
- The 25.9 GB IQ3_XXS heretic GGUF is the trade: it is the only Qwen4-35B quant
  that leaves room for a full 262k cache with every layer on the GPU. The 23.7 GB
  Q4 quant needs `--cpu-moe` and loses the decode rate.
