# Trial: Qwen4-35B-A3B on the basalt engine (5090)

Written 2026-12-05 at the owner's request. Nothing here has been run. Every
number about basalt below is the model card author's own claim.

## What is being tried

- Engine: basalt, https://github.com/jesdga95/basalt (MIT). One C++/CUDA binary
  with an OpenAI-compatible server. Experts that do not fit in VRAM stay in
  system RAM. Needs a Blackwell card (compute capability 12.0) and CUDA 13, so
  the 5090 only. The 3090 cannot serve it.
- Pack: https://huggingface.co/Plaguekind/Qwen4-35B-A3B-Parasyte-basalt, one
  46.2 GB `.basalt` file (not GGUF), Apache-2.0. Routed experts in NVFP4, an
  abliteration LoRA baked in, DFlash 2 and MTP drafters included. The card says
  it needs basalt 0.7.0 or newer, or a main build with the `qwen4exp` option.

## Why it is worth an evening

The arm to beat is our own, `deploy/5090-qwen4-heretic.md`: the same model
family on llama.cpp, Heretic IQ3_XXS, 262,144 window.

| | ours, measured 2026-12-04 | basalt, author's claim |
|---|---:|---:|
| decode, short context | 195.1 tok/s median | 300 to 500 tok/s |
| decode near a full window | 92.8 tok/s at 240k | not stated |
| prefill | 7,575 tok/s at 255k | 15,000 to 25,000 tok/s cold |
| expert quantization | IQ3_XXS | NVFP4 (card: KLD 0.0196, top-1 95.69% vs BF16) |
| window | 262,144 | 1,048,576 configured, about 300k run |

If the claim holds, it is faster and less quantized at once, because the
engine does not need every expert on the card.

## What could make it a no

- The claims are one author's, on a pack published a day ago with 8 downloads.
- The engine repo shows no stars and one author. It is a binary we build and
  run as root's neighbour on the serving box.
- It takes the whole card. The card's author says not to run another large
  model beside it, so the production lane is down for the length of the trial.
- A table of about 20.5 GB lives in system RAM, plus any experts that miss VRAM.
- The server has no auth unless `--api-key` is passed. The script binds it to
  127.0.0.1.

## The run, in order

1. **Pick a window when the 5090 is idle** and the owner has said the lane may
   go down. Rule: never interrupt the 5090 while it serves.
2. **Build from source on the 5090 host**, in `/home/basalt`, as a non-root user
   if one exists: clone, `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`, add
   `-DBASALT_MODELS=qwen4exp` if the release in hand is older than 0.7.0,
   `cmake --build build -j`. Record the commit hash.
3. **Download the pack** to `/home/models/qwen4-basalt/` and set
   `BASALT_PACK_SHA256` from the model card.
4. `deploy/basalt-serve.sh preflight`. Every line must read `[FACT]`. RAM is only
   noted here, because the production lane still holds host memory; `start`
   checks it again once the lane is down and refuses below 24 GB.
5. `deploy/basalt-serve.sh start`, then measure with the instruments we already
   trust, through an ssh tunnel to `127.0.0.1:8084`:

   | question | instrument |
   |---|---|
   | decode rate with setup time cancelled | `comms-lane/vllm_decode_rate.py --base-url http://127.0.0.1:8084 --model <served name> --runs 8` |
   | garbled output under load | `comms-lane/vllm_canary.py --base-url ... --model ... --concurrency 8 --jsonl <file>` (tagged must be 0) |
   | does a 240k window still answer, and how fast | `bench/needle.py --base-url http://127.0.0.1:8084/v1 --model ... --target-tokens 240000` |
   | tool calls parse | one request with a tool schema; the reply must carry `tool_calls`, not prose |

   `bench/ppl_kl.py` needs per-token top-k from the endpoint. Whether basalt
   returns logprobs is unknown; if it does not, say the quality screen could
   not run and quote the engine's own `basalt-bench` figure as the author's.
6. `deploy/basalt-serve.sh stop`, then `/home/restore-vllm-5090.sh`, then
   confirm `:8081` answers.

## What counts as a yes

All of: decode above 195 tok/s at short context by the delta method, decode at
240k above 92.8 tok/s, canary tagged 0, the needle found, tool calls parse, and
the production lane back up afterwards. Anything less is written down as
measured and the lane stays as it is.

## Not decided here

Whether an abliterated pack belongs on a client's private AI box. The
`box-licenses` gate covers that; a plain NVFP4 pack would be the one to ship.
