# Plan — 5080 lane: DavidAU Gemma 3 12B (VL) + OCR, on a gaming box

Status: planned, nothing installed, nothing loaded. The card is in use and was not touched.

## Constraints measured on the box (2026-12-03)

| fact | value | consequence |
|---|---|---|
| GPU | RTX 5080, **16,303 MiB**, driver 617.14 | hard VRAM ceiling for the lane |
| Role | operator box — Hermes, Lorca, MCP, games | must unload on demand, no resident service |
| SSH | none (Windows) | everything is driven locally |
| Ollama | installed, **daemon not running** | available, currently costs nothing |
| llama.cpp | **not installed** | no `llama-server`, no `llama-quantize` |
| WSL2 | Ubuntu (26.04) + Ubuntu-24.04, both running | the vLLM option exists |
| `D:/ocrstack` | **not on this machine** | OCR lane has to be rebuilt here |

## The model problem, stated plainly

The user's ask was "a DavidAU repo". What actually exists on the Hub, checked today:

| repo | format | suitable for documents? |
|---|---|---|
| `DavidAU/gemma-3-12b-it-vl-HighIQ-Polaris-Heretic-Uncensored-Thinking` | safetensors only (5 shards) | yes — VL + reasoning tune |
| `DavidAU/gemma-3-12b-it-vl-Gemini-3-Pro-Preview-Heretic-Uncensored-Thinking` | safetensors only | yes — strongest instruction-following of the set |
| `DavidAU/Gemma-3-12b-it-MAX-HORROR-Imatrix-GGUF` | 21 GGUF quants, IQ1_S 4.27 GB → | **no — horror/roleplay tune** |

So there is **no ready-made DavidAU Gemma-3-12B GGUF that is appropriate for OCR or document work**. The
choice is either a horror roleplay model (wrong job) or converting a VL safetensors repo ourselves.
The VL repos are the better target anyway: one model then covers both the second-opinion/review role and
the document/vision role, which is what "OCR in the stack at the same time" needs.

**Decision: convert a VL repo to GGUF ourselves.** Conversion is CPU/RAM work and does not need the
5080's card, so it runs on the 3090 (has torch, 517 GB free) and the result is copied over.

## Architecture truth for fit math (read from config.json, not assumed)

48 layers · 16 heads · **8 KV heads** · head_dim 256 · hidden 3840 · vocab 262,208 ·
native window **131,072** · **sliding_window 1024**, i.e. 5 local layers to 1 global.

KV per token, fp16: `2 × 48 × 8 × 256 × 2 B = 0.393 MB`; at q8_0 ≈ 0.197 MB.
Because only the 8 global layers keep the full window, the real cost is roughly 8/48 of that plus a
1024-token ring per local layer — which is why the full window can plausibly fit a 16 GB card.

| config | weights | mmproj | KV@32k (q8, SWA) | total | fits 16,303 MiB |
|---|---|---|---|---|---|
| Q4_K_M + mmproj, 32k | 7.3 GB | 0.9 GB | ~1.2 GB | ~9.4 GB | yes, comfortably |
| Q5_K_M + mmproj, 32k | 8.7 GB | 0.9 GB | ~1.2 GB | ~10.8 GB | yes |
| Q4_K_M + mmproj, 131k | 7.3 GB | 0.9 GB | ~4.5 GB | ~12.7 GB | yes, tight |
| Q8_0 + mmproj, 32k | 12.7 GB | 0.9 GB | ~1.2 GB | ~14.8 GB | borderline — not worth it |

KV figures assume llama.cpp keeps per-layer SWA caching for gemma3. **This is the one number that must be
measured, not trusted**: if SWA is flattened, 32k KV costs 6.3 GB instead of 1.2 GB and the plan drops to
16k context.

## Runtime: llama.cpp native Windows (recommended) vs vLLM in WSL2

| | llama.cpp native | vLLM in WSL2 |
|---|---|---|
| Start / stop | ~2 s, releases VRAM immediately | WSL2 cold start, holds VRAM while resident |
| Gaming coexistence | clean — process ends, card returns | workable, but a background WSL VM is heavier |
| Vision | mmproj, well supported for gemma3 | supported (`Gemma3ForConditionalGeneration`) |
| Throughput at batch | lower | higher (cudagraphs, batching, nvfp4 KV) |
| Fits the ask ("speed hacks") | flags + draft model | the same levers we already run on the 5090 |

Choose llama.cpp for an on-demand second-opinion lane on a gaming box. Keep vLLM/WSL2 as the throughput
mode if this ever becomes a batch service rather than a call-it-when-wanted lane.

## Speed hacks, each with the reason it is on the list

| lever | flag | why |
|---|---|---|
| Flash attention | `--flash-attn on` | gemma3 FA path; large prefill win |
| Quantised KV | `-ctk q8_0 -ctv q8_0` | halves KV, ~0.2% quality cost at 8-bit |
| All layers on GPU | `-ngl 99` | no CPU spill for a 12B at Q4 |
| Per-layer SWA | default (do not pass `--swa-full`) | the 5:1 local:global pattern is the whole reason 32k+ fits |
| Batch tuning | `-b 2048 -ub 512` | prefill throughput without inflating VRAM |
| Prefix reuse | `--cache-reuse 256` | shared system prompt pays once |
| Single sequence | `--parallel 1` | split-KV slots waste pool on a one-user lane |
| Jinja templates | `--jinja` | the DavidAU chat templates ship as .jinja |
| Draft model | `--model-draft` gemma-3-270m-it (GGUF) | same gemma3 family and 262k vocab — but **verify the draft's vocab is byte-identical to the target's 262,208 before enabling**, since the Google repo is licence-gated and its config could not be read here. Only lever that raises single-stream on a bandwidth-bound 12B |
| No mmap after first load | `--no-mmap` | model sits in page cache; avoids re-read on restart |

Rejected in advance, from measurements already on the 5090: `--parallel` above 1 for single-user work,
fp8 KV in vLLM (halves the pool for ~5%), and speculative decoding **against the 27B hybrid** (vLLM drops
its MTP head). None of those apply to a plain dense gemma3 on llama.cpp, which is why the draft model is
back on the table here.

## OCR lane — it does not need the GPU

The point of "OCR in the stack at the same time" is that OCR and a 12B VLM do different jobs and can run
concurrently without competing for VRAM if OCR stays on CPU:

| layer | engine | device | VRAM | job |
|---|---|---|---|---|
| text extraction | PaddleOCR (or RapidOCR/ONNX as the light fallback) | CPU | **0** | pixel → text, dense printed pages |
| layout / handwriting / semantics | Gemma 3 12B VL + mmproj | GPU, on demand | ~9 GB | tables, forms, "what is this document", field extraction |
| routing | **OpenDecider** (`system1_decide`, `system1_classify_expense`) | CPU, `:8766` | 0 | decide which lane a document needs, and auto-code receipts |

OpenDecider is not an OCR engine — it is the cheap classifier in front of them. That is the right role for
it: at ~280 ms per decision it can route a document to OCR-only, VLM-only, or both, and its
`system1_classify_expense` already maps receipts onto GL buckets.

Their own 204-page bench (Paddle 88 / Tesseract 90 / RapidOCR 84) says Paddle for photos, Tesseract for
clean scans. Ship Paddle as primary and keep the others as fallbacks rather than picking one.

## Build order (when the card is free)

1. **Convert** on the 3090: clone the chosen VL repo's safetensors, run llama.cpp's
   `convert_hf_to_gguf.py --mmproj`, quantise to Q4_K_M, keep the mmproj F16. Verify the GGUF loads.
2. **Install** llama.cpp prebuilt CUDA binary on the 5080 (no compile, no vLLM).
3. **Copy** the GGUF + mmproj over and serve with the flags above at 32k.
4. **Measure**: PPL on corpus-v1 for comparability, c1/c8 speed, and one real document test.
5. **OCR service**: PaddleOCR CPU + FastAPI on 127.0.0.1, no VRAM, start/stop scripts.
6. **Wire**: OpenDecider route → OCR / VLM / both; expose one endpoint that returns text + fields.
7. **Document** the result in `docs/lab-map.md` and refresh the stat sheet.

## Gates before it is called done

- KV-with-SWA measured (decides 32k vs 16k) — the plan's only soft number.
- PPL and c1/c8 recorded on the same harness as the other lanes, so the reviewer's quality is known
  rather than assumed.
- One document end-to-end: photo → OCR text → VLM fields → OpenDecider GL bucket.
- VRAM returns to baseline after the lane stops (gaming must not inherit a leaked context).

## Open questions for the user

1. Which tune: **HighIQ-Polaris** (reasoning) or **Gemini-3-Pro-Preview** (instruction following)?
2. Context target: 32k comfortable, or push 131k if SWA measures well?
3. Is Tesseract wanted in the stack too, or Paddle alone plus the VLM?
