# Calibrated 4-bit rebuild of the DavidAU merge - negative result, 2026-12-02

## What was tried

The 5090 lane runs a 4-bit checkpoint whose quantiser is plain RTN
(`memoryless_minmax`, group 128, symmetric) costing +4.93% perplexity against
Q6_K. The hypothesis was that an activation-aware quantiser (GPTQ) would recover
quality at the same bit width and keep the throughput.

The model in question is **GGUF-only** - no bf16 or fp16 repository exists for it,
including all mirrors. So the bf16 source had to be reconstructed from our own
Q6_K GGUF (866 tensors, 27.32B params, 54.66 GB, 13 shards).

## Pipeline that works (reusable)

1. **GGUF -> bf16 HF** (`/home/gguf2hf/convert*.py`). Three transforms are not
   obvious and each one silently produces a fluent-looking broken model if
   missed:
   - GDN value-heads are stored `[3][16]` in GGUF vs `[16][3]` in HF
     (hf head j = gguf head `16*(j%3)+j//3`), affecting `in_proj_qkv` (v region),
     `out_proj` (columns), `in_proj_z`, `in_proj_a/b`, `conv1d` (v region),
     `A_log`, `dt_bias`.
   - `ssm_a` is `A = -exp(A_log)`, so `A_log = log(-ssm_a)`.
   - `Qwen3_5RMSNorm` is zero-centred (`(1+weight)*x`), so stored norm weights
     are `gamma - 1` - and a constant offset is invisible to correlation, so
     verify with `max|diff|`, not `r`.
2. **Verify against a second GGUF of the same model** (Q4_K_M): linear weights
   land at r = 1.000 (+/-0.02 float32 dot-product error). Verify against the
   served 4-bit checkpoint only for tensors it stores unquantised.
3. **Coherence gate before spending GPU hours.** Generate from the bf16 model and
   refuse to quantise if the answers are wrong. Pitfall: the gate must disable
   thinking and budget ~96 tokens, otherwise truncation scores correct answers as
   failures (v1 of the gate did exactly that, on a model that was fine).
4. **GPTQ via llmcompressor 0.15**: `GPTQModifier(targets="Linear",
   scheme="W4A16", ignore=["lm_head","mtp"], dampening_frac=0.01)`,
   `dataset="ultrachat-200k"` (registered alias, NOT the HF repo id),
   `splits="train_sft"` (not `split`).
5. **OOM survival on a 32 GB card + 30 GB RAM**: drop page cache first
   (`echo 3 > /proc/sys/vm/drop_caches`) - without it, `free` reports 2.5 GB and
   the CPU half of the model cannot be placed. Use subgraph targets
   `["Qwen3_5Attention","Qwen3_5GatedDeltaNet","Qwen3_5MLP"]`; a full
   `DecoderLayer` OOMs at layer 63/65 and `["Linear"]` is not traceable on GDN
   (`TypeError: 'NoneType' object is not subscriptable`). Ignoring `mtp` also
   helps and costs nothing for serving.
6. **Serve**: llmcompressor writes `Qwen3_5ForConditionalGeneration` into the
   config, so vLLM looks for an image processor that does not exist. Set
   `architectures: ["Qwen3_5ForCausalLM"]` (a registered text-only class) and
   `language_model_only: true`.

## Measured result

Same flags, same card, weights swapped:

| width | incumbent `q27b-int4` | GPTQ rebuild |
|---|---|---|
| c1 | 95.3 tok/s | 77.5 |
| c8 | 682 | 561 |
| c16 | 1,217 | 1,017 |
| c32 | 1,812 | 1,567 |
| PPL (corpus-v1, 14,856 positions) | **5.0382** | 6.1016 |

## Verdict: not adopted

Slower at every concurrency AND worse perplexity. The incumbent lane was restored
and verified (`q27b-int4`, unit active).

Two confounds worth stating rather than hiding:

- The served checkpoint and the GGUF are **not the same weights**. The checkpoint's
  unquantised tensors differ from the rebuilt bf16 by up to 0.334 on the final
  norm - 80x bf16 rounding - so this PPL comparison measures two different models,
  not two quantisers on one model. The rebuild is faithful to its own GGUF
  (verified against Q4_K_M), which means the GGUF merge itself scores worse on
  this corpus than what we currently serve.
- Throughput IS comparable: same card, same flags, same sequence/batch caps. On
  that axis the tuned pack-quantised W4A16 kernel beats marlin/GPTQ by 13-19%.

Consequence: a calibrated quantiser is only worth revisiting for the weights we
actually serve, and those exist only as a 4-bit artifact - their bf16 source is
not on disk. Until that source exists, the incumbent kernel wins.

Artifacts kept: `/home/models/q27b-bf16` (54.66 GB, bf16 source),
`/home/models/q27b-gptq` (18 GB, GPTQ), `/home/gguf2hf/` (converters, gate,
quantiser, `ppl-{base,gptq}.jsonl.gz`).

---

# Follow-up 2026-12-03: AutoRound on the rebuilt bf16 - adopted

The GPTQ result above is a kernel result, not a quantiser result. GPTQ writes a
marlin/GPTQ layout; the incumbent and the GGUF plugin both ride the tuned
pack-quantised W4A16 kernel. AutoRound (`--format auto_round`) writes **that**
layout, so it is the one calibrated quantiser that can inherit the fast kernel.
That distinction is the whole finding: rebuilding with AutoRound took the same
rebuilt bf16 from 50.8 tok/s (served as GGUF) to 85.7 tok/s.

## Measured, same card, same flags, same harness (corpus-v1, 14,856 positions)

| arm | PPL | c1 | c8 | c16 | c32 |
|---|---|---|---|---|---|
| incumbent `q27b-int4` (stock Qwen, not DavidAU) | **5.0382** | **95.3** | **682** | **1,217** | **1,812** |
| Ultra served as GGUF Q4_K_M | 5.0792 | 50.8 | 155 | 160 | 234 |
| AutoRound from Q4_K_M-derived bf16 | 5.1437 | 85.7 | 621.8 | 1,120.6 | 1,705.2 |
| **AutoRound from Q6_K-derived bf16 (adopted)** | 5.1322 | 85.7 | 621.8 | 1,121.9 | 1,706.2 |

Repeat probes are bit-identical (5.1437 twice, 0.0000 apart), so the 0.0115 gap
between the two AutoRound sources is real: **source the rebuild from the
highest-bit GGUF on disk.** Q6_K costs one extra 80-second conversion.

## What the swap actually costs

AutoRound is a **+69% decode win versus serving the same model as GGUF**, and it
is also *worse* PPL than that GGUF (5.132 vs 5.079) - the calibration does not
recover what the pack kernel costs. Against the incumbent it loses on both axes:
**+1.87% perplexity and -10% single-stream**.

So `q27b-ultra-q6` is adopted for behaviour, not for scores. The incumbent
`q27b-int4` remains the fastest and lowest-perplexity lane on that card and is a
single launch away (`launch-w4a16.sh`) if the metrics matter more than the voice.

## The 40B cannot live on the 3090 (closed, with reasons)

The Deckard 40B is 97 layers and native 262,144 context. On a 24 GB card:

| quant | weights | + KV at 131k | fits 24 GB? |
|---|---|---|---|
| 4-bit (AutoRound/W4A16) | ~22 GB | 24.6 GB+ | no - no room for KV |
| GGUF IQ3_M | 18.3 GB | 20.9 GB | yes, only as GGUF |

Only the 3-bit GGUF fits, and vLLM's `qwen3_5` GGUF path cannot run there: the
box's native `_C_gguf.abi3.so` has no `qwen3_5` adapter, and the adapter version
shipped from the 5090 is an sm_120-only binary that poisons the CUDA context on
sm_86 (it surfaces as `no kernel image is available` on ops that launch nothing,
such as `torch.empty_like`). Six attempts - newer plugin, then adapter, then a
hybrid 27.8 MB native `.so` with the newer Python, plus a flashinfer norm shim -
each failed for an architecture reason. The box has no nvcc and the serving
account is unprivileged, so a rebuild is not available.

The 40B's home is therefore the 5090, as a swap-in. Note `/home/models/q40b-hf`
(75 GB) already exists there, so an AutoRound of it would give a 4-bit 40B that
fits the 5090 at 131k.

## Lorca wiring after the swap

| provider | endpoint | model id | window |
|---|---|---|---|
| `custom:q38` | 192.168.1.232:8081 | `q27b-ultra-q6` | 262,144 |
| `custom:qwen3090` | 127.0.0.1:18082 (tunnel) | `q27b-fast` | 262,144 |

Both bots pinned explicitly; a `None` pin silently follows the provider default,
so the pin is the thing that actually routes. Verified by generation through the
provider config, not by the server answering on the box.

