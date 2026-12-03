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
