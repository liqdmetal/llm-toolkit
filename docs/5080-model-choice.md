# Qwen4 on the 5080: the Strata packs

This page replaced an earlier answer that said no Qwen4 fits 16 GB. That was true of a **llama.cpp
full-native load** and false of a **Strata pack**, which keeps the hot part on the card and streams the
rest from RAM — the reason the format exists.

## The published packs (`strata-engine/Qwen4-35B-A3B-Strata`)

| pack | download | expert bits | next-word agreement | vendor's card | on this card |
|---|---:|---:|---:|---:|---|
| **Compact** | **11.49 GB** | 2.13 | 89.3 % | 12 GB | **fully resident** |
| Balanced | 22.64 GB | 4.85 | 96.8 % | 24 GB | partial, rest streamed |
| Ultra | 28.08 GB | 6.21 | 97.6 % | 32 GB | mostly streamed |

Every pack also needs the lookup table (`PLE-Q4` 11.52 GB, or `PLE-Q8_0` 21.76 GB for more precision),
optionally the drafter (`MTP` 0.38 GB) and `Vision` (0.89 GB, not yet measured with these packs).

Decode tracks how much of the expert tier stays resident, because a miss is a PCIe read on every token.
Compact is the only pack that never misses.

## The pick

**Compact + PLE-Q4 + MTP.** 11.49 GB against 13.6 GiB free leaves roughly 2 GiB for KV, the drafter's
runtime and the CUDA context — the only configuration on this card that is fully resident and therefore
compute-bound instead of PCIe-bound.

**Balanced** is the quality tier if 96.8 % matters more than speed: ~13 GiB resident and the remainder
streamed from 192 GB of DDR5. Price the decode loss by measurement, not by assumption.

**Not an option: a llama.cpp full load at any quant.** The smallest published GGUF is UD-IQ1_S at
21.27 GB, 8 GB larger than the card.

## The label is wrong by 22 B, and that drives every budget

Qwen4-35B-A3B measures **56.8 B parameters** — 113.65 GB of BF16 across the repo's safetensors, not the
35 B the name implies (sum the `?recursive=true` tree, divide by 2).

The compensation is on the KV side: 40 layers, of which only **10 are full attention** (30 linear), 2 KV
heads at head_dim 256 → fp16 KV is **20 KiB/token**, 0.62 GiB at 32k. Weights, never context, are the
binding term for this architecture — the inverse of a dense model's habit.

## 16 GB ledger, from measured components

Fixed costs (pack + drafter + graph/workspace/CUDA, ~2.3 GiB) come off the top; the rest buys expert slots
and KV. On the IQ4_XS-class tier: **1 GiB of experts = 642 slots = 6.3 % of the 10,240-slot tier**, and
**1 GiB of KV = ~199k tokens** at `--kv q4_0` (5.28 KiB/token).

| KV resident | KV GiB | slots resident | tier |
|---:|---:|---:|---:|
| 786,432 | 4.15 | 6,187 | 60 % |
| 262,144 | 1.38 | 7,925 | 77 % |
| 131,072 | 0.69 | 8,358 | 82 % |
| 32,768 | 0.17 | 8,684 | 85 % |

Those rows describe the 15.94 GiB IQ4_XS arena, which is larger than Balanced. Compact's arena is inside
the card, so its ledger collapses to "everything fits, buy KV".

## Rules that survive either pack

- Pick the quant by **expert tier size**, not by the label on the file.
- Buy expert residency before KV: a short expert cache is a throughput cliff, a short KV residency is a
  latency problem.
- Stream the PLE table from disk under 32 GB of RAM; this box has 192 GB and can pin it.
- Quote a ledger as a plan, the live start as the receipt.

## What this is not

Not a claim that the 5080 should serve. It is the target for measurement work, and the ruling in
`docs/lab-map.md` stands: the card belongs to the operator.

Sources: the `strata-engine/Qwen4-35B-A3B-Strata` README (pack sizes and agreement scores), the skill
`strata-qwen4-pack` — `references/vram-budgeting.md` for the per-card ledgers — and
`docs/vllm-5080-deploy-rollback.md` for why there is no serving lane here.
