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

## The pick, now measured

Both packs were run on this card. `Balanced` is unusable here and `Compact` is fast:

| pack | VRAM | decode (512 tok) | prefill (3,027 tok) | power |
|---|---:|---:|---:|---:|
| Balanced 22.64 GB | 15.6 GiB | **2.08 tok/s** | 5.8 tok/s | 87 W |
| **Compact 11.49 GB** | 12.5 GiB | **85.0 tok/s** | **2,183 tok/s** | 204 W |

41x decode and 376x prefill, for 7.5 points of next-word agreement. The pick is **Compact + PLE-Q4 + MTP**.

The engine's own log explains Balanced without any guessing:

```
q4lite tier: 10594 of 18640 MiB of experts on the card (50.5 % of the experts), the rest in pinned RAM
experts: 5172 in VRAM (10.35 GiB), 5068 in pinned host memory (7.86 GiB)
PLE table lock failed (VirtualLock stopped at 10240 of 10986 MiB (error 1455)): touching its pages instead
PLE table: the lock in RAM failed (): reading rows from the drive
prefill chunk 512 -> 256 (the model does not fit the card's 14917 MiB free memory)
```

Half the experts miss, and the 11.5 GB lookup table could not be locked, so its rows came off the drive.
The tell from outside was **100 % GPU utilisation at 87 W** — a card spinning on memory, not computing.
Compact's 204 W at 97 % is what real work looks like.

The arithmetic behind it: this box has **31.5 GB of RAM**, and 22.64 + 11.52 = 34.2 GB, so Balanced
cannot hold its pack and its table at once. Compact is 11.49 + 11.52 = 23.0 GB, which fits with room for
Windows.

Compact costs 89.3 % next-word agreement instead of 96.8 %. On a 16 GB card with 31.5 GB of RAM that is
the whole trade, and it is not close.

## Basalt wins on this card: Gemma 4 26B-A4B NVFP4

Basalt (v0.7.2, Windows x64, sm_120) plans its own weight placement instead of taking a fixed pack, and
on the same card it is both faster and better quantised:

| engine + model | decode | prefill | placement | quality |
|---|---:|---:|---|---|
| Strata Qwen4 Compact 11.49 GB | 85 tok/s | 2,183 tok/s | all resident | 89.3 % next-word |
| **Basalt Gemma 4 26B-A4B NVFP4-F8 18.4 GB** | **180–195 tok/s** | **6,551–7,317 tok/s** | 11.1 GiB CUDA + 4.9 GiB RAM | full NVFP4 experts, FP8 attn |

Its own planner reported `ram-experts=3.8GB pool=15`, then `placed cuda0 11.1GiB / ram 4.9GiB`, and at
runtime `hit=99.2% pcie=0.0%` — the expert cache holds essentially everything that matters, so the spill
costs nothing measurable. `acc=49% dl=3.3 spec=7` is its speculative decoder earning its keep.

The 18.4 GB file is *larger* than the 16 GB card and still wins, because what matters is the active set:
4 B of 26 B in a 128-expert top-8 MoE, not the file size. That is the inverse of the dense rule in the
table above, and the reason "does it fit" is the wrong question for MoE weights.

Two caveats measured, not assumed: the first request pays ~2.4 s of graph capture and reads as 38 tok/s
if you time it, and the default thinking budget (128 tokens) can spend the whole output cap before it
answers — set `reasoning_budget_tokens` or raise the cap for real work.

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
- Stream the PLE table from disk under 32 GB of RAM; this box has **31.5 GB**, which is why it streams.
- Quote a ledger as a plan, the live start as the receipt.

## What this is not

Not a claim that the 5080 should serve. It is the target for measurement work, and the ruling in
`docs/lab-map.md` stands: the card belongs to the operator.

Sources: the `strata-engine/Qwen4-35B-A3B-Strata` README (pack sizes and agreement scores), the skill
`strata-qwen4-pack` — `references/vram-budgeting.md` for the per-card ledgers — and
`docs/vllm-5080-deploy-rollback.md` for why there is no serving lane here.
