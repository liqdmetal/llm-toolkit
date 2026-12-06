# Qwen4 in the lab stack: three lanes, one model

2026-12-06. Same weights family everywhere (`Qwen4-35B-A3B`, 40 layers, 256 experts,
8 active, 3B active). What differs is the window each card can hold with the expert
tier fully resident — and that is what should decide routing, not model size.

## The lanes as measured

| lane | host / card | context | decode | prefill | experts resident | role |
|---|---|---|---|---|---|---|
| `qwen4_1m` | 5090, 32 GB, sm_120 | **1,048,576** (native — the model is trained at 1M) | 235 tok/s (Q4_K_XL) / 280-313 (IQ4_XS) | **4,120-5,070 tok/s** | **10,240 / 10,240** | deep: whole-repo or book ingestion, long agent transcripts, 200k-1M one-shots |
| `qwen4` | 3090, 24 GB, sm_86 | 262,144 | 178-184 tok/s | 2,610-2,960 tok/s | 10,182 / 10,240 | work: default long-context agent turns, 32k-200k |
| `vex` | 5080, 16 GB | 32,768 | varies | varies | n/a (dense 35B) | fast: routing, classification, short tool calls; leaves the card free for gaming |

**1M is native, not extrapolated.** Qwen4-35B-A3B is trained at 1,048,576 — the GGUF
carries `qwen4exp.context_length = 1048576` and Qwen's card says "Context Length:
1,048,576 natively". The engine still prints `--max-context 1048576 is past the
model's trained context of 262144`, and that warning is a **defaults artifact, not a
model limit**: `generate.cpp` reads `rope.scaling.original_context_length` from the
file (this GGUF has no such key) and otherwise keeps the compiled default
`RopeScaling::orig_ctx = 262144` (`rope_scaling.hpp:63`). No RoPE scaling is needed at
1M (rope theta 1e7, hybrid linear attention + 2048-token indexer budget are what buy
the window); pass `--yarn-orig-ctx 1048576` if you want the warning to say 1M instead.

Q4_K_XL at 262,144 measures **321 tok/s** (K-quants hit the fast prompt kernels that
IQ4_XS skips); at 1M with KV streamed it is 235 tok/s.

### Two lessons from making 1M fit with Q4_K_XL

1. The expert arena is a **host-RAM** buffer, not VRAM. Q4_K_XL's is 19.92 GiB against
   IQ4_XS's 16.25. With the PLE table `--ple-io ram` (11.5 GiB mlocked) the box has
   nothing left: the engine waits 20 s for the arena, then the OOM killer takes it —
   the 5090 went unresponsive for ~20 minutes with load 60. `--ple-io direct` (PLE
   streamed from SSD) frees the 11.5 GiB and is mandatory for this pack.
2. At 1M, Q4_K_XL's VRAM needs exceed the card by ~0.44 GiB, so `--kv-resident 786432`
   (¾ of the window in VRAM, whole KV in pinned RAM) is what makes 1,048,576 fit:
   31.3 GB VRAM, 29/30 GB RAM. Without it: `allocate` fails or the tier spills.

5090 depth bench (q4_0 KV, needle at 60% depth):
262k -> 51.7 s TTFT (5,070 tok/s), 524k -> 110.1 s (4,760 tok/s), **900k -> 218.4 s
(4,120 tok/s), recall OK at all three**.

3090 depth bench (same config, 262k window): 0.9/3.0/11.4/43.2/92.0 s at
1k/8k/32k/128k/240k, recall OK at every depth.

## Routing rules

1. **Size the task before naming a model.** <32k -> `vex` (no lab card burns);
   32k-200k -> `qwen4` (3090); >200k -> `qwen4_1m` (5090). Overflow only upward.
2. **Prefill is the bill.** 1M costs ~218 s to first token, 262k ~52 s, 32k ~3 s.
   Pin a session to its lane; bouncing between lanes pays the prefill twice.
3. **Concurrency is two.** Both lab lanes are `np=1`. Two long jobs run in
   parallel (one per card); a third queues.
4. **The 5090 at 1M has no RAM left** (30 GB box, PLE table 11.5 GB, `available 0`).
   Do not co-host ollama or anything else that wants host memory on that box while
   the 1M lane is up.
5. **Fallback chain:** `qwen4_1m` -> `qwen4` (3090, reached through an SSH
   local-forward at 127.0.0.1:18451 because that box drops every port but 22 and
   `a3090` has no sudo) -> `vex` (5080, always local).
6. **Prefer K-quants when a bigger one fits.** The fork's fast prompt kernels are
   written for Q4_K/Q5_K; IQ4_XS goes through the native IQ path.

## What each lane displaces

- **5090:** the `q27b-ultra-q6` vLLM lane (:8081) is stopped while Qwen4 holds the
  card. Restore with `/home/restore-vllm-5090.sh` (it reads `/root/.vllm-lane.env`).
  q27b stays the tool-calling/JSON lane if Qwen4 disappoints there.
- **3090:** the 27B int4 vLLM lane and its watchdog are stopped; `ollama` on :8090
  and the STT on :8091 still hold ~8 GB and survive only because Qwen4's expert
  tier fits around them.
- **5080:** unchanged. `vex` keeps 13.5 GB and 32k; nothing about Qwen4 touches it.

## Precision ceiling (why 1M is the constraint, not the card)

Sparing at 1M on the 5090: `31.84 usable - 28.60 measured = 3.24 GiB`.

| quant | bpw | experts | delta vs IQ4_XS | 262k | 512k | 1M |
|---|---|---|---|---|---|---|
| IQ4_XS (current) | 4.33 | 16.2 GiB | — | 24.7 | 26.0 | **28.6 ok** |
| UD-Q4_K_XL | 4.90 | 18.4 GiB | +2.1 | 26.9 | 28.2 | **30.7 ok (1.1 spare)** |
| IQ5_XS | 5.00 | 18.8 GiB | +2.5 | 27.2 | 28.5 | 31.1 (0.7 spare, no margin) |
| Q5_K_S | 5.50 | 20.6 GiB | +4.4 | 29.1 | 30.4 | 33.0 **NO** |
| Q5_K_M | 5.70 | 21.4 GiB | +5.1 | 29.9 | 31.2 (edge) | 33.7 **NO** |
| Q6_K | 6.56 | 24.6 GiB | +8.3 | 33.1 **NO** | 34.4 **NO** | 37.0 **NO** |

So: **5-bit needs a window of 512k or less; 6-bit does not fit at any window on a
32 GB card.** At 1M the best available step is `UD-Q4_K_XL`, which the repo already
publishes (+2.1 GiB, and it is a K-quant, so it also hits the faster prompt path).

The repo ships only IQ4_XS, Q2_K_XL, Q4_K_M and Q4_K_XL — no 5- or 6-bit exists to
download. Going above 4.9 bpw means quantizing from the source weights ourselves.

## Configuration

Hermes providers (both verified in the picker):

| provider | api | model | context |
|---|---|---|---|
| `qwen4` | `http://127.0.0.1:18451/v1` (SSH forward -> 3090) | `qwen4-35b-a3b-uncensored` | 262,144 |
| `qwen4_1m` | `http://192.168.1.232:18451/v1` (5090, port opened in firewalld) | `qwen4-35b-a3b-1m-q4kxl` | 1,048,576 |

Fleet lanes: `qwen4-3090-262k`, `qwen4-5090-1m`.

## Open gaps

- A learned expert profile would move the 3090's 10,182 to 10,240 and is the only
  remaining decode lever there.
- cvec projection works only on the Strata fork; stock llama.cpp ignores it.
- The fork is third-party; stock `llama-server` b13004 stays installed as the
  escape hatch (196,608 ctx, 97 tok/s, no cvec).
- 1M prefill is 218 s. If that ever becomes the bottleneck, the answer is prompt
  caching at the server, not a bigger card.
