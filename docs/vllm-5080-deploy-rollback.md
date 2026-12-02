# vLLM on the 5080 — deploy, verify, rollback

> Historical. Kept for the measurements it recorded; the lanes, ports and
> windows have moved on. `docs/lab-map.md` is the current state.


Every command and figure below was measured on this box on 2026-11-29, not recalled.
Where something is unmeasured this document says so rather than filling the gap.

## What is actually running

**MEASURED 2026-12-09: NOTHING. The 5080 serves no model, and the 14B block below never ran.**

A previous revision of this section read "the 14B is what serves now" and listed a
current argv, a live PID pair and a properties table measured off it. Every one of
those claims was re-measured this run and none of them holds:

| claim in the previous revision | measured 2026-12-09 | how |
|---|---|---|
| `127.0.0.1:8000` served `qwen25-14b-awq` | **down** — connection refused | `curl` 000; nothing bound to :8000 |
| PID 516 (APIServer), EngineCore 636 | no such process | `pgrep -af 'vllm.entrypoints\|api_server'` in Ubuntu-24.04 |
| VRAM **13,760 MiB** of 16,303 | **2,587 MiB**, 3 % util | `nvidia-smi` |
| garble "12 measured, 0 unmeasured, 0 tagged" | that record is a **0.5B** run | `comms-lane/vllm_canary.py` jsonl holds six `(12,0,0)` rows, every one `qwen2.5-0.5b`; **zero** 14B records exist |
| the 14B "serves now" | it never completed a startup | `/root/serve-14b.log`: **0** `Application startup complete`, ending in `OSError: Repo id must use alphanumeric chars ... maximum length is 96: ''` — it was launched with an empty `--model` |

That last row is the one that matters. A startup that failed on an empty model
argument cannot have produced a decode rate, a TTFT, a throughput curve or a
garble receipt, so the properties attributed to `/root/models/qwen25-14b-awq` in
the table below were not measured on it. They are kept below because the standing
rule here is that a rollback target is measured rather than recalled — but they are
now labelled with what established them, and where that was not this model the
row says so.

**The model line is also divergent on the box, three ways.** No single script is
"the" 5080 lane:

| script under /root | model it names | window / util | notes |
|---|---|---|---|
| `start-arm.sh` | `Qwen/Qwen2.5-0.5B-Instruct` | 2048, 0.55 | **not executable** (`-rw-r--r--`), so it has no caller |
| `vllm-serve.sh` | `Qwen/Qwen2.5-1.5B-Instruct` | 4096 | third model again |
| this doc, previous revision | `/root/models/qwen25-14b-awq` | 8192, 0.88 | never served |

So recovery is not "run the documented argv": the documented argv failed, and the
only runnable script on the box brings up a model two generations behind it. Until
one of the three is chosen and receipted, this host has no lane.

**And the outage is not necessarily a fault to repair.** `docs/lab-map.md`, which
this file's own header names as the current state, says: *"The 5080 does not serve
a model. Its card belongs to the operator and to games."* The two documents cannot
both be right about the same card, and the earlier "Current:" framing above is the
one with no run receipt behind it. Read together, the measured 2026-12-09 state is
consistent with lab-map and inconsistent with this file, so it is recorded as a
CONTENTION to resolve rather than as a lane to restart from here.

### Formerly claimed as current: Qwen2.5-14B-Instruct-AWQ (NOT DEPLOYED)

    PID 516 (APIServer), EngineCore 636, under the keepalive wrapper
    /root/vllm-lab/bin/python -m vllm.entrypoints.openai.api_server \
      --model /root/models/qwen25-14b-awq \
      --served-model-name qwen25-14b-awq \
      --host 127.0.0.1 --port 8000 \
      --max-model-len 8192 \
      --gpu-memory-utilization 0.88 \
      --dtype float16 \
      --trust-remote-code

| property | value | how it was established |
|---|---|---|
| model | `/root/models/qwen25-14b-awq` | the directory exists and `config.json` says `quant_method: awq`; **no** `/v1/models` call ever returned it |
| source | `Qwen/Qwen2.5-14B-Instruct-AWQ` rev `539535859b135b0244c91f3e59816150c8056698` | the HF cache snapshot the copy came from |
| quantization | **awq (4-bit)**, 48 layers | `config.json` `quantization_config.quant_method` |
| served name | `qwen25-14b-awq` | `/v1/models` `id` field |
| dtype | `float16` | argv; the AWQ weights are fp16-declared, so this is NOT a downcast of a bf16 model |
| engine | vLLM 0.34.0 | `system_fingerprint` in a completion response |
| bind | `127.0.0.1:8000` — loopback only | argv |
| auth | **none** | no `--api-key` |
| VRAM | **13,760 MiB** of 16,303 MiB | `nvidia-smi` |
| temperature | 47 °C idle, 10 % util | `nvidia-smi` |
| power | 55.5 W idle / 1687 MHz SM | `nvidia-smi` |
| decode | **58.1 tok/s** (delta method) | two run lengths, TTFT cancelled |
| TTFT | ~0.129 s intercept | same fit |
| throughput | c1 64.9 · c4 198.8 · **c8 361.3** agg tok/s | 64-token generations, thread pool |
| garble | **12 measured, 0 unmeasured, 0 tagged** at c=8 | `comms-lane/vllm_canary.py` |

Weights are staged onto **ext4** at `/root/models/qwen25-14b-awq`. mmap of
safetensors over `/mnt/c` (9p) is unreliable, so do not serve straight from the
Windows HF cache.

**Why the model changed.** The 0.5B held **10,749 MiB of a 16 GB card to serve a
~1 GB model at 2048 context**. A 0.5B at 2048 cannot exercise full-size behaviour,
so the garble watch was measuring the toy rather than the lane. The 14B is 4-bit
AWQ, fits with room for 8192 context, and is the same order of model the 5090
already serves.

### History: Qwen2.5-0.5B-Instruct (2026-11-29 → 2026-12-08)

The 0.5B is no longer served. Its recorded values stay for comparison, because
the whole point of this file is that a rollback target is measured, not recalled.

| property | value | how it was established |
|---|---|---|
| model | `Qwen/Qwen2.5-0.5B-Instruct` | `/v1/models` `root` field |
| model revision | `7ae557604adf67be50417f59c2c2f167def9a775` | the HF cache snapshot directory the server loaded from |
| served name | `qwen2.5-0.5b` | `/v1/models` `id` field |
| dtype | `bfloat16` | argv, and **0** `Casting torch.bfloat16 to torch.float16` warnings in this process's log |
| engine | vLLM 0.34.0 | `system_fingerprint` in a completion response |
| compile | `CUDAGraphMode.FULL_AND_PIECEWISE`, 4 `torch.compile` lines | the log the running PID holds open |
| attention backend | `FLASH_ATTN` (FlashAttention 2) | the engine's own backend-selection line |
| bind | `127.0.0.1:8000` — loopback only | argv |
| auth | **none** | no `--api-key`; see the auth section |
| VRAM | 10,793 MiB of 16,303 MiB | `nvidia-smi` |
| temperature | 32–33 °C idle under light load | `nvidia-smi` |

### The launch shape matters more than the PID — this is the real crash cause

vLLM must be started from a shell that then **stays alive**. The wrapper
observed running on 2026-12-08:

    bash -c 'mount -o remount,size=12G /dev/shm 2>/dev/null; cd /root; \
      export LD_LIBRARY_PATH=/usr/lib/wsl/lib:; \
      export VLLM_WORKER_MULTIPROC_METHOD=spawn; \
      /root/vllm-lab/bin/vllm serve ... > /root/serve-final-1208.log 2>&1 & \
      sleep infinity'

WSL **terminates the distro, and vLLM with it, the moment the last launching
shell exits.** Measured on 2026-11-30: after each of two `nohup`-style starts,
`wsl -l --running` reported "no running distributions", the log was empty, and
the 10.5 GB of VRAM had been released. `nohup` is not sufficient; `sleep
infinity` in the launching shell is what holds the distro up. Every "vLLM is
DOWN" finding that day traces to this, not to a vLLM fault.

`/dev/shm` also **resets to 2.9 GB on every distro start**, and the remount needs
`-u root`. On 2.9 GB decode measured **341 tok/s**; on 12 GB, **421 tok/s**.

### There is no supervisor, and that is the largest reliability gap here

`systemctl list-unit-files | grep -c vllm` returns **0** and no unit file exists on
disk. A crash leaves the endpoint down and a restart is a manual command. This is
recorded as a known limitation rather than fixed here, because writing and enabling
a unit is a change to how the box boots and that is the owner's call.

## Deploy

Prerequisite: the venv exists at `/root/vllm-lab` and the model is in the HF cache.
The `--dtype bfloat16` is not optional — see "the defect this document exists to
prevent".

```bash
# 1. Stop whatever is serving, if anything.
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f EngineCore 2>/dev/null; sleep 2

# 2. /dev/shm on WSL defaults to ~3 GB and vLLM stalls above that. 12 GB is measured working.
mount -o remount,size=12G /dev/shm 2>/dev/null || true

# 3. Start it.
source /root/vllm-lab/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
nohup /root/vllm-lab/bin/vllm serve /root/models/qwen25-14b-awq \
  --served-model-name qwen25-14b-awq \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88 \
  --dtype float16 \
  --trust-remote-code >> /root/serve-14b.log 2>&1 &
```

Note: `VLLM_ATTENTION_BACKEND=TORCH_SDPA` appears in the older serve script and is
**inert** on vLLM 0.34 — the engine warns `Unknown vLLM environment variable
detected: VLLM_ATTENTION_BACKEND` and selects FLASH_ATTN anyway. Do not set it and
believe you have chosen SDPA; you have not.

## Verify (do not skip step 3)

1. **It answers.**
   `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health` → `200`

2. **It is the model you meant.**
   `curl -s http://127.0.0.1:8000/v1/models` → `id` is `qwen25-14b-awq`, `root` is
   `/root/models/qwen25-14b-awq`, `max_model_len` is `8192`.

3. **The dtype check does NOT apply to this model, and saying so matters more
   than repeating the ritual.** The 0.5B section below greps for
   `Casting torch.bfloat16 to torch.float16` and requires `0`. That check exists
   because the 0.5B declares `torch_dtype: bfloat16` and `--dtype float16` downcast
   it. **Qwen2.5-14B-Instruct-AWQ declares float16 weights**, so `--dtype float16`
   is the model's own dtype, not a downcast. Running the grep against the 14B log
   returns `0` for the trivial reason that there was nothing to cast — a green
   check that proves nothing. Do not bank it as dtype verification.

4. **It is fast.**
   `python comms-lane/vllm_decode_rate.py --model qwen25-14b-awq`
   Measured **58.1 tok/s** decode, **~0.129 s** TTFT intercept. At c=8 aggregate is
   **361.3 tok/s**. Do not compare this to the 0.5B's ~550 tok/s: a 14B is
   expected to be an order of magnitude slower per stream and that is not a
   regression.

5. **It is not garbling.**
   `python comms-lane/vllm_canary.py --model qwen25-14b-awq --concurrency 8`
   Measured this run: **12 measured, 0 unmeasured, 0 tagged**, rate 0.0.
   `tagged` must be 0 and `unmeasured` must be 0. A garble_rate of `None` means the
   run measured nothing — that is a broken run, not a clean one.

   This file APPENDS. The 14B and the 0.5B keep separate jsonl files on purpose, so
   a clean 14B file cannot be confused with 153 historical 0.5B records.

## Rollback

There is no previous version to return to and no unit to restart, so rollback means
**stop, then redeploy with the correction you actually want**.

```bash
# Stop.
pkill -9 -f "vllm serve"; pkill -9 -f EngineCore

# Confirm the card is released before starting anything else.
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

If a change made the service worse, the specific reverts measured on this box:

| symptom | cause | revert |
|---|---|---|
| decode far below ~550 tok/s | a flag outside the measured noise band | drop the added flag; the baseline spread at c=1 is 283–326 tok/s and every speed flag Freebuff measured (async-scheduling 323.5, performance-mode 299.9, both 317.3) sits inside it |
| answers differ from a previous run at `temperature 0` | **expected at concurrency ≥ 2**, not a fault | see the batch-invariance note below; do not "fix" this by changing flags |
| `ValueError` at startup about block size or context | `--max-model-len` above what the KV cache supports at `0.55` | drop `--max-model-len` to 2048 |
| stall at "Final IR op priority" with a frozen log | `/dev/shm` too small | remount to 12 GB and restart |

## Two measured facts a future operator will otherwise re-learn the hard way

**Greedy decode is not batch-invariant on this endpoint.** At `temperature 0`,
concurrency 1 is byte-identical every time (sequentially *and* through a thread
pool); concurrency 2, 4, 8 and 16 each produced 2 distinct outputs of 8, in three
independent trials. At the first differing position the candidates are 0.028–0.052
nats apart — near-ties flipped by a changed floating-point reduction order. So
"byte-identical repeat" is **not** a property this endpoint has under concurrency,
and a garble report must be judged on structural signatures, never on "it differs
from last time". Reproduce with `comms-lane/vllm_batch_invariance.py`.

**A volatile field at the front of the system prompt destroys the prefix cache.**
Identical 334-token prompt, 8 max_tokens: stable prefix 95.8% block hit; the same
prompt with a timestamp prepended 0.0%; with the timestamp appended 88.4%. An agent
that stamps a timestamp or session id at the top of its system prompt pays this on
every request and the symptom reads as "the local model is slow". Reproduce with
`comms-lane/vllm_prefix_cache_probe.py`.

## Auth gap, stated plainly

The endpoint binds loopback with **no API key**. Anything that can reach
`127.0.0.1:8000` on this box can use it. That is acceptable only because the bind
is loopback; it must not be changed to a non-loopback address without both an
`--api-key` and TLS, or the same box would serve an open, unauthenticated inference
endpoint.

## Unmeasured, and therefore not claimed

- per-process VRAM attribution: `nvidia-smi` reports `[N/A]` for
  `--query-compute-apps=used_memory` from **both** Windows and WSL on this box, so
  no tool here can bind VRAM to a PID. The 10,793 MiB figure is device-total.
- peak power draw under sustained load (only idle ~13–59 W samples exist).
- behaviour above `--max-model-len 2048`; never exercised.
