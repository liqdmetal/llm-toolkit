# vLLM on the 5080 — deploy, verify, rollback

Every command and figure below was measured on this box on 2026-11-29, not recalled.
Where something is unmeasured this document says so rather than filling the gap.

## What is actually running

Re-measured **2026-12-08**. The PID below is from that run; the argv is unchanged
from 2026-11-29.

    PID 379 (the `vllm serve` process), under wrapper PID 298
    uptime at measurement: 01:55:14
    /root/vllm-lab/bin/python /root/vllm-lab/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
      --host 127.0.0.1 --port 8000 \
      --max-model-len 2048 \
      --gpu-memory-utilization 0.55 \
      --dtype bfloat16 \
      --served-model-name qwen2.5-0.5b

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
nohup /root/vllm-lab/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.55 \
  --dtype bfloat16 \
  --served-model-name qwen2.5-0.5b >> /root/serve-baseline_restore.log 2>&1 &
```

Note: `VLLM_ATTENTION_BACKEND=TORCH_SDPA` appears in the older serve script and is
**inert** on vLLM 0.34 — the engine warns `Unknown vLLM environment variable
detected: VLLM_ATTENTION_BACKEND` and selects FLASH_ATTN anyway. Do not set it and
believe you have chosen SDPA; you have not.

## Verify (do not skip step 3)

1. **It answers.**
   `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health` → `200`

2. **It is the model and dtype you meant.**
   `curl -s http://127.0.0.1:8000/v1/models` → `id` is `qwen2.5-0.5b`, `root` is
   `Qwen/Qwen2.5-0.5B-Instruct`.

3. **The dtype was NOT silently downcast.** This is the check that matters:

   ```bash
   grep -c "Casting torch.bfloat16 to torch.float16" /root/serve-turbo.log
   ```

   The answer must be `0`. The model's `config.json` declares `torch_dtype:
   bfloat16`; passing `--dtype float16` makes vLLM cast every weight down and WARN
   on each one. Neither warning is fatal, so the endpoint answers 200 and reports
   its model name while serving fp16 — every liveness check this lab owned would
   say "fine". bf16 has 8 exponent bits (max ~3.39e38) and fp16 has 5 (max 65,504),
   so a downcast model can emit inf/NaN mid-forward.

4. **It is fast.**
   `python comms-lane/vllm_decode_rate.py --model qwen2.5-0.5b`
   Expect ~550 tok/s decode and ~0.03 s TTFT (measured: 551.7 / 0.028).

5. **It is not garbling.**
   `python comms-lane/vllm_canary.py --model qwen2.5-0.5b --concurrency 8`
   `tagged` must be 0 and `unmeasured` must be 0. A garble_rate of `None` means the
   run measured nothing — that is a broken run, not a clean one.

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
