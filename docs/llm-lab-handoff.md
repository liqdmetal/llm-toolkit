# LLM lab — handoff notes

> Historical. Kept for the measurements it recorded; the lanes, ports and
> windows have moved on. `docs/lab-map.md` is the current state.


Where this stands, what is measured, what is not. Written so someone who was not
in the room can run it and cannot accidentally believe a number that was never
measured.

Repo: `liqdmetal/llm-toolkit`, branch `feat/vllm-lab-inventory`.

---

## 1. The shape of it

Four cards, three of them ours, all serving OpenAI-compatible HTTP so any client
talks to any of them by changing a base URL.

| host | GPU | VRAM | what serves | port | state |
|---|---|---|---|---|---|
| DESKTOP-V52NF2O | RTX 5080 | 16,303 MiB | vLLM 0.34.0, Qwen2.5-0.5B-Instruct **bf16** (argv `--dtype bfloat16`); ollama is **gone** (`:11434` → `000`) | `127.0.0.1:8000` | live, health 200 |
| 203.0.113.10 (`.232`) | RTX 5090 | 32,607 MiB | vLLM 0.34.0, q40b-q3k GGUF Q3_K | `:8081` | live, **key-gated (401)** |
| 203.0.113.11 (`.124`) | RTX 3090 | 24,576 MiB | `llama-server` + ollama; **vLLM 0.34.0 now INSTALLED** in `/home/<user>/vllm-lab` (9.4 GB) but **not serving** — `:8082` not listening | `:8090`, `:11434` | live, **vLLM installed, not started** |
| 203.0.113.12 (redbox) | — | — | — | — | **down, 100% packet loss** |

There is no RTX 4060 on any reachable host. The original four-machine plan named
one; it does not exist here.

### Reaching the boxes — use the SSH aliases, not the key files

```
ssh 3090     # 203.0.113.11, root, ~/.ssh/relayos_prod
ssh 5090     # 203.0.113.10, root, ~/.ssh/gpu5090_ed25519_new
```

This is worth stating plainly because it cost real time: the key files
`~/.ssh/a3090_ed25519` and `~/.ssh/gpu5090_ed25519` are **stale and rejected**.
Every earlier note saying "ssh DENIED" was a wrong-key measurement, not a
refused host. The working keys are the ones named in `~/.ssh/config`.

---

## 2. What vLLM bought us over ollama

Ollama is a model runner. vLLM is a serving engine. We moved the 5080 from one to
the other for four reasons, each of which was measured here rather than assumed:

**Concurrency.** vLLM at c=8 gives ~3.2k aggregate tok/s and c=32 ~10.9k, with
**0 preemptions to c=128**. That is the whole point of a shared lane.

**Metrics.** Prometheus counters for `num_requests_running`,
`gpu_cache_usage_perc`, `prefix_cache_hit_rate`. The standing garble watch is
built on them — and it is how we caught a sampler that had been dead for 104
minutes while reading as a quiet window.

**Prefix caching.** This is the one real speed lever, and ollama does not expose
it. Identical 334-token prompt: stable prefix **95.8%** block hit; a timestamp at
the *front* of the system prompt **0.0%**; the same timestamp at the *back*
**88.4%**. An agent that stamps a timestamp at the top of its prompt burns ~96
percentage points of cache on every request, and it presents as "the model is
slow".

**Dtype honesty.** vLLM said in its own startup log that we were serving float16
for a bfloat16-declared model. Fixing it: **368 → 476 tok/s**.

The rule that came out of this and now lives in `docs/vllm-baseline.md`: **no
llama.cpp measurement is a vLLM baseline**, even on the same GPU. Different
batching, different KV-cache management, different allocation. Each engine gets
its own receipt.

---

## 3. Numbers that are settled

- **Decode rate must be measured by differencing two run lengths.** 32 tokens
  took 0.086 s, 256 took 0.484 s → 224 tokens in 0.398 s = **562.8 tok/s** with a
  **0.029 s** TTFT intercept. Naive tokens÷wall moves with run length (372 at 32,
  529 at 256) because fixed setup is spread over a varying denominator. This repo
  once carried both 476.3 and 285.7 for one machine because of that.
- **Greedy decode is not batch-invariant.** c=1 byte-identical; c=2/4/8/16 give 2
  distinct outputs of 8, reproduced 3/3. At the first differing position the
  candidates are **0.028–0.052 nats** apart — near-ties flipped by a changed FP
  reduction order when batch shape selects a different kernel. So "the output
  differs from last run" at c>1 is **expected**, not a fault.
- **Garble** is judged on structural signatures — U+FFFD, template tokens in
  output, mid-word Latin/Cyrillic splice, degenerate runs, flat/non-finite
  logprobs — never on "it differs from last time".
- **The server-flag sweep is a measured null.** Baseline spread 283–326 tok/s
  with every flag inside it. Do not re-run it.
- **Per-process VRAM is unmeasurable on this box.** `nvidia-smi` reports `[N/A]`
  from both Windows and WSL.

### One number I will not defend

The record says **551.7 tok/s** on the 5080. Currently I measure **~410–425** on
the same card, argv, dtype and FLASH_ATTN, at 2,842 MHz and 156 W of 360 W — no
thermal or power limit. Neither figure has been banked as a regression or an
improvement. Treat ~420 as the working number and 551.7 as unverified until
someone runs them side by side.

---

## 4. Traps that will bite you

**WSL kills the distro when the last launching shell exits**, and vLLM with it.
`wsl -l --running` says "no running distributions" and the server log is empty.
The endpoint needs a keepalive shell; without one it dies the moment your command
returns.

**`/dev/shm` resets to 2.9 G on every WSL start** and the remount needs `-u root`.
On 2.9 G decode measured **341 tok/s** vs **421** on 12 G. Remount it every time:

```bash
wsl -d Ubuntu-24.04 -u root -- mount -o remount,size=12G /dev/shm
```

**There are zero `vllm` systemd units.** Nothing restarts it. A crash leaves the
endpoint down until a human notices. This is the top outstanding gap.

**`--runs 1` cannot measure drift.** The canary used to print "greedy drift: none"
from a set holding one element — true by construction, zero comparisons. It now
says `NOT COMPUTABLE` and tells you to pass `--runs 2`.

---

## 5. The tools

All under `comms-lane/`, all run with
`C:/Users/<user>/AppData/Local/Programs/Python/Python312/python.exe`.

| tool | what it answers |
|---|---|
| `vllm_canary.py` | is the output garbling? `--concurrency 8 --jsonl <file>` |
| `vllm_metrics_history.py` | is it restarting? catches `counter_reset` between samples |
| `vllm_decode_rate.py` | how fast, by the delta method so TTFT cancels |
| `vllm_prefix_cache_probe.py` | is a volatile field costing you cache? |
| `vllm_batch_invariance.py` | does a given shape reproduce byte-identically? |
| `vllm_baseline.py` | full receipt: TTFT, tokens, throughput, residency, power/temp |
| `serve_config_audit.py` | is a server flag actually honoured, or silently ignored? |
| `shape.py` | shape a task before spending frontier tokens (`--usage` shows the cost) |
| `fleet_probe.py` | which lanes are alive right now |
| `nous_ab.py` | A/B two routes |

`serve_config_audit.py` exists because of a specific class: a flag the engine
silently ignores. `VLLM_ATTENTION_BACKEND=TORCH_SDPA` is **inert** on 0.34 — the
engine warns "Unknown vLLM environment variable" and picks FLASH_ATTN anyway. A
serve script that sets it has asked for one backend and been served another.

---

## 6. Starting the 5080 by hand

Deploy, verify and rollback are in `docs/vllm-5080-deploy-rollback.md`. The short
version:

```bash
# 1. keep the distro alive, or the server dies with your shell
wsl -d Ubuntu-24.04 -u root -- mount -o remount,size=12G /dev/shm

# 2. serve (exact argv is in the doc; do not paraphrase it)
wsl -d Ubuntu-24.04 -u root -- /root/vllm-lab/bin/vllm serve \
  Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 --gpu-memory-utilization 0.55 \
  --dtype bfloat16 --served-model-name qwen2.5-0.5b

# 3. verify
curl -s http://127.0.0.1:8000/health
```

`--dtype bfloat16` is not decoration: the model declares bfloat16 and float16
costs real throughput plus cast warnings.

---

## 7. What is NOT done

Stated so nobody inherits a false impression:

- **No supervisor.** Highest-value remaining work: a Scheduled Task that runs the
  keepalive and restarts vLLM on crash.
- **3090 has no vLLM at all** — not even `pip`. Re-measured 2026-12-08:
  `ssh 3090 '/usr/bin/python3 -c "import vllm"'` → `ModuleNotFoundError: No module
  named 'vllm'`, and nothing listens on `:8082`. So the 11-29 inventory row that
  called `vllm-qwen38-graph.service` DEPLOYED describes a unit that is no longer
  there. It has ~21 GB free VRAM and SELinux is Enforcing, so this is an install,
  not a restart. Its ollama is CPU inference (`size_vram` 270 MB against a 19.4 GB
  model), so that lane is not using the card.
- **5090 has 3.2 GB of disk free** (96% full) and its worker runs
  `--disable-prefix-caching` with `compilation-config mode 0` — both measured
  levers left off.
- **No API key or TLS** on the 5080. It binds loopback, which is fine; moving it
  off loopback needs both.
- **The 5080 is the user's gaming card.** It must never be taken without asking,
  and the 5090 must never be interrupted while `llama-5090` serves.

---

## 8. The one habit that matters

Every defect this lane found was the same shape: **a surface reporting a number it
did not have.** A canary printing "no drift" from zero comparisons. A recorder
dead for 104 minutes reading as a quiet window. A shaper computing `expansion_x`
on every call and the CLI discarding it. A status word covering four opposite
causes.

So: when a tool says **0**, ask whether that is *probed, found nothing* or *never
probed*. They are different facts with opposite remedies, and collapsing them is
the most expensive mistake in this repo.
