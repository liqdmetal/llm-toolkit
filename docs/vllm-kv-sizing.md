# Picking a context window a vLLM endpoint can actually hold

A `--max-model-len` is a request to the scheduler, not a statement of capacity.
Set it too low and the server starts, serves, and silently truncates every
conversation at that ceiling — no error, no warning, one round number to notice.
Set it too high and the server refuses to start, which is the good failure.

Measured 2026-11-30 on one 32 GB card serving a 40B hybrid-attention GGUF
(Qwen3.8-40B, Q3_K, 96 layers of which 24 are full attention; head_dim 256,
4 KV heads, `--gpu-memory-utilization 0.95`):

| config | `--max-model-len` | reported KV pool | concurrency at full window |
|---|---|---|---|
| bf16 KV, util 0.90 (as found) | 65,536 | 102,300 | 1.56× |
| bf16 KV, util 0.95 | 114,688 | 117,941 | 1.03× |
| fp8 KV, util 0.95 | **217,088** | 220,211 | 1.01× |
| fp8 KV + prefix caching | 212,992 | 214,513 | 1.01× |
| fp8 KV, util 0.97 | refused at 217,088 | ceiling 214,400 | — |

Read the rows in order and the two levers separate cleanly:

- **The dtype is the real lever.** Halving KV bytes per token (bf16 → fp8) took
  the window from 114,688 to 217,088 on the same card — 1.9×, for the same
  weights. Attention KV is `2 × kv_heads × head_dim × bytes × full_attn_layers`
  per token: 96 KiB at bf16 here, 48 KiB at fp8, which matches the server's own
  arithmetic (~50 KiB/token measured).
- **Utilization stops mattering once a cap is in play.** Pushing
  `--gpu-memory-utilization` from 0.95 to 0.97 moved the pre-warmup "available"
  figure from 12.49 to 13.12 GiB and changed the *usable* KV budget not at all —
  the scheduler's post-profile ceiling stayed at 10.25 GiB and its estimated
  maximum model length actually fell (219,200 → 214,400) because the larger
  request pulled a larger activation reservation through the profile. Extra
  utilization bought headroom for nothing and cost recovery margin.

## Finding the ceiling instead of guessing it

Start once with a window above capacity on purpose. The refusal is the
measurement:

```
ValueError: To serve at least one request with the model's max seq len (233472),
(11.13 GiB KV cache is needed, which is larger than the available KV cache
memory (10.25 GiB). Based on the available memory, the estimated maximum model
length is 214400.
```

Set the window to that estimate rounded down to a multiple of 1024, restart, and
confirm the two numbers the log prints on success:

```
GPU KV cache size: 220,211 tokens, Maximum concurrency for 217,088 tokens per request: 1.01x
```

Keep `pool > window`. A concurrency of 1.01× is fine for a single agent lane —
shorter requests still batch against the same pool — but it means one request at
full length occupies everything.

## Prefix caching costs window, and is worth it

Prefix caching reuses KV blocks for a byte-identical prompt prefix. On this model
family the scheduler also switches linear-attention state to an aligned cache
mode for it (`Mamba cache mode is set to 'align' … when prefix caching is
enabled`), which raised the per-token KV cost about 2.5% — the window fell from
217,088 to 212,992 for the same pool.

Measured on a 38,260-token prompt against the same server, same weights:

| call | wall |
|---|---|
| cold (first sight of the prompt) | 18.32 s |
| warm (prefix cached) | 0.95 s |

19.3×, with an identical answer. For any multi-turn agent this is worth far more
than the 4,096 tokens it costs. Note what it does *not* fix: a volatile field at
the front of the system prompt (timestamp, session id) invalidates the cache for
every block behind it — see `comms-lane/vllm_prefix_cache_probe.py`, which
measures that cost directly.

## Deciding whether a smaller KV dtype is safe

It is tempting to treat fp8 KV as free once it starts. It is not free, and the
verdict does not transfer between stacks.

Same model, same prompts and seeds, two stacks:

| stack | bf16 KV | fp8 KV |
|---|---|---|
| IQ4_XS weights, Triton attention backend | 0/3 script-mixed at ~8.7k tokens | **2/3 script-mixed** (CJK and Cyrillic inserted into English) |
| Q3 weights, split-Q3 kernels, GDN prefill backend | 0/5 | 0/5 |

On the second stack fp8 was indistinguishable on every axis measured:

| probe | fp8 KV | bf16 KV |
|---|---|---|
| script mixing, 8,742-token prompts × 5 seeds, temp 1.0 | 0/5 | 0/5 |
| mean prompt NLL over 2,568 tokens of mixed corpus | 0.21982 | 0.22003 |
| needle, 5 passcodes at 95,683 tokens | 5/5 ordered | 5/5 ordered |
| needle, 5 passcodes at 151,481 tokens | 5/5 ordered | — |
| tool-call smoke (`get_time`) | pass | pass |

So the rule is: **re-run the probe set on the stack you are about to serve.** A
verdict from another set of weights, or another attention backend, is a rumour.

`comms-lane/vllm_kv_probe.py` runs that set and writes it to JSON; run it once per
KV dtype (restarting the server in between) and `compare` the two files. It flags
foreign-script output, a materially worse mean NLL, fewer needles retrieved, and a
lost tool call — and says so in those terms, without calling a wrong answer
"garbled".

## Reproducing

```bash
# 1. window, before you commit to it: read the refusal, set below the estimate
#    (see the log lines above), restart, then confirm what the server advertises:
python3 comms-lane/vllm_kv_probe.py info --base-url http://HOST:PORT/v1 \
    --api-key-file /path/to/key --model MODEL

# 2. per-dtype probe runs
python3 comms-lane/vllm_kv_probe.py run --base-url ... --model MODEL \
    --api-key-file /path/to/key --label bf16-kv --out kv-bf16.json
#   ... flip --kv-cache-dtype, restart, repeat with --label fp8-kv ...

# 3. the verdict
python3 comms-lane/vllm_kv_probe.py compare kv-bf16.json kv-fp8-kv.json
```

Result files record the endpoint as `redacted` unless `--keep-endpoint` is passed,
so they can be committed as evidence without publishing a host address.
