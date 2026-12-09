# llm-toolkit

Two things that grew in the same repo: a serving lab for local models, and a
client that falls back to free remote portals. `docs/lab-map.md` is the current
state of the lab; `docs/lorca-wiring.md` is how each lane is wired into Lorca and
Hermes.

## The lab, today

| | RTX 5090, 32 GB | RTX 3090, 24 GB |
|---|---|---|
| model | Qwen4-35B-A3B (MoE, ~3B active), UD-Q4_K_XL | Qwen4-35B-A3B, UD-IQ4_XS |
| window | **1,048,576** | 262,144 |
| KV | 4-bit, 5.28 KiB/token, 786,432 cells resident | 4-bit |
| decode | 783 tok/s at 1.5k prompt, 308 at 85k | 178–184 tok/s |
| experts resident | 10,240 / 10,240 | 10,182 / 10,240 |

The 5090 keeps the whole expert tier resident, so a million-token window costs KV
residency rather than experts; `docs/qwen4-labstack.md` has the arithmetic and
`docs/qwen4-1m-5090-writeup.md` the measurements. An IQ4_XS abliterated build of the
same model serves the same window in 26,517 MiB, leaving 4.8 GB spare.

The previous generation — a 27B hybrid at 262,144 under vLLM with nvfp4 KV — is retired.
Its measurements remain in `docs/vllm-*` and `docs/bench-plan.md`.

The operator box (RTX 5080, 16 GB, Windows) now *serves* as well as operates: `vllm 0.35.0` runs on
sm_120 inside WSL2 (torch 2.14+cu130), so the 5080 is a usable engine-test lane alongside its day job
hosting Hermes, Lorca, the MCP bridges and OpenDecider on CPU. `perf/` is the measurement toolkit that
established this, and `docs/roofline-5080.md` is what it found — the card's effective decode bandwidth is
425 GB/s against a 960 GB/s spec sheet, so any capacity claim built on the spec sheet is 2.3x optimistic.

## Tools

- `bench/gguf_geometry.py` — window, KV cost, weight quant and bits per weight from a GGUF header, no download.
- `bench/scorecard.py` — one KPI table (decode, TTFT, tok/J, needle, tools, Rosetta, VRAM) across bench runs.
- `bench/needle.py` — retrieval at depth, reported against the API's own token count.
- `bench/ppl_kl.py` — perplexity and KL across two stacks on one corpus.
- `bench/suite_runner.py` — instruction-following and knowledge suites.
- `deploy/vllm-hybrid-serve.sh` — the boot script both lanes derive from.
- `deploy/README.md` — the five ways a hybrid GGUF fails to serve, and the fix.
- `comms-lane/` — older serving probes from the Ollama era: batch invariance, a
  garble canary, prefix-cache placement, KV-dtype preflight. The measurements are
  still useful; the lane rosters in those files are historical.
- `llm_client.py` — the original client: local first, then free Nous Portal and
  OpenRouter fallbacks. See `docs/auth-wiring.md`.

## Docs

- `docs/lab-map.md` — what runs where, ports, windows, clients. Start here.
- `docs/qwen4-labstack.md` — the Qwen4 lanes: windows, ports, models, and why the
  1M warning is a defaults artifact.
- `docs/qwen4-1m-5090-writeup.md` — how the million-token window was measured.
- `docs/qwen4-bench-results.md` — per-suite results and what each setting cost.
- `docs/hf-post-qwen4-1m.md` — the public write-up shipped with the pack release.
- `docs/lorca-wiring.md` — wiring a lane into Lorca and Hermes, with the traps.
- `docs/vllm-kv-sizing.md` — how to find a window a server will actually accept.
- `docs/bench-plan.md` — the screen and the suites, and what they cost.
- `docs/vllm-baseline.md`, `docs/vllm-lab-inventory.md`,
  `docs/llm-lab-handoff.md`, `docs/vllm-5080-deploy-rollback.md` — historical.
  Kept for the measurements; the rosters and ports in them have moved on.

No live secrets here. Host addresses are placeholders; the real ones belong in
client config, not in a repo.

## The client

```bash
python3 llm_client.py        # status report
```

```python
import llm_client
llm_client.chat(messages=[{"role": "user", "content": "Say OK"}], prefer_local=True)
```

It reads credentials at runtime from the Hermes store or environment; nothing is
committed. `docs/auth-wiring.md` lists the sources.

## License

MIT. See `LICENSE`.
