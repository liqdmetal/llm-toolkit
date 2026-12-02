# llm-toolkit

Two things that grew in the same repo: a serving lab for local models, and a
client that falls back to free remote portals. `docs/lab-map.md` is the current
state of the lab; `docs/lorca-wiring.md` is how each lane is wired into Lorca and
Hermes.

## The lab, today

| | RTX 5090, 32 GB | RTX 3090, 24 GB |
|---|---|---|
| model | 27B, int4 W4A16 | 27B, int4 W4A16 |
| window | 262,144 | 262,144 |
| KV dtype | nvfp4 | int4 |
| pool | 587,202 tokens | 279,240 tokens |
| decode | 54.1 tok/s (c1), 419.5 (c8) | 51.4 tok/s (c1), 178.5 (c8) |

Both run vLLM with the reasoning parser and the tool-call parser on, so
reasoning arrives in its own field and tool calls come back structured. The
5090 additionally passes `enable_thinking: false` in its chat-template kwargs,
so it answers without deliberating unless the caller asks. The 27B is a hybrid
(16 of 64 layers are full attention), which is why a quarter-million window fits
on a 24 GB card.

The operator box (RTX 5080, Windows) runs no model. It hosts Hermes, Lorca, the
MCP bridges, and OpenDecider on CPU.

## Tools

- `bench/gguf_geometry.py` — window and KV cost from a GGUF header, no download.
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
