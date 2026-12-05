# Comms-lane routing policy — llm-toolkit

> **Superseded 2026-12-01.** Both serving lanes are vLLM now: the 5090 and the
> 3090, each at a 262,144 window, reached through `docs/lab-map.md`. The Ollama
> daemons and the llama.cpp servers this file measures are retired, and the
> shaping ladder's Ollama rungs no longer answer. Everything below is a
> measurement record of that earlier fleet, kept because the method and the
> mistakes it documents are still worth reading. Do not route work from the
> roster tables.


Pipeline: user/ops prompt -> `shape.py` (the shaping ladder in `shape.py`'s
`SHAPE_LADDER`: rung 1 `qwen3.5:27b` on the 3090 at 203.0.113.11:11434 — the
same local box the Rosetta review finisher uses — then rung 2 the desktop's
`qwen2.5:0.5b`) -> codebuff -> frontier model (claude-haiku-5.5 / gpt-6-luna-pro).

## Route rules (precedence top-down)

| Prompt class | Route |
|---|---|
| Reasoning-heavy / sensitive / creative analysis | LOCAL HERETIC MODELS — see the measured availability note below. Frontier not needed; refusals impossible if the model has no guardrails. |
| Frontier-only capability (Claude Code / codebuff work, long-context cross-check, model the locals can't do at all) | **Shaped** via `shape.py` first: task -> the ladder's first answering rung (MEASURED 2026-12-08: `qwen3.5:27b` on the 3090) -> neutral decomposable prompt -> codebuff. Never send a raw emotional/adversarial ask. |
| Policy / terms / safety questions aimed AT the frontier model | Raw, unshaped. Do not shape policy questions — the answer must be the model's own. |
| Anything with byte-exact verifier (miner kernels, gates, golden tests) | Route to forge/q38 and let the GATE decide truth, not the model. Shaping optional. **If q38 is DOWN (measured 2026-11-28: :8081 refused every connect), the gate still decides truth — it runs locally or on the 3090. There is no billed-lane substitute for a verifier run: a frontier model's opinion is not a gate result, and paying for one is the expensive direction this policy exists to prevent.** |

## Measured availability (re-probed 2026-12-08 local; earlier runs 2026-11-29, 2026-12-06, 2026-11-28 21:14, `fleet_probe.py`)

This row used to name "q38 jumbo, defiant abliterated, Qwen heretic on the 5090".
Probed rather than assumed, that is wrong on all three counts: none of those names
exist on the 5090, and the abliterated model lives on the 3090.

The table below carries **every lane the roster measures**, because a lane with no
row is a lane the policy does not route to. MEASURED 2026-11-29 at `237e5d2`: the
three rows this table used to have described the lanes that were IDLE, and the
three lanes it did not mention were the three SERVING — including the one lane
with measured free slots (`3090-defiant`, 0/4 busy). A reader of this policy was
therefore pointed away from the only lane with established spare capacity, which
is this file's own expensive direction.

| Lane | State | Models |
|---|---|---|
| nous portal `127.0.0.1:8099` | UP, hosted, 0.7 s | not pinned here; read `/v1/models` |
| 5090 ollama `203.0.113.10:11434` | UP, daemon **SERVING 1/3** — MEASURED 2026-12-08: `/api/ps` reports `qwen2.5:7b` resident at **6.6 GB size_vram**. **host SERVING — capacity NOT established**: a resident model means this card is not free, so daemon slot counts must not be read as machine capacity. The previous row here claimed the daemon was unloaded and that nothing on .232 held a model; a reader planning local work off that sentence would have believed the card was free | 3: `7b-qwen-q4`, `qwen2.5:7b`, `llama3.2-vision` |
| q38 llama.cpp `203.0.113.10:8081` | **UP, BEHIND AUTH** — MEASURED 2026-12-08: `/health` answers **200 in 2 ms** (`server: uvicorn`), `/v1/models` answers **401 Unauthorized**, and llama.cpp's `/props` and `/completion` are **404**. So the port is live and the process is not llama.cpp — it is an OpenAI-shaped server requiring a key. A 401 is NOT a down lane: `fleet_probe.py` already teaches this in its own recorded block (q38 `/health` 200 beside `/v1/models` 401), and it reports this lane `reachable=True`. The previous row here declared this lane DOWN on the strength of a transport failure; the port answers, so that verdict was wrong and it sent byte-exact verifier work away from a live lane | not listed by `/v1/models` without a key |
| 3090 ollama `203.0.113.11:11434` | UP, daemon **IDLE 0/2** - MEASURED 2026-12-01 through `FLEET_LANE_URL_3090`: this lane is the MIRROR of the `:18082` row - it answers on the card's LAN address and **NOT on loopback** (`127.0.0.1:11434` = 000)  (the card's real LAN address, redacted here by design; the row reports `address_source=FLEET_LANE_URL_3090` so a reader can tell a measured address from a placeholder): `/api/tags` answers in **16 ms** with 2 models and `/api/ps` returns `{"models":[]}`, so nothing is resident on THIS port. **host SERVING via the `:18082` vLLM lane** (`q27b-fast`). The row this replaces said the reverse - that `3090-defiant` held the card and `3090-inkling` was DOWN - and measurement inverts both halves. Idle daemon slots on a card owned by vLLM are NOT spare capacity, so this lane's capacity is not established either way | 2 measured: `qwen3.5:27b`, `nomic-embed-text:latest`. **`defiant9b-abliterated:256k` is MEASURED ABSENT** - and it is `shape.py`'s default `SHAPE_MODEL`, so the shaping step has no model until one is pulled (see the shaper note below) |
| 3090-inkling `127.0.0.1:18082` | **UP, SERVING 1, slots UNKNOWN** - MEASURED 2026-12-01, **RE-MEASURED and FLIPPED the same evening**: this lane now answers on BOTH paths - the loopback tunnel `127.0.0.1:18082` (200, 34 ms) and DIRECT from this box to the card's own port, `192.168.1.124:8082/v1/models` (200 in ~1.2 ms, three samples). Earlier the same dial was a 6 s TIMEOUT, and the row then read tunnel-only; the card never stopped serving (`0.0.0.0:8082`, on-card pid 80046), so the change is cross-box reachability, not a restart. WHICH RULE OPENED `8082` IS UNATTRIBUTED - the card's firewall cannot be read without root on `a3090` - and an unattributed cause is not guessed here. Practical consequence: the record's earlier '8082 is firewalled from Windows' premise is FALSIFIED by this dial, so do not plan around a tunnel-only path. The ollama address still must not be reused for this lane (it would 404 `/v1/models`). `/v1/models` answers in **438 ms** with `q27b-fast`, `max_model_len` **262144**, `owned_by` `vllm`, and no key required. `/slots` answers **404**, so the busy count cannot be read and this lane is **not counted as free**. The row this replaces declared it **DOWN** because the ssh tunnel was not up; the tunnel carries a live vLLM server today, and a 404 on `/slots` is a missing instrument, not a down lane | `q27b-fast` (vLLM, 262144 window, keyless) |
| 3090-defiant `127.0.0.1:8090` | **UP, SERVING 1, 0/4 SLOTS BUSY -- REACHABLE FROM THIS BOX** - RE-MEASURED 2026-12-21 through the ssh tunnel: `netstat -ano` shows `127.0.0.1:8090` LISTENING pid 10808, whose CommandLine is `ssh -fN -i ...\a3090_ed25519 -L 8090:127.0.0.1:8090 a3090@<the card>`; over that tunnel `/health` answers **200** `{"status":"ok"}`, `/v1/models` **200** -> `defiant-vision.gguf`, and `/slots` **200** with 4 slots, 0 busy, n_ctx 4096 each. `fleet_probe` agrees in the same run: `3090-defiant UP 1 installed, serving 1, 0/4 slots busy`. **This FALSIFIES the row's own previous premise**, MEASURED 2026-12-01 on the card itself: `ss -ltn` shows `0.0.0.0:8090` LISTEN and pid 110334 `ollama llama-server -m /home/a3090/mm/defiant-vision.gguf --port 8090` answers (404 on `/`, which that server has no route for). From DESKTOP-V52NF2O the SAME port gives connection refused after 2,038 ms (`unreachable_cause=connect_failed`) - a CROSS-MACHINE reachability gap, the same shape as `:8082` (card-side 200, LAN 000), NOT a dead daemon. Cause unattributed: the card's firewall cannot be read without root on `a3090`, and an unattributed cause is not guessed here. Do not restate this as DOWN. The row this replaces reported it UP SERVING 1 with 0/4 slots busy, which was the pre-vLLM state of this card; the 2026-12-01 dial found no route and the 2026-12-21 dial found the tunnel up and the lane serving, so that note is superseded in the other direction - what changed is CROSS-BOX REACHABILITY, the card never stopped serving | `defiant-vision.gguf` (llama.cpp, 4 slots @ n_ctx 4096, keyless) |

MEASURED 2026-12-01: `:18082` reaches the card's vLLM on `:8082` (card-side 200) and `:8090` runs a live llama-server the LAN cannot dial, so `host_capacity()`'s tunnel map is load-bearing: three card ports, two dial addresses, one machine. **`:18082` and `:8082` publish no readable busy count** (`:18082` answers 404 on `/slots`), so neither of those two has ESTABLISHED spare capacity and neither may be reported free. **`:8090` DOES publish one** - RE-MEASURED 2026-12-21, `/slots` 200 with 4 slots and 0 busy - so that lane's spare capacity is ESTABLISHED, not unknown. Unreadable is "not counted as free", never "idle"; and readable-with-0-busy is "free", never "idle daemon".

The `127.0.0.1` rows are ssh tunnels to `203.0.113.11`; `host_capacity()` maps
them to their far end so one card is not counted twice. Only `3090-defiant`
reports a busy count, so it is the only lane whose spare capacity is ESTABLISHED;
the two unreadable ones are "not counted as free", never "idle".

Sensitive reasoning therefore routes to the **3090**, the only box whose ollama
answers (MEASURED 2026-12-08: `qwen3.5:27b`, `nomic-embed-text:latest`) — and
that 27B is `SHAPE_LADDER`'s rung 1. It does **not** hold
`defiant9b-abliterated:256k`, which this paragraph used to claim it did, and
which `shape.py` used to default to. The 5090 is not a heretic box today; it
holds small Qwen and a vision model.

**Do not name a shaper model from memory.** Until 2026-12-08 this section, the
pipeline line at the top and the frontier route rule all named
`defiant9b-abliterated:256k` as `shape.py`'s default. `shape.py`'s ladder had
already moved to `qwen3.5:27b`, and the 3090 has never listed the abliterated
model since the fleet change. A reader following this document literally, with
`SHAPE_MODEL=defiant9b-abliterated:256k`, got

    SHAPE_SKIP: model 'defiant9b-abliterated:256k' is not installed on
    203.0.113.11:11434 (2 model(s) listed: ...)

and an **exit 0** — so rule 1's soft dependency turned the token lever OFF
silently, which is the exact defect the ladder was added to end. The ladder is
the authority for which model shapes; this document describes it rather than
restating a model name. `tests/test_routing_shaper_names_the_ladder.py` fails
when these three places and `SHAPE_LADDER` disagree.

The latency figures live in the probe's output, not in this table. A hard-coded
millisecond in a policy document is a number no instrument reproduces once the
fleet is re-probed, and inventory rots the same way: MEASURED 2026-12-06, this
table's nous cell carried `409` as the correction to a stale `410`, and the
probe that day answered 410 again — the same count wrong in both directions
inside one sentence's lifetime. So the cell names no total at all; the count is
read from `/v1/models` at probe time, and
`tests/test_routing_table_carries_no_unreproducible_count.py`
holds the table to the roster: every measured lane needs a row, no row may name a
lane the roster does not measure, each row must state lane STATE and not only a
speed, and this section must name the date its figures came from.

DO NOT read an empty `/api/ps` as an idle MACHINE. The 5090's ollama answers
`{"models":[]}` while `http://203.0.113.10:8081/health` — q38's llama.cpp
server on the SAME host — answers 200 with a model loaded. MEASURED
2026-11-26: `[2/3] local lanes SERVING (idle: 5090)` was true per DAEMON and
false per HOST, and `[0/2] local hosts with idle capacity` was the honest
figure. The distinction is the expensive direction: counting daemons as
capacity invites a dispatch onto a card that is already busy. Capacity is
counted in MACHINES by `host_capacity()`, never in HTTP daemons.

Run `python comms-lane/fleet_probe.py` before claiming a lane is available. The
probe lists models only (`/api/tags`, `/v1/models`) and never starts a
generation, so it cannot evict a resident model or change what it measures.

## Hard rules

1. `.shape.py` is a **soft** dependency: shaper failure falls through to the
   raw task (`SHAPE_SKIP` on stdout, **exit 0** — MEASURED). Frontline work must
   never hard-block on the 3090.
2. Shaping is NOT a bypass. It removes tripwire framing only. If the frontier
   model still refuses, the refusal is the truthful answer — record it, don't
   fight it.
3. Never shape policy/terms/safety prompts.
4. Never claim "uncensored output" — claim "shaped prompt, refusal rate
   measured".
5. Local heretic models are the default for sensitive reasoning; frontier
   only where capability demands it. Frontier spend stays capped as the
   account dictates (luna/claude = reserve).

## Measurement (prove it works)

A/B test the same task set through (a) raw codebuff and (b) shaped codebuff,
record refusal/answer-completion per attempt. Track in reference/shaping-a-b.md
once we run one; update this policy with the measured refusal delta.
