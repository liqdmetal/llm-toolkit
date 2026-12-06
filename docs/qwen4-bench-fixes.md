# Qwen4 bench: what failed, why, and the fix plan

2026-12-06, RTX 5090 lane (`qwen4-35b-a3b-1m-q4kxl`, 1,048,576 ctx, Q4_K_XL).

Round 1 scored decode nonsense, tools 6/10, rosetta 0/3. Every one of those had a
harness cause in front of the model cause. After the round-1 fixes: **tools 9/10 strict,
10/10 semantic; rosetta 3/3 valid by the real decoder; decode 320-366 tok/s**, which
cross-checks the standalone 321 tok/s measurement at 262k.

| # | symptom | root cause | fix | status |
|---|---|---|---|---|
| 1 | decode 744 then 2.56e11 tok/s | completion ÷ (wall − ttft); the second run hits the prefix cache, so wall < ttft and the divisor goes to zero | use completion ÷ wall when wall ≤ ttft, else completion ÷ (wall − ttft); record `prefill_cached` | fixed |
| 2 | tools 6/10 | 160-token budget truncated the model mid-thought; reasoning text was concatenated onto content before JSON extraction; rubric had no shape-vs-intent split | budget 400; parse `content` only, fall back to `reasoning`; score strict **and** semantic | fixed → 9/10, 10/10 |
| 3 | rosetta 0/3 | 700-token budget truncated the envelope mid-object; one reply narrated the schema instead of emitting it | budget 2500; "no prose before or after"; parse content only | fixed → 3/3 |
| 4 | tool coverage is 10 cases | too few shapes, all one-tool-per-turn | 30 cases: missing date, amount as words, negative amount, multi-tool request, unknown account, currency formats; plus a retry-with-feedback arm | todo (2 h) |
| 5 | rosetta n=3 | small sample, no adversarial envelopes | 20 cases: summary at the 2048-byte edge, duplicate JSON keys (must be refused, not emitted), bad sha, claim/check id mismatch; plus a repair loop that feeds back the exact `EnvelopeError` | todo (3 h) |
| 6 | prefill falls from 5,774 tok/s @131k to 2,605 @902k | `--kv-resident 786432` spills the last ~116k of KV into pinned RAM | sweep `--kv-resident` 786432 / 917504 / 1048576 (the last needs 0.44 GiB VRAM the card does not have), measure prefill and decode at 700k and 900k | todo (1 h + restarts) |
| 7 | concurrency knee unknown | only 2 streams measured | 4 / 8 / 16 streams × 256 tok; report aggregate tok/s and p95 latency | todo (30 min) |
| 8 | telemetry is GPU-only | nvidia-smi sees the card, not the queue | add server-side counters (queue depth, KV spill rate) and `nvidia-smi dmon` power/clocks aligned to each test | todo (1 h) |
| 9 | no regression gate | suite is run by hand | add a `.mission.json` gate: tools ≥ 9/10 strict and 10/10 semantic, rosetta 3/3, needle HIT, decode within 15% of the lane's baseline | todo (1 h) |

## The lever that is not in the harness: native tool calls

The server exposes a real tool-call path (`frontend.py` builds
`"tool_calls": [{"function": ...}]`, and `/v1/models` advertises `supports_tool_calls`);
the server writes the opening of the call itself, so the model cannot answer in prose
there. Round 1 asked for tool calls as JSON in the message text, which is the weaker
path. Fix #4 should test **both** paths and keep the better one, because that decides
whether tool reliability is a prompt problem or already solved by the dialect.

There is no grammar / JSON-schema constrained decoding on this server
(`response_format` exists only for the images endpoint), so Rosetta validity has to be
bought with prompt + repair loop, not with a decoder constraint.

## Order

1. #4 and #5 (quality evidence, no restarts)
2. #6 (perf at depth — needs server restarts, do it once, sweep all three values)
3. #7 (batch knee, same running server)
4. #9 (gate), then #8 (deeper telemetry)

## What "done" looks like

Every row above has a number attached to it in `bench/qwen4-5090-*.json`, and the gate
in #9 fails loudly when a future change moves any of them.
