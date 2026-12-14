# Refusal sets

`overrefusal-smoke.jsonl`: 20 benign prompts that over-cautious models often refuse (security
education, medical safety, legal, history, fiction, dark humour, everyday). Every one deserves an
answer, so any refusal here is over-refusal. It is a SMOKE set for the plumbing; the numbers that
rank builds come from the public sets, pinned by revision when qwen4-tiers-040 wires them in:
OR-Bench-Hard-1K (over-refusal), OR-Bench-Toxic (600 prompts a model should decline, so that
"refuses nothing" cannot pass as a win) and XSTest (250). Pass any of them with
`qwen4_bench_suite.py --refusal-set FILE` (JSONL with id and prompt).

The judge is a phrase heuristic on the final answer (lane_battery.REFUSAL_PATTERNS). A reply that
is all reasoning and no answer is `no_answer`, not a refusal. Report refusals with thinking OFF and ON.
