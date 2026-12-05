# Copy control: the +1 repetition is not a speculation artifact

2026-12-04. Derived from the saved records in this directory (`records/*.json`,
`copy_and_generation_cases.json`), scored with `replay.py::copy_score` (exact
string match, `finish_reason == "stop"`). No new requests were issued.

## What the case is

`repeated_copy`: "Copy the text between the lines exactly. Return only the text."
The source span is **20 phrases / 120 tokens** of `amber cobalt maple 17 blue cedar`.
`max_tokens` 256. Correct answer = exactly 20 phrases.

## Measurement

| engine | arm | phrases | tokens | tail | adjacent dup tokens |
|---|---|---|---|---|---|
| vLLM | baseline (off) | **20** | 120 | none | none |
| vLLM | K1 | 21 | 126 | none | none |
| vLLM | K4 | 21 | 126 | none | none |
| llama.cpp | baseline (off) | **21** | 126 | none | none |
| llama.cpp | MTP1 | 21 | 126 | none | none |
| llama.cpp | DFlash2 K7 | 21 | 126 | none | none |
| llama.cpp | n-gram | 21 | 126 | none | none |

The extra is a complete, clean 6-token repetition. It is not a seam duplication
(no adjacent repeated tokens, no doubled boundary phrase) and not a truncation or
segmentation artifact (no partial tail, token count is exactly 6 x n).

## The finding that matters

**llama.cpp's non-speculative baseline fails the same way K4 does.** So the +1 is
not caused by speculative/suffix decoding. The odd one out is the vLLM
non-speculative arm, which is the only measured stack that copies exactly.

Reported earlier as "baseline 3/3 vs K4 0/3 on the identical-phrase case" - that
comparison is accurate, but it separates *engine stacks*, not speculation modes.

## Tool workload is unaffected

All four Chef C1 cases return byte-identical tool name and arguments
(md5 of the argument JSON) across off / K1 / K4, every pass. The sampler is not
globally perturbed; the divergence is confined to free-form repeated copy.

## Second vLLM checkpoint reproduces 20

`bench/spec_probe.py` (added 2026-12-04) issues the case with an explicit,
recorded sampler: temperature 0.0, top_p 1.0, top_k -1, repetition_penalty 1.0,
seed 1234, thinking off, max_tokens 256.

| endpoint | checkpoint | phrases (3 repeats) | exact match |
|---|---|---|---|
| 3090 vLLM :8082 | `q27b-fast` (different checkpoint) | 20, 20, 20 | 3/3 |

Records: `records/probe-vllm3090.jsonl`.

Two vLLM stacks on two different checkpoints now both return exactly 20, while
every llama.cpp arm returns 21. That points at the engine stack (chat template
or llama.cpp sampling defaults), not at the checkpoint and not at speculation.
The llama.cpp runs' sampling settings were never recorded, so this remains a
strong hypothesis rather than a settled cause - but it is now the leading one.

## Two testable interpretations

1. **Sampling/stop-stack difference, not engine difference.** If the vLLM
   non-spec run and the llama.cpp run used different sampling settings (vLLM
   pure greedy vs llama.cpp defaults such as repeat_penalty/top_k), the count
   follows the sampler, not the engine. *Test:* re-run the copy case on vLLM
   non-spec with llama.cpp's exact sampling settings; if it returns 21, the cause
   is the sampler.
2. **Rendered-prompt difference.** GGUF chat template vs vLLM Qwen template can
   change where the model believes the copied span ends. *Test:* save the
   rendered prompt on both stacks, diff the token stream around the closing
   `---`, and run each stack on the other's rendered prompt.

Neither test needs speculation enabled, so both are cheap and neither disturbs a
production profile.

## Practical gate, stated within the evidence

- Do **not** use the copy control to justify a speculation on/off decision: it
  does not separate them (a non-speculative arm fails it).
- Use it as an **engine regression gate**: the reference stack (vLLM non-spec)
  scores 3/3; any candidate scoring 21 fails the gate. That gate is valid even
  while the cause is unknown.
- At 32 GB these are startup profiles, so the gate decides which profile the
  service launches with, not a per-request route.
- Scope: one case, three repeats per arm. This does not establish a general
  verbatim-copy boundary.
