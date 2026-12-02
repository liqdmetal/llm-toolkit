# The thinking gate on the 27B lane: what the template actually reads

Read-only inspection, 2026-12-09. No benchmark was run, no service was restarted,
and no GPU load was placed: the 5090 client benchmark belongs to the Hermes
worker. Everything below is quoted from files on the serving host or from this
repo.

## What was inspected

| what | where |
|---|---|
| the repo's request payload | `bench/suite_runner.py:28,34-39` |
| the repo's claim about it | `bench/suite_runner.py:9-12` (module docstring) |
| the checkpoint's chat template | `/home/models/q27b-fast/chat_template.jinja` |
| the served config | `vllm-q3tensor-5090.service` argv |
| the tokenizer config | `/home/models/q27b-fast/tokenizer_config.json` |

Served id is `q27b-int4`; `--model` and `--tokenizer` both resolve to
`/home/models/q27b-fast`.

## The template gates on exactly one variable

`chat_template.jinja:46` opens the reasoning block:

```jinja
{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
```

and `:165` decides whether the assistant turn is pre-closed:

```jinja
{%- if enable_thinking is defined and enable_thinking is false %}
    {{- ' thinking\n\n</think>\n\n' }}
{%- else %}
    {{- ' thinking\n' }}
```

So `reasoning_effort` is read **only inside** the thinking-on branch
(`:47-54`), where it selects one of three prose instructions — `xhigh`,
`medium`, `low` — injected into the prompt. It cannot turn thinking off. The
gate is binary and it is `enable_thinking`.

`tokenizer_config.json` carries no `enable_thinking` key and no inline
template (`tokenizer_class: Qwen2Tokenizer`), so the knob exists nowhere except
that jinja file and whatever the server or the client passes.

## Are `low`, explicit-off, and default distinct?

**As renderings, three states exist.** As *effective modes on this lane*, they
collapse to at most two, and the collapse is caused by the server, not the
client.

| client sends | template sees | thinking | effort |
|---|---|---|---|
| nothing | `enable_thinking` absent → **unless the server supplies it** | ON | `xhigh` |
| `{"enable_thinking": false}` | false | **OFF** | not read |
| `{"reasoning_effort": "low"}` | absent, plus any server default | ON at `low` → **unless the server supplies `false`** | `low` |

The confounder is on the served command line:

```
--default-chat-template-kwargs {"enable_thinking":false}
```

**The merge rule is read, not inferred.** The call site is
`entrypoints/openai/chat_completion/serving.py:207`:

```python
.with_defaults(self.default_chat_template_kwargs).chat_template_kwargs
```

and the body is `renderers/params.py:117` (note: `params.py`, not `param.py` —
the plural is why this looked absent):

```python
chat_template_kwargs=merge_kwargs(
    default_chat_template_kwargs,
    self.chat_template_kwargs,
),
```

with `merge_kwargs` documented as *"a shallow merge where runtime kwargs override
keys in default kwargs"*. So the request **wins on keys it sends**, and inherits
the server default on keys it omits.

**Consequence, settled:** a request that sends only `reasoning_effort: low`
inherits `enable_thinking: false` and runs with thinking **OFF**. On this lane,
`low`, explicit-off, and default are **not three distinct modes** — all three
render the same pre-closed assistant turn, and `reasoning_effort` is inert
because the branch that reads it is never entered. Distinctness appears only when
a client sends `enable_thinking: true`, and then effort selects one of three
prose instructions — all with identical token-level gating.

## The repo's statement and its code disagree

`bench/suite_runner.py:9` says:

> Thinking is suppressed per request (`chat_template_kwargs.enable_thinking=false`)
> … Both arms therefore answer directly instead of burning the token budget on a
> reasoning block that the grader would have to strip.

`bench/suite_runner.py:28` says:

```python
NO_THINK = {"reasoning_effort": "low"}
```

The payload never contains `enable_thinking`. So the documented mechanism is not
the implemented one. On the 5090 as currently configured the *effect* may still
be thinking-off — but it would be the server's flag doing it, and the same code
pointed at a lane without that flag would silently run thinking-**ON at xhigh**,
spending exactly the token budget the docstring says it saves, on a block the
grader then strips. That is the cross-arm mismatch: two endpoints, one boot flag
apart, measuring different work under one name.

## The live datum that makes this concrete

A real Hermes tool-call round on `q27b-int4` produced **6,079 completion
tokens in 68.3 s**, of which the assistant text was **185 characters** and the
reasoning was **≈19,800 characters** — on the order of 5,000 reasoning tokens,
≈82% of the completion budget, for a reply a user reads as two lines.

Two readings, and they are not equivalent:

1. That request carried `enable_thinking: true` (or equivalent). Given the merge
   rule above, this is the only way a request reaches this lane with thinking on
   while the unit carries `{"enable_thinking":false}` — so this reading is now
   the **only** one consistent with the flag being live at the time.
2. That request predates the current unit's
   `--default-chat-template-kwargs {"enable_thinking":false}` — the unit was
   restarted at `2026-12-02 01:05:44 CST` — so the server flag did not apply.

Reading 1 now carries most of the weight, and it has a sharp consequence: **the
bench and the agent lane are not measured under matched treatment.** The bench
sends `reasoning_effort: low` and therefore runs thinking-OFF; the Hermes
agent lane evidently runs thinking-ON. Any token or latency comparison across
those two is comparing different amounts of work under one label.

## Matched, quality-gated follow-up for routine tool calls

Designed, **not run** — the 5090 client work belongs to the Hermes worker.

**Arms**, on one lane, one prompt set, one `max_tokens`, sequential single client:

| arm | kwargs | what it tests |
|---|---|---|
| A | `{"enable_thinking": false}` | the docstring's stated intent |
| B | `{"enable_thinking": true, "reasoning_effort": "low"}` | current architecturally-cheapest reasoning |
| C | `{"enable_thinking": true, "reasoning_effort": "xhigh"}` | the template's own default |

Arm A must send `enable_thinking` **explicitly**, so it does not depend on a
server flag. That single change is what makes the arms comparable across hosts.

**Per-request metrics only.** Count nothing from `vllm:num_requests_running` or
other server-wide gauges: a previous baseline review found they mix other
clients. Record, per request: reasoning tokens, content tokens, valid completed
job (content non-empty **and** tool call parses), time to first **visible**
content or tool call as distinct from time to first reasoning chunk, and total
wall.

**Quality gate.** A fixed task set whose correctness is checkable by exact match
or JSON-schema validation — not by another model's opinion. Minimum 40 tasks per
arm, two repetitions per arm, and a difference is claimed only if it exceeds the
arm's own between-repetition drift.

**Adoption rule.** An arm is adopted only if valid-tool-call rate is not worse,
**and** it improves p95 time-to-first-visible **or** cuts completion tokens by
more than 20%. Arm A wins by default if B and C are within drift on quality,
since it spends no reasoning tokens at all.

**Preconditions.** Run only when the lane is quiet and Hermes has released it;
record the unit's argv in the receipt, because `enable_thinking` presence is
part of the treatment, not context.

## What would change this document

1. One captured request body from the Hermes tool-call lane — the merge rule is
   settled, so this is now the only open item, and it decides whether the agent
   lane is deliberately thinking-on or was measured before the flag landed.
2. The 3090's own `--default-chat-template-kwargs` value, which the same
   comparison needs and which my probe did not return cleanly.
