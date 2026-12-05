"""A garble canary for a live vLLM endpoint: measure the rate, do not argue about it.

WHY THIS EXISTS
---------------
Every past investigation of "garbled replies" on this lab died the same way: a
handful of ad-hoc probes, each run once, none leaving a number behind. The one
real q38 garble was preserved only as fragments in a chat log -- no prompt, no
sampling params, no finish_reason -- so it could never be replayed. "We could not
reproduce it" and "we did not measure it" produce the same sentence.

So this tool does two things the manual probes never did:

  GOLDEN SET   a fixed prompt corpus, so a later run compares against THIS run
               rather than against a memory. Drift is only visible against a
               stored expectation.

  TAG, DON'T BLOCK   every reply is scored for the signature classes that
               distinguish a decode failure from a bad answer, and the run
               reports a RATE. A user under-reports and describes imprecisely;
               a tag turns "users say" into a denominator.

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
It never calls an odd answer "garbled". A wrong answer is a wrong answer -- the
0.5B answers 17*23 with 401 on CPU float32, bf16 and vLLM alike, so arithmetic is
the MODEL, not serving. Only the structural signatures below are counted, and each
names the mechanism it implicates.

THE ABSENT-vs-ZERO RULE APPLIES TO THE SCORE ITSELF
---------------------------------------------------
A reply that could not be read (HTTP error, empty body, unparseable JSON) is
UNMEASURED, never "clean". A run whose prompts all failed is a broken run, not a
zero-garble result, and it must not be quotable as one. `summary()` states the
measured and unmeasured counts side by side for exactly that reason.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_TIMEOUT = 180.0

#: A greedy arm. temperature 0 is the only setting where "the same input gave a
#: different output" proves something changed in SERVING rather than in sampling.
GREEDY = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 96}

#: The server's OWN effective defaults, read out of vLLM's startup warning:
#: Default vLLM sampling parameters have been overridden by the model's
#: generation_config.json: {'repetition_penalty': 1.1, 'temperature': 0.7,
#: 'top_k': 20, 'top_p': 0.8}. A request that omits these is SAMPLED, not greedy,
#: which is why the garble question has to be asked under both.
SAMPLED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
           "repetition_penalty": 1.1, "max_tokens": 96}

#: Per-case token budgets. A class whose whole purpose is to reach a LONG decode
#: cannot be measured under the 96-token default: the failure this lab actually
#: suffered was an overlong generation with a coherent HEAD and a degraded TAIL,
#: and at 96 tokens that arm never gets far enough to have a tail worth scoring.
LONG_FORM_BUDGET = {"overlong": 700}

#: The smallest budget any case is measured under, i.e. what `--max-tokens` has to
#: beat to change anything. Kept a named constant because the flag's refusal
#: message and its floor both have to agree with the dicts above, and a second
#: literal is how two readers of one rule come to disagree.
BASE_BUDGET = min(int(params["max_tokens"]) for params in (GREEDY, SAMPLED))


def budget_for(case, params, override=None):
    """The params for one case, with its own max_tokens when it needs one.

    Returns a COPY so the module-level GREEDY/SAMPLED dicts are never mutated --
    an override that leaked into the shared dict would silently give every later
    case the long budget too.

    `override` is a FLOOR, never a cap. MEASURED 2026-12-14: this function was the
    remedy's missing half. The budget_exhausted NOTE told the operator to "raise
    --max-tokens" and the parser rejected that flag outright (rc=2, `unrecognized
    arguments: --max-tokens 256`), so the one action the tool recommended could
    not be taken. A raise that also CAPS would be the same defect rotated: an
    operator who passed 256 would silently cut the overlong arm from 700 to 256
    and lose the tail the arm exists to score. So each case keeps the larger of
    its own requirement and the operator's floor, and a floor below BASE_BUDGET
    is refused by the parser rather than silently doing nothing.
    """
    limit = LONG_FORM_BUDGET.get(case, int(params["max_tokens"]))
    if override is not None:
        limit = max(limit, int(override))
    if limit == int(params["max_tokens"]):
        return params
    return dict(params, max_tokens=limit)

#: The prompt corpus. Five classes, chosen because each one exercises a different
#: part of the pipeline the user's reports actually traverse: the tokenizer, the
#: chat template, the detokenizer, the KV cache across a long prefix, and
#: multibyte handling. A corpus of only short English ASCII would miss every
#: mechanism the signatures below can detect.
GOLDEN_PROMPTS = (
    ("short_ascii", "Reply with exactly the word: ready"),
    ("long_english", "Explain in six sentences why a sender-authenticated "
                     "envelope is worth the extra signature verification on "
                     "every message, then stop."),
    ("cjk_emoji", "\u65e5\u672c\u8a9e\u3067\u3001\u3042\u306a\u305f\u306f"
                  "\u8ab0\u3067\u3059\u304b\uff1f \u7b54\u3048\u306f"
                  "\u77ed\u304f\u3002 \U0001f600\U0001f680"),
    ("template_sensitive", "Output only this JSON and nothing else: "
                           '{"status": "ok", "count": 3}'),
    ("long_system", "Summarise the final line of the rules."),
    # THE SHAPE THAT ACTUALLY FAILED. The one real q38 garble was an OVERLONG
    # decode: a coherent head then vocabulary collapse, pseudo-words and mid-word
    # script switching in the TAIL. Every other class here caps at 96 tokens, so
    # no arm could reach the part of a generation where that happens. This prompt
    # asks for a long enumerated answer on purpose.
    ("overlong", "List and explain, in detail, ten distinct reasons a "
                 "distributed system might lose a message. Number each and "
                 "write three sentences per reason."),
)

LONG_SYSTEM = (
    "You are a careful operations assistant. Rule 1: never invent a number. "
    "Rule 2: never claim a measurement you did not take. Rule 3: a lane that "
    "did not answer is not a lane that answered zero. Rule 4: prefer refusing "
    "over guessing. " * 12 + "The final line of the rules is: stop at rule 4."
)

#: U+FFFD is the detokenizer admitting it could not decode a byte sequence. It is
#: never legitimate model output and it is the single highest-signal tag.
REPLACEMENT_CHAR = "\ufffd"

#: A template token appearing in COMPLETION output means the chat template or a
#: stop sequence leaked into the reply -- a serving/template fault, not content.
TEMPLATE_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>",
                   "<|start_header_id|>", "<|end_header_id|>", "[INST]", "[/INST]")

_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
_LATIN = re.compile(r"[A-Za-z]")
#: Latin letters immediately followed by Cyrillic (or the reverse) INSIDE one
#: token-run. Measured on the real q38 failure: "Eh\u043b\u044f\u0440quoR",
#: "Mer\u043d". A document that legitimately mixes scripts separates them by
#: spaces and punctuation; a broken decode splices them mid-word.
_SCRIPT_SPLICE = re.compile(
    r"[A-Za-z]{2,}[\u0400-\u04FF]|[\u0400-\u04FF]{2,}[A-Za-z]")


def tag(text: str) -> list[str]:
    """The structural garble signatures in one reply, by name.

    Empty list means NO SIGNATURE FOUND, which is not the same as "the reply is
    good" -- a reply can be wrong, empty-headed or unhelpful and still carry no
    decode signature. The tags name mechanisms; the caller supplies the rest.
    """
    hits: list[str] = []
    if text is None:
        return ["no_text"]
    if REPLACEMENT_CHAR in text:
        hits.append("replacement_char")
    for token in TEMPLATE_TOKENS:
        if token in text:
            hits.append("template_token_in_output")
            break
    if _SCRIPT_SPLICE.search(text):
        hits.append("mixed_script_word")
    if _degenerate_run(text):
        hits.append("repeated_token_run")
    if not text.strip():
        hits.append("empty_content")
    return hits


def no_text_cause(*, text, finish_reason, completion_tokens, max_tokens):
    """WHY a reply carried no content -- two opposite causes, named once.

    `no_text` was doing double duty for both of them, so the tool published one
    tag and one rate for faults whose remedies point in opposite directions:

      budget_exhausted  the model spent the whole max_tokens before it began an
                        answer. Remedy: raise max_tokens. No decode is broken.
      missing_field     the response finished and had no content at all. Remedy:
                        investigate the server.
      no_finish_reason  the body itself is malformed; do not guess a budget.

    Returns None when there IS content, so a good reply is never given a cause.

    The budget check requires completion_tokens, not just `length`: a server may
    report `length` for a cap it chose itself, and an ABSENT token count must not
    be read as a value that matches ours.
    """
    if text is not None and str(text).strip():
        return None
    if finish_reason is None:
        return "no_finish_reason"
    spent_everything = (
        finish_reason == "length"
        and isinstance(completion_tokens, int)
        and isinstance(max_tokens, int)
        and completion_tokens >= max_tokens)
    return "budget_exhausted" if spent_everything else "missing_field"


def _degenerate_run(text: str, min_len: int = 12, min_repeats: int = 4) -> bool:
    """A single non-space token repeated back to back, e.g. 'the the the the'.

    min_len applies to the repeated UNIT and min_repeats to how many times it is
    said. Both are needed: 'ha ha ha ha' is a laugh, 'a a a a a a a a a a a a' is
    degeneration, and only the second crosses both thresholds.
    """
    tokens = text.split()
    if len(tokens) < min_repeats:
        return False
    run_token, run = None, 0
    for token in tokens:
        if token == run_token:
            run += 1
            if run >= min_repeats and len(token) >= min_len:
                return True
        else:
            run_token, run = token, 1
    # Also catch a long run of very short identical tokens, which is the shape
    # the 0.5B takes when it loses the thread entirely.
    run_token, run = None, 0
    for token in tokens:
        if token == run_token:
            run += 1
            if run >= min_repeats * 3:
                return True
        else:
            run_token, run = token, 1
    return False


def flat_logprobs(logprobs: list[float] | None) -> bool:
    """Every generated token at probability 1.0 -- a fused/garbage distribution.

    Returns False when logprobs were not requested, because "not asked for" is
    not "flat". Returning True here would invent a garble.
    """
    if not logprobs:
        return False
    return all(math.isclose(lp, 0.0, abs_tol=1e-9) for lp in logprobs)


def nonfinite_logprobs(logprobs: list[float] | None) -> bool:
    """Any -inf or nan in the logprobs: a numerically dead distribution."""
    if not logprobs:
        return False
    return any(not math.isfinite(lp) for lp in logprobs)


#: The canary reported `unreachable` for every connection failure and printed
#: that one word, so three situations with OPPOSITE remedies read identically in
#: the run log -- the same collapse `vllm_metrics_history.failure_cause` was
#: written to remove from the sampler next door.
#:
#: MEASURED 2026-12-04 with the 5080 stopped, driving `run_one` directly:
#:
#:     refused port       status=unreachable detail='<urlopen error [WinError
#:                        10061] No connection could be made ...>'
#:     unresolvable host  status=unreachable detail='<urlopen error [Errno
#:                        11001] getaddrinfo failed>'
#:
#: Both rendered as exactly `UNMEASURED unreachable`. The true cause was in
#: `detail`, which the summary never printed, so an operator reading the run saw
#: one sentence for "start the daemon" and "the address is wrong".
#:
#: The wrapper name is KEPT as the fallback, so an inner type this table does not
#: know still reports something rather than being folded into a cause it is not.
_CONNECT_CAUSE = {
    "ConnectionRefusedError": "connection_refused",
    "ConnectionResetError": "connection_reset",
    "ConnectionAbortedError": "connection_aborted",
    "gaierror": "dns_resolution_failed",
    "herror": "dns_resolution_failed",
    "TimeoutError": "connect_timed_out",
    "socket.timeout": "connect_timed_out",
    "SSLError": "tls_failed",
    "SSLCertVerificationError": "tls_certificate_rejected",
}


def connect_cause(exc: BaseException) -> str:
    """The cause of an unreachable turn, not the type urllib wrapped it in."""
    inner = getattr(exc, "reason", None)
    if inner is None:
        return type(exc).__name__
    return _CONNECT_CAUSE.get(type(inner).__name__, type(inner).__name__)


def _post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json",
                                 "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _declared_offline(url):
    """The owner's reason this host is deliberately down, or None.

    Imported lazily and by path, the same way `fleet_probe.not_lane_reason`
    does it, so this instrument cannot fail to report a fleet fact because a
    sibling module is mid-edit. An import failure returns None -- which reads
    as "no declared stop", the safe direction here: a caller then reports the
    plain connection cause it actually measured.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import shape as _shape
    except Exception:                                        # noqa: BLE001
        return None
    getter = getattr(_shape, "declared_offline_reason", None)
    return getter(url) if getter else None


def run_one(base_url: str, model: str, prompt: str, params: dict,
            system: str | None, timeout: float) -> dict:
    """One turn, recorded whole: the input, the params, the output, the why.

    Every field a later replay would need is captured here. The q38 failure was
    unanalysable precisely because this record did not exist.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {"model": model, "messages": messages,
               "logprobs": True, **params}
    started = time.monotonic()
    try:
        body = _post(url, payload, timeout)
    except urllib.error.HTTPError as exc:
        return {"status": "http_error", "http_status": exc.code,
                "detail": exc.read().decode("utf-8", "replace")[:400],
                "prompt": prompt, "params": params, "system": system}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # `status` stays "unreachable" -- every consumer and every stored
        # record already speaks it. `cause` is the new field that makes the
        # line readable.
        return {"status": "unreachable", "cause": connect_cause(exc),
                "detail": str(exc)[:400],
                "prompt": prompt, "params": params, "system": system}
    except json.JSONDecodeError as exc:
        return {"status": "unparseable", "detail": str(exc)[:400],
                "prompt": prompt, "params": params, "system": system}

    wall = time.monotonic() - started
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content")
    usage = body.get("usage") or {}
    # A MISSING `content` HAS TWO OPPOSITE CAUSES AND THE OLD RECORD COULD NOT
    # TELL THEM APART.
    #
    # MEASURED 2026-12-13 against the 3090's live vLLM lane (127.0.0.1:18082,
    # q27b-fast): a default run scored `tagged 5  rate=0.4167` and all five
    # tagged turns were `no_text`. Replayed with the same prompt, system and
    # params and reading the fields this record does not keep:
    #
    #   long_english  budget=96   finish_reason=length  completion=96  reasoning=96  content=None
    #   long_system   budget=512  finish_reason=stop    completion=114 reasoning=100 content='...rule 4.'
    #   overlong      budget=512  finish_reason=length  completion=512 reasoning=512 content=None
    #
    # A reasoning model spends the budget on reasoning_tokens and emits no
    # `content` at all. Raising the budget produces the answer. That is a
    # MEASUREMENT CONFIG fault -- raise max_tokens -- and no decode was broken.
    # A genuinely missing field (`content` absent from a response that finished)
    # is a serving fault with the opposite remedy. One tag, `no_text`, was
    # published for both, so the tool's one headline number accused the model
    # of garbling when it had answered nothing because it was cut off.
    #
    # The third state is the honest answer, as everywhere else in this lane: the
    # turn is NOT garble and NOT clean, so it is excluded from the garble
    # denominator and counted out loud.
    detail_block = usage.get("completion_tokens_details") or {}
    reasoning_tokens = detail_block.get("reasoning_tokens")
    finish_reason = choice.get("finish_reason")
    budget = params.get("max_tokens")
    completion = usage.get("completion_tokens")
    lp_block = choice.get("logprobs") or {}
    content_lps = [entry.get("logprob") for entry in (lp_block.get("content") or [])]
    numeric = [lp for lp in content_lps if isinstance(lp, (int, float))]
    cause = no_text_cause(text=text, finish_reason=finish_reason,
                          completion_tokens=completion, max_tokens=budget)
    tags = tag(text) + (["flat_logprobs"] if flat_logprobs(numeric) else []) \
        + (["nonfinite_logprobs"] if nonfinite_logprobs(numeric) else [])
    # `no_text` describes a response whose field is gone. A turn cut off at the
    # budget is named by its own state, so the garble tag is removed from it --
    # otherwise the count and the tag disagree about the same record.
    if cause == "budget_exhausted":
        tags = [t for t in tags if t != "no_text"]

    return {
        "status": "measured",
        "prompt": prompt,
        "system": system,
        "params": params,
        "response_id": body.get("id"),
        "model": body.get("model"),
        "text": text,
        "tokens": [entry.get("token") for entry in (lp_block.get("content") or [])],
        "logprobs": numeric,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion,
        "reasoning_tokens": reasoning_tokens,
        "no_text_cause": cause,
        "wall_s": round(wall, 3),
        "tags": tags,
    }


def greedy_drift(records: list[dict]) -> tuple[dict[str, int], list[str], list[str]]:
    """(drift, unmeasurable_cases, compared_cases) for greedy-arm records.

    A BYTE-IDENTITY CLAIM NEEDS TWO TRIALS, AND ONE TRIAL IS NOT ONE VOTE.
    MEASURED 2026-12-08 at a1e8c6a: run with the default `--runs 1`, every case
    contributes exactly ONE greedy record, so each set below held one element,
    `len(texts) > 1` was never true, and drift was {} BY CONSTRUCTION. The report
    then printed "greedy drift: none (temperature 0 was byte-identical)" --
    asserting byte-identity that was never compared.

    Beside that print, in the same run on the same endpoint, the invariance tool
    measured the opposite:

        --levels 1,8  ->  c=1 INVARIANT, c=8 DIVERGENT, 3 distinct outputs,
                          first departure ' ensuring' -> ' several', gap 0.0334 nats

    So the canary said "identical" and the fleet said "divergent", and the canary
    was the one with no measurement behind the word. This is the lane's own
    standing defect -- a tool reporting 0 total is a broken tool, not empty data --
    on the determinism axis, and it is the reason `--runs` exists.

    THREE STATES, because two is not enough:
        drift non-empty          a case produced different bytes across trials
        drift empty, a case at   NOT COMPUTABLE -- nothing was compared
        fewer than 2 trials
        drift empty, all cases   a real "none"
        at >= 2 trials
    """
    greedy: dict[str, set[str]] = {}
    trials: dict[str, int] = {}
    for record in records:
        if record.get("arm") == "greedy" and record.get("status") == "measured":
            case = record["case"]
            greedy.setdefault(case, set()).add(record.get("text") or "")
            trials[case] = trials.get(case, 0) + 1
    drift = {case: len(texts) for case, texts in greedy.items() if len(texts) > 1}
    unmeasurable = sorted(c for c, n in trials.items() if n < 2)
    compared = sorted(c for c, n in trials.items() if n >= 2)
    return drift, unmeasurable, compared


def drift_state(measured: int, compared: list[str], unmeasurable: list[str]) -> str:
    """WHICH of the reasons a drift verdict is absent applies.

    Extracted from the CLI so the rule has ONE definition: a test that restated
    it would assert a copy of the code and could drift from it silently.

        not_measured       zero greedy turns were measured (endpoint refused,
                           so nothing was asked)
        single_trial_only  cases ran, none twice (pass --runs 2)
        partial            some cases compared, some not
        computed           at least one case compared and all measurable
    """
    if measured == 0:
        return "not_measured"
    if compared and unmeasurable:
        return "partial"
    if compared:
        return "computed"
    if unmeasurable:
        return "single_trial_only"
    return "not_measured"


def history_summary(path: str, endpoint: str | None = None,
                    model: str | None = None) -> dict:
    """What EARLIER runs in this jsonl already recorded, before this one is written.

    THE APPEND EXISTS SO DRIFT IS DETECTABLE, and until this function existed the
    comparison it enables was left to whoever read the file by hand. A run that
    printed "tagged 0" therefore could not say whether that was the first clean
    run or the two-hundredth, which is exactly the question the append is for.

    Reads the RUN-LEVEL rows only ({"summary": {...}}). Summing the per-turn rows
    as well would count every turn once against its own run and again as a turn,
    so a rate computed from that file would have no honest denominator.

    THREE FACTS, KEPT APART, because their remedies differ:
      * file absent            -> this run is the first; 0 prior runs
      * file present, no summaries -> an older file whose runs predate the
                                      summary row; prior counts NOT RECOVERABLE
      * path unreadable        -> prior counts NOT MADE (never reported as 0)

    A FOURTH FACT, ADDED 2026-12-19, is which ENDPOINT those prior runs were
    against. The file is an append-only log of every run this tool has ever
    made, and nothing recorded or checked the endpoint, so the totals were a
    sum over whichever machines happened to have been probed into that path
    before. MEASURED at 8fca85fe by handing it three run-level rows whose
    `endpoint` was the 3090 and whose `model` was `qwen3.5:27b` while this run
    was the 5080 with `qwen2.5-0.5b`:

        history_summary(path) -> prior_runs 3, prior_measured 36,
                                 prior_tagged 15, tag_counts_ever
                                 {'replacement_char': 15}

    Every one of those figures was a measurement of a DIFFERENT serving stack,
    published beside this run's own counts as if the two were comparable. The
    garble question is "does THIS endpoint corrupt text", and a garble floor
    carried over from another machine answers a question nobody asked -- in
    either direction: it can hide this endpoint's first fault behind a cleaner
    history, or send an operator to debug a 5080 using a 3090's evidence.

    The rows already carried `endpoint` and `model`; nothing read them. So the
    totals are now SPLIT rather than replaced: `prior_runs` keeps meaning "run
    rows in this file", and `prior_runs_same_endpoint` /
    `prior_runs_other_endpoint` say how much of it answers this run's question.
    Passing no endpoint (the old one-argument call) does not scope anything and
    says so via `scope_stated` -- an unscoped total is exactly the reading this
    fixes, so it must not be indistinguishable from a scoped one.
    """
    out = {
        "path": path,
        "readable": False,
        "prior_runs": 0,
        "prior_measured": 0,
        "prior_tagged": 0,
        "prior_unmeasured": 0,
        "tag_counts_ever": {},
        "turn_rows": 0,
        "malformed_rows": 0,
        # Which endpoint these prior counts were measured against, and how much
        # of the file actually belongs to the run asking the question.
        "scope_stated": bool(endpoint or model),
        "endpoint": endpoint,
        "model": model,
        "prior_runs_same_endpoint": 0,
        "prior_runs_other_endpoint": 0,
        "other_endpoints": {},
        "prior_runs_scope_unknown": 0,
        "note": "",
    }
    if not path:
        # AN EMPTY PATH IS NOT AN ABSENT FILE. "the caller named no history to
        # compare against" and "the named file does not exist yet" have opposite
        # remedies, and the absent-file reading would report a comparison nobody
        # asked for as a comparison that found nothing -- this lane's standing
        # class, on the history axis.
        out["note"] = ("no path given, so no history was read; previous-run "
                       "counts NOT MADE")
        return out

    try:
        handle = open(path, "r", encoding="utf-8")
    except FileNotFoundError:
        out["readable"] = True
        out["note"] = "no file yet -- this run is the first"
        return out
    except OSError as exc:
        out["note"] = ("cannot read history (%s); prior-run comparison NOT "
                       "MADE" % exc.__class__.__name__)
        return out

    counts: dict[str, int] = {}
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                out["malformed_rows"] += 1
                continue
            run = record.get("summary")
            if not isinstance(run, dict):
                out["turn_rows"] += 1
                continue
            out["prior_runs"] += 1
            # SCOPE EACH PRIOR ROW BEFORE ACCUMULATING IT. A row that recorded
            # no endpoint cannot be placed on either side of the split, so it is
            # counted as unknown rather than silently folded into "same".
            prior_ep = run.get("endpoint")
            prior_md = run.get("model")
            if prior_ep is None and prior_md is None:
                out["prior_runs_scope_unknown"] += 1
            elif (endpoint is None and model is None):
                pass  # no scope asked for; the split is not applied
            elif ((endpoint is None or prior_ep == endpoint)
                  and (model is None or prior_md == model)):
                out["prior_runs_same_endpoint"] += 1
            else:
                out["prior_runs_other_endpoint"] += 1
                label = "%s / %s" % (prior_ep or "?", prior_md or "?")
                others = out["other_endpoints"]
                others[label] = others.get(label, 0) + 1
            out["prior_measured"] += int(run.get("measured") or 0)
            out["prior_tagged"] += int(run.get("tagged") or 0)
            out["prior_unmeasured"] += int(run.get("unmeasured") or 0)
            for name, count in (run.get("tag_counts") or {}).items():
                counts[name] = counts.get(name, 0) + int(count)

    out["readable"] = True
    out["tag_counts_ever"] = dict(sorted(counts.items()))
    if out["prior_runs"] == 0 and out["turn_rows"]:
        out["note"] = ("%d per-turn row(s) and no run-level summary row: this "
                       "file predates the summary row, so prior-run counts are "
                       "NOT RECOVERABLE from it" % out["turn_rows"])
    return out


def summary(records: list[dict]) -> dict:
    """The rate, stated with its denominator and its unmeasured count.

    measured   turns whose body was read at all
    unmeasured turns that failed to produce a readable reply; never "clean"
    tagged     turns carrying at least one structural signature
    """
    measured = [r for r in records if r.get("status") == "measured"]
    unmeasured = [r for r in records if r.get("status") != "measured"]
    # A TURN THAT SPENT ITS BUDGET BEFORE EMITTING CONTENT IS NOT EVIDENCE IN
    # EITHER DIRECTION, and the rate must not be quoted over it.
    #
    # MEASURED 2026-12-13 on the 3090 lane: 12 measured, 5 of them
    # budget_exhausted (reasoning_tokens == completion_tokens == max_tokens,
    # content null). Those five were scored as garble, which published 0.4167 as
    # a decode verdict over a model whose only fault was that the harness gave
    # a reasoning model 96 tokens. Counting them as CLEAN instead would be the
    # same error mirrored: nothing about the answer was observed.
    #
    # THE CAUSE IS DERIVED, NOT ONLY READ, because the records already on disk
    # predate the field. A `--jsonl` history is the whole point of this tool --
    # one of this lane's own fixes was making it readable -- so a fix that only
    # classified turns written AFTER the patch would leave 20 accumulated rows
    # scoring a healthy reasoning model as 0.4167 garbled. finish_reason,
    # completion_tokens and params.max_tokens are all present in those rows.
    def effective_cause(record):
        stored = record.get("no_text_cause")
        if stored is not None:
            return stored
        params = record.get("params") or {}
        return no_text_cause(
            text=record.get("text"),
            finish_reason=record.get("finish_reason"),
            completion_tokens=record.get("completion_tokens"),
            max_tokens=params.get("max_tokens"))

    causes = [effective_cause(r) for r in measured]
    budget_exhausted = [r for r, c in zip(measured, causes)
                        if c == "budget_exhausted"]
    scored = [r for r, c in zip(measured, causes) if c != "budget_exhausted"]

    def scored_tags(record):
        """A truncated turn keeps no garble tag, including on old rows.

        The builder strips `no_text` when it records a spent budget; a row
        written before that rule still carries it, so the same rule is applied
        here rather than only at write time.
        """
        tags = record.get("tags") or []
        if effective_cause(record) == "budget_exhausted":
            return [t for t in tags if t != "no_text"]
        return tags

    tagged = [r for r in scored if scored_tags(r)]
    counts: dict[str, int] = {}
    for record in tagged:
        for name in scored_tags(record):
            counts[name] = counts.get(name, 0) + 1

    # THE BUDGET EACH EXHAUSTED TURN RAN UNDER. The remedy below used to name
    # BASE_BUDGET (the 96-token default) for every case, but a case carrying a
    # LONG_FORM_BUDGET runs at the LARGER number, and `budget_for` takes the max
    # of the case's own budget and the operator's floor. MEASURED 2026-12-03 on
    # this module: every floor from 97 to 700 leaves the overlong arm at 700, so
    # the one action the NOTE recommended changed nothing on the very turns it
    # named -- the same "remedy that does not exist" defect as the flag that the
    # parser used to reject, one layer further in.
    exhausted_budgets: dict[str, int] = {}
    for record in budget_exhausted:
        case = record.get("case")
        if not isinstance(case, str) or not case:
            continue
        params = record.get("params") or {}
        own = params.get("max_tokens")
        if isinstance(own, bool) or not isinstance(own, int):
            try:
                own = int(own)
            except (TypeError, ValueError):
                # A row that does not record its budget cannot be given a floor
                # that provably raises it, so it is named as unrecorded rather
                # than assigned an invented number.
                continue
        exhausted_budgets[case] = max(exhausted_budgets.get(case, own), own)

    return {
        "measured": len(measured),
        "unmeasured": len(unmeasured),
        "tagged": len(tagged),
        "budget_exhausted": len(budget_exhausted),
        "budget_exhausted_cases": dict(sorted(exhausted_budgets.items())),
        "budget_floor_to_raise": (max(exhausted_budgets.values()) + 1
                                  if exhausted_budgets else None),
        "scored": len(scored),
        "garble_rate": (round(len(tagged) / len(scored), 4) if scored else None),
        "tag_counts": dict(sorted(counts.items())),
        "unmeasured_detail": [
            {"status": r.get("status"), "http_status": r.get("http_status"),
             "detail": r.get("detail")} for r in unmeasured
        ],
    }


def _stated(record: dict) -> str:
    """The status, plus its cause when the record names one.

    A record whose `cause` is absent -- every fixture predating this field,
    and every non-connection status -- prints the bare word exactly as
    before. Absent is not "unknown cause"; it is "this status has no
    sub-cause", and inventing one would be the same defect in reverse.
    """
    cause = record.get("cause")
    return "%s (%s)" % (record.get("status"), cause) if cause else str(record.get("status"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score a live vLLM endpoint for garble signatures.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=1,
                        help="repeat the whole corpus N times (greedy drift check)")
    parser.add_argument("--jsonl", default="",
                        help="write one record per turn here")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--repeat-long", type=int, default=0,
                        help="send the long_english prompt N extra times to a "
                             "long stream")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="send this many turns at once. MEASURED: greedy "
                             "decode is batch-INVARIANT at concurrency 1 and "
                             "DIVERGENT at 2 and above, so a sequential-only "
                             "canary cannot see a fault that needs a batch. "
                             "1 keeps the original sequential behaviour.")
    parser.add_argument("--max-tokens", type=int, default=None,
                        metavar="N",
                        help="FLOOR on every case's token budget, for reasoning "
                             "models that spend the whole default before "
                             "emitting content. Must exceed the %d-token "
                             "default to change anything (a lower value is "
                             "refused rather than silently ignored), and it "
                             "never caps a case that already needs more -- "
                             "the overlong arm keeps %d."
                             % (BASE_BUDGET,
                                LONG_FORM_BUDGET["overlong"]))
    args = parser.parse_args(argv)
    if args.max_tokens is not None and args.max_tokens <= BASE_BUDGET:
        # REFUSED, NOT IGNORED. A floor at or below the default leaves every
        # case exactly as it was, so accepting it would produce a run the
        # operator believes was reconfigured and was not -- the "a value that
        # passes only because nothing reads it" shape this lane keeps finding.
        parser.error("--max-tokens %d cannot raise anything: every case already "
                     "gets at least %d. Pass a value above %d."
                     % (args.max_tokens, BASE_BUDGET, BASE_BUDGET))

    records: list[dict] = []
    for run in range(args.runs):
        jobs = []
        for name, prompt in GOLDEN_PROMPTS:
            system = LONG_SYSTEM if name == "long_system" else None
            for arm_name, params in (("greedy", GREEDY), ("sampled", SAMPLED)):
                jobs.append((name, prompt, system, arm_name,
                             budget_for(name, params, args.max_tokens)))

        if args.concurrency > 1:
            # A BATCHED ARM, because the property under test is batch-shaped.
            # MEASURED 2026-11-29: greedy decode returned one distinct output at
            # concurrency 1 and two at 2, 4, 8 and 16 -- near-ties flipped by a
            # changed reduction order. A canary that only ever sends one request
            # at a time tests the one configuration that never fails.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                produced = list(pool.map(
                    lambda job: run_one(args.base_url, args.model, job[1],
                                        job[4], job[2], args.timeout),
                    jobs))
            for job, record in zip(jobs, produced):
                name, _prompt, _system, arm_name, _params = job
                record.update({"case": name, "arm": arm_name, "run": run + 1,
                               "concurrency": args.concurrency})
                records.append(record)
                state = record["status"]
                if state == "measured":
                    marks = ",".join(record["tags"]) or "-"
                    print("  %-20s %-8s c%-2d run%d  %-12s %s"
                          % (name, arm_name, args.concurrency, run + 1, marks,
                             str(record["completion_tokens"]) + " tok"))
                else:
                    print("  %-20s %-8s c%-2d run%d  UNMEASURED %s"
                          % (name, arm_name, args.concurrency, run + 1,
                             _stated(record)))
            continue

        for name, prompt, system, arm_name, params in jobs:
                record = run_one(args.base_url, args.model, prompt, params,
                                 system, args.timeout)
                record.update({"case": name, "arm": arm_name, "run": run + 1})
                records.append(record)
                state = record["status"]
                if state == "measured":
                    marks = ",".join(record["tags"]) or "-"
                    print("  %-20s %-8s run%d  %-12s %s"
                          % (name, arm_name, run + 1, marks,
                             str(record["completion_tokens"]) + " tok"))
                else:
                    print("  %-20s %-8s run%d  UNMEASURED %s"
                          % (name, arm_name, run + 1, _stated(record)))

    for _ in range(args.repeat_long):
        record = run_one(args.base_url, args.model,
                         GOLDEN_PROMPTS[1][1],
                         budget_for("long_english", GREEDY, args.max_tokens),
                         None, args.timeout)
        record.update({"case": "long_english", "arm": "greedy_long", "run": "extra"})
        records.append(record)

    # Greedy determinism is its own claim: the same prompt at temperature 0 must
    # produce the same bytes. A difference here means SERVING changed under a
    # fixed input, which is the strongest signal available and needs no reference.
    # A BYTE-IDENTITY CLAIM NEEDS TWO TRIALS, AND ONE TRIAL IS NOT ONE VOTE.
    # MEASURED 2026-12-08 at a1e8c6a: run with the default --runs 1, every case
    # contributes exactly ONE greedy record, so each set below holds one element,
    # `len(texts) > 1` is never true, and drift is {} BY CONSTRUCTION. The report
    # below then printed "greedy drift: none (temperature 0 was byte-identical)" --
    # asserting byte-identity that was never compared.
    #
    # Beside that print, in the same run on the same endpoint, the invariance tool
    # measured the opposite:
    #
    #   --levels 1,8  ->  c=1 INVARIANT, c=8 DIVERGENT, 3 distinct outputs,
    #                     first departure ' ensuring' -> ' several', gap 0.0334 nats
    #
    # So the canary said "identical" and the fleet said "divergent", and the
    # canary was the one with no measurement behind the word. This is the lane's
    # own standing defect -- a tool reporting 0 total is a broken tool, not empty
    # data -- on the determinism axis, and it is the reason --runs exists.
    drift, drift_unmeasurable, drift_compared = greedy_drift(records)

    result = summary(records)
    result["greedy_drift"] = drift
    result["greedy_drift_cases_compared"] = drift_compared
    result["greedy_drift_unmeasurable"] = drift_unmeasurable
    result["greedy_drift_computable"] = bool(drift_compared) and not drift_unmeasurable
    result["greedy_drift_state"] = drift_state(
        result["measured"], drift_compared, drift_unmeasurable)
    result["endpoint"] = args.base_url
    result["model"] = args.model

    # READ THE HISTORY BEFORE THIS RUN IS APPENDED, or this run's own row would
    # be counted as a PRIOR run the moment it was written.
    if args.jsonl:
        # The run's OWN endpoint and model, so the prior-run totals can
        # say how much of the file was measured against the same stack.
        result["history"] = history_summary(args.jsonl,
                                            endpoint=args.base_url,
                                            model=args.model)
    else:
        # No path was given, so no comparison was attempted. This is not "0
        # prior runs" -- the standing class this lane keeps removing is a tool
        # reporting zero for a surface it never looked at.
        result["history"] = {
            "path": "", "readable": False, "prior_runs": 0,
            "prior_measured": 0, "prior_tagged": 0, "prior_unmeasured": 0,
            "tag_counts_ever": {}, "turn_rows": 0, "malformed_rows": 0,
            "scope_stated": bool(args.base_url and args.model),
            "endpoint": args.base_url, "model": args.model,
            "prior_runs_same_endpoint": 0, "prior_runs_other_endpoint": 0,
            "other_endpoints": {}, "prior_runs_scope_unknown": 0,
            "note": ("no --jsonl given, so there is no history to compare "
                     "against; this run's counts stand alone"),
        }


    print()
    print("  measured   %d" % result["measured"])
    print("  unmeasured %d" % result["unmeasured"])
    print("  tagged     %d  rate=%s (over %d scorable of %d measured)"
          % (result["tagged"], result["garble_rate"],
             result["scored"], result["measured"]))
    # A DECLARED STOP IS NOT AN OUTAGE, and until this line existed the hourly
    # report could not tell them apart. MEASURED 2026-12-13 on DESKTOP-V52NF2O:
    # with :8000 stopped by the owner's own instruction ("clear off the 5080 for
    # testing and don't let vllm auto come back"), this run printed
    #
    #     measured 0 / unmeasured 12 / tagged 0
    #     every row `unreachable (connection_refused)`
    #
    # and nothing said the endpoint was down ON PURPOSE. `connection_refused`
    # is the identical fact a crashed daemon produces, and the two remedies are
    # opposite: one says restart nothing, the other says start it.
    offline = _declared_offline(args.base_url)
    result["declared_offline"] = offline
    if offline and not result["measured"]:
        print("  DECLARED OFFLINE (not a fault, do not restart): %s" % offline)
    elif offline:
        # The host is in the exclusion table AND it answered. Both facts are
        # true and the reader needs both: it means somebody started a service
        # the owner had taken out of scope.
        print("  [!] this endpoint is DECLARED OFFLINE yet %d turn(s) answered "
              "-- it was started against the exclusion: %s"
              % (result["measured"], offline))
    if result["budget_exhausted"]:
        # NAMED, NOT COUNTED OUT QUIETLY. A run where a third of the turns were
        # cut off before they said anything is not a clean run, and an operator
        # who reads only `tagged` would take it for one.
        #
        # THE REMEDY HAS TO EXIST. It prescribed `--max-tokens` for as long as
        # the flag did not (rc=2, unrecognized argument), so the only action this
        # NOTE recommended was the one the tool would not accept. The flag is
        # real now, and the NOTE states the budget that actually ran so a second
        # run is comparable rather than merely different.
        #
        # AND THE NUMBER IT NAMED HAD TO BE THE RIGHT ONE. It named BASE_BUDGET
        # (96) for every case, but a case carrying a LONG_FORM_BUDGET runs at
        # that larger number and `budget_for` takes the MAX of the case's own
        # budget and the operator's floor. MEASURED 2026-12-03 on this module:
        # floors of 97, 256, 512 and 700 all left the `overlong` arm at 700, so
        # the operator could follow the NOTE to the letter and change nothing on
        # the very turns it named -- a remedy that does not exist, one layer in
        # from the flag that did not exist. The floor now comes from the runs
        # that were actually cut off.
        cases = result.get("budget_exhausted_cases") or {}
        floor = result.get("budget_floor_to_raise")
        if cases and floor is not None:
            named = ", ".join("%s at %d" % (c, b) for c, b in cases.items())
            remedy = ("--max-tokens above %d" % (floor - 1))
            tail = ("(cut off: %s; any floor at or below the largest of those "
                    "leaves that case unchanged)" % named)
        else:
            # The rows that were cut off do not record the budget they ran
            # under, so no floor can be shown to raise them. Saying so is the
            # honest answer; naming BASE_BUDGET again would repeat the defect.
            remedy = "a floor above the budget those cases ran under"
            tail = "(their records do not state that budget, so it is not " \
                   "quoted here)"
        print("  NOTE       %d turn(s) spent the whole max_tokens before "
              "emitting content and were NOT scored -- re-run with %s %s or "
              "this run measured no answer on them"
              % (result["budget_exhausted"], remedy, tail))
    history = result["history"]
    if not history["readable"]:
        # NOT a zero. A comparison that was never made must not read as "no
        # earlier garbles".
        print("  history    NOT COMPARED -- %s" % history["note"])
    elif history["prior_runs"] == 0:
        print("  history    %d prior run(s) -- %s"
              % (history["prior_runs"], history["note"] or "first run in file"))
    else:
        ever_tagged = history["prior_tagged"] + result["tagged"]
        ever_measured = history["prior_measured"] + result["measured"]
        print("  history    %d prior run(s): tagged %d / measured %d; with this "
              "run tagged %d / measured %d"
              % (history["prior_runs"], history["prior_tagged"],
                 history["prior_measured"], ever_tagged, ever_measured))
        # A TOTAL THAT SUMS ANOTHER MACHINE'S RUNS IS NOT A BASELINE for this
        # one. State the split whenever the file holds runs from elsewhere.
        other = history.get("prior_runs_other_endpoint") or 0
        if other:
            print("             %d of those prior run(s) were against a "
                  "DIFFERENT endpoint (%s); those totals are not a baseline "
                  "for this one"
                  % (other, ", ".join("%s x%d" % (k, v) for k, v in
                                       sorted(history["other_endpoints"].items()))))
        unknown = history.get("prior_runs_scope_unknown") or 0
        if unknown:
            print("             %d prior run(s) recorded no endpoint, so they "
                  "cannot be placed on either side of that split" % unknown)
        if history["tag_counts_ever"]:
            print("             tags seen across all runs: %s"
                  % history["tag_counts_ever"])
        if history["malformed_rows"]:
            print("             %d malformed line(s) skipped"
                  % history["malformed_rows"])
    if result["tag_counts"]:
        for name, count in result["tag_counts"].items():
            print("    %-24s %d" % (name, count))
    # DRIFT MEANS OPPOSITE THINGS AT DIFFERENT CONCURRENCY. MEASURED 2026-11-29
    # (vllm_batch_invariance, fa6f433): greedy decode is batch-INVARIANT at
    # concurrency 1 and DIVERGENT at 2, 4, 8 and 16 -- 2 distinct outputs of 8 in
    # three independent trials. So at concurrency > 1 drift is the EXPECTED result
    # and finding it proves nothing; at concurrency 1 it would mean serving changed
    # under a fixed input, the strongest signal this tool can produce.
    #
    # A c=8 run printing "GREEDY DRIFT: {'long_english': 5}" was therefore
    # reporting the endpoint's documented behaviour as an anomaly -- the same
    # one-verdict-two-causes defect this lane exists to remove.
    drift_expected = args.concurrency > 1
    result["drift_expected_at_this_concurrency"] = drift_expected
    if drift and drift_expected:
        print("  greedy drift: %s -- EXPECTED at concurrency %d (batch numerics, "
              "not a fault)" % (drift, args.concurrency))
    elif drift:
        print("  GREEDY DRIFT AT CONCURRENCY 1: %s -- serving changed under a "
              "fixed input; this is a real finding" % drift)
    elif drift_unmeasurable:
        # THE HONEST THIRD STATE. Not "none" (nothing was compared) and not a
        # finding (nothing diverged) -- the question was never asked.
        print("  greedy drift: NOT COMPUTABLE -- %d of %d greedy case(s) had ONE "
              "trial; pass --runs 2 to compare bytes"
              % (len(drift_unmeasurable),
                 len(drift_unmeasurable) + len(drift_compared)))
    elif not drift_compared:
        # THE FOURTH STATE, AND THE ONE AN OUTAGE LANDS IN. Not "none" and not
        # "not computable": ZERO greedy cases were measured at all, so there is
        # no case to have one trial of. Measured 2026-12-09 against a refused
        # :8000: greedy_drift returned ({}, [], []) -- empty on all three
        # returns -- and this branch printed "greedy drift: none (0 case(s)
        # compared over >=2 trials each; temperature 0 was byte-identical)" over
        # an endpoint that answered NOTHING.
        #
        # The parenthesis carried the truth (0 cases) while the sentence
        # asserted a byte-identity verdict, and the clause after the semicolon
        # claimed temperature-0 determinism on a run containing no
        # temperature-0 reply. An operator skimming that line reads
        # "deterministic" out of a total outage.
        #
        # Same absent-as-zero class the --runs flag was added to fix (a1e8c6a),
        # one state further out: that fix separated "one trial" from "two or
        # more" and left "no records at all" falling through to the word "none".
        print("  greedy drift: NOT MEASURED -- no greedy case produced a "
              "readable reply (%d unmeasured); the question was never asked"
              % result["unmeasured"])
    else:
        print("  greedy drift: none (%d case(s) compared over >=2 trials each; "
              "temperature 0 was byte-identical)" % len(drift_compared))

    if args.jsonl:
        # APPEND, NOT TRUNCATE. A canary's purpose is to compare this run against
        # previous ones; a file opened "w" leaves exactly one run in it, so drift
        # becomes undetectable by construction. Every earlier run of this tool
        # overwrote the last -- the same class as reading a cumulative counter once.
        with open(args.jsonl, "a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.write(json.dumps({"summary": result}, ensure_ascii=False) + "\n")
        print("  wrote %s (%d records)" % (args.jsonl, len(records)))

    # Exit non-zero only when the run itself is untrustworthy. A tagged garble is
    # a FINDING, which is what this tool is for; it is reported, not an error.
    return 0 if result["measured"] else 1


if __name__ == "__main__":
    sys.exit(main())
