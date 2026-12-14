"""Can a lane that answers ``/v1/models`` actually GENERATE? Measure, don't assume.

THE DEFECT THIS EXISTS FOR
--------------------------
MEASURED 2026-12-11 from this box, through the real endpoints:

    lane              /v1/models                       14-token generation
    loop :18451       200, 1 model                     OK, 0.27 s, finish=stop
    3090 :11434       200, 2 models                    TIMEOUT after 90 s

The 3090's ollama lane answered the availability probe and could not complete a
fourteen-token reply. Any tool that reads ``/v1/models`` as "this lane is up"
scores that lane as capacity, dispatches to it, and loses the work.

WHY IT IS THE STANDING DEFECT CLASS, NOT AN ODDITY
--------------------------------------------------
``bench/strata_sweep.py:110`` polls ``/v1/models`` and returns ``None`` when it
gets a 200 -- its readiness verdict. So a models-only lane is indistinguishable
from a serving lane to the only readiness check in this repo. The same shape was
already recorded here on three other axes (dtype_preflight's "every liveness
probe passes", ``bench_local`` residency, ``vllm_canary``'s absent-vs-zero rule):
a probe that answers a DIFFERENT question than the one its verdict implies.

THE RULE, STATED SO IT CANNOT DRIFT
-----------------------------------
A lane is AVAILABLE only if it both lists a model AND completes a generation.
``/v1/models`` answers "is an HTTP server there and does it have a model
configured" -- which is why ollama answers it for a model whose weights are not
resident. This module therefore refuses to call that state anything but
MODELS_ONLY, and states the generation attempt's outcome beside it.

WHY A SHORT GENERATION BUDGET IS PART OF THE MEASUREMENT
--------------------------------------------------------
The 3090 took more than 90 s to fail a 14-token request. A liveness probe that
inherits a 300 s decode budget is a probe that hangs. The default here is 20 s,
which is four orders of magnitude above the 0.27 s a working lane took, and the
timeout is stated in the verdict rather than being a hidden default.

WHAT IS DELIBERATELY NOT CLAIMED
--------------------------------
MODELS_ONLY is not "broken". It is "not proved able to answer". A slow lane that
exceeds the budget lands there too, and the verdict says which it was: the
generation attempt's own error text is carried through, so "timed out" and
"returned an HTTP error" never collapse into one word.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.request

#: A working lane answered in 0.27 s (measured 2026-12-11). 20 s is 74x that, so
#: a timeout here is a statement about the lane, not about impatience.
GEN_TIMEOUT = 20.0
MODELS_TIMEOUT = 6.0

#: The five states a lane can be in, and nothing else. No "unknown": an
#: unmeasured lane is UNREACHABLE with the reason named, never a silent pass.
#: MODEL_REFUSED exists so a lane that ANSWERS and rejects the model we asked
#: is not filed beside one that never answered at all: a lane that 4xx's a chat
#: completion for one advertised id is reachable capacity with a bad model id
#: picked, and the fix is "ask another", not "restart the server".
AVAILABLE = "AVAILABLE"
MODEL_SUBSTITUTED = "MODEL_SUBSTITUTED"
MODELS_ONLY = "MODELS_ONLY"
MODEL_REFUSED = "MODEL_REFUSED"
ANSWERLESS = "ANSWERLESS"
REFUSED = "REFUSED"
UNREACHABLE = "UNREACHABLE"

STATES = (AVAILABLE, MODEL_SUBSTITUTED, MODELS_ONLY, MODEL_REFUSED,
          ANSWERLESS, REFUSED, UNREACHABLE)


#: How much of an HTTP error body is carried into a verdict. A lane that fails
#: to allocate says so in its first few hundred characters; the rest is stack.
ERROR_CAUSE_CHARS = 400


def _error_cause(exc):
    """The server's own words for a failed request, bounded, or a stated blank.

    Never raises and never returns an empty string: a body that cannot be read
    is a fact about the body and is said as one, rather than silently becoming
    "no cause".
    """
    try:
        raw = exc.read()
    except Exception as read_failure:
        return "body unreadable (%s)" % type(read_failure).__name__
    if not raw:
        return "empty body"
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return "empty body"
    text = " ".join(text.split())
    if len(text) > ERROR_CAUSE_CHARS:
        return text[:ERROR_CAUSE_CHARS] + "..."
    return text


def _request(url, payload=None, timeout=MODELS_TIMEOUT, api_key=None):
    """One HTTP call. Returns (status_or_None, body_or_error_text)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        # The STATUS is the verdict; the BODY is the cause. Keeping only the
        # code threw the cause away: MEASURED 2026-12-12, the 3090 answers 500
        # after ~112 s with "llama-server process has terminated ... failed to
        # allocate Vulkan0 buffer of size 180162560 ... failed to allocate
        # compute pp buffers" and this function returned the 8-byte string
        # "HTTP 500". The one fact that says WHICH component to restart was in
        # the body and was dropped. Still prefixed "HTTP <code>" so every
        # existing startswith() reader and every log keeps its meaning.
        return exc.code, "HTTP %s: %s" % (exc.code, _error_cause(exc))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        # The CLASS comes first: it is the only signal that tells a refusal from a
        # timeout, and the exception type is where urllib puts it.
        return None, "%s: %s: %s" % (dial_failure(exc), type(exc).__name__,
                                     str(exc)[:100])


#: The dial failures whose REMEDIES are opposite, named separately. curl's
#: rc 7 and rc 28 make the same split on the command line, but this module never
#: runs curl: it calls urllib, which raises instead. MEASURED 2026-12-13 from this
#: box, urllib against four shapes --
#:     127.0.0.1:18453      ConnectionRefusedError   nothing on that address
#:     127.0.0.1:8090       ConnectionResetError   something there, hung up
#:     192.168.1.124:18451   TimeoutError            filtered, not absent
#:     no-such-host.invalid  gaierror                the name did not resolve
#: -- so the verdict is carried by the EXCEPTION TYPE and never by a return code.
DIAL_REFUSED = "connection refused"
DIAL_TIMEOUT = "timed out"
DIAL_RESET = "connection reset"
DIAL_UNRESOLVED = "name did not resolve"


def dial_failure(exc):
    """Which dial failure this is, from what the socket actually raised.

    A refusal says the address is empty and the fix is to start or re-point the
    lane; a timeout says something may well be there and the fix is a route or a
    firewall. Folding them into one word makes a filtered port look like a dead
    lane, which is the diagnosis this whole report exists to avoid.
    """
    cause = getattr(exc, "reason", exc)
    if isinstance(cause, ConnectionRefusedError):
        return DIAL_REFUSED
    if isinstance(cause, TimeoutError):
        return DIAL_TIMEOUT
    if isinstance(cause, ConnectionResetError):
        return DIAL_RESET
    if isinstance(cause, socket.gaierror):
        return DIAL_UNRESOLVED
    return "dial failed"


def _api_root(base):
    """The base with any trailing ``/v1`` removed, so one join cannot double it.

    MEASURED 2026-12-23 on DESKTOP-V52NF2O: `--base http://192.168.1.124:11434/v1`
    -- the spelling the CLI's own help invites, since every lane documents its
    endpoint as `<addr>/v1` -- produced `GET /v1/v1/models`, ollama answered
    **404**, and the verdict was

        REFUSED, "the endpoint answered 404"

    for a lane whose `/v1/models` answers **200 with 2 models**. The probe blamed
    the LANE for its own path, and REFUSED reads as "fix the credential" in the
    state ladder, so a caller following the help text was told to repair the
    wrong thing.

    The same doubling hit `generate()`, which meant a lane spelled both ways
    could list nothing and generate nothing while being perfectly healthy. A
    normalizer is not a convenience here: the state ladder has no slot for "the
    probe built a bad URL", so the bug had to be impossible rather than reported.
    """
    root = (base or "").rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


def list_models(base, api_key=None):
    """The ids a lane advertises, or an error. Never returns [] for a failure.

    A failure is (None, reason) and an empty list is ([], None): "the server
    answered and has no model" is a different fact from "nothing answered". A
    caller that folds them reports a down lane as an idle one.
    """
    status, body = _request(_api_root(base) + "/v1/models", api_key=api_key)
    if status is None:
        return None, body
    if status != 200:
        return None, body
    try:
        doc = json.loads(body)
    except ValueError as exc:
        return None, "unparseable /v1/models body: %s" % exc
    ids = [m.get("id") for m in doc.get("data") or [] if isinstance(m, dict)]
    return [i for i in ids if i], None


def generate(base, model, prompt="Reply with exactly: OK", max_tokens=16,
             timeout=GEN_TIMEOUT, api_key=None):
    """One greedy generation. Returns a verdict dict; states its own outcome.

    ``reached`` is False only when no HTTP answer came back at all -- that is
    the one case where we cannot say whether the model produced anything.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    started = time.time()
    status, body = _request(_api_root(base) + "/v1/chat/completions",
                            payload=payload, timeout=timeout, api_key=api_key)
    elapsed = round(time.time() - started, 3)
    if status is None:
        return {"reached": False, "seconds": elapsed, "error": body,
                "status": None, "model": model,
                "content": None, "finish_reason": None,
                "completion_tokens": None}
    if status != 200:
        # status is carried, not folded into the error text: a 4xx is the model
        # being refused and a 5xx/None is the lane failing, and only the status
        # tells them apart after the fact.
        return {"reached": False, "seconds": elapsed, "error": body,
                "status": status, "model": model,
                "content": None, "finish_reason": None,
                "completion_tokens": None}
    try:
        doc = json.loads(body)
    except ValueError as exc:
        return {"reached": True, "seconds": elapsed,
                "error": "unparseable body: %s" % exc, "status": status,
                "model": model, "content": None,
                "finish_reason": None, "completion_tokens": None}
    choice = (doc.get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    usage = doc.get("usage") or {}
    return {
        "reached": True,
        "seconds": elapsed,
        "error": None,
        "status": status,
        "model": model,
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        # absent stays None: a reply with no usage block did not complete zero
        # tokens, it reported nothing.
        "completion_tokens": usage.get("completion_tokens"),
        "served_model": doc.get("model"),
    }


DECODE_SMALL_TOKENS = 2
DECODE_LARGE_TOKENS = 34


def measure_decode(base, model, api_key=None, timeout=GEN_TIMEOUT,
                   small_tokens=DECODE_SMALL_TOKENS,
                   large_tokens=DECODE_LARGE_TOKENS):
    """Decode rate by DELTA -- the only number this module will call a rate.

    A single call's ``completion_tokens / elapsed`` is NOT a decode rate: it
    carries prefill, queueing and the fixed per-request cost, and for a short
    completion those dominate the arithmetic entirely. Two calls that differ
    only in ``max_tokens`` cancel every constant cost, so the difference in
    completion tokens over the difference in elapsed time is the marginal cost
    of one token. That is what is reported here and nothing else.

    Every way the delta can fail is a stated ``reason`` with ``tps`` None, never
    a zero: a lane that reports no usage, and a lane that stopped at the same
    cap in both arms, would both divide by zero and print 0.0 tok/s -- an
    unmeasured lane and an infinitely slow one read the same.
    """
    small = generate(base, model, max_tokens=small_tokens, timeout=timeout,
                     api_key=api_key)
    large = generate(base, model, max_tokens=large_tokens, timeout=timeout,
                     api_key=api_key)
    out = {"tps": None, "method": "delta",
           "small_tokens": small.get("completion_tokens"),
           "large_tokens": large.get("completion_tokens"),
           "small_seconds": small.get("seconds"),
           "large_seconds": large.get("seconds"),
           "tokens_delta": None, "seconds_delta": None, "reason": None}
    for label, arm in (("small", small), ("large", large)):
        if not arm.get("reached"):
            out["reason"] = ("the %s arm never answered (%s), so there is no "
                             "pair to difference" % (label, arm.get("error") or "no answer"))
            return out
        if arm.get("completion_tokens") is None:
            out["reason"] = ("the %s arm answered but reported no "
                             "usage.completion_tokens, so there is no token count to "
                             "difference -- an absent count is not zero" % label)
            return out
    tokens_delta = out["large_tokens"] - out["small_tokens"]
    seconds_delta = (large.get("seconds") or 0.0) - (small.get("seconds") or 0.0)
    out["tokens_delta"] = tokens_delta
    out["seconds_delta"] = round(seconds_delta, 3)
    if tokens_delta <= 0:
        out["reason"] = ("both arms completed the same %d token(s) -- the lane stopped "
                         "at its own cap, so the difference carries no decode time and "
                         "no rate is attributable" % out["large_tokens"])
        return out
    if seconds_delta <= 0:
        out["reason"] = ("the arm asking for %d more token(s) was not slower (%.3fs), "
                         "so no decode time is attributable" % (tokens_delta, seconds_delta))
        return out
    out["tps"] = round(tokens_delta / seconds_delta, 2)
    return out


def classify(models_state, gen, decode=None, key_supplied=False):
    """The verdict, from two measurements that are kept separate until here."""
    ids, models_error = models_state
    if ids is None:
        # No model list. Distinguish a REFUSAL from silence, because their
        # remedies are opposite: fix the credential versus fix the route.
        if models_error and models_error.startswith("HTTP 401"):
            if key_supplied:
                return REFUSED, ("the endpoint answered 401 to a request that carried a bearer key -- the key was rejected; a different key is required")
            return REFUSED, "the endpoint answered 401; a key is required"
        if models_error and models_error.startswith("HTTP "):
            return REFUSED, "the endpoint answered %s" % models_error[5:]
        return UNREACHABLE, "nothing answered /v1/models (%s)" % (models_error or "")
    if not ids:
        return MODELS_ONLY, ("the lane answered /v1/models with zero models, so "
                             "it cannot be asked to generate")
    if not gen.get("reached"):
        status = gen.get("status")
        if status is not None and 400 <= status < 500:
            return MODEL_REFUSED, (
                "/v1/models lists %d model(s) and %r was refused with HTTP %s "
                "-- the lane answered, so this is a model id it will not serve "
                "a chat completion for, not a lane that cannot generate"
                % (len(ids), gen.get("model"), status))
        return MODELS_ONLY, (
            "/v1/models lists %d model(s) but the generation never came back "
            "(%s) -- the availability probe answers a different question"
            % (len(ids), gen.get("error") or "no answer"))
    if not (gen.get("content") or "").strip():
        return ANSWERLESS, (
            "the generation completed in %.3fs but returned no answer text "
            "(finish_reason=%r, completion_tokens=%r); tokens billed into "
            "reasoning are not an answer"
            % (gen.get("seconds") or 0.0, gen.get("finish_reason"),
               gen.get("completion_tokens")))
    requested = gen.get("model")
    served = gen.get("served_model")
    if served and requested and served != requested:
        return MODEL_SUBSTITUTED, (
            "/v1/models lists %d model(s) and a generation completed in "
            "%.3fs, but the reply names %r where %r was asked for -- the "
            "endpoint served a model it was not asked to serve, so this "
            "lane is not the capacity the request named. An absent model "
            "field is NOT this state: nothing reported is unknown, and "
            "unknown is not a substitution"
            % (len(ids), gen.get("seconds") or 0.0, served, requested))
    if decode is not None and decode.get("tps") is not None:
        tail = ("; decode %.2f tok/s by delta (%d token(s) over %.3fs, not "
                "tokens/wall)" % (decode["tps"], decode["tokens_delta"],
                                  decode["seconds_delta"]))
    elif decode is not None:
        tail = ("; decode NOT measured (%s) -- the elapsed time above is not a "
                "decode rate" % decode.get("reason"))
    else:
        tail = "; elapsed time is not a decode rate (run --decode-rate for one)"
    return AVAILABLE, ("listed %d model(s) and answered in %.3fs%s"
                       % (len(ids), gen.get("seconds") or 0.0, tail))


def probe(base, model=None, api_key=None, gen_timeout=GEN_TIMEOUT,
          measure_decode_rate=False):
    """Probe one lane and return everything the verdict was computed from.

    When ``model`` is not named, every advertised id is tried in the order the
    lane lists them and the first one the generation endpoint does not refuse
    is the one asked. A lane that advertises an embedding model beside a chat
    model must not read MODELS_ONLY because list order put the embedder first:
    that is the lane's capacity condemned by a choice this probe made.

    Every attempt is kept in ``attempts`` so the report says which ids were
    asked and how each answered, rather than only which one survived.
    """
    ids, models_error = list_models(base, api_key=api_key)
    attempts = []
    gen = {}
    chosen = None
    if ids:
        candidates = [model] if model else list(ids)
        last = None
        for candidate in candidates:
            attempt = generate(base, candidate, timeout=gen_timeout,
                               api_key=api_key)
            attempts.append({"model": candidate,
                             "status": attempt.get("status"),
                             "seconds": attempt.get("seconds"),
                             "error": attempt.get("error")})
            last = (attempt, candidate)
            status = attempt.get("status")
            if not (status is not None and 400 <= status < 500):
                break          # answered, timed out or errored: stop asking
        if last is not None:
            gen, chosen = last
    elif ids is not None:
        gen = {"reached": False, "error": "no model name to ask for",
               "status": None, "model": None, "seconds": None,
               "content": None, "finish_reason": None,
               "completion_tokens": None}
    decode = None
    if measure_decode_rate and ids and chosen is not None:
        decode = globals()["measure_decode"](base, chosen, api_key=api_key,
                                             timeout=gen_timeout)
    state, reason = classify((ids, models_error), gen, decode=decode,
                             key_supplied=bool(api_key))
    return {
        "base": base,
        "model": chosen,
        "models": ids,
        "models_error": models_error,
        "attempts": attempts,
        "generation": gen,
        "decode": decode,
        "state": state,
        "reason": reason,
    }


def render(rows):
    """One line per lane. Every state is printed, including the clean one."""
    out = ["%-22s %-12s %s" % ("lane", "state", "why")]
    for row in rows:
        out.append("%-22s %-12s %s"
                   % (row["base"], row["state"], row["reason"]))
    available = sum(1 for r in rows if r["state"] == AVAILABLE)
    substituted = [r for r in rows if r["state"] == MODEL_SUBSTITUTED]
    for row in substituted:
        out.append("%-22s MODEL_SUBSTITUTED -- see the line above" % row["base"])
    out.append("")
    out.append("%d of %d lane(s) AVAILABLE. A lane is AVAILABLE only if it "
               "listed a model AND completed a generation; /v1/models alone is "
               "MODELS_ONLY, which is not capacity." % (available, len(rows)))
    if substituted:
        out.append("%d lane(s) served a model they were not asked for; a "
                   "substituted lane is NOT AVAILABLE and NOT dead -- the "
                   "remedy is to ask for the id it actually holds."
                   % len(substituted))
    return "\n".join(out)


def _resolve_api_key(args):
    """The bearer key from --api-key-file, then --api-key-env, else None.

    A key-gated lane answers 401 to /v1/models and reads REFUSED, which is a
    verdict about the credential and says nothing about whether the lane can
    generate. Every function below main() already took ``api_key``; main() had
    no way to supply one, so the 5090's serving lane -- 401 to every caller
    without the key -- could only ever be measured as REFUSED from the CLI.
    """
    if getattr(args, "api_key_file", None):
        try:
            with open(args.api_key_file, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        return line
        except OSError as exc:
            raise SystemExit("--api-key-file %s could not be read: %s"
                             % (args.api_key_file, exc))
        raise SystemExit("--api-key-file %s held no key line" % args.api_key_file)
    if getattr(args, "api_key_env", None):
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit("--api-key-env %s is not set in this environment; "
                             "saying nothing and probing anyway would report "
                             "the lane REFUSED for want of a key nobody "
                             "passed" % args.api_key_env)
        return key
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", action="append", required=True,
                    help="Lane base URL, repeatable (e.g. http://127.0.0.1:18451)")
    ap.add_argument("--model", default=None,
                    help="Model id to ask for; defaults to the first listed")
    ap.add_argument("--gen-timeout", type=float, default=GEN_TIMEOUT)
    ap.add_argument("--decode-rate", action="store_true",
                    help="measure decode by the DELTA method (two generations per "
                         "lane); the rate is never derived from tokens/wall")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--api-key-env", default=None,
                    help="name of the environment variable holding the bearer "
                         "key; the key is read from the environment and never "
                         "printed or written into a receipt")
    ap.add_argument("--api-key-file", default=None,
                    help="file whose first non-comment line is the key")
    args = ap.parse_args(argv)

    if not 1.0 <= args.gen_timeout <= 300.0:
        raise SystemExit("--gen-timeout must be 1..300 s; a liveness probe that "
                         "inherits a decode budget is a probe that hangs")

    api_key = _resolve_api_key(args)

    rows = [probe(base, model=args.model, gen_timeout=args.gen_timeout,
                  measure_decode_rate=args.decode_rate, api_key=api_key)
            for base in args.base]
    if args.json:
        print(json.dumps({"lanes": rows,
                          "available": sum(1 for r in rows
                                           if r["state"] == AVAILABLE)}, indent=2))
    else:
        print(render(rows))

    # Nonzero when any lane is not usable capacity, so this can gate a router.
    return 0 if all(r["state"] == AVAILABLE for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
