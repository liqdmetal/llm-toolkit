"""What the endpoint said it served, for the bench/hard receipts.

MEASURED 2026-12-10 against the live lane at http://127.0.0.1:18451/v1: it
answers HTTP 200 to ANY model id and substitutes whatever it has loaded.

    asked qwen4-35b-a3b-darkfrost-1m  -> served qwen4-35b-a3b-darkfrost-3090
    asked qwen4-35b-a3b-1m-q4kxl      -> served qwen4-35b-a3b-darkfrost-3090
    asked qwen4-35b-a3b-darkfrost-3090-> served qwen4-35b-a3b-darkfrost-3090

Every script in this directory hardcodes the requested id `qwen4-35b-a3b-darkfrost-1m`
and none of them read `d["model"]`, so the four receipts of 2026-12-07 carry NO
model field at all: the published AIME/MMLU/needle numbers cannot be attributed to
any model, and nothing in the file says so. A missing field reads exactly like a
matching one.

This module is the same three-state verdict as attribution_of() in
../qwen4_bench_suite.py, kept here because these scripts are copied to the 5090 and
run standalone. The duplication is pinned, not free: the test loads both copies and
asserts they agree in every state.
"""

SERVED = set()

# Sentinel: a caller that passes no served_models wants the module's own record;
# a caller that passes None wants the empty set. Keeping those apart is what lets
# this copy agree with qwen4_bench_suite.py, where None already means empty.
_FROM_MODULE = object()


def record(d):
    """Remember the model a single response says it was served by. Absent -> nothing."""
    if isinstance(d, dict):
        m = d.get("model")
        if m:
            SERVED.add(m)
    return d


def attribution_of(requested_model, served_models=_FROM_MODULE):
    """Did the endpoint serve the model this receipt names? THREE states.

      reported_match  every response named the requested model
      substituted     the endpoint named a DIFFERENT model, so this receipt's
                      `model` line and this run do not describe the same thing
      not_reported    no response carried a `model` field, so nothing was ever
                      established. NOT a pass: unknown is not matching.
    """
    if served_models is _FROM_MODULE:
        served_models = SERVED
    served = sorted(m for m in (served_models or ()) if m)
    if not served:
        verdict = "not_reported"
        note = "no response stated a model; the served model is unknown"
    elif served == [requested_model]:
        verdict = "reported_match"
        note = "every response named the requested model"
    else:
        verdict = "substituted"
        note = ("the endpoint served a model this receipt did not name: "
                + ", ".join(served))
    return {"requested_model": requested_model, "served_models": served,
            "verdict": verdict, "note": note}
