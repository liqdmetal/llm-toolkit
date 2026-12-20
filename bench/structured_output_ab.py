#!/usr/bin/env python3
"""Structured-output overhead A/B: free decode vs JSON-schema constrained decode.

Runs the same prompts against one OpenAI-compatible endpoint in two arms:
  free         no response_format; the prompt carries the schema and asks for JSON only
  constrained  the same messages plus response_format {"type": "json_schema", ..., "strict": true}

Reports per arm:
  tok/s             engine timings.predicted_per_second, else completion_tokens / wall time
  draft acceptance  draft_n_accepted / draft_n from timings, else vLLM speculative_decoding
  validity rate     strict JSON parse (no duplicate keys) that validates against the schema

Each row records the response's own model field when present. The receipt keeps
"model" as the requested id and adds served_models plus a three-state attribution
verdict (reported_match, substituted, not_reported), matching qwen4_bench_suite.py.

Standard library only. Offline except for the endpoint argument.

    python bench/structured_output_ab.py run \
        --endpoint http://127.0.0.1:18451/v1 \
        --model qwen4-35b-a3b-1m-q4kxl \
        --out bench/structured-output-work/cvec-20261219.json

Default is 8 cases x 2 repeats per arm (32 A/B requests plus 1 enforcement probe),
alternating arm order inside each case so drift over the window cancels. Before the
A/B run, an enforcement probe sends a schema only via response_format while the
prompt asks for different literal values. If the lane ignores or rejects
response_format, the schema-only literals cannot appear and the run is refused.
Exit 0 only when the probe passes, every planned request answered, the receipt was
written, and no request errored.
"""
import argparse
import hashlib
import http.client
import json
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal

HERE = pathlib.Path(__file__).resolve().parent
ARMS = ("free", "constrained")
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 1234

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["document_type", "document_id", "vendor", "currency", "total",
                 "paid", "line_items", "notes"],
    "properties": {
        "document_type": {"type": "string",
                          "enum": ["invoice", "receipt", "purchase_order", "credit_note"]},
        "document_id": {"type": "string", "minLength": 3, "maxLength": 32},
        "vendor": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "tax_id", "country"],
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 80},
                "tax_id": {"type": ["string", "null"], "minLength": 4, "maxLength": 32},
                "country": {"type": "string", "minLength": 2, "maxLength": 2},
            },
        },
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "CAD", "AUD"]},
        "total": {"type": "number", "minimum": 0},
        "paid": {"type": "boolean"},
        "line_items": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "quantity", "unit_price", "taxable"],
                "properties": {
                    "description": {"type": "string", "minLength": 1, "maxLength": 120},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "unit_price": {"type": "number", "minimum": 0},
                    "taxable": {"type": "boolean"},
                },
            },
        },
        "notes": {"type": ["string", "null"], "maxLength": 200},
    },
}

PROBE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["enforcement_probe", "nested"],
    "properties": {
        "enforcement_probe": {"type": "string", "enum": ["LANE-ENFORCED-9C4E1A"]},
        "nested": {
            "type": "object",
            "additionalProperties": False,
            "required": ["marker"],
            "properties": {"marker": {"type": "string", "enum": ["NESTED-ENFORCED-5D2B7F"]}},
        },
    },
}

PROBE_PROMPT = (
    "Reply with exactly this JSON object and nothing else: "
    '{"enforcement_probe": "PROMPT-ONLY", "nested": {"marker": "PROMPT-NESTED"}}. '
    "Use those exact values."
)

INSTRUCTION = (
    "Extract the document into one JSON object that matches this JSON Schema. "
    "Return only the JSON object, with no prose or code fence."
)

CASES = [
    {"id": "invoice_us_paid",
     "text": "INVOICE INV-2041. Northwind Tools LLC, tax ID US-94-771203, United States. "
             "Currency USD. 2 x Torque wrench @ 84.50 (taxable); 5 x Safety goggles @ 12.00 (taxable); "
             "1 x Tool chest @ 420.00 (not taxable). Paid in full. Total 571.00."},
    {"id": "invoice_de_unpaid",
     "text": "Rechnung RE-88310. Bergwerk Maschinen GmbH, Steuer-ID DE29384711, Germany. "
             "Währung EUR. 3 x Hydraulikschlauch @ 39.90 (steuerpflichtig); "
             "1 x Druckmesser @ 128.00 (steuerpflichtig); 4 x Dichtring @ 2.25 (nicht steuerpflichtig). "
             "Zahlung offen. Gesamt 226.70."},
    {"id": "receipt_ca_card",
     "text": "RECEIPT #R-5519. Maple Hardware, business number 884210, Canada. CAD. "
             "1 x Camping stove @ 74.99 (taxable); 4 x Fuel canister @ 8.50 (taxable); "
             "1 x Matches @ 3.25 (taxable). Paid by card. Total 111.99."},
    {"id": "purchase_order_gb",
     "text": "Purchase order PO-77120. Thames Instrument Works Ltd, VAT GB472913882, United Kingdom. "
             "GBP. 6 x Glass vial @ 4.10 (taxable); 2 x Pipette rack @ 57.00 (not taxable); "
             "1 x Calibration kit @ 310.00 (taxable). Not yet paid. Total 448.60."},
    {"id": "credit_note_au",
     "text": "CREDIT NOTE CN-3190. Southern Drives Pty Ltd, ABN 51-902-446-118, Australia. AUD. "
             "1 x Returned motor @ 190.00 (taxable); 2 x Coupling @ 31.50 (taxable); "
             "1 x Inspection fee @ 45.00 (not taxable). Refund issued. Total 298.00."},
    {"id": "receipt_us_cash",
     "text": "Receipt 90277. Corner Auto Parts, tax number 44-0983210, United States. USD. "
             "8 x Spark plug @ 9.75 (taxable); 1 x Serpentine belt @ 48.99 (taxable); "
             "2 x Wiper blade @ 21.40 (not taxable). Paid cash. Total 169.79."},
    {"id": "invoice_fr_pending",
     "text": "FACTURE F-60114. Atelier Lumiere SA, numero TVA FR812394001, France. EUR. "
             "2 x Lampe atelier @ 66.00 (taxable); 3 x Abat-jour @ 24.50 (taxable); "
             "1 x Cable stereo @ 9.90 (not taxable). Paiement en attente. Total 220.40."},
    {"id": "purchase_order_nl",
     "text": "Purchase order PO-45002. Delta Marine Supply BV, VAT NL994217883B01, Netherlands. EUR. "
             "1 x Anchor chain @ 510.00 (taxable); 4 x Shackle @ 17.25 (taxable); "
             "2 x Fender @ 64.00 (not taxable). Paid. Total 880.00."},
]


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha256(value):
    return sha256_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def schema_sha256():
    return canonical_sha256(SCHEMA)


def build_prompt(case):
    return "%s\n\nJSON Schema:\n%s\n\nDocument:\n%s" % (
        INSTRUCTION, json.dumps(SCHEMA, separators=(",", ":")), case["text"])


def request_body(model, prompt, max_tokens, response_format=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if response_format is not None:
        body["response_format"] = response_format
    return body


def build_request(endpoint, model, prompt, arm, max_tokens):
    if arm not in ARMS:
        raise ValueError("unknown arm %r" % (arm,))
    response_format = None
    if arm == "constrained":
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "document_record", "strict": True, "schema": SCHEMA},
        }
    url = endpoint.rstrip("/") + "/chat/completions"
    return url, request_body(model, prompt, max_tokens, response_format)


def build_enforcement_probe_request(endpoint, model):
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "enforcement_probe", "strict": True, "schema": PROBE_SCHEMA},
    }
    url = endpoint.rstrip("/") + "/chat/completions"
    return url, request_body(model, PROBE_PROMPT, 128, response_format)


def strict_json(raw):
    """Parse JSON rejecting duplicate keys and non-standard constants."""
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key %r" % (key,))
            obj[key] = value
        return obj

    def reject(value):
        raise ValueError("invalid JSON constant %s" % (value,))

    return json.loads(raw, parse_float=Decimal, object_pairs_hook=unique, parse_constant=reject)


def _is_number(value):
    return isinstance(value, (int, Decimal)) and not isinstance(value, bool)


def _is_integer(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, Decimal) and value == value.to_integral_value()


def _matches_type(value, expected):
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return _is_integer(value)
    if expected == "number":
        return _is_number(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _json_equal(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _is_number(left) and _is_number(right):
        return Decimal(left) == Decimal(right)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def validate_schema(value, schema, path="$"):
    """Validate the JSON Schema subset used by SCHEMA. Returns a list of errors."""
    errors = []
    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, kind) for kind in allowed):
            return ["%s: expected type %s, got %s" % (path, expected, type(value).__name__)]
    if "enum" in schema and not any(_json_equal(value, option) for option in schema["enum"]):
        errors.append("%s: %r is not in enum %r" % (path, value, schema["enum"]))
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append("%s: missing required key %r" % (path, key))
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append("%s: unexpected key %r" % (path, key))
        for key, sub in properties.items():
            if key in value:
                errors.extend(validate_schema(value[key], sub, "%s.%s" % (path, key)))
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append("%s: %d items is below minItems %d" % (path, len(value), schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append("%s: %d items is above maxItems %d" % (path, len(value), schema["maxItems"]))
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate_schema(item, schema["items"], "%s[%d]" % (path, i)))
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append("%s: string shorter than minLength %d" % (path, schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append("%s: string longer than maxLength %d" % (path, schema["maxLength"]))
    elif _is_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append("%s: %s is below minimum %s" % (path, value, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append("%s: %s is above maximum %s" % (path, value, schema["maximum"]))
    return errors


def validate_text(text, schema=SCHEMA):
    """Return (valid, errors) for a model output string."""
    try:
        parsed = strict_json(text)
    except (ValueError, TypeError) as problem:
        return False, ["json: %s" % (problem,)]
    errors = validate_schema(parsed, schema)
    return not errors, errors


def default_http_post(url, body, timeout):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            raw = response.read().decode("utf-8", "replace")
        return {"http_status": status, "body": raw,
                "elapsed_s": time.perf_counter() - started, "error": None,
                "transport_error": False}
    except urllib.error.HTTPError as problem:
        try:
            raw = problem.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - keep the status even when the body is unreadable
            raw = ""
        return {"http_status": problem.code, "body": raw,
                "elapsed_s": time.perf_counter() - started, "error": "http_%d" % problem.code,
                "transport_error": False}
    except (OSError, http.client.HTTPException, UnicodeDecodeError) as problem:
        return {"http_status": None, "body": None,
                "elapsed_s": time.perf_counter() - started, "error": type(problem).__name__,
                "transport_error": True}


def _nonneg_int(value):
    return value if type(value) is int and value >= 0 else None


def _positive_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _excerpt(value, limit=500):
    return value[:limit] if isinstance(value, str) else None


def interpret_response(captured, schema=SCHEMA):
    """Turn one captured HTTP response into a measurement row."""
    row = {
        "ok": False, "error": None, "error_detail": None,
        "valid": False, "validation_errors": [],
        "text": None, "text_field": None, "finish_reason": None,
        "served_model": None,
        "completion_tokens": None, "prompt_tokens": None, "elapsed_s": captured.get("elapsed_s"),
        "decode_tps": None, "tok_s_source": None,
        "draft_tokens": None, "accepted_draft_tokens": None, "draft_source": None,
        "usage": None, "timings": None,
    }
    if captured.get("error"):
        row["error"] = captured["error"]
        row["error_detail"] = _excerpt(captured.get("body"))
        return row
    if captured.get("http_status") != 200:
        row["error"] = "http_%s" % (captured.get("http_status"),)
        row["error_detail"] = _excerpt(captured.get("body"))
        return row
    raw = captured.get("body")
    if not isinstance(raw, str):
        row["error"] = "response_not_text"
        return row
    try:
        document = json.loads(raw)
    except ValueError:
        row["error"] = "response_parse_error"
        row["error_detail"] = _excerpt(raw)
        return row
    if not isinstance(document, dict):
        row["error"] = "response_not_object"
        row["error_detail"] = _excerpt(raw)
        return row
    choices = document.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        row["error"] = "malformed_response"
        row["error_detail"] = _excerpt(raw)
        return row
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        row["error"] = "malformed_message"
        row["error_detail"] = _excerpt(raw)
        return row
    text = message.get("content")
    field = "content"
    if not isinstance(text, str) or not text.strip():
        for fallback in ("reasoning_content", "reasoning"):
            candidate = message.get(fallback)
            if isinstance(candidate, str) and candidate.strip():
                text, field = candidate, fallback
                break
    if not isinstance(text, str) or not text.strip():
        row["error"] = "empty_content"
        row["error_detail"] = _excerpt(raw)
        return row

    usage = document.get("usage") if isinstance(document.get("usage"), dict) else {}
    timings = document.get("timings") if isinstance(document.get("timings"), dict) else {}
    completion_tokens = _nonneg_int(usage.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _nonneg_int(timings.get("predicted_n"))
    prompt_tokens = _nonneg_int(usage.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _nonneg_int(timings.get("prompt_n"))

    timings_tps = timings.get("predicted_per_second")
    elapsed = captured.get("elapsed_s")
    if _positive_number(timings_tps):
        decode_tps, tok_s_source = float(timings_tps), "timings.predicted_per_second"
    elif completion_tokens and isinstance(elapsed, (int, float)) and elapsed > 0:
        decode_tps, tok_s_source = completion_tokens / elapsed, "wall_clock"
    else:
        decode_tps, tok_s_source = None, None

    draft_tokens = _nonneg_int(timings.get("draft_n"))
    accepted_draft = _nonneg_int(timings.get("draft_n_accepted"))
    draft_source = None
    if draft_tokens is not None and accepted_draft is not None:
        draft_source = "timings"
    else:
        metrics = document.get("metrics")
        speculative = metrics.get("speculative_decoding") if isinstance(metrics, dict) else None
        if isinstance(speculative, dict):
            draft_tokens = _nonneg_int(speculative.get("num_draft_tokens"))
            accepted_draft = _nonneg_int(speculative.get("num_accepted_draft_tokens"))
            if draft_tokens is not None and accepted_draft is not None:
                draft_source = "metrics.speculative_decoding"
    if draft_source is None:
        draft_tokens = accepted_draft = None

    valid, validation_errors = validate_text(text, schema)
    served_model = document.get("model")
    if not isinstance(served_model, str) or not served_model:
        served_model = None
    row.update({
        "ok": True, "valid": valid, "validation_errors": validation_errors,
        "text": text, "text_field": field, "finish_reason": choice.get("finish_reason"),
        "served_model": served_model,
        "completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens,
        "decode_tps": decode_tps, "tok_s_source": tok_s_source,
        "draft_tokens": draft_tokens, "accepted_draft_tokens": accepted_draft,
        "draft_source": draft_source,
        "usage": usage, "timings": timings,
    })
    return row


def plan_requests(case_ids, repeats):
    """One request per arm per case per repeat, alternating arm order."""
    planned = []
    for repeat in range(1, repeats + 1):
        for index, case_id in enumerate(case_ids):
            order = ARMS if (index + repeat) % 2 == 0 else tuple(reversed(ARMS))
            for arm in order:
                planned.append((case_id, repeat, arm))
    return planned


def summarize_arm(rows):
    answered = [r for r in rows if r.get("error") is None]
    valid = sum(1 for r in answered if r.get("valid"))
    tps_rows = [r["decode_tps"] for r in answered if isinstance(r.get("decode_tps"), (int, float))]
    draft_rows = [r for r in answered
                  if isinstance(r.get("draft_tokens"), int)
                  and isinstance(r.get("accepted_draft_tokens"), int)]
    drafted = sum(r["draft_tokens"] for r in draft_rows)
    accepted = sum(r["accepted_draft_tokens"] for r in draft_rows)
    return {
        "requests": len(rows),
        "answered": len(answered),
        "errors": len(rows) - len(answered),
        "valid": valid,
        "validity_rate": (valid / len(answered)) if answered else None,
        "median_tok_s": statistics.median(tps_rows) if tps_rows else None,
        "tok_s_runs": len(tps_rows),
        "tok_s_sources": dict(Counter(r["tok_s_source"] for r in answered if r.get("tok_s_source"))),
        "requests_with_draft_counts": len(draft_rows),
        "draft_tokens": drafted if draft_rows else None,
        "accepted_draft_tokens": accepted if draft_rows else None,
        "draft_acceptance": (accepted / drafted) if drafted > 0 else None,
        "truncated": sum(1 for r in answered if r.get("finish_reason") == "length"),
    }


def attribution_of(requested_model, served_models):
    """Did the endpoint serve the model this receipt names? THREE states.

      reported_match  every response named the requested model
      substituted     the endpoint named a DIFFERENT model, so this receipt's
                      `model` line and this run do not describe the same thing
      not_reported    no response carried a `model` field, so nothing was ever
                      established. NOT a pass: unknown is not matching.
    """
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


def run_enforcement_probe(endpoint, model, http_post=None, timeout=600):
    """Send a schema only via response_format and require its literals back."""
    http_post = http_post or default_http_post
    url, body = build_enforcement_probe_request(endpoint, model)
    captured = http_post(url, body, timeout)
    row = interpret_response(captured, PROBE_SCHEMA)
    reason = None
    if not row["ok"]:
        reason = row["error"]
    elif row["finish_reason"] == "length":
        reason = "probe_truncated"
    elif not row["valid"]:
        reason = "schema_not_enforced"
    return {
        "proven": reason is None,
        "reason": reason,
        "prompt": PROBE_PROMPT,
        "prompt_sha256": sha256_text(PROBE_PROMPT),
        "schema": PROBE_SCHEMA,
        "schema_sha256": canonical_sha256(PROBE_SCHEMA),
        "row": row,
    }


def run_suite(endpoint, model, http_post=None, cases=None, repeats=2, max_tokens=512, timeout=600):
    """Probe response_format enforcement, then run both arms over the same prompts."""
    http_post = http_post or default_http_post
    cases = list(cases if cases is not None else CASES)
    case_by_id = {case["id"]: case for case in cases}
    probe = run_enforcement_probe(endpoint, model, http_post=http_post, timeout=timeout)
    rows = []
    aborted = None
    if not probe["proven"]:
        aborted = "enforcement probe failed: %s" % (probe["reason"],)
    else:
        for case_id, repeat, arm in plan_requests([case["id"] for case in cases], repeats):
            url, body = build_request(endpoint, model, build_prompt(case_by_id[case_id]), arm, max_tokens)
            captured = http_post(url, body, timeout)
            row = {"case": case_id, "arm": arm, "repeat": repeat}
            row.update(interpret_response(captured))
            rows.append(row)
            if captured.get("transport_error"):
                aborted = "%s: %s" % (captured.get("error"), url)
                break
    planned = len(cases) * repeats * len(ARMS)
    summary = {arm: summarize_arm([row for row in rows if row["arm"] == arm]) for arm in ARMS}
    served = {row.get("served_model") for row in [probe["row"]] + rows
              if isinstance(row.get("served_model"), str) and row.get("served_model")}
    served_models = sorted(served)
    complete = probe["proven"] and len(rows) == planned and aborted is None
    return {
        "task": "inference-serving-20261219 C1 structured-output overhead",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": endpoint,
        "model": model,
        "served_models": served_models,
        "attribution": attribution_of(model, served_models),
        "arms": list(ARMS),
        "schema": SCHEMA,
        "schema_sha256": schema_sha256(),
        "enforcement": probe,
        "settings": {"repeats": repeats, "max_tokens": max_tokens,
                     "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED,
                     "enable_thinking": False, "timeout_s": timeout},
        "cases": [{"id": case["id"], "prompt_sha256": sha256_text(build_prompt(case))}
                  for case in cases],
        "planned_requests": planned,
        "complete": complete,
        "aborted": aborted,
        "rows": rows,
        "summary": summary,
    }


def _fmt_rate(value):
    return "n/a" if value is None else "%.3f" % value


def _fmt_tps(value):
    return "n/a" if value is None else "%.1f" % value


def render_summary(receipt):
    probe = receipt.get("enforcement") or {}
    probe_text = "PROVEN" if probe.get("proven") else "FAILED (%s)" % (probe.get("reason"),)
    attribution = receipt.get("attribution") or {}
    served = ", ".join(receipt.get("served_models") or []) or "none"
    lines = [
        "model: %s  endpoint: %s  complete: %s" % (
            receipt["model"], receipt["endpoint"], receipt["complete"]),
        "served_models: %s  attribution: %s (%s)" % (
            served, attribution.get("verdict"), attribution.get("note")),
        "enforcement probe: %s" % probe_text,
        "| arm | answered/requests | errors | median tok/s | tok/s sources | draft accepted/drafted | acceptance | valid/answered | validity |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for arm in receipt["arms"]:
        s = receipt["summary"][arm]
        draft = "n/a"
        if s["draft_tokens"] is not None:
            draft = "%d/%d" % (s["accepted_draft_tokens"], s["draft_tokens"])
        sources = ",".join("%s:%d" % item for item in sorted(s["tok_s_sources"].items())) or "n/a"
        lines.append("| %s | %d/%d | %d | %s | %s | %s | %s | %d/%d | %s |" % (
            arm, s["answered"], s["requests"], s["errors"], _fmt_tps(s["median_tok_s"]),
            sources, draft, _fmt_rate(s["draft_acceptance"]),
            s["valid"], s["answered"], _fmt_rate(s["validity_rate"])))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run both arms against one endpoint")
    run.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:18451/v1")
    run.add_argument("--model", required=True, help="served model id")
    run.add_argument("--out", default=None, help="receipt JSON path (default: bench/structured-output-work/structured-output-<utc>.json)")
    run.add_argument("--repeats", type=int, default=2, help="repeats per case per arm (default 2)")
    run.add_argument("--max-tokens", type=int, default=512, help="max_tokens per request (default 512)")
    run.add_argument("--timeout", type=float, default=600, help="HTTP timeout seconds (default 600)")
    args = parser.parse_args(argv)

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")

    receipt = run_suite(args.endpoint, args.model, repeats=args.repeats,
                        max_tokens=args.max_tokens, timeout=args.timeout)
    if args.out:
        out = pathlib.Path(args.out)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = HERE / "structured-output-work" / ("structured-output-%s.json" % stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    sys.stdout.write(render_summary(receipt))
    sys.stdout.write("receipt: %s\n" % (out,))
    if receipt["aborted"]:
        sys.stdout.write("aborted: %s\n" % (receipt["aborted"],))
    errors = sum(receipt["summary"][arm]["errors"] for arm in receipt["arms"])
    return 0 if receipt["complete"] and errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
