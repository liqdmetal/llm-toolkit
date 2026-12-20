"""Arms for bench/structured_output_ab.py (C1 structured-output overhead harness).

The harness compares free decode against response_format json_schema strict on
the same prompts. These tests pin the parts that would otherwise make a report
lie:

- an enforcement probe sends a schema only via response_format while the prompt
  asks for different literals; the A/B run is refused if the lane returns the
  prompt literals and the schema literals never appear
- the two arms send the same messages; only the constrained arm carries response_format
- validity means strict JSON (no duplicate keys) that validates against the schema,
  not merely json.loads succeeding
- a failed request is an error row, never a zero-token valid answer; denominators
  in the summary name the population they belong to
- tok/s and draft acceptance come from engine counters when present and are labelled
  with their source, with wall time only as a labelled fallback
- each row records the response's own model field; the receipt keeps model as the
  requested id and states served_models plus the repo's three-state attribution
- a transport failure aborts the run and marks the receipt incomplete

Run: python -m pytest tests/test_structured_output_ab.py -q
"""

import copy
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS = os.path.join(ROOT, "bench", "structured_output_ab.py")

VALID = {
    "document_type": "invoice",
    "document_id": "INV-2041",
    "vendor": {"name": "Northwind Tools LLC", "tax_id": "US-94-771203", "country": "US"},
    "currency": "USD",
    "total": 571.0,
    "paid": True,
    "line_items": [
        {"description": "Torque wrench", "quantity": 2, "unit_price": 84.5, "taxable": True},
        {"description": "Safety goggles", "quantity": 5, "unit_price": 12.0, "taxable": True},
        {"description": "Tool chest", "quantity": 1, "unit_price": 420.0, "taxable": False},
    ],
    "notes": None,
}


PROBE_VALID = {"enforcement_probe": "LANE-ENFORCED-9C4E1A",
              "nested": {"marker": "NESTED-ENFORCED-5D2B7F"}}
PROMPT_ONLY_PROBE = {"enforcement_probe": "PROMPT-ONLY",
                     "nested": {"marker": "PROMPT-NESTED"}}


def load():
    spec = importlib.util.spec_from_file_location("structured_output_ab_under_test", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def is_probe(body):
    response_format = body.get("response_format") or {}
    json_schema = response_format.get("json_schema") or {}
    return json_schema.get("name") == "enforcement_probe"


def probe_ok(model=None):
    return captured_body(chat_body(json.dumps(PROBE_VALID), model=model))


def chat_body(content, *, timings=None, usage=None, metrics=None, finish="stop", model=None):
    document = {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": usage if usage is not None else {"prompt_tokens": 300, "completion_tokens": 120},
    }
    if timings is not None:
        document["timings"] = timings
    if metrics is not None:
        document["metrics"] = metrics
    if model is not None:
        document["model"] = model
    return json.dumps(document)


def captured_body(body, elapsed=1.0):
    return {"http_status": 200, "body": body, "elapsed_s": elapsed, "error": None}


def test_schema_accepts_valid_shape_and_rejects_each_contract_break():
    mod = load()
    assert mod.validate_schema(mod.strict_json(json.dumps(VALID)), mod.SCHEMA) == []

    breaks = []
    extra = copy.deepcopy(VALID)
    extra["unexpected"] = 1
    breaks.append((extra, "unexpected key"))
    missing = copy.deepcopy(VALID)
    del missing["vendor"]["country"]
    breaks.append((missing, "missing required key"))
    wrong_type = copy.deepcopy(VALID)
    wrong_type["paid"] = 1
    breaks.append((wrong_type, "expected type"))
    bad_enum = copy.deepcopy(VALID)
    bad_enum["document_type"] = "statement"
    breaks.append((bad_enum, "enum"))
    too_many = copy.deepcopy(VALID)
    too_many["line_items"] = [copy.deepcopy(VALID["line_items"][0]) for _ in range(6)]
    breaks.append((too_many, "maxItems"))
    fractional_quantity = copy.deepcopy(VALID)
    fractional_quantity["line_items"][0]["quantity"] = 2.5
    breaks.append((fractional_quantity, "expected type"))
    negative = copy.deepcopy(VALID)
    negative["total"] = -1
    breaks.append((negative, "minimum"))
    too_short = copy.deepcopy(VALID)
    too_short["vendor"]["country"] = "USA"
    breaks.append((too_short, "maxLength"))
    too_long = copy.deepcopy(VALID)
    too_long["notes"] = "x" * 201
    breaks.append((too_long, "maxLength"))
    no_items = copy.deepcopy(VALID)
    no_items["line_items"] = []
    breaks.append((no_items, "minItems"))
    over_max = copy.deepcopy(VALID)
    over_max["line_items"][0]["quantity"] = 1001
    breaks.append((over_max, "maximum"))
    negative_price = copy.deepcopy(VALID)
    negative_price["line_items"][0]["unit_price"] = -0.01
    breaks.append((negative_price, "minimum"))

    for broken, needle in breaks:
        errors = mod.validate_schema(mod.strict_json(json.dumps(broken)), mod.SCHEMA)
        assert errors, "schema accepted a broken sample: %r" % (broken,)
        assert any(needle in error for error in errors), errors

    nullable = copy.deepcopy(VALID)
    nullable["vendor"]["tax_id"] = None
    assert mod.validate_schema(mod.strict_json(json.dumps(nullable)), mod.SCHEMA) == []
    whole_float = copy.deepcopy(VALID)
    whole_float["line_items"][0]["quantity"] = 2.0
    assert mod.validate_schema(mod.strict_json(json.dumps(whole_float)), mod.SCHEMA) == []


def test_validity_rejects_duplicate_keys_prose_and_nonstandard_constants():
    mod = load()
    valid_text = json.dumps(VALID)
    assert mod.validate_text(valid_text)[0] is True

    duplicate = valid_text[:-1] + ', "paid": true}'
    assert mod.validate_text(duplicate)[0] is False
    fenced = "```json\n%s\n```" % valid_text
    assert mod.validate_text(fenced)[0] is False
    nan_total = valid_text.replace("571.0", "NaN")
    assert mod.validate_text(nan_total)[0] is False


def test_enforcement_probe_prompt_omits_schema_literals_and_request_carries_schema():
    mod = load()
    _, body = mod.build_enforcement_probe_request("http://127.0.0.1:18451/v1", "m1")
    prompt = body["messages"][0]["content"]
    assert "LANE-ENFORCED-9C4E1A" not in prompt
    assert "NESTED-ENFORCED-5D2B7F" not in prompt
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "enforcement_probe"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == mod.PROBE_SCHEMA


def test_enforcement_probe_passes_only_with_schema_literals():
    mod = load()

    def with_content(content, finish="stop"):
        def post(url, body, timeout):
            return captured_body(chat_body(json.dumps(content), finish=finish))
        return post

    proven = mod.run_enforcement_probe("http://127.0.0.1:18451/v1", "m1",
                                        http_post=with_content(PROBE_VALID))
    assert proven["proven"] is True and proven["reason"] is None
    assert proven["row"]["valid"] is True

    ignored = mod.run_enforcement_probe("http://127.0.0.1:18451/v1", "m1",
                                         http_post=with_content(PROMPT_ONLY_PROBE))
    assert ignored["proven"] is False
    assert ignored["reason"] == "schema_not_enforced"
    assert ignored["row"]["valid"] is False

    truncated = mod.run_enforcement_probe("http://127.0.0.1:18451/v1", "m1",
                                          http_post=with_content(PROBE_VALID, finish="length"))
    assert truncated["proven"] is False and truncated["reason"] == "probe_truncated"

    def unsupported(url, body, timeout):
        return {"http_status": 400, "body": "response_format not supported",
                "elapsed_s": 0.1, "error": "http_400"}

    refused = mod.run_enforcement_probe("http://127.0.0.1:18451/v1", "m1", http_post=unsupported)
    assert refused["proven"] is False and refused["reason"] == "http_400"
    assert refused["row"]["error_detail"] == "response_format not supported"


def test_suite_refuses_ab_run_when_enforcement_probe_fails():
    mod = load()
    calls = []

    def post(url, body, timeout):
        calls.append(body)
        return captured_body(chat_body(json.dumps(PROMPT_ONLY_PROBE)))

    receipt = mod.run_suite("http://127.0.0.1:18451/v1", "m1", http_post=post,
                            cases=[mod.CASES[0]], repeats=1)
    assert len(calls) == 1, "A/B requests must not run after a failed enforcement probe"
    assert receipt["enforcement"]["proven"] is False
    assert receipt["complete"] is False
    assert "enforcement probe failed" in receipt["aborted"]
    assert receipt["rows"] == []
    assert receipt["summary"]["free"]["requests"] == 0
    assert receipt["summary"]["free"]["validity_rate"] is None


def test_cli_refuses_run_when_probe_is_ignored_or_rejected(tmp_path, monkeypatch, capsys):
    mod = load()
    receipt_path = tmp_path / "receipt.json"
    calls = []

    def ignored_post(url, body, timeout):
        calls.append(body)
        return captured_body(chat_body(json.dumps(PROMPT_ONLY_PROBE)))

    monkeypatch.setattr(mod, "default_http_post", ignored_post)
    code = mod.main(["run", "--endpoint", "http://127.0.0.1:18451/v1", "--model", "m1",
                     "--out", str(receipt_path), "--repeats", "1"])
    output = capsys.readouterr().out
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert code == 1
    assert len(calls) == 1
    assert "enforcement probe: FAILED (schema_not_enforced)" in output
    assert receipt["complete"] is False
    assert receipt["enforcement"]["proven"] is False
    assert receipt["enforcement"]["reason"] == "schema_not_enforced"
    assert receipt["rows"] == []

    def rejecting_post(url, body, timeout):
        if body.get("response_format"):
            return {"http_status": 400, "body": "response_format not supported",
                    "elapsed_s": 0.1, "error": "http_400"}
        raise AssertionError("A/B request must not run after a rejected probe")

    monkeypatch.setattr(mod, "default_http_post", rejecting_post)
    code = mod.main(["run", "--endpoint", "http://127.0.0.1:18451/v1", "--model", "m1",
                     "--out", str(receipt_path), "--repeats", "1"])
    output = capsys.readouterr().out
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert code == 1
    assert "enforcement probe: FAILED (http_400)" in output
    assert receipt["complete"] is False
    assert receipt["enforcement"]["reason"] == "http_400"
    assert receipt["enforcement"]["row"]["error_detail"] == "response_format not supported"
    assert receipt["rows"] == []


def test_free_and_constrained_arms_send_the_same_messages():
    mod = load()
    for case in mod.CASES:
        prompt = mod.build_prompt(case)
        _, free = mod.build_request("http://127.0.0.1:18451/v1", "m1", prompt, "free", 512)
        _, constrained = mod.build_request("http://127.0.0.1:18451/v1", "m1", prompt, "constrained", 512)

        assert free["messages"] == constrained["messages"]
        assert free["model"] == constrained["model"] == "m1"
        for key in ("max_tokens", "temperature", "top_p", "seed", "stream", "chat_template_kwargs"):
            assert free[key] == constrained[key]
        assert "response_format" not in free
        response_format = constrained["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["strict"] is True
        assert response_format["json_schema"]["schema"] == mod.SCHEMA


def test_attribution_matches_repo_three_state_standard():
    mod = load()
    path = os.path.join(ROOT, "bench", "hard", "attribution.py")
    spec = importlib.util.spec_from_file_location("repo_attribution_standard", path)
    standard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standard)
    for requested, served in [("m", {"m"}), ("asked", {"served"}), ("m", set()),
                              ("m", None), ("m", {"m", "other"})]:
        assert mod.attribution_of(requested, served) == standard.attribution_of(requested, served)


def test_interpret_response_records_served_model_and_errors_record_none():
    mod = load()
    row = mod.interpret_response(captured_body(chat_body(json.dumps(VALID), model="served-1")))
    assert row["served_model"] == "served-1"
    row = mod.interpret_response(captured_body(chat_body(json.dumps(VALID))))
    assert row["served_model"] is None
    failed = mod.interpret_response({"http_status": 500, "body": "boom", "elapsed_s": 0.1,
                                     "error": "http_500"})
    assert failed["served_model"] is None


def test_suite_receipt_states_served_models_and_attribution():
    mod = load()

    def post(url, body, timeout):
        if is_probe(body):
            return probe_ok(model="served-elsewhere")
        return captured_body(chat_body(json.dumps(VALID), model="served-elsewhere", timings={
            "predicted_per_second": 700.0, "predicted_n": 120, "draft_n": 60, "draft_n_accepted": 59,
        }))

    receipt = mod.run_suite("http://127.0.0.1:18451/v1", "m1", http_post=post,
                            cases=[mod.CASES[0]], repeats=1)
    assert receipt["model"] == "m1"
    assert receipt["served_models"] == ["served-elsewhere"]
    assert receipt["attribution"]["requested_model"] == "m1"
    assert receipt["attribution"]["verdict"] == "substituted"
    assert "served-elsewhere" in receipt["attribution"]["note"]
    assert receipt["enforcement"]["row"]["served_model"] == "served-elsewhere"
    assert all(row["served_model"] == "served-elsewhere" for row in receipt["rows"])


def test_engine_timings_drive_tok_s_and_draft_acceptance():
    mod = load()
    body = chat_body(json.dumps(VALID), timings={
        "predicted_per_second": 700.0, "predicted_n": 200,
        "draft_n": 100, "draft_n_accepted": 99,
    })
    row = mod.interpret_response(captured_body(body))
    assert row["ok"] is True
    assert row["valid"] is True
    assert row["decode_tps"] == 700.0
    assert row["tok_s_source"] == "timings.predicted_per_second"
    assert row["draft_tokens"] == 100 and row["accepted_draft_tokens"] == 99
    assert row["draft_source"] == "timings"


def test_wall_clock_fallback_is_labelled_and_has_no_draft_counts():
    mod = load()
    body = chat_body(json.dumps(VALID), usage={"prompt_tokens": 300, "completion_tokens": 120})
    row = mod.interpret_response(captured_body(body, elapsed=2.0))
    assert row["ok"] is True
    assert row["decode_tps"] == 60.0
    assert row["tok_s_source"] == "wall_clock"
    assert row["draft_tokens"] is None and row["draft_source"] is None


def test_vllm_speculative_metrics_supply_draft_counts_when_timings_are_absent():
    mod = load()
    body = chat_body(json.dumps(VALID), metrics={"speculative_decoding": {
        "num_draft_tokens": 40, "num_accepted_draft_tokens": 30, "num_spec_steps": 10,
    }})
    row = mod.interpret_response(captured_body(body))
    assert row["draft_tokens"] == 40 and row["accepted_draft_tokens"] == 30
    assert row["draft_source"] == "metrics.speculative_decoding"


def test_zero_drafted_tokens_is_observed_with_undefined_acceptance():
    mod = load()

    def post(url, body, timeout):
        if is_probe(body):
            return probe_ok()
        return captured_body(chat_body(json.dumps(VALID), timings={
            "predicted_per_second": 700.0, "predicted_n": 120, "draft_n": 0, "draft_n_accepted": 0,
        }))

    receipt = mod.run_suite("http://127.0.0.1:18451/v1", "m1", http_post=post,
                            cases=[mod.CASES[0]], repeats=1)
    arm = receipt["summary"]["free"]
    assert arm["requests_with_draft_counts"] == 1
    assert arm["draft_tokens"] == 0 and arm["accepted_draft_tokens"] == 0
    assert arm["draft_acceptance"] is None


def test_failed_request_is_not_a_zero_token_valid_answer():
    mod = load()
    cases = [mod.CASES[0], mod.CASES[1]]

    def post(url, body, timeout):
        if is_probe(body):
            return probe_ok()
        if body.get("response_format"):
            return {"http_status": 400, "body": "bad schema", "elapsed_s": 0.1, "error": "http_400"}
        return captured_body(chat_body(json.dumps(VALID), timings={
            "predicted_per_second": 650.0, "predicted_n": 150, "draft_n": 50, "draft_n_accepted": 49,
        }))

    receipt = mod.run_suite("http://127.0.0.1:18451/v1", "m1", http_post=post, cases=cases, repeats=1)
    free = receipt["summary"]["free"]
    constrained = receipt["summary"]["constrained"]
    assert receipt["complete"] is True
    assert free["requests"] == free["answered"] == 2 and free["errors"] == 0
    assert free["validity_rate"] == 1.0 and free["median_tok_s"] == 650.0
    assert free["draft_acceptance"] == 49 / 50
    assert constrained["requests"] == 2 and constrained["answered"] == 0 and constrained["errors"] == 2
    assert constrained["validity_rate"] is None and constrained["median_tok_s"] is None
    assert constrained["draft_acceptance"] is None
    assert constrained["valid"] == 0
    constrained_rows = [row for row in receipt["rows"] if row["arm"] == "constrained"]
    assert all(row["error_detail"] == "bad schema" for row in constrained_rows)
    free_rows = [row for row in receipt["rows"] if row["arm"] == "free"]
    assert all(row["error_detail"] is None for row in free_rows)
    assert receipt["served_models"] == []
    assert receipt["attribution"]["verdict"] == "not_reported"


def test_transport_failure_aborts_and_marks_receipt_incomplete():
    mod = load()

    def post(url, body, timeout):
        return {"http_status": None, "body": None, "elapsed_s": 0.0,
                "error": "URLError", "transport_error": True}

    receipt = mod.run_suite("http://127.0.0.1:18451/v1", "m1", http_post=post,
                            cases=[mod.CASES[0], mod.CASES[1]], repeats=1)
    assert receipt["complete"] is False
    assert receipt["enforcement"]["proven"] is False
    assert "URLError" in receipt["aborted"]
    assert receipt["rows"] == []
    assert receipt["enforcement"]["row"]["error"] == "URLError"


def test_arm_order_alternates_per_case_and_covers_both_arms_each_time():
    mod = load()
    planned = mod.plan_requests(["a", "b"], repeats=2)
    assert planned == [
        ("a", 1, "constrained"), ("a", 1, "free"),
        ("b", 1, "free"), ("b", 1, "constrained"),
        ("a", 2, "free"), ("a", 2, "constrained"),
        ("b", 2, "constrained"), ("b", 2, "free"),
    ]


def test_cli_writes_receipt_and_exit_code_reflects_request_errors(tmp_path, monkeypatch):
    mod = load()
    receipt_path = tmp_path / "receipt.json"

    def ok_post(url, body, timeout):
        if is_probe(body):
            return probe_ok()
        return captured_body(chat_body(json.dumps(VALID), timings={
            "predicted_per_second": 700.0, "predicted_n": 120,
            "draft_n": 60, "draft_n_accepted": 59,
        }))

    monkeypatch.setattr(mod, "default_http_post", ok_post)
    code = mod.main(["run", "--endpoint", "http://127.0.0.1:18451/v1", "--model", "m1",
                     "--out", str(receipt_path), "--repeats", "1"])
    assert code == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["complete"] is True
    assert receipt["summary"]["free"]["validity_rate"] == 1.0
    assert receipt["summary"]["constrained"]["validity_rate"] == 1.0
    assert receipt["schema_sha256"] == mod.schema_sha256()

    def refusing_post(url, body, timeout):
        if is_probe(body):
            return ok_post(url, body, timeout)
        if body.get("response_format"):
            return {"http_status": 400, "body": "response_format unsupported", "elapsed_s": 0.1,
                    "error": "http_400"}
        return ok_post(url, body, timeout)

    monkeypatch.setattr(mod, "default_http_post", refusing_post)
    code = mod.main(["run", "--endpoint", "http://127.0.0.1:18451/v1", "--model", "m1",
                     "--out", str(receipt_path), "--repeats", "1"])
    assert code == 1
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["summary"]["constrained"]["errors"] == len(mod.CASES)
    assert receipt["summary"]["free"]["errors"] == 0
