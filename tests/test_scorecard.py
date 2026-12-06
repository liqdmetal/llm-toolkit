"""The scorecard must not print a number that is not the model's.

Two ways a KPI row goes wrong without looking wrong:
  - an early decode test divided by ~0 when the prefix was cached and recorded
    2.56e11 tok/s; a table that prints it wins every comparison;
  - a run against a remote or cloud endpoint sampled the bench box's own idle GPU,
    so VRAM and tok/J describe the desktop, not the model.
Both must come out as missing ("-"), and a normal local run must come out whole.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import scorecard as S  # noqa: E402


def _tel(util_max, mem_max=30000, watts=100.0):
    return {"gpu_util": {"avg": util_max / 2, "max": util_max},
            "mem_mib": {"avg": mem_max, "max": mem_max},
            "power_w": {"avg": watts, "max": watts}}


def _run(tmp_path, results, **top):
    d = {"when": "t", "url": "u", "model": "m", "suite": "quick", "results": results, **top}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(d))
    return S.score(str(p))


def _decode(ctx, tok_s, tel):
    return {"test": "decode", "ctx_target": ctx, "decode_tok_s": tok_s, "ttft_s": 0.4, "telemetry": tel}


def test_local_run_reports_every_column(tmp_path):
    row = _run(tmp_path, [_decode(2048, 800.0, _tel(100, watts=100.0)),
                          {"test": "tools", "cases": 30, "passed": 22, "telemetry": _tel(100)},
                          {"test": "needle", "hit": True, "telemetry": _tel(100)},
                          {"test": "multineedle", "needles": 6, "found": 5, "telemetry": _tel(100)}],
               weights={"quant_type": "Q1_0_G128", "bits_per_weight": 1.125})
    assert row["dec@2k"] == 800.0
    assert row["tok/J@2k"] == 8.0
    assert row["mem GiB"] == round(30000 / 1024, 1)
    assert row["tools"] == "22/30"
    assert row["needle"] == "6/7"
    assert (row["quant"], row["bpw"]) == ("Q1_0_G128", 1.125)


def test_impossible_decode_rate_is_missing_not_a_record(tmp_path):
    row = _run(tmp_path, [_decode(2048, 744.0, _tel(100)), _decode(131072, 2.56e11, _tel(100))])
    assert row["dec@2k"] == 744.0
    assert row["dec@128k"] is None


def test_idle_bench_gpu_is_not_reported_as_the_models(tmp_path):
    # Old remote run: the bench box's GPU peaked at 22% drawing the desktop.
    row = _run(tmp_path, [_decode(2048, 120.0, _tel(22, mem_max=1300)),
                          {"test": "tools", "cases": 30, "passed": 25, "telemetry": _tel(22)}])
    assert row["dec@2k"] == 120.0          # the endpoint's own timing is still valid
    assert row["tok/J@2k"] is None and row["mem GiB"] is None
    assert row["tools"] == "25/30"


def test_remote_flag_suppresses_gpu_columns(tmp_path):
    row = _run(tmp_path, [_decode(2048, 120.0, None)], gpu_telemetry="off (remote)")
    assert row["dec@2k"] == 120.0
    assert row["tok/J@2k"] is None and row["mem GiB"] is None


def test_non_bench_json_is_refused(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"exe": "vllm"}))
    try:
        S.score(str(p))
    except ValueError as e:
        assert "not a bench suite output" in str(e)
    else:
        raise AssertionError("expected ValueError")
