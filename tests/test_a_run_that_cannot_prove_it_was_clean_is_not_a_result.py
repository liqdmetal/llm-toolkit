"""run_guard: a bench result must prove the run was clean (qwen4-tiers-020).

MEASURED 2026-12-11 on the 5090: a host-RAM kill degraded the engine mid-run; accuracy fell while
tokens/s rose, and two runs were reported before anyone noticed. These arms pin each way a run can
be dirty, plus the controls that a clean run is VALID and an unmeasured probe is UNVERIFIED, not VALID.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import run_guard as rg

CANARY = [{"id": f"c{i}", "prompt": f"q{i}"} for i in range(4)]
OK_CMD = [sys.executable, "-c", "pass"]


class FakeProbes(rg.Probes):
    def __init__(self, restarts=(0, 0), oom=(1, 1), swap=((5, 5), (5, 5)), mem=8000.0,
                 apps=("123, /usr/local/bin/strata",), measured=True):
        super().__init__("unit", "strata")
        self.r, self.o, self.s, self.m, self.a, self.measured = list(restarts), list(oom), list(swap), mem, apps, measured

    def n_restarts(self):
        return self.r.pop(0) if self.measured else None

    def oom_count(self):
        return self.o.pop(0) if self.measured else None

    def swap_pages(self):
        return self.s.pop(0) if self.measured else None

    def mem_available_mib(self):
        return self.m if self.measured else None

    def gpu_apps(self):
        return list(self.a) if self.measured else None


class FakeLane:
    """Answers the canary; after ``flip_after`` calls it changes one answer, speeds up, or renames itself."""

    def __init__(self, flip_after=None, faster_after=None, served="m", rename_after=None, fail=False):
        self.n, self.flip_after, self.faster_after = 0, flip_after, faster_after
        self.served, self.rename_after, self.fail = served, rename_after, fail

    def __call__(self, prompt):
        self.n += 1
        if self.fail:
            raise OSError("connection refused")
        text = f"answer to {prompt}"
        if self.flip_after is not None and self.n > self.flip_after and prompt == "q2":
            text = "something else"
        wall = 1.0 if self.faster_after is None or self.n <= self.faster_after else 0.5
        served = self.served if self.rename_after is None or self.n <= self.rename_after else "other"
        return {"text": text, "served": served, "completion_tokens": 10, "wall_s": wall}


def run(lane, probes, **kw):
    return rg.guard(OK_CMD, lane, probes, CANARY, "m", "strata", interval=0.05, **kw)


def test_clean_run_is_valid():
    g = run(FakeLane(), FakeProbes())
    assert g["verdict"] == "VALID" and g["void_reasons"] == [] and g["not_measured"] == []
    assert g["command_exit"] == 0 and g["mem_available_min_mib"] == 8000.0


@pytest.mark.parametrize("blank", ["", " \t\n", "<think>only reasoning</think>"])
@pytest.mark.parametrize("all_blank", [False, True])
def test_stable_blank_canary_is_unverified(blank, all_blank):
    lane = FakeLane()

    def ask(prompt):
        reply = lane(prompt)
        if all_blank or prompt == "q2":
            reply["text"] = blank
        return reply

    g = run(ask, FakeProbes())
    assert g["verdict"] == "UNVERIFIED"
    assert g["not_measured"] == ["canary_incomplete"] and g["void_reasons"] == []


@pytest.mark.parametrize("blank_before", [False, True])
def test_one_sided_blank_canary_still_voids(blank_before):
    lane = FakeLane()

    def ask(prompt):
        reply = lane(prompt)
        if prompt == "q2" and (lane.n <= len(CANARY)) == blank_before:
            reply["text"] = "<think>only reasoning</think>"
        return reply

    g = run(ask, FakeProbes())
    assert g["verdict"] == "VOID" and g["void_reasons"] == ["canary_changed:c2"]
    assert g["not_measured"] == ["canary_incomplete"]


def test_changed_canary_answer_voids():
    g = run(FakeLane(flip_after=4), FakeProbes())
    assert g["verdict"] == "VOID" and g["void_reasons"] == ["canary_changed:c2"]


def test_speedup_across_the_run_voids_the_dying_engine_signature():
    g = run(FakeLane(faster_after=4), FakeProbes())
    assert g["verdict"] == "VOID" and g["void_reasons"][0].startswith("decode_rose_")
    assert g["canary_decode_rise"] == 1.0


def test_restart_oom_and_swap_each_void():
    for probes, reason in (
        (FakeProbes(restarts=(0, 1)), "n_restarts_rose_0_to_1"),
        (FakeProbes(oom=(1, 2)), "oom_lines_rose_1_to_2"),
        (FakeProbes(swap=((5, 5), (9, 5))), "swap_activity_in4_out0"),
    ):
        g = run(FakeLane(), probes)
        assert g["verdict"] == "VOID" and reason in g["void_reasons"]


def test_another_gpu_process_voids():
    g = run(FakeLane(), FakeProbes(apps=("123, /usr/local/bin/strata", "456, /usr/bin/python3")))
    assert g["verdict"] == "VOID" and g["void_reasons"] == ["other_gpu_process:456, /usr/bin/python3"]


def test_substituted_model_voids():
    g = run(FakeLane(rename_after=4), FakeProbes())
    assert g["verdict"] == "VOID" and g["void_reasons"] == ["served_model:m,other"]


def test_low_memory_floor_voids_when_set():
    g = run(FakeLane(), FakeProbes(mem=900.0), min_mem_mib=2048)
    assert "mem_available_below_2048MiB" in g["void_reasons"]


def test_unmeasured_probes_are_unverified_not_valid():
    g = run(FakeLane(), FakeProbes(measured=False))
    assert g["verdict"] == "UNVERIFIED" and g["void_reasons"] == []
    assert set(g["not_measured"]) >= {"n_restarts", "oom_lines", "swap", "mem_available", "gpu_apps"}


def test_unreachable_lane_is_unverified_not_a_pass():
    g = run(FakeLane(fail=True), FakeProbes())
    assert g["verdict"] == "UNVERIFIED" and "canary_incomplete" in g["not_measured"]


def test_no_served_model_field_is_unverified():
    g = run(FakeLane(served=None), FakeProbes())
    assert g["verdict"] == "UNVERIFIED" and "served_model_not_reported" in g["not_measured"]


def test_command_exit_is_recorded_not_replaced():
    g = rg.guard([sys.executable, "-c", "raise SystemExit(7)"], FakeLane(), FakeProbes(), CANARY, "m", "strata", interval=0.05)
    assert g["command_exit"] == 7 and g["verdict"] == "VALID"


def test_cli_refuses_to_overwrite_and_needs_a_command(tmp_path):
    out = tmp_path / "g.json"
    out.write_text("{}", encoding="utf-8")
    assert rg.main(["--url", "http://x", "--model", "m", "--out", str(out), "--", "true"]) == rg.EXIT_ERROR
    assert rg.main(["--url", "http://x", "--model", "m", "--out", str(tmp_path / "n.json")]) == rg.EXIT_ERROR
    assert json.loads(out.read_text(encoding="utf-8")) == {}


def test_shipped_canary_is_20_unique_items():
    items = rg.load_canary(rg.DEFAULT_CANARY)
    assert len(items) == 20 and len({i["id"] for i in items}) == 20


def test_thinking_text_is_not_part_of_the_answer():
    assert rg._norm("<think>long\nreasoning</think>  391 ") == "391"


def test_a_canary_too_fast_to_time_is_not_judged_on_speed(monkeypatch):
    monkeypatch.setattr(rg, "MIN_TIMED_WALL_S", 100.0)
    g = run(FakeLane(faster_after=4), FakeProbes())
    assert g["verdict"] == "UNVERIFIED" and "canary_decode_rate" in g["not_measured"]
    assert not any(r.startswith("decode_rose") for r in g["void_reasons"])


def test_ordinary_noise_below_the_threshold_does_not_void():
    class Noisy(FakeLane):
        def __call__(self, prompt):
            r = super().__call__(prompt)
            r["wall_s"] = 1.0 if self.n <= 4 else 0.88  # +13.6%, inside 8-12% stdev territory
            return r
    assert run(Noisy(), FakeProbes())["verdict"] == "VALID"
