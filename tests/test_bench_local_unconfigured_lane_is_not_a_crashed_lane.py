"""A lane nobody configured is not a lane that crashed.

WHY THIS EXISTS
---------------
``bench_local.LANES`` must not carry real LAN addresses into a committed file,
so two of its three roster entries are RFC 5737 TEST-NET placeholders and an
environment override supplies the truth:

    ("l5090-vllm",   "http://203.0.113.10:8081", "q27b-int4", "openai"),
    ("l3090-vllm",   "http://203.0.113.11:8080", "q27b-fast", "openai"),

No host exists on 203.0.113.0/24, so a dial there can never answer. The file
states that intent in a comment and then had no code that acted on it.

MEASURED 2026-12-10 through the real ``main()`` on this machine, with neither
``BENCH_LANE_URL_L5090_VLLM`` nor ``BENCH_LANE_URL_L3090_VLLM`` set:

    | lane | model | decode tok/s | drift | prefill tok/s | on GPU |
    | l5090-vllm | q27b-int4 | **FAILED** | — | — | URLError: <urlopen ... |
    | l3090-vllm | q27b-fast | **FAILED** | — | — | URLError: <urlopen ... |

and, directly on the placeholder:

    urllib.request.urlopen("http://203.0.113.10:8081/v1/models", timeout=4)
      -> URLError <urlopen error timed out>  after 4.02 s
    urllib.request.urlopen("http://203.0.113.11:8080/v1/models", timeout=4)
      -> URLError <urlopen error timed out>  after 4.00 s

**FAILED is the word a configured lane prints when its daemon has crashed.**
So the table called two UNCONFIGURED lanes dead, and the two states have
opposite remedies: set a variable versus go fix a box. Worse, each placeholder
row cost a full connect timeout before printing, so an unset roster spent its
wall clock dialling addresses that RFC 5737 reserves precisely so nobody
dials them.

This is the file's own standing defect class, one state further out than the
401 arm above it: that arm already refuses to call "the port answered and
refused us" a FAILED lane. A lane with no address to dial deserves its own
third word for the same reason.

WHAT THE FIX DOES
-----------------
``is_testnet_placeholder`` classifies the roster entry, and both ``measure``
and ``measure_concurrency`` return BEFORE any probe when it matches, carrying
``unconfigured: True`` plus the exact variable name to set. Both renderers give
it a ``not configured`` row naming that variable. Nothing is dialled.

THE CONTROLS. Three states must stay three states, so the fix is pinned on both
sides: a row that crashed with a real error must still render FAILED (or this
fix has swallowed every genuine outage), and a 401 must still render
``needs a key``. The by-value control executes the pinned pre-fix blob and
asserts it printed FAILED for the same row, so no arm below can be satisfied by
a renderer that simply refuses everything.
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "comms-lane" / "bench_local.py"

#: A literal BLOB id of comms-lane/bench_local.py at HEAD before the fix --
#: never HEAD~1, which slides.
PRE_FIX_BLOB = "e89c74057113b0623f4caba5d0227d53507a9698"


def _load_module(source, name):
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture(scope="module")
def live_module():
    spec = importlib.util.spec_from_file_location("bench_local_live", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pre_fix_module():
    """The real pre-fix renderer, executed, not described."""
    got = subprocess.run(
        ["git", "cat-file", "-p", PRE_FIX_BLOB],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert got.returncode == 0, got.stderr
    return _load_module(got.stdout, "bench_local_pre_fix")


def _unconfigured_row(live, lane_name, model, base):
    """The row ``measure`` now returns for a placeholder roster entry."""
    return {"lane": lane_name, "model": model, "kind": "openai",
            "base_url": base, "auth": "none", "unconfigured": True,
            "error": "no address: the roster entry is an RFC 5737 "
                     "placeholder and %s is unset"
                     % live.lane_override(lane_name)}


# ------------------------------------------------ the classification itself


@pytest.mark.parametrize("base", [
    "http://203.0.113.10:8081", "https://203.0.113.11:8080",
    "http://198.51.100.7:8000", "https://198.51.100.7:8000",
    "http://192.0.2.5:11434", "https://192.0.2.5:11434",
])
def test_every_rfc5737_block_is_recognised(live_module, base):
    assert live_module.is_testnet_placeholder(base) is True, base


@pytest.mark.parametrize("base", [
    "http://127.0.0.1:8099",
    "http://192.168.1.232:8090",
    "http://10.99.0.5:11434",
    "http://100.64.0.6:8081",
])
def test_a_real_address_is_never_called_a_placeholder(live_module, base):
    """The classifier must not swallow loopback, LAN or CGNAT addresses.

    A fix that called every private address a placeholder would stop the bench
    from measuring the lanes that ARE configured, which is worse than the
    defect it repairs.
    """
    assert live_module.is_testnet_placeholder(base) is False, base


def test_the_real_roster_entries_are_the_ones_classified(live_module):
    """Pinned against LANES itself, not a literal, so a roster edit follows."""
    lanes = {lane[0]: lane[1] for lane in live_module.LANES}
    assert live_module.is_testnet_placeholder(lanes["l5090-vllm"]) is True
    assert live_module.is_testnet_placeholder(lanes["l3090-vllm"]) is True
    assert live_module.is_testnet_placeholder(lanes["nous"]) is False


# ------------------------------------------------------- the rendered states


def test_a_placeholder_lane_renders_not_configured(live_module):
    row = _unconfigured_row(live_module, "l5090-vllm", "q27b-int4",
                            "http://203.0.113.10:8081")
    table = live_module.render([row])
    assert "**not configured**" in table, table
    assert "**FAILED**" not in table, (
        "an unconfigured lane was rendered as a crashed one: " + table)


def test_the_row_names_the_variable_to_set(live_module):
    """An operator reads the table, not the source: the remedy goes in the row."""
    row = _unconfigured_row(live_module, "l3090-vllm", "q27b-fast",
                            "http://203.0.113.11:8080")
    table = live_module.render([row])
    line = [ln for ln in table.splitlines() if ln.startswith("| l3090-vllm ")]
    assert len(line) == 1, table
    assert "BENCH_LANE_URL_L3090_VLLM" in line[0], line[0]


def test_the_concurrency_table_also_says_not_configured(live_module):
    """Both renderers, because both were reachable with a placeholder row."""
    row = _unconfigured_row(live_module, "l5090-vllm", "q27b-int4",
                            "http://203.0.113.10:8081")
    table = live_module.render_concurrency([row])
    assert "not configured" in table, table
    assert "BENCH_LANE_URL_L5090_VLLM" in table, table


# ------------------------------- the states that must NOT move (both sides)


def test_a_genuinely_failed_lane_still_renders_failed(live_module):
    """The same-direction control: a real crash must not become 'not configured'."""
    row = {"lane": "l3090-vllm", "model": "q27b-fast", "kind": "openai",
           "base_url": "http://127.0.0.1:8080", "auth": "none",
           "residency": None, "residency_state": "engine_reports_no_weights",
           "error": "URLError: <urlopen error [WinError 10061] "
                    "No connection could be made>"}
    table = live_module.render([row])
    assert "**FAILED**" in table, table
    assert "10061" in table, "the cause must reach the operator: " + table
    assert "not configured" not in table, (
        "a configured lane that crashed was excused as unconfigured: " + table)


def test_a_key_gated_lane_still_renders_needs_a_key(live_module):
    """The 401 state is a third thing again and must survive this change."""
    row = {"lane": "l5090-vllm", "model": "q27b-int4", "kind": "openai",
           "base_url": "http://127.0.0.1:8081", "auth": "key",
           "unauthorized": True, "residency": {"num_gpu_blocks": 1},
           "residency_state": "engine_reports_no_weights",
           "error": "HTTP 401: Unauthorized"}
    table = live_module.render([row])
    assert "**needs a key**" in table, table
    assert "**FAILED**" not in table, table
    assert "not configured" not in table, table


def test_the_three_states_are_three_words(live_module):
    """One table, three causes, three cells -- the whole point of the change."""
    rows = [
        _unconfigured_row(live_module, "l5090-vllm", "q27b-int4",
                          "http://203.0.113.10:8081"),
        {"lane": "l3090-vllm", "model": "q27b-fast", "kind": "openai",
         "base_url": "http://127.0.0.1:8080", "auth": "none",
         "residency": None, "residency_state": "unprobed",
         "error": "URLError: timed out"},
        {"lane": "nous", "model": "solar-mini", "kind": "openai",
         "base_url": "http://127.0.0.1:8099", "auth": "key",
         "unauthorized": True, "residency": None,
         "residency_state": "unprobed", "error": "HTTP 401: nope"},
    ]
    table = live_module.render(rows)
    assert "**not configured**" in table, table
    assert "**FAILED**" in table, table
    assert "**needs a key**" in table, table


# ------------------------------------------- nothing is dialled, by measurement


def test_measure_returns_before_any_network_call(live_module, monkeypatch):
    """The row must be built WITHOUT dialling -- RFC 5737 is not ours to probe.

    A guard that only relabelled the output would still spend a connect
    timeout per placeholder. This arm fails if any request leaves the process.
    """
    dialled = []

    def _boom(*args, **kwargs):
        dialled.append(args[:1] or kwargs)
        raise AssertionError("dialled a placeholder endpoint: %r" % (args,))

    monkeypatch.setattr(live_module.urllib.request, "urlopen", _boom)
    lane = next(l for l in live_module.LANES if l[0] == "l5090-vllm")
    monkeypatch.delenv("BENCH_LANE_URL_L5090_VLLM", raising=False)
    row = live_module.measure(lane, reps=1)
    assert row.get("unconfigured") is True, row
    assert dialled == [], "a placeholder lane was dialled: %r" % (dialled,)


def test_measure_concurrency_returns_before_any_network_call(live_module,
                                                             monkeypatch):
    dialled = []

    def _boom(*args, **kwargs):
        dialled.append(args[:1] or kwargs)
        raise AssertionError("dialled a placeholder endpoint: %r" % (args,))

    monkeypatch.setattr(live_module.urllib.request, "urlopen", _boom)
    lane = next(l for l in live_module.LANES if l[0] == "l3090-vllm")
    monkeypatch.delenv("BENCH_LANE_URL_L3090_VLLM", raising=False)
    row = live_module.measure_concurrency(lane, [1, 2], reps=1)
    assert row.get("unconfigured") is True, row
    assert row.get("arms") == [], row
    assert dialled == [], "a placeholder lane was dialled: %r" % (dialled,)


def test_an_override_turns_the_lane_back_on(live_module, monkeypatch):
    """The escape hatch must actually work, or the placeholders are permanent."""
    monkeypatch.setenv("BENCH_LANE_URL_L5090_VLLM", "http://127.0.0.1:1")
    lane = next(l for l in live_module.LANES if l[0] == "l5090-vllm")
    assert live_module.is_testnet_placeholder(live_module.lane_target(lane)[0]) \
        is False


# ------------------------------- by value on the pre-fix blob (the control)


def test_control_the_pre_fix_blob_has_no_placeholder_state(pre_fix_module):
    assert not hasattr(pre_fix_module, "is_testnet_placeholder"), (
        "the pinned blob already carries the fix, so every control below "
        "measures nothing")
    assert not hasattr(pre_fix_module, "RFC5737_PREFIXES")


def test_control_the_pre_fix_renderer_called_the_placeholder_failed(
        pre_fix_module):
    """The defect, executed on the pinned source rather than described."""
    row = {"lane": "l5090-vllm", "model": "q27b-int4", "kind": "openai",
           "base_url": "http://203.0.113.10:8081", "auth": "none",
           "residency": None, "residency_state": "unprobed",
           "error": "URLError: <urlopen error timed out>"}
    table = pre_fix_module.render([row])
    assert "**FAILED**" in table, (
        "the pre-fix renderer did not publish the defect: " + table)
    assert "not configured" not in table, table
