"""A lane that never reported its spend was recorded as a lane that spent nothing.

WHAT WAS MEASURED (2026-12-05)

``nous_ab.call()`` read the frontier's output side as

    completion_tokens = usage.get("completion_tokens") or 0

three lines below a comment that forbids exactly that for ``prompt_tokens``,
with the words "no zero-fill: an absent count is not a measured zero". Two
stubbed responses, both ``finish_reason=length`` and no content:

    arm A  usage absent   -> completion_tokens 0     wasted 0
    arm B  usage 1200     -> completion_tokens 1200  wasted 1200

So a lane whose spend was never reported was byte-identical to a lane that
spent nothing, and the summary line that exists to say "raise AB_MAX_TOKENS"
printed ``0`` -- the lever looked unnecessary. ``wasted`` was then summed with
``r.get(...) or 0``, so the total could only ever be read as complete.

WHY THE GUARD READS PRINTED OUTPUT

A guard asserting on a new field would fail on the pre-fix tree by
``KeyError``/``TypeError`` and would bound no behaviour; the whole point is
that the RUN reported a number it had not measured. So both arms drive
``main()`` and assert on what it printed.

THE CONTROL EXECUTES THE PRE-FIX CODE

The pin is a literal blob id, not ``HEAD:`` -- a pin loaded from ``HEAD:``
becomes the fix the moment the fix is committed. The pre-fix module is
registered in ``sys.modules`` before ``exec`` (a module resolving
``sys.modules[cls.__module__]`` raises otherwise) and its ``OUT_DIR`` is
redirected, so the control runs the old code rather than skipping.
"""
import json
import pathlib
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANE = ROOT / "comms-lane"
sys.path.insert(0, str(LANE))

import nous_ab  # noqa: E402
import shape  # noqa: E402

# Literal, pinned, pre-fix. Not "HEAD:comms-lane/nous_ab.py".
PREFIX_SHA = "a6641f1b2ec854cc9431ef39d90008c06154869c"


class _Resp:
    def __init__(self, payload: dict):
        self._b = json.dumps(payload).encode()
        self.status = 200

    def read(self, *_a):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _body(finish="length", content="", completion=None):
    payload = {"choices": [{"finish_reason": finish,
                            "message": {"content": content, "reasoning": ""}}]}
    if completion is not None:
        payload["usage"] = {"completion_tokens": completion}
    return payload


def _drive(module, monkeypatch, tmp_path, capfd, body):
    """Run module.main() over one task x two conditions with a stubbed lane."""
    monkeypatch.setattr(module, "OUT_DIR", tmp_path)
    monkeypatch.setattr(module, "TASKS", [{"name": "t", "label": "t", "raw": "o"}])
    monkeypatch.setattr(module.shape, "shape", lambda _t: "")  # no 3090 in tests
    monkeypatch.setattr(module.urllib.request, "urlopen",
                        lambda _req, timeout=None: _Resp(body))
    monkeypatch.setattr(sys, "argv", ["nous_ab.py", "--out", str(tmp_path / "r.json")])
    assert module.main() == 0
    return capfd.readouterr().out


def _prefix_module():
    """The pre-fix module, executed for real from its pinned blob."""
    src = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_SHA],
        capture_output=True, encoding="utf-8", check=True).stdout
    assert "usage.get(\"completion_tokens\") or 0" in src, (
        "the pin no longer names the pre-fix text -- a pin that quietly "
        "acquired the fix measures nothing")
    name = "nous_ab_prefix_%s" % PREFIX_SHA[:8]
    # A REAL module object, not a bare dict: the pre-fix module defines
    # functions that read module-level state, and a dict cannot be
    # monkeypatched. Registered in sys.modules BEFORE exec because a module
    # resolving ``sys.modules[cls.__module__]`` raises otherwise.
    mod = types.ModuleType(name)
    mod.__file__ = str(LANE / "nous_ab.py")
    sys.modules[name] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------ guards ---

def test_a_silent_usage_count_is_not_published_as_a_measured_zero(monkeypatch, tmp_path, capfd):
    """THE DEFECT: the lane never said what it spent and the run recorded 0."""
    out = _drive(nous_ab, monkeypatch, tmp_path, capfd, _body(completion=None))
    assert "ZERO usable output: 0" in out, out
    assert "never reported a completion count" in out, (
        "a run whose completion count was never reported was totalled as a "
        f"run that spent nothing, with nothing saying the total was a floor:\n{out}")
    assert "FLOOR" in out, out


def test_the_record_carries_no_fabricated_completion_count(monkeypatch, tmp_path):
    """The run record itself must not hold 0 where nothing was measured."""
    def fake(_req, timeout=None):
        return _Resp(_body(completion=None))
    monkeypatch.setattr(nous_ab.urllib.request, "urlopen", fake)
    row = nous_ab.call("a task", tmp_path / "run.json")
    assert row["completion_tokens"] is None, (
        f"an absent usage block was recorded as {row['completion_tokens']!r}")
    assert row["wasted_completion_tokens"] is None, (
        "an unmeasured wasted count was recorded as "
        f"{row['wasted_completion_tokens']!r}")


# ---------------------------------------------------------- negative control ---

def test_control_the_prefix_tree_publishes_the_unmeasured_zero(monkeypatch, tmp_path, capfd):
    """FAILS BY VALUE on the pinned pre-fix tree, at the guard's own claim."""
    pre = _prefix_module()
    out = _drive(pre, monkeypatch, tmp_path, capfd, _body(completion=None))
    assert "ZERO usable output: 0" in out, (
        "the control could not even reach the pre-fix output:\n" + out)
    assert "never reported a completion count" not in out, (
        "the pre-fix tree already named the unmeasured total, so this guard "
        "bounds nothing")
    assert "FLOOR" not in out, (
        "the pre-fix tree already stated the floor -- the pin is not pre-fix")


# ----------------------------------------------------------- counter-arms ---
# These pass on BOTH trees. The fix must not turn a measured number into a
# caveat, nor a real answer into a wasted run.

def test_a_measured_spend_still_reports_its_exact_total(monkeypatch, tmp_path, capfd):
    out = _drive(nous_ab, monkeypatch, tmp_path, capfd, _body(completion=1200))
    assert "ZERO usable output: 2400" in out, out     # 2 runs x 1200
    assert "never reported a completion count" not in out, (
        "a fully measured sweep was given the unmeasured-floor caveat:\n" + out)


def test_an_answering_run_still_wastes_nothing(monkeypatch, tmp_path):
    def fake(_req, timeout=None):
        return _Resp(_body(finish="stop", content="Use a flat huge-page buffer " * 12,
                           completion=None))
    monkeypatch.setattr(nous_ab.urllib.request, "urlopen", fake)
    row = nous_ab.call("a task", tmp_path / "run.json")
    assert row["wasted_completion_tokens"] == 0, (
        "a run that answered was reported as wasting an unknown amount: "
        f"{row['wasted_completion_tokens']!r}")


def test_the_prefix_tree_still_measures_a_reported_count(monkeypatch, tmp_path, capfd):
    """The control is not vacuous the other way: on the pre-fix tree a REPORTED
    count was also totalled correctly, so the difference above is the absent
    case alone."""
    pre = _prefix_module()
    out = _drive(pre, monkeypatch, tmp_path, capfd, _body(completion=1200))
    assert "ZERO usable output: 2400" in out, out
