"""THE SHAPING LANE WAS THE ONE LANE THE FLEET REPORT NEVER ASKED ABOUT.

ROUTING.md rule 1 sends every shaped frontier call through `shape.py`, and
`shape.py` defaults to one (host, model) pair. The fleet report probed six
lanes and asked about all of them -- except that pair. So the pair could stop
resolving and the report would still read `[6/6] lanes reachable`, while the
policy row that depends on it could not execute at all.

MEASURED 2026-12-07 on this box, live, not a fixture:

    shape.OLLAMA = http://203.0.113.11:11434
    shape.MODEL  = defiant9b-abliterated:256k
    that host's /api/tags -> ['qwen3.5:27b', 'nomic-embed-text:latest']

so `shape.shape(task)` raised

    ShaperUnavailable: model 'defiant9b-abliterated:256k' is not installed on
    203.0.113.11:11434 (2 model(s) listed)

on EVERY default call, and the fleet report printed six UP rows and no hint
that the token-saving lever was inert. ROUTING.md rule 1 calls the shaper a
soft dependency whose failure means "use the caller's own prompt" -- which is
exactly why its absence is silent unless something says so: every shaped call
quietly became an unshaped call, and the token cost of that is never counted.

The fix asks the question and prints the answer only when there is one worth
printing, so a healthy shaper leaves the report byte-identical to before.

ABSENT != ZERO on the answer axis: `carried` is True, False or None. None means
"the question could not be answered" (host down, listing gated, host not among
the probed lanes) and is NOT folded into False -- an unreadable listing saying
"not installed" would refuse every shaped call on a box whose /api/tags is
merely unhealthy, which is the same trap `list_models` already documents.

Control pins pre-fix blob b6e2ce82 (a BLOB id, so `cat-file blob`; a
`git show <blob>:<path>` lookup is a TREE lookup and dies "bad object") and
fails BY VALUE there: the pinned `main([])` runs fine on the same synthetic
fleet and simply prints no shaper line at all.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "comms-lane" / "fleet_probe.py"

# HEAD's blob. A BLOB id -> `cat-file blob`.
PRE_FIX_BLOB = "b6e2ce823c7ed1752d053e20995f452e27b033c3"

SHAPER_HOST = "http://203.0.113.11:11434"
SHAPER_MODEL = "defiant9b-abliterated:256k"


def _load(name, source=None):
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if source is None:
        spec.loader.exec_module(module)
    else:
        exec(compile(source, f"<prefix {PRE_FIX_BLOB}>", "exec"), module.__dict__)
    return module


def _current():
    return _load("fleet_probe_shaper_current")


def _prefix():
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, check=True,
    )
    source = out.stdout.decode("utf-8")
    # A pin that quietly acquired the fix would make this control vacuous.
    assert "shaper_capacity" not in source, (
        "pre-fix pin already carries shaper_capacity; the control measures "
        "nothing")
    assert "[shaper]" not in source, (
        "pre-fix pin already prints a shaper line")
    return _load("fleet_probe_shaper_prefix", source=source)


def _row(lane, url, models, *, reachable=True, error=None):
    return {
        "lane": lane, "url": url, "kind": "ollama", "reachable": reachable,
        "error": error, "models": models,
        "model_count": None if models is None else len(models),
        "resident": [] if reachable else None, "resident_count": 0,
        "serving": False, "parked": None, "slots": None,
        "slots_error": None, "slots_cause": None,
        "resident_error": None, "latency_ms": 1, "key_source": None,
        "slot_ctx": None, "slot_ctx_slots": None,
    }


def _fleet(models, *, reachable=True, error=None):
    """The real six lanes of 2026-12-07, with the shaping host's list varied."""
    return [
        _row("nous", "http://127.0.0.1:8099", ["m1"], reachable=True),
        _row("5090", "http://203.0.113.10:11434", ["7b-qwen-q4:latest"]),
        _row("q38", "http://203.0.113.10:8081", None),
        _row("3090", SHAPER_HOST, models, reachable=reachable, error=error),
        _row("3090-inkling", "http://127.0.0.1:18082", None),
        _row("3090-defiant", "http://127.0.0.1:8090",
             ["/home/<user>/mm/defiant-vision.gguf"]),
    ]


def _report(module, rows, monkeypatch):
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: rows)
    saved, buf = sys.stdout, io.StringIO()
    try:
        sys.stdout = buf
        rc = module.main([])
    finally:
        sys.stdout = saved
    assert rc == 0
    return buf.getvalue()


def _shaper_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith("[shaper]")]


# ---------------------------------------------------------------------------
# THE GUARD: fails by value on the pre-fix tree, which stays silent.
# ---------------------------------------------------------------------------

def test_an_absent_shaper_model_is_named_in_the_report(monkeypatch):
    text = _report(_current(), _fleet(["qwen3.5:27b", "nomic-embed-text:latest"]),
                   monkeypatch)
    lines = _shaper_lines(text)
    assert lines, (
        "the report probed six lanes and said nothing about the shaping pair, "
        "which is the lane ROUTING.md rule 1 routes shaped work through")
    assert SHAPER_MODEL in lines[0]
    assert SHAPER_HOST in lines[0]
    assert "not one of them" in lines[0]


def test_the_line_names_what_the_host_does_carry(monkeypatch):
    text = _report(_current(), _fleet(["qwen3.5:27b", "nomic-embed-text:latest"]),
                   monkeypatch)
    line = _shaper_lines(text)[0]
    # Naming the substitute models is what turns "absent" into a fix.
    assert "qwen3.5:27b" in line


def test_a_carried_model_prints_nothing(monkeypatch):
    """Counter-arm: a healthy shaper leaves the report byte-identical."""
    text = _report(_current(), _fleet([SHAPER_MODEL, "qwen3.5:27b"]), monkeypatch)
    assert _shaper_lines(text) == []


# ---------------------------------------------------------------------------
# ABSENT != ZERO on the answer axis.
# ---------------------------------------------------------------------------

def test_an_unreadable_listing_is_not_an_absent_model():
    """A gated /api/tags must not refuse every shaped call.

    This is the trap `list_models` documents for the lane table; the shaper
    check must not reintroduce it one function over. `None` (could not be
    read) is NOT `[]` (answered, nothing installed).
    """
    module = _current()
    for rows, label in (
        (_fleet(None), "listing unreadable"),
        (_fleet([], reachable=False), "host down"),
        (_fleet([], reachable=False, error="URLError: timed out"),
         "host timed out"),
    ):
        got = module.shaper_capacity(rows)
        assert got["carried"] is None, (
            f"{label} was reported as a verdict about the model ({got})")
        assert got["reason"], "an unknown must say why it is unknown"


def test_an_answered_but_empty_listing_IS_an_absent_model():
    """Counter-arm to the one above: [] answered the question.

    A host that answers /api/tags with zero models has told us the model is
    not there. Folding THIS into "unknown" would be the mirror error -- a real
    absence laundered into a maybe.
    """
    got = _current().shaper_capacity(_fleet([]))
    assert got["carried"] is False
    assert "not one of them" in got["reason"]


def test_a_host_outside_the_probed_lanes_is_unknown_not_absent():
    module = _current()
    got = module.shaper_capacity(
        _fleet([SHAPER_MODEL]), ollama="http://10.0.0.9:11434",
        model=SHAPER_MODEL)
    assert got["carried"] is None
    assert "not one of the probed lanes" in got["reason"]


def test_the_check_reads_shape_py_rather_than_hardcoding_a_pair():
    """The policy lives in shape.py; a second copy here would drift."""
    module = _current()
    got = module.shaper_capacity(_fleet([SHAPER_MODEL]))
    import shape as _shape
    assert got["host"] == _shape.OLLAMA
    assert got["model"] == _shape.MODEL


def test_a_true_is_a_true_and_a_false_is_a_false():
    module = _current()
    assert module.shaper_capacity(_fleet([SHAPER_MODEL]))["carried"] is True
    assert module.shaper_capacity(_fleet(["other"]))["carried"] is False


# ---------------------------------------------------------------------------
# THE NEGATIVE CONTROL: the pre-fix silence, measured rather than described.
# ---------------------------------------------------------------------------

def test_pre_fix_report_is_silent_about_the_shaper(monkeypatch):
    module = _prefix()
    text = _report(module, _fleet(["qwen3.5:27b", "nomic-embed-text:latest"]),
                   monkeypatch)
    assert "[6/6] lanes reachable" in text, (
        "the pin must still produce the report this control is about")
    assert _shaper_lines(text) == [], (
        "the pre-fix tree already named the shaper; the control no longer "
        "measures the silence it was written for")


def test_pre_fix_has_no_shaper_question_to_ask():
    assert not hasattr(_prefix(), "shaper_capacity")
    assert hasattr(_current(), "shaper_capacity")


def test_pre_fix_and_fixed_agree_when_the_model_is_carried(monkeypatch):
    """The fix must be silent on a healthy fleet -- on BOTH trees."""
    rows = _fleet([SHAPER_MODEL, "qwen3.5:27b"])
    assert _shaper_lines(_report(_prefix(), rows, monkeypatch)) == []
    assert _shaper_lines(_report(_current(), rows, monkeypatch)) == []
