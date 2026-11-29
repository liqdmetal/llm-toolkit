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

#: Rung 2 of shape.py's ladder: this desktop's ollama.
DESKTOP_HOST = "http://127.0.0.1:11434"

#: fleet_probe.py at 3210609 -- the tree that still read the IMPORT-TIME
#: globals (`shape.MODEL`) instead of walking SHAPE_LADDER. A BLOB id, so
#: `cat-file blob`; `git show <blob>:<path>` is a TREE lookup and dies.
PRE_GLOBALS_BLOB = "4c935f151af9c4016acc3fad263431ff1fab4922"


def _load(name, source=None, path=None):
    spec = importlib.util.spec_from_file_location(name, path or MODULE_PATH)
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


def _fleet(models, *, reachable=True, error=None, desktop=None):
    """The real six lanes of 2026-12-07, with the shaping host's list varied."""
    return [
        _row("nous", "http://127.0.0.1:8099", ["m1"], reachable=True),
        _row("5090", "http://203.0.113.10:11434", ["7b-qwen-q4:latest"]),
        _row("q38", "http://203.0.113.10:8081", None),
        _row("3090", SHAPER_HOST, models, reachable=reachable, error=error),
        _row("3090-inkling", "http://127.0.0.1:18082", None),
        _row("3090-defiant", "http://127.0.0.1:8090",
             ["/home/<user>/mm/defiant-vision.gguf"]),
    ] + ([_row("desktop-ollama", DESKTOP_HOST, desktop)] if desktop is not None
         else [])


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
    """Every rung ruled out => the report says so, naming what each host lists."""
    text = _report(_current(), _fleet([], desktop=[]), monkeypatch)
    lines = _shaper_lines(text)
    assert lines, (
        "the report probed six lanes and said nothing about the shaping pair, "
        "which is the lane ROUTING.md rule 1 routes shaped work through")
    assert "qwen3.5:27b" in lines[0]
    assert SHAPER_HOST in lines[0]
    assert "not one of them" in lines[0]


def test_a_sole_ruled_out_rung_still_names_what_that_host_carries(monkeypatch):
    """rung 1 absent, rung 2 unprobed => UNKNOWN, and the line names .124's list.

    Naming the models the host DOES carry is what turns "absent" into a fix, and
    it must survive the ladder change: the reader still needs to see
    qwen3.5:27b beside the rung that failed.
    """
    text = _report(_current(), _fleet([]), monkeypatch)
    line = _shaper_lines(text)[0]
    assert "qwen3.5:27b" in line
    assert SHAPER_HOST in line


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
    got = _current().shaper_capacity(_fleet([], desktop=[]))
    assert got["carried"] is False
    assert "not one of them" in got["reason"]


def test_one_ruled_out_rung_is_not_an_absent_ladder():
    """ABSENT requires EVERY rung answered, on the ladder axis.

    rung 1 answers "not there"; rung 2 was never measured. Folding that into
    False would be the same ABSENT != ZERO error this module keeps meeting, one
    axis over: a real maybe laundered into a no.
    """
    got = _current().shaper_capacity(_fleet([]))
    assert got["carried"] is None, (
        "one ruled-out rung and one unprobed rung was reported as a verdict "
        "about the whole ladder (%r)" % (got["reason"],))
    assert "NOT established" in got["reason"]


def test_a_host_outside_the_probed_lanes_is_unknown_not_absent():
    module = _current()
    got = module.shaper_capacity(
        _fleet([SHAPER_MODEL]), ollama="http://10.0.0.9:11434",
        model=SHAPER_MODEL)
    assert got["carried"] is None
    assert "not one of the probed lanes" in got["reason"]


def test_the_check_reads_shape_py_rather_than_hardcoding_a_pair():
    """The policy lives in shape.py; a second copy here would drift.

    It must read the LADDER the runtime walks, not the import-time globals. The
    two disagreed MEASURED 2026-12-08: shape.MODEL still read
    'defiant9b-abliterated:256k' while SHAPE_LADDER rung 1 was 'qwen3.5:27b' and
    `shape.py "<task>"` shaped in one call, exit 0.
    """
    module = _current()
    import shape as _shape
    rung_host, rung_model = _shape.SHAPE_LADDER[0]
    got = module.shaper_capacity(_fleet([rung_model]))
    assert got["host"] == rung_host
    assert got["model"] == rung_model


def test_the_report_does_not_advertise_the_retired_global():
    """The line must name the pair the policy would USE, not a dead global."""
    module = _current()
    got = module.shaper_capacity(_fleet([], desktop=[]))
    assert got["how"] == "ladder"
    assert got["model"] != SHAPER_MODEL, (
        "the probe still reports the import-time global %r as the shaping pair"
        % SHAPER_MODEL)
    assert "qwen3.5:27b" in (got["label"] or got["model"])


def test_a_true_is_a_true_and_a_false_is_a_false():
    module = _current()
    import shape as _shape
    rung_model = _shape.SHAPE_LADDER[0][1]
    assert module.shaper_capacity(_fleet([rung_model]))["carried"] is True
    assert module.shaper_capacity(
        _fleet(["other"], desktop=["other"]))["carried"] is False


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


# ---------------------------------------------------------------------------
# THE NEW CONTROL: the tree at 3210609 CRIED WOLF about a healthy lane.
#
# MEASURED 2026-12-08 on this box, both halves, one after the other:
#
#     shape.MODEL (import-time global)      : defiant9b-abliterated:256k
#     shape.SHAPE_LADDER rung 1             : qwen3.5:27b @ 203.0.113.11:11434
#     globals still at default?             : True True
#     `shape.py "<373-char task>"`          : a 5-imperative rewrite, exit 0
#     fleet_probe verdict                   : carried=False, "not one of them"
#
# So the report told an operator the token lever was OFF while shaping was
# measurably ON. A monitor that cries wolf is worse than none: it sends someone
# to repair a working lane and teaches the reader to discount the line that must
# be believed when it is real.
# ---------------------------------------------------------------------------

def _pre_globals():
    """fleet_probe.py at 3210609, materialised as a real file so __file__ exists.

    Loaded from a file rather than exec'd into a bare namespace: the module
    inserts `os.path.dirname(os.path.abspath(__file__))` into sys.path, which
    under a bare `exec` raises NameError and makes the function return an
    UNKNOWN -- an instrument artifact that would have made this control pass for
    the wrong reason.
    """
    import subprocess
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", PRE_GLOBALS_BLOB],
        capture_output=True, check=True,
    )
    target = REPO_ROOT / "_pre_globals_fleet_probe.py"
    try:
        target.write_bytes(out.stdout)
        return _load("fleet_probe_pre_globals", source=None, path=target)
    finally:
        target.unlink(missing_ok=True)


def test_control_the_globals_reading_tree_cries_wolf_on_a_healthy_ladder():
    """On the real 3090 row, the pre-fix tree says NO and the fixed tree says YES.

    This is the whole defect in one assertion pair, and it uses the fleet THIS
    BOX actually reports rather than a synthetic list.
    """
    pre = _pre_globals()
    current = _current()
    live_row = _row("3090", SHAPER_HOST, ["qwen3.5:27b", "nomic-embed-text:latest"])

    pre_verdict = pre.shaper_capacity([live_row])
    now_verdict = current.shaper_capacity([live_row])

    assert pre_verdict["carried"] is False, (
        "the pre-fix tree did not report the healthy lane as absent, so this "
        "control is not measuring the false alarm it was written for: %r"
        % (pre_verdict,))
    assert pre_verdict["model"] == SHAPER_MODEL, (
        "the pre-fix tree was expected to name the retired global %r: %r"
        % (SHAPER_MODEL, pre_verdict["model"]))
    assert now_verdict["carried"] is True, (
        "the fixed tree still reports the healthy ladder as unresolved: %r"
        % (now_verdict,))
    assert now_verdict["model"] != SHAPER_MODEL, (
        "the fixed tree still names the retired global %r" % SHAPER_MODEL)


def test_control_a_stated_pair_is_still_honoured_verbatim():
    """Counter-control: the ladder must NOT displace an explicit choice.

    resolve_lane case 1 -- a caller who names a pair gets that pair, and if its
    model is missing the answer is False about THAT pair, never a silent
    substitution with the ladder's.
    """
    got = _current().shaper_capacity(
        _fleet(["qwen3.5:27b"]), model=SHAPER_MODEL, ollama=SHAPER_HOST)
    assert got["how"] == "stated"
    assert got["model"] == SHAPER_MODEL
    assert got["carried"] is False, (
        "an explicitly named pair whose model is absent was not reported as "
        "absent; the ladder must never answer for a stated pair: %r" % (got,))
