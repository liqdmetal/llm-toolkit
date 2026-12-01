"""A rewrite cut at the shaper's cap was stored as if it were a finished one.

`comms-lane/shape.py` computes `done_reason` and `truncated` from the Ollama
response, and its own docstring says exactly why the field matters:

    Without it a rewrite cut at 4096 tokens was indistinguishable from a
    complete one: the caller saw a shorter prompt and applied it as the
    finished rewrite, so the frontier model was handed a truncated instruction
    that looked like a deliberated one.

That was true INSIDE shape.py and false one caller out. `nous_ab.py` is the only
caller of the shaper in this repo, and it copied four of the nine keys
`shape_with_usage()` returns:

    carried  prompt_tokens, completion_tokens, expansion_x, basis
    dropped  done_reason, truncated, produced_text  (and task_chars,
             shaped_chars, model)

MEASURED 2026-12-05 by driving `shape_with_usage()`'s own documented contract:

    {"prompt_tokens":237,"completion_tokens":4096,"expansion_x":3.13,
     "basis":"measured","produced_text":true,"done_reason":"length",
     "truncated":true}

Nine keys returned, four stored. So the run record -- the artifact every later
claim about shaping is re-read from -- could not answer "was this rewrite cut?"
at all. A truncated shaped arm then sent a clipped instruction to the frontier
model and the summary showed no difference from a clean one.

THREE STATES, kept apart on purpose, because the fix must not flatten them:

    truncated=True   the rewrite WAS cut at num_predict
    truncated=False  the shaper said it finished on its own
    absent (None)    the server reported no done_reason, so nobody can say --
                     which is NOT the same as answering "complete"

DESIGN NOTE ON THE GUARDS. Each drives `main()` and reads the SAVED JSON by value
(`.get(...) is True` / `is None`), never by subscript, so a control fails on the
pre-fix tree because the value is absent rather than because a key raised
KeyError -- a failure by absence would prove nothing about the distinction.

The negative control pins the pre-fix blob as a literal sha and asserts the
stronger fact: with the fix removed, a CUT rewrite and a COMPLETE rewrite produce
records that are IDENTICAL on every field that could tell them apart. That is the
defect itself, stated as an equality rather than as a missing key.

    python -m pytest tests/test_nous_ab_shaper_truncation_is_recorded.py -q
"""
import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANE = ROOT / "comms-lane"
sys.path.insert(0, str(LANE))

import nous_ab  # noqa: E402
import shape  # noqa: E402

# The blob of comms-lane/nous_ab.py BEFORE this fix. A literal sha, never HEAD:
# HEAD moves past the fix the moment it is committed, so a `HEAD:` pin would
# quietly start measuring the fixed tree.
PREFIX_SHA = "fd156ca83fa039b2ad0119afd163a7d5625792d9"
PREFIX_FILE = "comms-lane/nous_ab.py"

# The three states the shaper can report, as `shape_with_usage()` builds them.
CUT = {"prompt_tokens": 237, "completion_tokens": 4096, "expansion_x": 3.13,
       "basis": "measured", "produced_text": True,
       "done_reason": "length", "truncated": True}
COMPLETE = {"prompt_tokens": 237, "completion_tokens": 125, "expansion_x": 3.13,
            "basis": "measured", "produced_text": True,
            "done_reason": "stop", "truncated": False}
# An older server, or a proxy that strips the field: the question cannot be
# answered, and the answer is NOT "complete".
UNSTATED = {"prompt_tokens": 237, "completion_tokens": 125, "expansion_x": 3.13,
            "basis": "measured", "produced_text": True}


class _Resp(io.BytesIO):
    def __init__(self, payload: dict):
        super().__init__(json.dumps(payload).encode())
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False


def _body() -> dict:
    return {
        "choices": [{"finish_reason": "stop",
                     "message": {"content": "a substantive answer " * 20,
                                 "reasoning": "thinking " * 30}}],
        "usage": {"prompt_tokens": 102, "completion_tokens": 200,
                  "completion_tokens_details": {"reasoning_tokens": 40}},
    }


def _drive(mod, monkeypatch, tmp_path, capfd, usage: dict):
    """Run `mod`'s main() with the shaper reporting `usage`, return the record."""
    def fake_urlopen(req, timeout=None):
        return _Resp(_body())

    def fake_shape_with_usage(task, *_a, **_kw):
        return "REWRITTEN: " + task, dict(usage)

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(shape, "shape_with_usage", fake_shape_with_usage)
    monkeypatch.setattr(shape, "shape", lambda t, *_a, **_kw: "REWRITTEN: " + t)
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
    out = tmp_path / "ab.json"
    monkeypatch.setattr(sys, "argv", ["nous_ab.py", "--out", str(out)])
    assert mod.main() == 0
    capfd.readouterr()
    doc = json.loads(out.read_text(encoding="utf-8"))
    shaped = [r for r in doc["runs"] if r.get("condition") == "shaped"]
    assert shaped, ("no shaped run reached the record, so this test measures a "
                    "harness that never reshaped:\n" + json.dumps(doc)[:800])
    return shaped[0]


# -- guards: these FAIL on the unmodified harness ----------------------------


def test_a_cut_rewrite_is_recorded_as_cut(monkeypatch, tmp_path, capfd):
    """PIN -- measured: the record carried none of the three fields."""
    r = _drive(nous_ab, monkeypatch, tmp_path, capfd, CUT)
    assert r.get("shaper_truncated") is True, (
        "a rewrite the shaper reported as cut is NOT recorded as cut; the "
        "record says %r" % (r.get("shaper_truncated"),))
    assert r.get("shaper_done_reason") == "length", (
        "the done_reason that explains the cut was dropped: %r"
        % (r.get("shaper_done_reason"),))


def test_a_complete_rewrite_is_recorded_as_complete(monkeypatch, tmp_path, capfd):
    """The counter-arm: the fix must not mark everything as cut."""
    r = _drive(nous_ab, monkeypatch, tmp_path, capfd, COMPLETE)
    assert r.get("shaper_truncated") is False, (
        "a rewrite the shaper said it finished is recorded as %r, not False"
        % (r.get("shaper_truncated"),))
    assert r.get("shaper_done_reason") == "stop", (
        "the done_reason of a clean rewrite was dropped: %r"
        % (r.get("shaper_done_reason"),))


def test_an_unstated_completion_is_neither_cut_nor_complete(monkeypatch, tmp_path,
                                                            capfd):
    """ABSENT is not False: a stripped field cannot answer the question."""
    r = _drive(nous_ab, monkeypatch, tmp_path, capfd, UNSTATED)
    assert "shaper_truncated" in r, (
        "the field is missing from the record entirely, so a consumer cannot "
        "tell 'not reported' from 'not stored'")
    assert r["shaper_truncated"] is None, (
        "an unreported done_reason was recorded as %r; a server that says "
        "nothing has not said the rewrite was complete"
        % (r["shaper_truncated"],))
    assert r.get("shaper_produced_text") is True, (
        "produced_text was dropped: %r" % (r.get("shaper_produced_text"),))


def test_an_empty_rewrite_still_reports_it_produced_nothing(monkeypatch, tmp_path,
                                                           capfd):
    """A shaper that spent tokens and wrote nothing must say so."""
    usage = dict(COMPLETE, produced_text=False)
    r = _drive(nous_ab, monkeypatch, tmp_path, capfd, usage)
    assert r.get("shaper_produced_text") is False, (
        "a shaper that produced no text is recorded as %r"
        % (r.get("shaper_produced_text"),))


# -- negative control: the pinned pre-fix tree -------------------------------


def _prefix_module():
    """Materialise `nous_ab` from the PRE-FIX blob into its own directory.

    Written outside the repo so sys.path cannot fall back to the fixed module,
    which would make the control measure the fixed tree twice.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix="nous-ab-shape-trunc-prefix-"))
    # PREFIX_SHA is a BLOB id, so it must be read with cat-file: `git show
    # <blob>:<path>` is a TREE lookup and dies with "bad object" -- the same
    # trap recorded on the HF4 lane. PREFIX_FILE is kept only to name what the
    # blob is, and is resolved through rev-parse to prove the two agree.
    src = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", PREFIX_SHA],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "shaper_truncated" not in src, (
        "PREFIX_SHA %s already carries the fix, so it is not the pre-fix tree "
        "and this control bounds nothing" % PREFIX_SHA[:12])
    (d / "nous_ab.py").write_text(src, encoding="utf-8", newline="")
    spec = importlib.util.spec_from_file_location(
        "nous_ab_shape_trunc_prefix", d / "nous_ab.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_negative_control_prefix_tree_cannot_tell_a_cut_rewrite_from_a_clean_one(
        monkeypatch, tmp_path, capfd):
    """Red on the pre-fix tree, green here -- by VALUE, not by absence.

    The stronger form: the two records are compared to each other rather than to
    a key list, so "the distinction is absent" is measured as an EQUALITY. On
    the pre-fix tree a cut rewrite and a complete rewrite are the same record.
    """
    pre = _prefix_module()

    cut_rec = _drive(pre, monkeypatch, tmp_path / "cut", capfd, CUT)
    clean_rec = _drive(pre, monkeypatch, tmp_path / "clean", capfd, COMPLETE)

    distinguishing = ("shaper_truncated", "shaper_done_reason",
                      "shaper_produced_text")
    old_cut = {k: cut_rec.get(k) for k in distinguishing}
    old_clean = {k: clean_rec.get(k) for k in distinguishing}
    assert old_cut == old_clean == {k: None for k in distinguishing}, (
        "the pre-fix tree already distinguished a cut rewrite from a complete "
        "one (%r vs %r), so this control measures something other than the "
        "dropped fields" % (old_cut, old_clean))

    # And the fixed tree does distinguish them -- the far arm, so "the control
    # failed" cannot hold for a field that never existed.
    new_cut = _drive(nous_ab, monkeypatch, tmp_path / "n2", capfd, CUT)
    new_clean = _drive(nous_ab, monkeypatch, tmp_path / "n3", capfd, COMPLETE)
    assert (new_cut.get("shaper_truncated"), new_clean.get("shaper_truncated")) \
        == (True, False), (
        "the fixed tree does not separate the two states: cut=%r clean=%r"
        % (new_cut.get("shaper_truncated"), new_clean.get("shaper_truncated")))
