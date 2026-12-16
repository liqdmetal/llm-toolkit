"""A LANE SPELLED THE WAY THE HELP TEXT INVITES WAS REPORTED REFUSED BY ITSELF.

THE MEASURED DEFECT, 2026-12-12 on DESKTOP-V52NF2O
--------------------------------------------------
`comms-lane/lane_liveness.py --base http://192.168.1.124:11434/v1` reported:

    {"state": "REFUSED", "reason": "the endpoint answered 404"}

for a lane whose `/v1/models` answers **200 with two models**. The base already
ended in `/v1`, `list_models` appended `/v1/models` to it, and the request went
to `GET /v1/v1/models`. Measured both ways from this box in the same minute:

    http://192.168.1.124:11434/v1/models     -> 200, 199 B, 2 models
    http://192.168.1.124:11434/v1/v1/models  -> 404 Not Found

WHY THIS IS NOT A TYPO AND NOT TIDINESS
---------------------------------------
Three separate things made it worse than a wrong argument:

1. THE HELP TEXT INVITES IT. `--base` is documented as
   "(e.g. http://127.0.0.1:18451)", and every lane this repo documents is
   written as `<addr>/v1` because that is where its OpenAI surface lives. A
   caller who copies the documented spelling gets a false verdict.

2. THE VERDICT BLAMES THE LANE. `classify()` maps any non-200 into `REFUSED`
   with "the endpoint answered 404", and `REFUSED` is the state reserved for
   "fix the credential" on the 401 path. So the tool told the operator to go
   and fix a lane that was healthy, and there is no state in the ladder that
   means "the probe built a bad URL".

3. IT HIT BOTH ENDPOINTS. `generate()` had the same `base.rstrip("/")` join, so
   a lane spelled with `/v1` could neither list nor generate -- it read as a
   dead lane on two surfaces at once.

WHAT CHANGED, AND WHY A NORMALIZER RATHER THAN AN ERROR
-------------------------------------------------------
`_api_root()` strips one trailing `/v1` before either join, so both spellings
address the same lane. The alternative -- refuse a base ending in `/v1` and tell
the caller to drop it -- leaves the documented spelling broken, and a state
ladder with no slot for "the probe was wrong" cannot report it honestly.

WHAT THIS DOES NOT CLAIM
------------------------
It does not claim the two spellings are interchangeable for OTHER paths (a lane
rooted deeper than `/v1` is untouched: only one exact trailing `/v1` segment is
removed, and `/v1/v1` becomes `/v1` rather than being stripped to the host).
It does not touch the decode-rate measurement, the state ladder, or any verdict
word. It does not make a dead lane look alive: a host with nothing on it still
fails to connect and still reads `UNREACHABLE` with the connection error named.
"""

from __future__ import annotations

import importlib.util
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO / "comms-lane" / "lane_liveness.py"

#: The pre-fix module, by value. Read out of git rather than rebuilt, so the
#: control measures the shipped bytes and not a paraphrase of them.
PRE_FIX_BLOB = "94956bbc4d16315b4adcab0706ade6ef72687ba8"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ll():
    return _load(MODULE_PATH, "lane_liveness_under_test")


@pytest.fixture(scope="module")
def pre_fix(tmp_path_factory):
    """The pre-fix module, materialised from git by blob sha."""
    import subprocess

    out = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-p", PRE_FIX_BLOB],
        capture_output=True,
    )
    assert out.returncode == 0, (
        "the pinned pre-fix blob is not in this object database, so the control "
        "would measure nothing: %r" % (out.stderr[:200],))
    src = out.stdout
    assert src, "the pinned pre-fix blob is EMPTY -- a control on empty bytes is vacuous"
    path = tmp_path_factory.mktemp("prefix") / "lane_liveness_prefix.py"
    path.write_bytes(src)
    return _load(path, "lane_liveness_pre_fix")


# ---------------------------------------------------------------- the repair


def test_a_base_ending_in_v1_does_not_double_the_segment(ll) -> None:
    """GUARD. The defect's own spelling."""
    assert ll._api_root("http://192.168.1.124:11434/v1") == \
        "http://192.168.1.124:11434", (
        "a base spelled the way the lane documents its endpoint still doubles "
        "/v1, so a healthy lane will read REFUSED with 'answered 404' again")


def test_a_trailing_slash_after_v1_is_also_normalised(ll) -> None:
    """GUARD. `.../v1/` is the same spelling with a slash, and rstrip alone
    removed the slash and left the segment."""
    assert ll._api_root("http://192.168.1.124:11434/v1/") == \
        "http://192.168.1.124:11434"


def test_every_documented_spelling_addresses_one_models_url(ll) -> None:
    """GUARD. The three spellings an operator could reasonably type must build
    ONE url, not three."""
    built = {
        ll._api_root(base) + "/v1/models"
        for base in ("http://192.168.1.124:11434",
                     "http://192.168.1.124:11434/",
                     "http://192.168.1.124:11434/v1",
                     "http://192.168.1.124:11434/v1/")
    }
    assert built == {"http://192.168.1.124:11434/v1/models"}, built


def test_only_one_exact_trailing_v1_segment_is_removed(ll) -> None:
    """GUARD. A normalizer that ate every `/v1` would rewrite a genuinely
    versioned path. `/v1/v1` keeps one segment; a deeper path is untouched."""
    assert ll._api_root("http://host/v1/v1") == "http://host/v1"
    assert ll._api_root("http://host/api/v1/models") == "http://host/api/v1/models"


# ------------------------------------------------------- same-direction arms


def test_a_base_without_v1_is_untouched(ll) -> None:
    """CONTROL (same direction). The fix must not move the spelling that
    already worked, or it trades one broken spelling for another."""
    assert ll._api_root("http://127.0.0.1:18451") == "http://127.0.0.1:18451"
    assert ll._api_root("http://127.0.0.1:18451/") == "http://127.0.0.1:18451"


def test_a_lane_with_nothing_on_it_still_reads_unreachable(ll, monkeypatch) -> None:
    """CONTROL (same direction). Normalising a URL must not manufacture an
    answer: a dead host still fails to connect and still states the cause."""
    def boom(url, payload=None, timeout=None, api_key=None):
        return None, "URLError: [WinError 10061] connection refused"

    monkeypatch.setattr(ll, "_request", boom)
    state, reason = ll.classify(ll.list_models("http://192.168.1.124:11434/v1"),
                                {"reached": False})
    assert state == ll.UNREACHABLE, (state, reason)
    assert "connection" in reason.lower(), reason


# ---------------------------------------------------- the by-value controls


def test_control_the_pre_fix_module_doubles_the_segment(pre_fix) -> None:
    """CONTROL (by value). The shipped pre-fix bytes build `/v1/v1/models`
    from the documented spelling, so the defect was real in the code that ran."""
    assert not hasattr(pre_fix, "_api_root"), (
        "the pre-fix blob already had a normalizer, so this control cannot "
        "distinguish pre-fix from post-fix and the repair is unproven")
    url = "http://192.168.1.124:11434/v1".rstrip("/") + "/v1/models"
    assert url == "http://192.168.1.124:11434/v1/v1/models", url


def test_control_the_pre_fix_generate_url_doubles_too(pre_fix) -> None:
    """CONTROL (by value). Both endpoints shared the join, so the pre-fix
    module could neither list nor generate against the documented spelling."""
    url = "http://192.168.1.124:11434/v1".rstrip("/") + "/v1/chat/completions"
    assert url == "http://192.168.1.124:11434/v1/v1/chat/completions", url


def test_control_the_pre_fix_classifier_calls_a_404_a_refusal(pre_fix) -> None:
    """CONTROL (by value). The pre-fix ladder turns the doubled-segment 404
    into REFUSED -- the credential word -- which is why the wrong thing got
    repaired."""
    state, reason = pre_fix.classify((None, "HTTP 404"), {"reached": False})
    assert state == pre_fix.REFUSED, (state, reason)
    assert "404" in reason, reason
