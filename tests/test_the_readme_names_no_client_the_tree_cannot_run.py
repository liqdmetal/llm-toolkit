"""The README told a reader to run a module no checkout carries.

MEASURED 2026-12-16 at f3365f8 (master), README blob 8a91b6a3:

    $ git cat-file -t HEAD:llm_client.py
    fatal: path 'llm_client.py' does not exist in 'HEAD'

`llm_client.py` was removed on 2026-12-09 by the prune commit 773d1de (380 lines
deleted alongside comms-lane/fleet_probe.py, shape.py, nous_ab.py, smoke_test.py
and the skills snapshot: 27 files, -6,268). Five origin branches still carry it
because they predate that commit; master and origin/master do not, and the home
copy docs/auth-wiring.md points at is not on this box either. The two
llm_client test modules at HEAD already fail 17 of 19 on the absent import.

README.md still told a reader to run it:

    - `llm_client.py` - the original client: local first, then free Nous Portal and
      OpenRouter fallbacks. See `docs/auth-wiring.md`.
    ## The client
    ```bash
    python3 llm_client.py        # status report
    ```
    import llm_client
    llm_client.chat(messages=[...])

THE PIN. Every .py file the README tells a reader to RUN (fenced `python3 X.py`)
or IMPORT (`import X` on its own line) must exist as a tracked blob at HEAD.
Zero tests in this repo open README.md, so nothing saw the gap.

CONTROL: pre-fix blob 8a91b6a3 read by the same extractor must name a file the
tree does not have (`llm_client.py`), and the removal must be in history (absent
at HEAD, present at the parent of the commit that deleted it). Both arms grade
the pre-fix text red on the same function the fixed text passes.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

#: README.md as it stood before this fix; the by-value control reads it.
PREFIX_BLOB = "8a91b6a3d752a55c3e91587a43a6c5e10eb246f9"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.strip()


def _blob(rev_path: str):
    proc = subprocess.run(
        ["git", "cat-file", "blob", rev_path], cwd=str(ROOT), capture_output=True
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace")


def _tracked(path: str) -> bool:
    return _git("cat-file", "-t", f"HEAD:{path}") == "blob"


def _tokens(text: str):
    """Every ``*.py`` path the README backticks, runs or imports."""
    flat = text.replace("\r\n", "\n")
    ticks = re.findall(r"`([A-Za-z0-9_./-]+\.py)`", flat)
    runs = re.findall(r"python3?\s+([A-Za-z0-9_./-]+\.py)", flat)
    imports = [
        m + ".py"
        for m in re.findall(r"^[ \t]*import[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*$", flat, re.M)
    ]
    return sorted(set(ticks + runs + imports))


def _runnable(text: str):
    """Files the README tells a reader to RUN or IMPORT - these must be real."""
    flat = text.replace("\r\n", "\n")
    runs = re.findall(r"python3?\s+([A-Za-z0-9_./-]+\.py)", flat)
    imports = [
        m + ".py"
        for m in re.findall(r"^[ \t]*import[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*$", flat, re.M)
    ]
    return sorted(set(runs + imports))


def _missing_runnable(text: str, tracked=_tracked):
    return sorted(n for n in _runnable(text) if not tracked(n))


def _untracked_mentioned(text: str, tracked=_tracked):
    return sorted(n for n in _tokens(text) if not tracked(n))


def test_the_readme_names_no_module_the_tree_cannot_run():
    text = README.read_text(encoding="utf-8", errors="replace")
    tokens = _tokens(text)
    assert len(tokens) >= 5, f"extractor found only {tokens} - it is blind"
    assert not _missing_runnable(text), (
        "README.md tells a reader to run or import a .py file HEAD does not "
        "track: " + ", ".join(_missing_runnable(text))
    )
    for name in _untracked_mentioned(text):
        assert name == "llm_client.py", "untracked .py named without saying so: " + name
        flat = re.sub(r"\s+", " ", text)
        assert "`llm_client.py` is NOT in this tree" in flat or "`llm_client.py` is not in this tree" in flat, (
            "the one untracked .py is named but the README never says it is absent"
        )


def test_the_readme_says_the_client_is_not_in_this_tree():
    text = README.read_text(encoding="utf-8", errors="replace")
    flat = re.sub(r"\s+", " ", text)
    assert "is not in this tree" in flat, (
        "the README must say plainly that llm_client.py is not in the tree"
    )
    assert "llm_client.py" in flat, "the client is not named at all any more"
    assert "python3 llm_client.py" not in flat, "the stale run command is back"


def test_control_the_pre_fix_readme_names_a_file_the_tree_lacks():
    """By value: the pre-fix text must grade RED on the same extractor."""
    pre = _blob(PREFIX_BLOB)
    assert pre is not None, "pre-fix README blob is not in the object database"
    assert _runnable(pre) == ["llm_client.py"], _runnable(pre)
    assert _missing_runnable(pre) == ["llm_client.py"], _missing_runnable(pre)
    assert not _tracked("llm_client.py"), "the control premise changed: it is tracked now"


def test_control_the_removal_is_in_history_not_a_guess():
    absent = _git("cat-file", "-t", "HEAD:llm_client.py")
    assert absent == "", f"HEAD now carries llm_client.py again ({absent})"
    remover = _git("log", "--format=%H", "--diff-filter=D", "-1", "--", "llm_client.py")
    assert remover, "no commit in history deletes llm_client.py"
    parent = remover + "^"
    present_at_parent = _git("cat-file", "-t", f"{parent}:llm_client.py")
    assert present_at_parent == "blob", (
        "the deletion commit's parent does not carry llm_client.py, so that commit "
        "is not the removal"
    )
    assert _git("rev-parse", "--short", remover) == "773d1de", (
        "the removal commit moved: " + _git("rev-parse", "--short", remover)
    )
