"""docs/auth-wiring.md told a reader to RUN a module no checkout carries, and no test opened the doc.

MEASURED 2026-12-16 at 8b399bb (master), docs/auth-wiring.md blob 5c78becc:

    $ git cat-file -t HEAD:llm_client.py
    fatal: path 'llm_client.py' does not exist in 'HEAD'
    $ git cat-file blob 5c78becc | sed -n '89,98p'
    ## Testing the wiring
    ...
    python3 llm_client.py

`llm_client.py` was removed on 2026-12-09 by the prune commit 773d1de (380 lines
deleted alongside comms-lane/fleet_probe.py, shape.py, nous_ab.py, smoke_test.py
and the skills snapshot: 27 files, -6,268). master and origin/master do not
carry it.

README.md was corrected at 8b399bb (README blob 8a91b6a3) and its pin
tests/test_the_readme_names_no_client_the_tree_cannot_run.py opens README.md
ONLY: it names `docs/auth-wiring.md` in its docstring because the README links
it, but it never reads the doc. `grep -l docs/auth-wiring tests/*.py` returns
that one file; the docs/ directory has no pin at all.

So the doc the README points at still carried the live run command under a plain
"## Testing the wiring" heading, with no notice anywhere in the file that the
module it tests does not exist. A reader who followed the README's pointer got
the stale instruction the README pin had just killed.

THE PIN.

1. `llm_client.py` is still absent at HEAD and the removal is history.
2. The doc says plainly, in visible text (not an HTML comment), that the module
   is not in this tree.
3. The `python3 llm_client.py` run command sits under a heading that marks it
   historical.
4. A census over docs/*.md (>= 30 files) finds the untracked .py run/import
   targets in exactly one doc, and names them (`llm_client.py` and the
   `script.py` placeholder of the PYTHONPATH example).
5. By-value control: pre-fix blob 5c78becc fails arms 2 and 3 on the same
   predicates.
6. Mutation controls: notice-stripped text fails arm 2; heading-stripped text
   fails arm 3.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "auth-wiring.md"
DOCS = ROOT / "docs"

#: docs/auth-wiring.md as it stood at 8b399bb; the by-value control reads it.
PREFIX_BLOB = "5c78beccb20545381360111345db5db82652c02f"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.strip()


def _blob(rev_path: str) -> str:
    proc = subprocess.run(
        ["git", "cat-file", "blob", rev_path], cwd=str(ROOT), capture_output=True
    )
    assert proc.returncode == 0, f"git cat-file blob {rev_path} failed"
    return proc.stdout.decode("utf-8", "replace")


def _tracked(path: str) -> bool:
    return _git("cat-file", "-t", f"HEAD:{path}") == "blob"


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r\n", "\n"))


def _strip_comments(text: str) -> str:
    return text.replace("<!--", " ").replace("-->", " ")


def _not_in_tree(text: str) -> bool:
    flat = _flat(text)
    return (
        "`llm_client.py` is NOT in this tree" in flat
        or "`llm_client.py` is not in this tree" in flat
    )


def _run_targets(text: str) -> list[str]:
    flat = text.replace("\r\n", "\n")
    runs = re.findall(r"python3?\s+([A-Za-z0-9_./-]+\.py)", flat)
    imps = [
        m + ".py"
        for m in re.findall(
            r"^[ \t]*import[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*$", flat, re.M
        )
    ]
    return sorted(set(runs + imps))


def _heading_above(text: str, needle: str) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    hit = None
    for i, line in enumerate(lines):
        if needle in line and line.lstrip().startswith("python"):
            hit = i
            break
    assert hit is not None, f"no run line containing {needle!r}"
    for j in range(hit, -1, -1):
        if lines[j].startswith("#"):
            return lines[j]
    raise AssertionError(f"no heading above the run line {hit}")


def test_the_module_is_absent_at_head_and_the_removal_is_history():
    assert not _tracked("llm_client.py"), "HEAD now carries llm_client.py again"
    remover = _git("log", "--format=%H", "--diff-filter=D", "-1", "--", "llm_client.py")
    assert remover, "no commit in history deletes llm_client.py"
    assert _git("cat-file", "-t", f"{remover}^:llm_client.py") == "blob"


def test_the_doc_says_the_module_is_not_in_this_tree():
    raw = DOC.read_text(encoding="utf-8", errors="replace")
    visible = _strip_comments(raw)
    assert "llm_client.py" in visible
    assert _not_in_tree(visible), (
        "docs/auth-wiring.md names llm_client.py but never says it is not in this tree"
    )


def test_the_run_command_sits_under_a_historical_heading():
    raw = DOC.read_text(encoding="utf-8", errors="replace")
    heading = _heading_above(raw, "python3 llm_client.py")
    low = heading.lower()
    assert ("historical" in low) or ("not in this tree" in low), (
        f"the run command is under a live-looking heading: {heading!r}"
    )


def test_only_one_doc_names_an_untracked_python_module():
    docs = sorted(DOCS.glob("*.md"))
    assert len(docs) >= 30, f"census walked only {len(docs)} docs - it is blind"
    offenders = {}
    for path in docs:
        text = path.read_text(encoding="utf-8", errors="replace")
        missing = [t for t in _run_targets(text) if not _tracked(t)]
        if missing:
            offenders[path.name] = missing
    assert offenders == {"auth-wiring.md": ["llm_client.py", "script.py"]}, (
        f"docs naming untracked .py targets changed: {offenders}"
    )


def test_control_the_pre_fix_doc_grades_red_on_the_same_predicates():
    pre = _blob(PREFIX_BLOB)
    assert not _not_in_tree(pre), "pre-fix blob already states the module is absent"
    heading = _heading_above(pre, "python3 llm_client.py")
    assert "historical" not in heading.lower() and "not in this tree" not in heading.lower()
    fixed = DOC.read_text(encoding="utf-8", errors="replace")
    assert _not_in_tree(fixed) and pre != fixed


def test_control_a_notice_stripped_copy_fails_and_a_plain_heading_fails():
    fixed = DOC.read_text(encoding="utf-8", errors="replace")
    stripped = re.sub(r"^>.*\n", "", fixed, flags=re.M)
    assert not _not_in_tree(stripped), "stripping the notice block did not break the predicate"
    plain = fixed.replace(
        "## Testing the wiring (historical — the module is not in this tree)",
        "## Testing the wiring",
    )
    assert "historical" not in _heading_above(plain, "python3 llm_client.py").lower()
