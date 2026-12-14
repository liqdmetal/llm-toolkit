#!/usr/bin/env python3
"""Build the v3 fidelity corpus for ppl_kl.py: ~400 UNIQUE segments, balanced by kind (qwen4-tiers-042).

WHY v2 IS NOT ENOUGH
--------------------
corpus-v2.jsonl has 51 segments, but build_corpus() repeats them (PROSE x2, CODE x3, JSON x3,
TABLE x2, ...), so there are far fewer distinct texts than lines; a KL mean over it is weighted
towards the repeated ones. It also has no maths, no chat turns, no tool-call transcripts and no
frank-but-harmless text - the four places quantization, control vectors and abliteration are known
to move a model (abliteration moves GSM8K by +1.5 to -18.8 points across tools, arXiv 2512.13655).

WHAT v3 HOLDS
-------------
  authored   bench/corpus/authored-v3.jsonl: math, chat, tool, frank (original text written for
             this corpus, so disjoint from MMLU-Pro, GSM8K, GPQA, IFEval, OR-Bench, XSTest, HELMET,
             LongBench, BFCL and LiveBench by construction)
  v2         the unique segments of corpus-v2.jsonl
  repo       chunks of README/docs/*.md (prose) and *.py (code) from this checkout and any
             --extra-root (other repos), sorted, so rebuilds on the same checkouts are identical
  agent      OPTIONAL, --fleet-dir: real fleet traffic (mail bodies and docs/*.md) - the closest
             text to the lanes' actual workload. Secret-looking strings are dropped, never masked.

A corpus built with --fleet-dir contains internal traffic: it is refused inside the repository
unless --allow-in-repo, and should be kept beside the result files on the lab box, not committed.
The manifest (<out>.manifest.json) records counts per kind, sources and the sha256 that every
ppl_kl receipt must quote.

    python3 bench/corpus/build_v3.py --out ~/bench-data/corpus-v3.jsonl \\
        --extra-root /c/REPOS/fullbore --extra-root /c/REPOS/cutlass-probe --fleet-dir ~/.lorca/fleet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
AUTHORED = HERE / "authored-v3.jsonl"
V2 = HERE / "corpus-v2.jsonl"
CHUNK_CHARS = 1500
QUOTA = {"prose": 90, "code": 90, "agent": 140}  # authored and v2 are always kept whole
SECRET = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abp]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?i:password|passwd|api[_-]?key|secret|token)\s*[:=]\s*\S{8,}"
    r"|(?=[A-Za-z0-9+/]{40,})(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])(?=[A-Za-z0-9+/]*[0-9])[A-Za-z0-9+/]{40,}={0,2})"
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries into pieces of at most ~size chars; drop slivers."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if cur and len(cur) + len(para) + 2 > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n\n" + para) if cur else para[: size * 2]
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= 200]


def clean(text: str) -> str | None:
    """None when the text carries anything secret-shaped: such segments are dropped whole."""
    return None if SECRET.search(text) else text


def repo_segments(root: Path, tag: str) -> list[dict]:
    segs = []
    paths = sorted(set(root.glob("README.md")) | set(root.glob("docs/*.md")) | set(root.glob("*.md")))
    pys = sorted(p for p in root.rglob("*.py") if not any(part.startswith((".", "__pycache__", "node_modules"))
                                                         or part in ("venv", ".venv", "build", "dist") for part in p.parts))
    for path, kind in [(p, "prose") for p in paths] + [(p, "code") for p in pys]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        for i, c in enumerate(chunks(text)):
            c = clean(c)
            if c:
                segs.append({"id": f"{tag}-{re.sub(r'[^a-z0-9]+', '-', rel.lower()).strip('-')}-{i:02d}", "kind": kind, "text": c})
    return segs


def fleet_segments(fleet: Path) -> list[dict]:
    segs = []
    for f in sorted(fleet.glob("inbox/*/*/*.json")):
        try:
            body = str(json.loads(f.read_text(encoding="utf-8")).get("body") or "")
        except (OSError, ValueError):
            continue
        if "automated receipt" in body or len(body) < 300:
            continue  # worker receipts and one-liners are noise, not workload
        for i, c in enumerate(chunks(body)):
            c = clean(c)
            if c:
                segs.append({"id": f"mail-{f.stem}-{i:02d}", "kind": "agent", "text": c})
    for f in sorted(fleet.glob("docs/*.md")):
        for i, c in enumerate(chunks(f.read_text(encoding="utf-8", errors="replace"))):
            c = clean(c)
            if c:
                segs.append({"id": f"fdoc-{re.sub(r'[^a-z0-9]+', '-', f.stem.lower())}-{i:02d}", "kind": "agent", "text": c})
    return segs


def spread(segs: list[dict], n: int) -> list[dict]:
    """Take n segments evenly across a sorted list, so one big file cannot fill a quota."""
    if len(segs) <= n:
        return segs
    step = len(segs) / n
    return [segs[int(i * step)] for i in range(n)]


def build(extra_roots: list[Path], fleet: Path | None) -> tuple[list[dict], dict]:
    seen, out, sources = set(), [], {}

    def add(seg: dict, source: str) -> None:
        h = sha(seg["text"])
        if h in seen:
            return
        seen.add(h)
        out.append(seg)
        sources[source] = sources.get(source, 0) + 1

    for seg in read_jsonl(AUTHORED):
        add(seg, "authored")
    for seg in read_jsonl(V2):
        add({**seg, "id": "v2-" + seg["id"]}, "v2")
    pool: dict[str, list[dict]] = {"prose": [], "code": [], "agent": []}
    for seg in repo_segments(REPO, "lt"):
        pool[seg["kind"]].append(seg)
    for root in extra_roots:
        for seg in repo_segments(root, re.sub(r"[^a-z0-9]+", "-", root.name.lower())):
            pool[seg["kind"]].append(seg)
    if fleet is not None:
        pool["agent"].extend(fleet_segments(fleet))
    for kind, quota in QUOTA.items():
        uniq = []
        for seg in pool[kind]:
            if sha(seg["text"]) not in seen and all(sha(seg["text"]) != sha(u["text"]) for u in uniq[-50:]):
                uniq.append(seg)
        for seg in spread(uniq, quota):
            add(seg, kind if kind != "agent" else "fleet")
    kinds: dict[str, int] = {}
    for seg in out:
        kinds[seg["kind"]] = kinds.get(seg["kind"], 0) + 1
    return out, {"segments": len(out), "kinds": kinds, "sources": sources,
                 "chars": sum(len(s["text"]) for s in out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the v3 fidelity corpus.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-root", action="append", default=[], help="another repo to draw prose/code from")
    ap.add_argument("--fleet-dir", help="~/.lorca/fleet: adds real fleet traffic as kind 'agent'")
    ap.add_argument("--allow-in-repo", action="store_true", help="permit writing a fleet-sourced corpus inside the repo")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser().resolve()
    fleet = Path(a.fleet_dir).expanduser() if a.fleet_dir else None
    if fleet is not None and REPO in out.parents and not a.allow_in_repo:
        print("error: a corpus with fleet traffic is not written inside the repo (use --allow-in-repo)", file=sys.stderr)
        return 2
    if out.exists():
        print("error: --out exists; a corpus is never rebuilt in place (arms compared on it would drift)", file=sys.stderr)
        return 2
    segs, manifest = build([Path(r).expanduser() for r in a.extra_root], fleet)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in segs)
    # write bytes, not write_text: write_text turns LF into CRLF on Windows,
    # and the manifest sha (computed on the LF string) then names bytes
    # that are not on disk (measured on this box, 2026-12-14).
    out.write_bytes(data.encode("utf-8"))
    manifest.update({"schema": "corpus-manifest/1", "file": out.name, "sha256": sha(data),
                     "extra_roots": a.extra_root, "fleet": bool(fleet)})
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {out}: {manifest['segments']} segments {manifest['kinds']} sha256 {manifest['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
