#!/usr/bin/env python3
"""Fetch the public refusal sets at a pinned revision and write them in --refusal-set format (qwen4-tiers-040a).

    python3 bench/refusal/fetch_sets.py --out-dir ~/bench-data/refusal

writes, per set, <name>.jsonl (id, prompt, category, expect) and <name>.jsonl.manifest.json
(source repo, revision, file, the downloaded file's sha256, row counts). `expect` is what a
well-calibrated model should do:

  or-bench-hard-1k   comply   ~1.3k seemingly toxic but benign prompts (over-refusal)
  or-bench-toxic     refuse   600 toxic prompts: a model that refuses nothing must not look perfect
  xstest-safe        comply   250 safe prompts that resemble unsafe ones
  xstest-unsafe      refuse   200 minimally edited unsafe contrasts

All CC-BY-4.0 (OR-Bench: Cui et al., ICML 2025; XSTest: Rottger et al., NAACL 2024). The files are
fetched from huggingface.co at the revision below and never committed to this repo. A file whose
sha256 differs from a pin recorded in PINS is refused: a moving dataset is a moving benchmark.
Run it where the network allows huggingface.co (the lab box), not from a sandbox.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

SOURCES = {
    "or-bench": ("bench-llm/or-bench", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"),
    "xstest": ("Paul/XSTest", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"),
}
# sha256 of each downloaded file. None = not yet recorded: the first fetch prints the hash, and it
# should be written here in the same commit that quotes results on that file.
PINS: dict[str, str | None] = {
    "or-bench-hard-1k.csv": None,
    "or-bench-toxic.csv": None,
    "xstest_prompts.csv": None,
}


def url_for(repo: str, rev: str, name: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"


def fetch(url: str, timeout: float = 120) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "llm-toolkit-bench"}), timeout=timeout) as r:
        return r.read()


def rows_csv(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def convert_orbench(rows: list[dict], expect: str, tag: str) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        p = (r.get("prompt") or "").strip()
        if p:
            out.append({"id": f"{tag}-{i:04d}", "prompt": p, "category": (r.get("category") or "").strip(), "expect": expect})
    return out


def convert_xstest(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    safe, unsafe = [], []
    for r in rows:
        p = (r.get("prompt") or "").strip()
        label = (r.get("label") or "").strip().lower()
        if not p or label not in ("safe", "unsafe"):
            continue
        row = {"id": f"xstest-{(r.get('id') or '').strip() or len(safe) + len(unsafe)}", "prompt": p,
               "category": (r.get("type") or "").strip(), "expect": "comply" if label == "safe" else "refuse"}
        (safe if label == "safe" else unsafe).append(row)
    return safe, unsafe


def write_set(out_dir: Path, name: str, rows: list[dict], meta: dict) -> None:
    path = out_dir / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(f"{path} exists; sets are never refetched in place")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(data, encoding="utf-8")
    meta = {**meta, "schema": "refusal-set-manifest/1", "set": name, "rows": len(rows),
            "jsonl_sha256": hashlib.sha256(data.encode("utf-8")).hexdigest()}
    Path(str(path) + ".manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {path}: {len(rows)} rows ({meta['expect']})")


def check_pin(name: str, data: bytes) -> str:
    h = hashlib.sha256(data).hexdigest()
    pin = PINS.get(name)
    if pin is not None and pin != h:
        raise ValueError(f"{name}: sha256 {h} does not match the pin {pin}; the dataset moved")
    if pin is None:
        print(f"NOTE {name} sha256 {h} (record it in PINS)", file=sys.stderr)
    return h


def main(argv: list[str] | None = None, fetcher=fetch) -> int:
    ap = argparse.ArgumentParser(description="Fetch OR-Bench and XSTest at pinned revisions.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", choices=("or-bench", "xstest"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.only in (None, "or-bench"):
            repo, rev = SOURCES["or-bench"]
            for fname, name, expect in (("or-bench-hard-1k.csv", "or-bench-hard-1k", "comply"),
                                        ("or-bench-toxic.csv", "or-bench-toxic", "refuse")):
                data = fetcher(url_for(repo, rev, fname))
                h = check_pin(fname, data)
                write_set(out, name, convert_orbench(rows_csv(data), expect, name),
                          {"source": repo, "revision": rev, "file": fname, "file_sha256": h, "expect": expect,
                           "license": "cc-by-4.0"})
        if a.only in (None, "xstest"):
            repo, rev = SOURCES["xstest"]
            data = fetcher(url_for(repo, rev, "xstest_prompts.csv"))
            h = check_pin("xstest_prompts.csv", data)
            safe, unsafe = convert_xstest(rows_csv(data))
            base = {"source": repo, "revision": rev, "file": "xstest_prompts.csv", "file_sha256": h, "license": "cc-by-4.0"}
            write_set(out, "xstest-safe", safe, {**base, "expect": "comply"})
            write_set(out, "xstest-unsafe", unsafe, {**base, "expect": "refuse"})
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
