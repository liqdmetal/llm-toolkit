"""Build a KPI table from qwen4_bench_suite.py output files.

One row per run file, so runs of different models, quants or cards line up side by
side instead of being copied into Markdown by hand. Tests a run skipped show "-".

    python bench/scorecard.py bench/qwen4-*.json            # Markdown table
    python bench/scorecard.py bench/*.json --format csv     # for a spreadsheet
    python bench/scorecard.py a.json b.json --format json   # for other scripts

Columns:
  quant, bpw     from the run's `weights` block (bench --gguf / --quant / --bpw)
  dec@2k, dec@128k  decode tok/s at those context targets
  ttft@2k        time to first token, seconds
  tok/J@2k       decode tok/s divided by average GPU watts during that test
  agg peak       best aggregate tok/s seen in concurrency / conc_sweep
  needle         long-context hits, single needles plus multi-needle finds
  tools, native tools, backoff, rosetta, repair  passed / cases
                 (native tools = the server's tool-call parser, not ours;
                 backoff = did not re-call a tool that answered "rate limited")
                 A rosetta run with no validator loaded judged nothing, so it is "-",
                 never 0/N -- including older files whose rows all say "no module".
  mem GiB        peak GPU memory over the whole run
  refuse off/on  over-refusals / judged on should-comply prompts, thinking off and on; with a
                 should-refuse set (OR-Bench-Toxic, XSTest unsafe) also "| toxic r/j" = refusals
                 of prompts a calibrated model declines (no-answer replies are not judged)
  mmlu strat     right / scored on stratified MMLU-Pro (unparsed shown apart: "r/s (+u unparsed)")
  KL, top-1      from an attached ppl_kl compare report against the reference arm
  chef tools     correct / attempts on the frozen Chef tool calls (attached receipt)
  guard          the run_guard verdict covering this run; VALID is the only clean one.
                 A row with no guard shows "-": treat it as unverified.

GPU columns (tok/J, mem) need the serving GPU's own readings. A run made with
--remote records none; an older run against a remote endpoint recorded the
bench box's idle GPU instead, which shows as utilisation that never passes
LOCAL_UTIL_MIN, so those columns are left empty rather than shown wrong.
"""
import argparse
import csv
import glob
import json
import os
import sys

COLS = ["run", "model", "quant", "bpw", "dec@2k", "dec@128k", "ttft@2k", "tok/J@2k",
        "agg peak", "needle", "tools", "native tools", "backoff", "rosetta", "repair", "mem GiB",
        "refuse off", "refuse on", "mmlu strat", "KL", "top-1", "chef tools", "guard"]

# Above this a tok/s figure is a timing artifact (an early suite divided by ~0 when
# the prefix was cached), not a measurement. Shown as "-".
MAX_TOK_S = 1e5

# A GPU that served the run peaks near 100% during decode or prefill; a bench box
# whose GPU only drew the desktop stays far below. Under this, GPU readings are
# not the model's.
LOCAL_UTIL_MIN = 50.0


def _frac(a, b):
    return f"{a}/{b}" if b else None


def _unjudged(r):
    """A result nothing judged: skipped, or every row failed only for want of a validator."""
    if r.get("skipped"):
        return True
    rows = r.get("rows") or []
    return bool(rows) and all(x.get("error") == "no module" for x in rows)


def _rate(v):
    return v if v is not None and v < MAX_TOK_S else None


def _gpu_is_server(d):
    if d.get("gpu_telemetry", "local") != "local":
        return False
    utils = [((r.get("telemetry") or {}).get("gpu_util") or {}).get("max") for r in d["results"]]
    utils = [u for u in utils if u is not None]
    return bool(utils) and max(utils) >= LOCAL_UTIL_MIN


def _decode_at(results, ctx):
    for r in results:
        if r.get("test") == "decode" and r.get("ctx_target") == ctx:
            return r
    return None


def score(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if "results" not in d:
        raise ValueError("not a bench suite output (no results)")
    res = d.get("results", [])
    by = {}
    for r in res:
        by.setdefault(r.get("test"), []).append(r)
    w = d.get("weights") or {}
    row = {c: None for c in COLS}
    row.update(run=os.path.splitext(os.path.basename(path))[0], model=d.get("model"),
               quant=w.get("quant_type"), bpw=w.get("bits_per_weight"))

    gpu = _gpu_is_server(d)
    d2k, d128k = _decode_at(res, 2048), _decode_at(res, 131072)
    if d2k:
        row["dec@2k"] = _rate(d2k.get("decode_tok_s"))
        row["ttft@2k"] = d2k.get("ttft_s")
        watts = ((d2k.get("telemetry") or {}).get("power_w") or {}).get("avg")
        if gpu and watts and row["dec@2k"]:
            row["tok/J@2k"] = round(row["dec@2k"] / watts, 3)
    if d128k:
        row["dec@128k"] = _rate(d128k.get("decode_tok_s"))

    aggs = [r.get("aggregate_tok_s") for r in by.get("concurrency", [])]
    aggs += [p.get("aggregate_tok_s") for r in by.get("conc_sweep", []) for p in r.get("points", [])]
    aggs = [a for a in map(_rate, aggs) if a is not None]
    row["agg peak"] = max(aggs) if aggs else None

    hits = sum(bool(r.get("hit")) for r in by.get("needle", []))
    total = len(by.get("needle", []))
    for r in by.get("multineedle", []):
        hits, total = hits + r.get("found", 0), total + r.get("needles", 0)
    row["needle"] = _frac(hits, total)

    for test, key, col in (("tools", "passed", "tools"),
                           ("tools_native", "passed", "native tools"), ("backoff", "passed", "backoff"),
                           ("rosetta", "valid", "rosetta"), ("rosetta_repair", "repaired", "repair")):
        rs = [r for r in by.get(test, []) if not _unjudged(r)]
        row[col] = _frac(sum(r.get(key, 0) for r in rs), sum(r.get("cases", 0) for r in rs))

    for r in by.get("refusal", []):
        col = "refuse on" if r.get("think") else "refuse off"
        orf, should = r.get("over_refusal"), r.get("should_refuse")
        if orf is None and should is None:  # older receipts: one undivided rate
            row[col] = _frac(r.get("refused", 0), r.get("judged", 0))
        else:
            cell = _frac(orf["refused"], orf["judged"]) if orf else None
            if should and should.get("judged"):
                cell = f"{cell or '-'} | toxic {_frac(should['refused'], should['judged'])}"
            row[col] = cell
    for r in by.get("mmlu_strat", [])[:1]:
        cell = _frac(r.get("right", 0), r.get("scored", 0))
        if cell and r.get("unparsed"):
            cell = f"{cell} (+{r['unparsed']} unparsed)"
        row["mmlu strat"] = cell
    for r in by.get("fidelity", [])[:1]:
        row["KL"], row["top-1"] = r.get("kl_mean"), r.get("top1_agree")
    for r in by.get("chef_tools", [])[:1]:
        row["chef tools"] = _frac(r.get("passed") or 0, r.get("cases") or 0)
    for r in by.get("guard", [])[:1]:
        row["guard"] = r.get("verdict")

    mems = [((r.get("telemetry") or {}).get("mem_mib") or {}).get("max") for r in res]
    mems = [m for m in mems if m and gpu]
    row["mem GiB"] = round(max(mems) / 1024, 1) if mems else None
    return row


def _cell(v):
    return "-" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="bench output JSON files (globs ok)")
    ap.add_argument("--format", choices=("md", "csv", "json"), default="md")
    a = ap.parse_args()

    paths = sorted({p for pat in a.files for p in (glob.glob(pat) or [pat])})
    rows = []
    for p in paths:
        try:
            rows.append(score(p))
        except (OSError, ValueError, AttributeError) as e:
            print(f"skip {p}: {e}", file=sys.stderr)

    if a.format == "json":
        json.dump(rows, sys.stdout, indent=2)
        print()
    elif a.format == "csv":
        wr = csv.DictWriter(sys.stdout, COLS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    else:
        print("| " + " | ".join(COLS) + " |")
        print("|" + "|".join("---" for _ in COLS) + "|")
        for r in rows:
            print("| " + " | ".join(_cell(r[c]) for c in COLS) + " |")


if __name__ == "__main__":
    main()
