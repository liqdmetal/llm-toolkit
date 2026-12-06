#!/usr/bin/env python3
"""Run one engine launch under several settings and measure each the same way.

Built for the Strata lane on the 3090 (docs/qwen4-3090.md, levers in
docs/qwen4-speed-levers.md), but it knows nothing about Strata: it starts a
command, waits for an OpenAI-compatible endpoint, measures, stops it, and moves on.

  python bench/strata_sweep.py plan.json --dry-run      # print every command, start nothing
  python bench/strata_sweep.py plan.json --out results/strata-3090-<date>

For each variant it records, from a streamed chat completion:
  ttft_s        seconds to the first content token
  prefill_tps   prompt tokens / ttft (only meaningful on the long prompt)
  decode_tps    (completion tokens - 1) / (last token time - first token time),
                so setup time is not in the rate
plus the card's resident memory from nvidia-smi once the server is up.

Rules it keeps:
- It refuses to start if something already answers on the port. It never stops a
  server it did not start.
- A variant that fails to come up, dies, or returns no tokens is a row with its
  reason and the last lines of its log. It is never skipped silently.
- The first variant is the baseline and is run again at the end, so drift over
  the session shows up as a difference between two rows that should match.

Plan file:
  {"cwd": "...", "env": {"LD_LIBRARY_PATH": "..."}, "port": 18451, "model": "...",
   "command": ["python", "-m", "serve.server", "--port", "{port}", ...],
   "config_file": "strata-3090.json",          optional: a JSON config the command names as {config}
   "ready_timeout_s": 900,
   "short": {"prompt": "...", "max_tokens": 256, "runs": 5},
   "long":  {"prompt_file": "corpus/long.txt", "max_tokens": 256, "runs": 1},   optional
   "variants": [
     {"name": "baseline"},
     {"name": "cache-14336", "flags": {"--expert-cache": "14336"}},
     {"name": "no-cvec", "drop": ["--control-vector-scaled", "--cvec-mode", "--control-vector-layer-range"]},
     {"name": "prefill-auto", "config": {"prefill": "auto"}}
   ]}
`flags` replaces the value after a flag already in the command, or appends the
pair. `drop` removes a flag and every value after it. `config` is merged into a copy of
`config_file`, and {config} in the command points at that copy.
Standard library only.
"""
import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


class PlanError(Exception):
    pass


def build_command(plan, variant, config_path=None):
    args = [str(a) for a in plan["command"]]
    for flag in variant.get("drop", []):
        while flag in args:
            at = end = args.index(flag)
            while end + 1 < len(args) and not args[end + 1].startswith("--"):
                end += 1                      # a flag may take several values: drop them all
            del args[at:end + 1]
    for flag, value in (variant.get("flags") or {}).items():
        if flag in args and args.index(flag) + 1 < len(args) and not args[args.index(flag) + 1].startswith("--"):
            args[args.index(flag) + 1] = str(value)
        elif flag not in args:
            args += [flag, str(value)]
        else:
            args.insert(args.index(flag) + 1, str(value))
    fill = {"port": str(plan["port"]), "config": str(config_path or plan.get("config_file", ""))}
    return [a.format(**fill) if "{" in a else a for a in args]


def variant_config(plan, variant, out):
    """A patched copy of the plan's config file for this variant, or None."""
    if not plan.get("config_file"):
        if variant.get("config"):
            raise PlanError("variant %r patches a config, but the plan names no config_file" % variant["name"])
        return None
    source = Path(plan.get("cwd", ".")) / plan["config_file"]
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as problem:
        raise PlanError("cannot read config_file %s: %s" % (source, problem)) from None
    data.update(variant.get("config") or {})
    path = (Path(out) / ("config-%s.json" % variant["name"])).resolve()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def port_answers(port, timeout=1.0):
    with socket.socket() as probe:
        probe.settimeout(timeout)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0


def wait_ready(port, process, timeout, sleep=time.sleep):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return "the server exited with code %s before it answered" % process.returncode
        try:
            with urllib.request.urlopen("http://127.0.0.1:%s/v1/models" % port, timeout=5) as answer:
                if answer.status == 200:
                    return None
        except (urllib.error.URLError, OSError, ValueError):
            pass
        sleep(2)
    return "no answer on /v1/models after %d s" % timeout


def _kill_tree(process, sig):
    """Signal a whole process group where the platform has them.

    Windows has no process groups for Popen and no os.killpg, so fall back to the
    handle: terminate() for the polite signal, kill() for the hard one. A sweep that
    crashes on the platform it is developed on is worse than one that cannot sweep
    POSIX trees.
    """
    if hasattr(os, "killpg"):
        os.killpg(process.pid, sig)
    elif sig == signal.SIGTERM:
        process.terminate()
    else:
        process.kill()


def stop(process, grace=30):
    if process.poll() is None:
        try:
            _kill_tree(process, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
        try:
            process.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                _kill_tree(process, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            process.wait(10)


def gpu_resident_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def stream_once(port, model, prompt, max_tokens, timeout=3600):
    """One streamed chat completion: time to first token, token times, usage."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
                       "max_tokens": max_tokens, "temperature": 0,
                       "stream_options": {"include_usage": True}}).encode()
    request = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, data=body,
                                     headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = last = None
    pieces, usage = 0, {}
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        for raw in answer:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.monotonic()
                    first = first or now
                    last = now
                    pieces += 1
    if first is None:
        return {"error": "the stream carried no tokens"}
    tokens = usage.get("completion_tokens") or pieces
    span = last - first
    return {"ttft_s": first - start, "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": tokens,
            "tokens_counted_from": "usage" if usage.get("completion_tokens") else "stream pieces",
            "decode_tps": (tokens - 1) / span if tokens > 1 and span > 0 else None}


def measure(port, model, spec, stream=stream_once):
    """Median over `runs` of one prompt. The first run also warms the server and is kept:
    a cold first request is part of what a variant costs, and the runs are listed."""
    runs = [stream(port, model, spec["prompt"], spec.get("max_tokens", 256)) for _ in range(spec.get("runs", 3))]
    good = [r for r in runs if not r.get("error")]
    if not good:
        return {"error": runs[0]["error"], "runs": runs}
    median = lambda key: (statistics.median([r[key] for r in good if r.get(key) is not None])
                          if any(r.get(key) is not None for r in good) else None)
    out = {"runs": runs, "ok": len(good), "ttft_s": median("ttft_s"), "decode_tps": median("decode_tps"),
           "prompt_tokens": good[0].get("prompt_tokens")}
    out["prefill_tps"] = (out["prompt_tokens"] / out["ttft_s"]
                          if out["prompt_tokens"] and out["ttft_s"] else None)
    return out


def run_variant(plan, variant, out, popen=subprocess.Popen, stream=stream_once, sleep=time.sleep):
    row = {"name": variant["name"], "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if port_answers(plan["port"]):
        row["failed"] = "something already answers on port %s; this tool only measures servers it started" % plan["port"]
        return row
    config = variant_config(plan, variant, out)
    command = build_command(plan, variant, config)
    row["command"] = command
    log_path = Path(out) / ("log-%s.txt" % variant["name"])
    env = dict(os.environ, **{k: str(v) for k, v in (plan.get("env") or {}).items()})
    with open(log_path, "wb") as log:
        try:
            process = popen(command, cwd=plan.get("cwd") or None, env=env, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as problem:
            row["failed"] = "could not start: %s" % problem
            return row
        try:
            problem = wait_ready(plan["port"], process, plan.get("ready_timeout_s", 900), sleep)
            if problem:
                row["failed"] = problem
            else:
                row["resident_mib"] = gpu_resident_mib()
                row["short"] = measure(plan["port"], plan["model"], plan["short"], stream)
                if plan.get("long"):
                    row["long"] = measure(plan["port"], plan["model"], plan["long"], stream)
                if process.poll() is not None:
                    row["failed"] = "the server died during measurement (code %s)" % process.returncode
        except (urllib.error.URLError, OSError) as problem:
            row["failed"] = "request failed: %s" % problem
        finally:
            stop(process)
    if row.get("failed") or (row.get("short") or {}).get("error"):
        row["log_tail"] = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
    for _ in range(30):                       # the port must be free before the next variant
        if not port_answers(plan["port"]):
            break
        sleep(1)
    return row


def fmt(value, digits=1):
    return "-" if value is None else ("%.*f" % (digits, value))


def render(rows):
    lines = ["| variant | resident MiB | short decode tok/s | short TTFT s | long prefill tok/s | long TTFT s | long decode tok/s | note |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        short, long_ = row.get("short") or {}, row.get("long") or {}
        note = row.get("failed") or short.get("error") or long_.get("error") or ""
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["name"], row.get("resident_mib") if row.get("resident_mib") is not None else "-",
            fmt(short.get("decode_tps")), fmt(short.get("ttft_s"), 2), fmt(long_.get("prefill_tps"), 0),
            fmt(long_.get("ttft_s")), fmt(long_.get("decode_tps")), note))
    return "\n".join(lines) + "\n"


def load_plan(path):
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as problem:
        raise PlanError("cannot read plan %s: %s" % (path, problem)) from None
    for key in ("command", "port", "model", "short", "variants"):
        if not plan.get(key):
            raise PlanError("the plan needs %r" % key)
    names = [v.get("name") for v in plan["variants"]]
    if None in names or len(set(names)) != len(names):
        raise PlanError("every variant needs its own name")
    for spec in (plan["short"], plan.get("long") or {}):
        if spec.get("prompt_file"):
            try:
                spec["prompt"] = (Path(path).parent / spec["prompt_file"]).read_text(encoding="utf-8")
            except OSError as problem:
                raise PlanError("cannot read prompt_file: %s" % problem) from None
        if spec and not spec.get("prompt"):
            raise PlanError("short and long each need a prompt or a prompt_file")
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("plan")
    parser.add_argument("--out", default="strata-sweep-out")
    parser.add_argument("--dry-run", action="store_true", help="print each variant's command and start nothing")
    parser.add_argument("--only", action="append", help="run only this variant (repeatable)")
    parser.add_argument("--no-repeat-baseline", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        variants = [v for v in plan["variants"] if not args.only or v["name"] in args.only]
        if not variants:
            raise PlanError("no variant matches --only")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.dry_run:
            for variant in variants:
                print("%-22s %s" % (variant["name"], " ".join(build_command(plan, variant, variant_config(plan, variant, out)))))
            return 0
        if len(variants) > 1 and not args.no_repeat_baseline:
            variants = variants + [dict(variants[0], name=variants[0]["name"] + "-again")]
        rows = []
        with open(out / "rows.jsonl", "a", encoding="utf-8") as record:
            for variant in variants:
                print("== %s" % variant["name"], flush=True)
                row = run_variant(plan, variant, out)
                rows.append(row)
                record.write(json.dumps(row) + "\n"); record.flush()
                print(render([row]).splitlines()[-1], flush=True)
    except PlanError as problem:
        print("[PLAN] %s" % problem)
        return 2
    table = render(rows)
    (out / "table.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return 1 if any(r.get("failed") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
