#!/usr/bin/env python3
"""A bench result has to prove the run was clean. This wraps any bench command and says whether it was.

THE FAILURE THIS EXISTS FOR
---------------------------
MEASURED 2026-12-11 on the 5090 (192.168.1.232): the 1M strata pack maps about 22 GB of host
RAM on a 30 GB box. A second large process makes the kernel kill or starve the engine mid-run,
and the failure is SILENT: accuracy drifts down while tokens/s goes up, giving plausible,
worthless numbers. Two overnight runs were lost that way before anyone noticed. The same lane
answers HTTP 200 to ANY model id and serves whatever it has loaded (bench/hard/attribution.py),
so a receipt can also name a model that never ran.

WHAT IT DOES
------------
    python bench/run_guard.py --url http://127.0.0.1:18451/v1 --model qwen4-35b-a3b-stock-cvec-4kxl \\
        --unit strata-qwen4-1m --engine-name strata --out guard.json -- python3 bench/mmlu_balanced.py ...

1. Before the command: the unit's NRestarts, the kernel's oom-kill count, and a CANARY - 20 fixed
   prompts answered greedily (bench/canary/canary-20.jsonl), with their answers, the served model
   ids and the decode rate.
2. During: once a second, host MemAvailable, swap-in/out pages, and the GPU's compute apps.
3. After: the canary again, NRestarts, oom count.
4. A verdict, written to --out as JSON (the `guard` block every result row must carry):

     VALID       every probe ran and none tripped
     VOID        a probe tripped: canary answers changed, NRestarts rose, a new oom-kill line,
                 swap activity, the canary decode rate rose more than --max-decode-rise
                 (default 25%: the speed-up that comes with a dying engine), another process on the GPU,
                 or the endpoint served a model other than --model
     UNVERIFIED  nothing tripped but a probe could not run. Unknown is not clean.

The wrapped command's exit code is recorded, never replaced: run_guard exits 0 on VALID, 1 on
VOID, 3 on UNVERIFIED, 2 if it could not run at all.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CANARY = HERE / "canary" / "canary-20.jsonl"
EXIT_VALID, EXIT_VOID, EXIT_ERROR, EXIT_UNVERIFIED = 0, 1, 2, 3
# Below this much timed canary wall, per-request jitter swamps the rate (seen on a local fake lane:
# a 150% "rise" from millisecond noise), so the rise is reported as not measured rather than judged.
MIN_TIMED_WALL_S = 2.0
# bench/qwen4-bench-method.md measures run-to-run decode stdev at 8-12% on these lanes; the dying-engine
# signature was a large rise, so the default sits well above that noise.
DEFAULT_MAX_DECODE_RISE = 0.25


# --------------------------------------------------------------------------- probes (a seam for tests)


class Probes:
    """Host and service probes. Every method returns None when it cannot measure, never 0."""

    def __init__(self, unit: str | None = None, engine_name: str | None = None):
        self.unit, self.engine_name = unit, engine_name

    def mem_available_mib(self) -> float | None:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
        except OSError:
            return None
        return None

    def swap_pages(self) -> tuple[int, int] | None:
        try:
            v = dict(ln.split() for ln in Path("/proc/vmstat").read_text().splitlines() if ln.count(" ") == 1)
            return int(v["pswpin"]), int(v["pswpout"])
        except (OSError, KeyError, ValueError):
            return None

    def n_restarts(self) -> int | None:
        if not self.unit or not shutil.which("systemctl"):
            return None
        try:
            out = subprocess.run(
                ["systemctl", "show", "-p", "NRestarts", "--value", self.unit],
                check=False, capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            return int(out) if out.isdigit() else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    def oom_count(self) -> int | None:
        for cmd in (["journalctl", "-k", "--no-pager", "-o", "cat"], ["dmesg"]):
            if not shutil.which(cmd[0]):
                continue
            try:
                p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if p.returncode == 0:
                return len(re.findall(r"(?i)out of memory|oom-kill|killed process", p.stdout))
        return None

    def gpu_apps(self) -> list[str] | None:
        if not shutil.which("nvidia-smi"):
            return None
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                check=False, capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if p.returncode != 0:
            return None
        return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


# --------------------------------------------------------------------------- canary


def load_canary(path: str | Path) -> list[dict]:
    items = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not items or any("id" not in i or "prompt" not in i for i in items):
        raise ValueError("canary needs id and prompt on every line")
    return items


def _norm(text: str) -> str:
    text = re.sub(r"(?s)<think>.*?</think>", "", text or "")
    return re.sub(r"\s+", " ", text).strip().lower()


def ask(url: str, model: str, prompt: str, max_tokens: int, extra: dict, key: str | None, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        **extra,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    wall = time.monotonic() - t0
    toks = (d.get("usage") or {}).get("completion_tokens")
    return {
        "text": d["choices"][0]["message"].get("content") or "",
        "served": d.get("model"),
        "completion_tokens": toks,
        "wall_s": wall,
    }


def run_canary(asker, items: list[dict]) -> dict:
    answers, served, errors, toks, wall = {}, set(), [], 0, 0.0
    for it in items:
        try:
            r = asker(it["prompt"])
        except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
            errors.append(f"{it['id']}: {type(exc).__name__}")
            continue
        answers[it["id"]] = _norm(r["text"])
        if r.get("served"):
            served.add(r["served"])
        if isinstance(r.get("completion_tokens"), int):
            toks += r["completion_tokens"]
            wall += r["wall_s"]
    return {
        "answers": answers,
        "served": sorted(served),
        "errors": errors,
        "tok_s": round(toks / wall, 2) if toks and wall > 0 else None,
        "timed_wall_s": round(wall, 3),
    }


# --------------------------------------------------------------------------- sampler


class Sampler(threading.Thread):
    def __init__(self, probes: Probes, interval: float = 1.0):
        super().__init__(daemon=True)
        self.p, self.interval = probes, interval
        self.mem: list[float] = []
        self.apps: set[str] = set()
        self.apps_measured = False
        self.mem_measured = False
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.tick()
            self._halt.wait(self.interval)

    def tick(self) -> None:
        m = self.p.mem_available_mib()
        if m is not None:
            self.mem.append(m)
            self.mem_measured = True
        a = self.p.gpu_apps()
        if a is not None:
            self.apps_measured = True
            self.apps.update(a)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)
        self.tick()  # one last read after the command ends


# --------------------------------------------------------------------------- verdict


def verdict(g: dict, model: str, engine_name: str | None, max_decode_rise: float, min_mem_mib: float | None) -> dict:
    void, unknown = [], []

    a, b = g["canary_before"], g["canary_after"]
    # A nonempty map can still contain no visible answer after reasoning is stripped.
    # Retain blank entries so a change to or from a visible reply still voids the run.
    if any(c["errors"] or not c["answers"] or not all(c["answers"].values()) for c in (a, b)):
        unknown.append("canary_incomplete")
    changed = sorted(k for k in a["answers"] if k in b["answers"] and a["answers"][k] != b["answers"][k])
    missing = sorted(set(a["answers"]) ^ set(b["answers"]))
    if changed:
        void.append(f"canary_changed:{','.join(changed)}")
    if missing and not (a["errors"] or b["errors"]):
        void.append(f"canary_missing:{','.join(missing)}")

    timeable = min(a.get("timed_wall_s") or 0, b.get("timed_wall_s") or 0) >= MIN_TIMED_WALL_S
    if a["tok_s"] and b["tok_s"] and timeable:
        rise = b["tok_s"] / a["tok_s"] - 1
        g["canary_decode_rise"] = round(rise, 4)
        if rise > max_decode_rise:
            void.append(f"decode_rose_{rise:.0%}")
    else:
        unknown.append("canary_decode_rate")

    served = sorted(set(a["served"]) | set(b["served"]))
    if not served:
        unknown.append("served_model_not_reported")
    elif served != [model]:
        void.append(f"served_model:{','.join(served)}")

    for key, name in (("restarts", "n_restarts"), ("oom", "oom_lines")):
        x0, x1 = g[f"{key}_before"], g[f"{key}_after"]
        if x0 is None or x1 is None:
            unknown.append(name)
        elif x1 > x0:
            void.append(f"{name}_rose_{x0}_to_{x1}")

    s0, s1 = g["swap_before"], g["swap_after"]
    if s0 is None or s1 is None:
        unknown.append("swap")
    else:
        si, so = s1[0] - s0[0], s1[1] - s0[1]
        g["swap_pages_in_out"] = [si, so]
        if si or so:
            void.append(f"swap_activity_in{si}_out{so}")

    if g["mem_available_min_mib"] is None:
        unknown.append("mem_available")
    elif min_mem_mib is not None and g["mem_available_min_mib"] < min_mem_mib:
        void.append(f"mem_available_below_{min_mem_mib:.0f}MiB")

    if not g["gpu_apps_measured"]:
        unknown.append("gpu_apps")
    elif not engine_name:
        unknown.append("gpu_apps_no_engine_name")
    else:
        others = [x for x in g["gpu_apps"] if engine_name.lower() not in x.lower()]
        if others:
            void.append(f"other_gpu_process:{';'.join(others)}")

    state = "VOID" if void else ("UNVERIFIED" if unknown else "VALID")
    return {"verdict": state, "void_reasons": void, "not_measured": unknown}


# --------------------------------------------------------------------------- main


def guard(command: list[str], asker, probes: Probes, canary: list[dict], model: str,
          engine_name: str | None, max_decode_rise: float = DEFAULT_MAX_DECODE_RISE, min_mem_mib: float | None = None,
          interval: float = 1.0) -> dict:
    g: dict = {"schema": "run-guard/1", "command": command, "model_asked": model}
    g["restarts_before"], g["oom_before"], g["swap_before"] = probes.n_restarts(), probes.oom_count(), probes.swap_pages()
    g["canary_before"] = run_canary(asker, canary)
    sampler = Sampler(probes, interval)
    sampler.start()
    t0 = time.time()
    try:
        g["command_exit"] = subprocess.run(command, check=False).returncode
    finally:
        sampler.stop()
    g["command_wall_s"] = round(time.time() - t0, 2)
    g["canary_after"] = run_canary(asker, canary)
    g["restarts_after"], g["oom_after"], g["swap_after"] = probes.n_restarts(), probes.oom_count(), probes.swap_pages()
    g["mem_available_min_mib"] = round(min(sampler.mem), 1) if sampler.mem else None
    g["gpu_apps_measured"], g["gpu_apps"] = sampler.apps_measured, sorted(sampler.apps)
    g.update(verdict(g, model, engine_name, max_decode_rise, min_mem_mib))
    return g


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print("usage: run_guard.py [options] -- COMMAND ...", file=sys.stderr)
        return EXIT_ERROR
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description="Wrap a bench command and certify the run.")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unit", help="systemd unit of the engine (for NRestarts)")
    ap.add_argument("--engine-name", help="substring of the engine's GPU process name; any other GPU process voids")
    ap.add_argument("--canary", default=str(DEFAULT_CANARY))
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--extra-body", default="{}", help='JSON merged into each canary request, e.g. {"chat_template_kwargs":{"enable_thinking":false}}')
    ap.add_argument("--max-decode-rise", type=float, default=DEFAULT_MAX_DECODE_RISE)
    ap.add_argument("--min-mem-mib", type=float)
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args(argv[:cut])
    command = argv[cut + 1:]
    if not command:
        print("error: no command after --", file=sys.stderr)
        return EXIT_ERROR
    out = Path(a.out)
    if out.exists():
        print("error: --out exists; guard receipts are never overwritten", file=sys.stderr)
        return EXIT_ERROR
    try:
        extra = json.loads(a.extra_body)
        canary = load_canary(a.canary)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    key = os.environ.get("BENCH_API_KEY")

    def asker(prompt: str) -> dict:
        return ask(a.url, a.model, prompt, a.max_tokens, extra, key, a.timeout)

    g = guard(command, asker, Probes(a.unit, a.engine_name), canary, a.model, a.engine_name,
              a.max_decode_rise, a.min_mem_mib)
    with out.open("x", encoding="utf-8") as fh:
        json.dump(g, fh, indent=1)
    print(f"guard: {g['verdict']}  void={g['void_reasons']}  not_measured={g['not_measured']}  "
          f"command_exit={g['command_exit']}")
    return {"VALID": EXIT_VALID, "VOID": EXIT_VOID}.get(g["verdict"], EXIT_UNVERIFIED)


if __name__ == "__main__":
    sys.exit(main())
