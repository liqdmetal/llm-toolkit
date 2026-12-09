#!/usr/bin/env python3
"""Restart the lane N times and look for the slow-first-requests start.

Per restart: host memory before, expert load rate, then short requests for
WINDOW seconds after `ready`, each with the engine's own decode rate and the
/proc/vmstat deltas (swap, major faults, direct reclaim, compaction) that
accrued while it ran. Run on the lane host as root.

usage: restart_probe.py [N=8] [WINDOW=40]
env:   AB_URL, AB_MODEL, UNIT (systemd unit)
"""
import json, os, re, subprocess, sys, time, urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
WINDOW = float(sys.argv[2]) if len(sys.argv) > 2 else 40
URL = os.environ.get("AB_URL", "http://127.0.0.1:18451")
MODEL = os.environ.get("AB_MODEL", "qwen4-35b-a3b-darkfrost-1m")
UNIT = os.environ.get("UNIT", "strata-qwen4-1m")
KEYS = ["pswpin", "pswpout", "pgmajfault", "allocstall_normal", "allocstall_movable",
        "compact_stall", "pgscan_direct", "pgscan_kswapd", "thp_fault_alloc", "thp_fault_fallback"]
PROMPTS = ["Explain how a hash map handles collisions.", "Write a Python function that merges two sorted lists.",
           "Describe the water cycle in detail.", "Explain TCP slow start."]


def vmstat():
    d = dict(l.split() for l in open("/proc/vmstat"))
    return {k: int(d.get(k, 0)) for k in KEYS}


def meminfo():
    d = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return {k: round(d[k] / 1048576, 1) for k in ("MemAvailable", "Cached", "SwapFree")}


def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=10))


def ask(tag, i):
    body = {"model": MODEL, "max_tokens": 384, "temperature": 0,
            "messages": [{"role": "user", "content": f"[{tag}-{i}] {PROMPTS[i % len(PROMPTS)]}"}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=300))
    n = out["usage"]["completion_tokens"]
    m = get("/metrics")
    reqs = m.get("requests") or m.get("recent") or []
    last = reqs[-1] if reqs else {}
    mine = n in (last.get("output_tokens"), last.get("engine_generated"))
    rate = last.get("decode_tok_s") if mine else None
    return n, rate


def wait_ready(t0):
    while time.time() - t0 < 300:
        try:
            get("/v1/models")
            return time.time()
        except Exception:
            time.sleep(0.25)
    raise SystemExit("lane did not come back")


for r in range(N):
    before = meminfo()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.time()
    subprocess.run(["systemctl", "restart", UNIT], check=True)
    time.sleep(2)
    ready = wait_ready(t0)
    j = subprocess.run(["journalctl", "-u", UNIT, "--since", since, "--no-pager"],
                       capture_output=True, text=True, errors="replace").stdout
    m = re.search(r"experts loaded: [\d.]+ GiB at ([\d.]+) GiB/s", j)
    row = {"restart": r, "at": since[11:], "before": before, "after_ready": meminfo(),
           "load_gib_s": float(m.group(1)) if m else None, "ready_s": round(ready - t0, 1), "reqs": []}
    i = 0
    while time.time() - ready < WINDOW:
        v0 = vmstat()
        n, rate = ask(f"rp{int(t0)}", i)
        v1 = vmstat()
        delta = {k: v1[k] - v0[k] for k in KEYS if v1[k] != v0[k]}
        row["reqs"].append({"t": round(time.time() - ready, 1), "tok": n, "tok_s": rate, "vm": delta})
        i += 1
    rates = [q["tok_s"] for q in row["reqs"][:5] if q["tok_s"]]
    row["slow_start"] = bool(rates) and sorted(rates)[len(rates) // 2] < 300
    print(json.dumps(row), flush=True)
print("PROBE-DONE", flush=True)
