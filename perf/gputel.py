#!/usr/bin/env python3
"""gputel.py - GPU telemetry recorder for benchmark runs.

Records util / VRAM / power / clocks / temp / per-process VRAM at N Hz to JSONL,
integrates energy (Wh) over the run, and prints a summary. Works on Windows and
in WSL (NVML via nvidia-ml-py, falls back to nvidia-smi -q polling).

Usage
  python gputel.py --wrap "python m0_bw.py"          # profile a command
  python gputel.py --duration 30 --out run.jsonl     # standalone, 30 s
  python gputel.py --wrap "..." --nsys out.nsys-rep  # also capture an nsys trace
"""
import argparse, json, os, shutil, subprocess, sys, time, datetime

FIELDS = ["util_gpu", "util_mem", "mem_used_mib", "mem_total_mib", "power_w",
          "temp_c", "sm_clock_mhz", "mem_clock_mhz", "pcie_rx_kbs", "pcie_tx_kbs"]


class Nvml:
    def __init__(self):
        import pynvml as nv
        self.nv = nv
        nv.nvmlInit()
        self.h = nv.nvmlDeviceGetHandleByIndex(0)
        self.name = nv.nvmlDeviceGetName(self.h)
        if isinstance(self.name, bytes):
            self.name = self.name.decode()

    def sample(self):
        nv, h = self.nv, self.h
        u = nv.nvmlDeviceGetUtilizationRates(h)
        m = nv.nvmlDeviceGetMemoryInfo(h)
        d = {"util_gpu": u.gpu, "util_mem": u.memory,
             "mem_used_mib": round(m.used / 2**20, 1), "mem_total_mib": round(m.total / 2**20, 1)}
        for k, fn in (("power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0),
                      ("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                      ("sm_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                      ("mem_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))):
            try:
                d[k] = round(fn(), 1)
            except Exception:
                d[k] = None
        try:
            rx, tx = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES), \
                     nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES)
            d["pcie_rx_kbs"], d["pcie_tx_kbs"] = rx, tx
        except Exception:
            d["pcie_rx_kbs"] = d["pcie_tx_kbs"] = None
        procs = []
        try:
            for p in nv.nvmlDeviceGetComputeRunningProcesses(h):
                procs.append({"pid": p.pid, "vram_mib": round((p.usedGpuMemory or 0) / 2**20, 1)})
        except Exception:
            pass
        d["procs"] = procs
        return d

    def close(self):
        try:
            self.nv.nvmlShutdown()
        except Exception:
            pass


class Smi:
    """Fallback: nvidia-smi query, ~200 ms per sample."""
    Q = "utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem"
    name = "nvidia-smi"

    def sample(self):
        out = subprocess.run(["nvidia-smi", f"--query-gpu={self.Q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        v = [x.strip() for x in out.split(",")]
        d = dict(zip(["util_gpu", "util_mem", "mem_used_mib", "mem_total_mib", "power_w",
                      "temp_c", "sm_clock_mhz", "mem_clock_mhz"], v))
        for k in FIELDS:
            try:
                d[k] = float(d[k])
            except Exception:
                d[k] = None
        d["pcie_rx_kbs"] = d["pcie_tx_kbs"] = None
        d["procs"] = []
        return d

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrap", default=None, help="command to run under telemetry")
    ap.add_argument("--duration", type=float, default=None, help="seconds if not wrapping")
    ap.add_argument("--hz", type=float, default=4.0)
    ap.add_argument("--out", default=None, help="jsonl path")
    ap.add_argument("--nsys", default=None, help="also record an nsys trace to this path")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    try:
        dev = Nvml()
    except Exception as e:
        print(f"[gputel] pynvml unavailable ({type(e).__name__}), using nvidia-smi", file=sys.stderr)
        dev = Smi()

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = a.out or f"results/tel_{stamp}.jsonl"
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    fh = open(out, "w", encoding="utf-8")

    cmd = None
    if a.wrap:
        cmd = a.wrap
        if a.nsys:
            nsys = shutil.which("nsys")
            if not nsys:
                print("[gputel] nsys not found, skipping trace", file=sys.stderr)
                cmd = None
            else:
                cmd = f'{nsys} profile -t cuda,nvtx,osrt -o "{a.nsys}" --force-overwrite true {a.wrap}'
    elif a.duration:
        cmd = None
    else:
        ap.error("need --wrap or --duration")

    print(f"[gputel] device={dev.name} hz={a.hz} out={out}")
    t_end = None
    proc = None
    t0 = time.time()
    if cmd:
        print(f"[gputel] exec: {cmd}")
        proc = subprocess.Popen(cmd, shell=True)
        t_end = None
    else:
        t_end = t0 + a.duration

    samples, energy_j = [], 0.0
    last_t = t0
    n = 0
    try:
        while True:
            now = time.time()
            d = dev.sample()
            d["t"] = round(now - t0, 3)
            d["label"] = a.label
            fh.write(json.dumps(d) + "\n")
            samples.append(d)
            if d.get("power_w"):
                energy_j += d["power_w"] * (now - last_t)
            last_t = now
            n += 1
            if proc is not None and proc.poll() is not None:
                break
            if t_end is not None and now >= t_end:
                break
            time.sleep(max(0.0, 1.0 / a.hz - (time.time() - now)))
    except KeyboardInterrupt:
        print("[gputel] interrupted")
    finally:
        fh.close()
        dev.close()

    wall = time.time() - t0
    rc = proc.returncode if proc else 0
    ok = [s for s in samples if s.get("util_gpu") is not None]
    peak_mem = max((s.get("mem_used_mib") or 0) for s in ok) if ok else 0
    sm = {
        "label": a.label, "device": dev.name, "wall_s": round(wall, 2), "samples": n,
        "util_gpu_mean": round(sum(s["util_gpu"] for s in ok) / len(ok), 1) if ok else None,
        "util_gpu_max": max((s["util_gpu"] for s in ok), default=None),
        "mem_peak_mib": peak_mem,
        "mem_peak_pct": round(peak_mem / (ok[0]["mem_total_mib"] or 1) * 100, 1) if ok else None,
        "power_mean_w": round(sum(s["power_w"] for s in ok if s.get("power_w")) / max(1, len([s for s in ok if s.get("power_w")])), 1),
        "power_max_w": max((s["power_w"] for s in ok if s.get("power_w")), default=None),
        "energy_wh": round(energy_j / 3600, 3),
        "energy_kwh": round(energy_j / 3.6e6, 5),
        "rc": rc, "jsonl": out,
    }
    print(json.dumps(sm, indent=2))
    if a.nsys:
        print(f"[gputel] nsys trace: {a.nsys}.nsys-rep")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
