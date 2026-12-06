#!/usr/bin/env python3
"""Paired A/B runner for the Qwen4 lanes: proves an optimisation instead of claiming one.

Interleaves A and B (A B A B ...) so thermal/clock drift hits both arms, keeps every
sample, and decides with a bootstrap CI on the ratio of medians. Reports tok/s,
tokens per joule, and TTFT, because two of these lanes run at their power limit and a
speed win that costs the same watts is not the same win.

    python3 qwen4_ab.py decode --a "stock=http://127.0.0.1:18451/v1|qwen4-35b-a3b-1m-q4kxl" \
                               --b "batch4=http://127.0.0.1:18451/v1|qwen4-35b-a3b-1m-q4kxl" \
                               --ctx 85000 --reps 5 --out ab-decode.json

    python3 qwen4_ab.py gate --result ab-decode.json --baseline baseline.json --min-gain 0.05
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

FILLER = ("The tide tables for the outer harbour were revised again this season, and the "
          "harbourmaster noted that the dredging schedule would shift by two weeks. ")


def parse_target(s):
    """label=url|model"""
    label, rest = s.split("=", 1)
    url, model = rest.split("|", 1)
    return label, url, model


def chat(url, model, messages, max_tokens, timeout=1800):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
    except Exception as e:
        return {"error": str(e)[:200], "wall": time.time() - t0}
    wall = time.time() - t0
    u = d.get("usage") or {}
    return {"prompt_tokens": u.get("prompt_tokens") or 0,
            "completion_tokens": u.get("completion_tokens") or 0, "wall": wall}


class Power(threading.Thread):
    """Sample package power so every arm can be scored in tokens per joule."""

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.samples.append(float(out.strip().splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=2)
        return statistics.mean(self.samples) if self.samples else 0.0


def filler_to(tokens):
    per = len(FILLER) / 16.0
    return "".join([FILLER] * max(50, int(tokens / per * 16 / len(FILLER))))


def one_decode(url, model, ctx, out_tokens):
    prompt = filler_to(ctx) + "\n\nWrite a compact numbered list of 20 facts about tides."
    first = chat(url, model, [{"role": "user", "content": prompt}], 1)
    if "error" in first:
        return first
    ttft = first["wall"]
    p = Power()
    p.start()
    r = chat(url, model, [{"role": "user", "content": prompt}], out_tokens)
    watts = p.stop()
    if "error" in r:
        return r
    dec = r["completion_tokens"] / max(1e-9, (r["wall"] if r["wall"] <= ttft else r["wall"] - ttft))
    energy = watts * r["wall"] if watts else 0.0
    return {"ttft": ttft, "tok_s": dec, "wall": r["wall"], "watts": watts,
            "tok_per_j": (r["completion_tokens"] / energy) if energy else 0.0,
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}


def bootstrap_ratio(a, b, rounds=4000):
    """CI for median(B)/median(A) by resampling both arms."""
    if not a or not b:
        return None
    rnd = random.Random(7)
    ratios = []
    for _ in range(rounds):
        ra = [a[rnd.randrange(len(a))] for _ in a]
        rb = [b[rnd.randrange(len(b))] for _ in b]
        ma, mb = statistics.median(ra), statistics.median(rb)
        if ma > 0:
            ratios.append(mb / ma)
    ratios.sort()
    return ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios))]


def summarise(name, xs):
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {"n": len(xs), "median": round(statistics.median(xs), 2),
            "mean": round(statistics.mean(xs), 2), "min": round(s[0], 2), "max": round(s[-1], 2),
            "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
            "stdev": round(statistics.pstdev(xs), 2) if len(xs) > 1 else 0.0}


def cmd_decode(a):
    la, ua, ma = parse_target(a.a)
    lb, ub, mb = parse_target(a.b)
    arms = {la: [], lb: []}
    extra = {la: [], lb: []}
    for i in range(a.reps):
        for label, url, model in ((la, ua, ma), (lb, ub, mb)):   # interleaved
            r = one_decode(url, model, a.ctx, a.out_tokens)
            if "error" in r:
                print(label, "ERROR", r["error"])
                continue
            arms[label].append(r["tok_s"])
            extra[label].append({"tok_per_j": r["tok_per_j"], "ttft": r["ttft"], "watts": r["watts"]})
            print("rep %d %-12s %7.1f tok/s  %5.2f tok/J  ttft %5.2fs" %
                  (i + 1, label, r["tok_s"], r["tok_per_j"], r["ttft"]))
    res = {"test": "decode", "ctx": a.ctx, "reps": a.reps,
           "arms": {k: summarise(k, v) for k, v in arms.items()},
           "energy": {k: summarise(k + ".tok_per_j", [x["tok_per_j"] for x in v]) for k, v in extra.items()},
           "ttft": {k: summarise(k + ".ttft", [x["ttft"] for x in v]) for k, v in extra.items()}}
    ci = bootstrap_ratio(arms[la], arms[lb])
    res["ratio_median_B_over_A"] = round(statistics.median(arms[lb]) / statistics.median(arms[la]), 3) if arms[la] and arms[lb] else None
    res["ratio_ci95"] = [round(x, 3) for x in ci] if ci else None
    if ci:
        if ci[0] > 1.0:
            res["verdict"] = "%s is faster (CI entirely above 1.0)" % lb
        elif ci[1] < 1.0:
            res["verdict"] = "%s is slower (CI entirely below 1.0)" % lb
        else:
            res["verdict"] = "inconclusive at this sample size"
    print(json.dumps({k: res[k] for k in ("arms", "ratio_median_B_over_A", "ratio_ci95", "verdict")}, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("wrote", a.out)


def cmd_gate(a):
    """Fail loudly when a result is worse than the baseline it must beat."""
    res = json.load(open(a.result, encoding="utf-8"))
    base = json.load(open(a.baseline, encoding="utf-8")) if a.baseline else None
    ratios = res.get("arms", {})
    ok = True
    print("result:", a.result)
    for label, s in ratios.items():
        line = "  %-14s median %s tok/s" % (label, s.get("median"))
        if base and label in base.get("arms", {}):
            b = base["arms"][label]["median"]
            gain = (s["median"] - b) / b if b else 0
            good = gain >= -a.max_regress
            ok = ok and good
            line += "  vs baseline %s  (%+.1f%%)  %s" % (b, gain * 100, "PASS" if good else "FAIL")
        print(line)
    if res.get("verdict"):
        print("  verdict:", res["verdict"])
    print("GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--a", required=True)
    d.add_argument("--b", required=True)
    d.add_argument("--ctx", type=int, default=85000)
    d.add_argument("--out-tokens", type=int, default=256)
    d.add_argument("--reps", type=int, default=5)
    d.add_argument("--out", default="")
    g = sub.add_parser("gate")
    g.add_argument("--result", required=True)
    g.add_argument("--baseline", default="")
    g.add_argument("--max-regress", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "decode":
        cmd_decode(a)
        return 0
    return cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
