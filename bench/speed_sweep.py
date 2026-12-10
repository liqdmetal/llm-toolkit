"""Speed sweep for the 5090 lane. One flag change per variant, restart, measure, quality-check, restore."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

CFG = "/home/qwen4-uncensored/strata-1m-darkfrost.json"
BAK = CFG + ".bak-pre-sweep"
SVC = "strata-qwen4-1m"
URL = "http://127.0.0.1:18451/v1/chat/completions"
OUT = "/home/qwen4-uncensored/bench/speed_sweep.json"
MMLU = "/home/qwen4-uncensored/bench/mmlu_pro_test.jsonl"
VALUELESS = {"--vision", "--kv-grow", "--stream-token", "--greedy", "--no-ple", "--ple-sync-submit"}


def sh(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def post(payload, timeout=1800):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def set_flag(args, flag, value):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 1 if flag in VALUELESS else 2
            continue
        out.append(args[i])
        if args[i].startswith("--") and args[i] not in VALUELESS and i + 1 < len(args) \
                and not args[i + 1].startswith("--"):
            out.append(args[i + 1])
            i += 2
            continue
        i += 1
    if value is not None:
        out.append(flag)
        if flag not in VALUELESS:
            out.append(str(value))
    return out


def write_cfg(deltas):
    cfg = json.load(open(BAK))
    args = cfg["args"]
    for flag, val in deltas:
        args = set_flag(args, flag, val)
    cfg["args"] = args
    json.dump(cfg, open(CFG, "w"), indent=1)
    return args


def restart():
    sh("systemctl restart %s" % SVC, timeout=180)


def wait_ready(limit=420):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            r = post({"model": "m", "messages": [{"role": "user", "content": "ok"}],
                      "max_tokens": 2, "chat_template_kwargs": {"enable_thinking": False}}, timeout=120)
            if r.get("choices"):
                return True
        except Exception:
            pass
        time.sleep(5)
    return False


def vram():
    rc, out = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    try:
        return int(out.strip().split("\n")[0])
    except Exception:
        return -1


def build_prompt(chars, skip=0):
    """Deterministic text of roughly `chars` characters, taken from MMLU questions."""
    parts, n, seen = [], 0, 0
    for line in open(MMLU, encoding="utf-8"):
        q = json.loads(line)["question"]
        seen += len(q)
        if seen <= skip:
            continue
        parts.append(q)
        n += len(q)
        if n >= chars:
            break
    return "\n".join(parts)


def call(prompt, max_tokens, timeout=1800):
    """One request. Speed numbers come from the engine's own timings block, not wall-clock math."""
    t0 = time.time()
    r = post({"model": "m", "messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0.0,
              "chat_template_kwargs": {"enable_thinking": False}}, timeout=timeout)
    u, t = r.get("usage", {}), (r.get("timings") or {})
    return {"wall": time.time() - t0,
            "ptok": t.get("prompt_n") or u.get("prompt_tokens") or 0,
            "ctok": t.get("predicted_n") or u.get("completion_tokens") or 0,
            "prefill_tps": t.get("prompt_per_second") or 0.0,
            "decode_tps": t.get("predicted_per_second") or 0.0,
            "draft": t.get("draft_n") or 0,
            "accept": t.get("draft_n_accepted") or 0,
            "text": (r["choices"][0]["message"].get("content") or "")}


def quality(n=32, mt=64):
    """n fixed MMLU-Pro items with known answers: scored, not just fingerprinted.

    AN UNPARSEABLE ANSWER IS NOT A WRONG ANSWER. The score used to be published
    only as ``correct`` over ``n``, so a model that burned its budget on preamble
    and returned nothing recorded ``'?'``, scored zero, and rendered exactly like
    a model that answered every question wrongly. This docstring used to note the
    symptom ("which recorded a '?' and faked a drift flag") and answer it by
    telling the operator to raise ``mt``: that asks a human to notice a silent
    collapse, which is the shape this tree keeps paying for.

    So the reading is split. ``letters`` still carries one entry per item, ``'?'``
    for an unreadable reply, because a packet of letters is the checkable record.
    But ``unanswered`` counts those separately, ``scored`` names the population
    that actually answered, and ``correct`` is published beside the denominator it
    belongs to. A run where nothing parsed therefore cannot read as a low score:
    ``scored: 0`` and ``unanswered: 32`` say the model was not measured, while
    ``correct: 0, unanswered: 0, scored: 32`` says it was and got none right.
    """
    letters, right = [], 0
    unanswered = 0
    for i, line in enumerate(open(MMLU, encoding="utf-8")):
        if i >= n:
            break
        d = json.loads(line)
        opts = "\n".join("%s. %s" % ("ABCDEFGHIJ"[j], o) for j, o in enumerate(d["options"]))
        p = ("Answer this multiple-choice question. Reply with one capital letter only, nothing else.\n\n"
             "Question: %s\n\n%s\n\nLetter:" % (d["question"], opts))
        m = re.findall(r"[A-J]", call(p, mt)["text"].upper())
        letters.append(m[-1] if m else "?")
        if not m:
            unanswered += 1
        elif letters[-1] == str(d.get("answer", "")).upper():
            right += 1
    return {"letters": letters, "correct": right, "n": n,
            "unanswered": unanswered, "scored": n - unanswered}


def concurrency(prompt, nreq=4, mt=128):
    """Aggregate throughput with nreq requests in flight - the only honest test of --slots.

    A FAILED REQUEST IS NOT A ZERO-TOKEN REQUEST. The first version recorded each
    failure as ``{"ctok": 0}`` and summed the rest, so an aggregate over a PARTIAL
    population was published under a label naming the full one: measured on blob
    ``c104b489``, 2 of 4 requests failing yielded ``reqs: 4, tokens: 512`` and an
    ``aggregate_tps`` computed from half the tokens, with the two failures written
    under an ``err`` key that nothing read. The number was wrong AND unlabelled,
    which is the shape this tree keeps paying for: a partial reading rendered as a
    complete one.

    So the aggregate is now published only when every request answered. When any
    failed, ``aggregate_tps`` is None and the receipt carries the failure count, so
    "this lane dropped requests" can never read as "this lane is slow" or as a
    throughput figure. ``ok``/``failed`` are published either way: a run where all
    four answered and a run where none did must not render identically.
    """
    import threading
    out = [None] * nreq

    def w(i):
        try:
            out[i] = call(prompt, mt)
        except Exception as e:
            out[i] = {"ctok": 0, "err": "%s: %s" % (type(e).__name__, e)}

    t0 = time.time()
    th = [threading.Thread(target=w, args=(i,)) for i in range(nreq)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.time() - t0
    ok = [o for o in out if o is not None and not (o or {}).get("err")]
    failed = nreq - len(ok)
    toks = sum((o or {}).get("ctok") or 0 for o in ok)
    aggregate = round(toks / max(wall, 1e-6), 1) if failed == 0 else None
    return {"reqs": nreq, "ok": len(ok), "failed": failed,
            "tokens": toks, "wall": round(wall, 2),
            "aggregate_tps": aggregate,
            "errors": [o.get("err") for o in out if (o or {}).get("err")][:4]}


VARIANTS = [
    ("baseline", []),
    ("kv-grow", [("--kv-grow", None)]),
    ("kv-fp8", [("--kv", "fp8")]),
    ("kv-k8v4", [("--kv", "k8v4")]),
    ("ple-mmap", [("--ple-io", "mmap")]),
    ("ple-rowcache-4M", [("--ple-row-cache", "4194304")]),
    ("ple-inflight-512", [("--ple-inflight", "512")]),
    ("vram-reserve-0", [("--vram-reserve-mib", "0")]),
    ("kv-resident-786432", [("--kv-resident", "786432")]),
    ("conv-park-gain-512", [("--conversation-cache-park-gain", "512")]),
]


def main():
    only = sys.argv[1:] or None
    if not os.path.exists(BAK):
        shutil.copy2(CFG, BAK)
    p8_pre = [build_prompt(32_000, s) for s in (0, 120_000, 240_000)]      # ~8-9k tokens, three distinct texts
    p8_dec = [build_prompt(32_000, s) for s in (400_000, 520_000, 640_000)]  # decode probe, no cache hits
    p100 = [build_prompt(400_000, s) for s in (800_000, 920_000, 1_040_000)]  # ~84k tokens, three distinct texts
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    base_letters = ((results.get("baseline") or {}).get("quality") or {}).get("letters")

    for name, deltas in VARIANTS:
        if only and name not in only:
            continue
        print("=== %s ===" % name, flush=True)
        write_cfg(deltas)
        restart()
        if not wait_ready():
            results[name] = {"status": "START_FAILED", "deltas": deltas}
            print("  START_FAILED", flush=True)
        else:
            call("warm up", 16)
            pres = [call(p, 8) for p in p8_pre]
            decs = [call(p, 256) for p in p8_dec]
            lngs = [call(p, 64) for p in p100]
            conc = concurrency(p8_dec[0], 4, 128)
            q = quality(32)

            def med(xs):
                return sorted(xs)[len(xs) // 2]

            pre = sorted(pres, key=lambda d: d["prefill_tps"])[1]
            dec = sorted(decs, key=lambda d: d["decode_tps"])[1]
            lng = sorted(lngs, key=lambda d: d["decode_tps"])[1]
            rec = {
                "status": "ok", "deltas": deltas,
                "prefill_ptok": pre["ptok"], "prefill_tps": round(med([p["prefill_tps"] for p in pres])),
                "prefill_spread": [round(p["prefill_tps"]) for p in pres],
                "ctx_ptok": dec["ptok"], "decode_tps": round(med([d["decode_tps"] for d in decs]), 1),
                "decode_spread": [round(d["decode_tps"], 1) for d in decs],
                "draft_accept": "%d/%d" % (sum(d["accept"] for d in decs), sum(d["draft"] for d in decs)),
                "long_ptok": lng["ptok"], "long_prefill_tps": round(med([l["prefill_tps"] for l in lngs])),
                "long_decode_tps": round(med([l["decode_tps"] for l in lngs]), 1),
                "long_spread": [round(l["decode_tps"], 1) for l in lngs],
                "conc4_aggregate_tps": conc["aggregate_tps"], "conc4_wall": conc["wall"],
                "conc4_ok": conc["ok"], "conc4_failed": conc["failed"],
                "vram_mib": vram(), "quality": q,
            }
            if base_letters and q["letters"] != base_letters:
                rec["status"] = "QUALITY_DRIFT"
            results[name] = rec
            if name == "baseline":
                base_letters = q["letters"]
            print("  %s" % json.dumps({k: v for k, v in rec.items() if k != "deltas"}), flush=True)
        json.dump(results, open(OUT, "w"), indent=1)

    shutil.copy2(BAK, CFG)
    restart()
    wait_ready()
    print("restored baseline config and restarted", flush=True)


if __name__ == "__main__":
    main()

