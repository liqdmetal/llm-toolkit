#!/usr/bin/env python
"""bench_local.py — measure our own model lanes and write a receipt.

Two standard tools answer two different questions, and this script does the
first one because it needs nothing installed:

  SPEED      llama-bench (llama.cpp) or, with zero install, the server's own
             timings. Ollama reports eval_count/eval_duration (decode),
             prompt_eval_count/prompt_eval_duration (prefill) and size_vram
             (did the model actually reach the GPU) on every call. That is
             exact, not a wall clock, and it is what this script reads.
  CAPABILITY lm-evaluation-harness (EleutherAI) — MMLU, GSM8K, ARC, HellaSwag,
             plus HumanEval/MBPP for code. Not installed here; it needs
             transformers+datasets and is a separate, much longer run.

Every number below is measured on this machine and carries the model id, the
quant-independent size, and the VRAM residency, because a tok/s figure with no
residency is the trap this fleet keeps falling into: a model served from system
RAM and one on the card differ by an order of magnitude and read identically in
a chat answer.

Usage:  python bench_local.py [--reps 3] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import statistics
import urllib.error
import urllib.request

# The lanes, as probed. `kind` decides how the rate is obtained.
LANES = [
    # name,          base url,                        model,            kind
    ("nous",         "http://127.0.0.1:8099",         "upstage/solar-mini-4-5", "openai"),
    ("l5090-ollama", "http://203.0.113.10:11434",    "qwen2.5:7b",     "ollama"),
    ("l3090-ollama", "http://203.0.113.11:11434",    "qwen3.5:27b",    "ollama"),
]

# One deterministic prompt. Short, so prefill is dominated by the model, and
# long output, so decode noise averages out.
PROMPT = ("Write exactly ten numbered lines. Each line must be a single short "
          "sentence about hash functions. Do not add any other text.")
NUM_PREDICT = 128


def _post(url, payload, timeout=300):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def ollama_once(base, model):
    """Exact figures from the server, plus whether the model reached the GPU."""
    url = base + "/api/generate"
    d = _post(url, {"model": model, "prompt": PROMPT, "stream": False,
                    "options": {"num_predict": NUM_PREDICT,
                                "temperature": 0, "seed": 42}})
    # A field the server did not send stays None. `or 0` here invented a
    # MEASURED ZERO in the one column a reader is least able to check -- a
    # SPEED. MEASURED 2026-12-02: a payload carrying eval_duration but no
    # eval_count produced decode_tok_s 0.0 (0 tokens / the real duration),
    # and the table prints a measured 0.0 as a number rather than a dash, so
    # the receipt stated a speed the server never gave. A router reading that
    # receipt skips a working lane and falls through to a billed one -- the
    # exact outcome this stack exists to prevent, arrived at THROUGH the
    # receipt. Same rule shape.py states for its usage dict and fleet_probe
    # states for residency: absent is not zero.
    dec_n = d.get("eval_count")
    dec_d = d.get("eval_duration")
    dec_s = (dec_d / 1e9) if dec_d else None
    pre_n = d.get("prompt_eval_count")
    pre_d = d.get("prompt_eval_duration")
    pre_s = (pre_d / 1e9) if pre_d else None
    load_d = d.get("load_duration")
    # Same answer axis as openai_once: a server can spend the whole budget and
    # return no text. /api/generate puts the answer in `response`, and nothing
    # here read it, so an empty answer and a real one produced the same row.
    resp = d.get("response")
    resp_chars = len(resp) if isinstance(resp, str) else None
    return {
        # A real 0 is a measurement: `is not None` on both sides, so an honest
        # 0 tokens in 2.0 s still reports 0.0 tok/s.
        "decode_tok_s": (dec_n / dec_s
                        if (dec_n is not None and dec_s) else None),
        "prefill_tok_s": (pre_n / pre_s
                         if (pre_n is not None and pre_s) else None),
        "load_s": (load_d / 1e9) if load_d is not None else None,
        "decode_tokens": dec_n,
        "prefill_tokens": pre_n,
        "answer_chars": resp_chars,
        "answer_state": ("unreported" if resp_chars is None
                         else ("answered" if resp_chars else "empty")),
    }


def ollama_residency(base):
    """size_vram / size per loaded model: 0 means it never left system RAM.

    A field the server did not send is None here, never 0.  The whole point of
    this column is that a model in system RAM and a model on the card read the
    same in a chat answer; rendering an ABSENT ``size`` as ``0%`` invents the
    CPU-resident verdict instead of reporting it, which is the same trap one
    level down.  ``None`` for a failed probe, ``[]`` for a server that answered
    and holds nothing -- those are different facts and the caller keeps them
    apart with ``residency_state``.
    """
    try:
        d = _post(base + "/api/ps", {}, timeout=20)
    except Exception:                              # noqa: BLE001
        return None
    rows = []
    for m in d.get("models", []):
        total = m.get("size")
        vram = m.get("size_vram")
        rows.append({
            "name": m.get("name"),
            "size_reported": total is not None,
            "total_gb": (total / 1e9) if total is not None else None,
            "vram_gb": (vram / 1e9) if vram is not None else None,
            "pct_on_gpu": (100.0 * vram / total)
                          if (total is not None and total and vram is not None)
                          else None,
        })
    return rows


def openai_once(base, model):
    """No server timings, so the rate is a wall clock over usage tokens.

    Stated as the weaker measurement it is: it includes network and scheduling
    overhead the ollama path excludes.
    """
    import time
    url = base + "/v1/chat/completions"
    started = time.time()
    d = _post(url, {"model": model,
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": NUM_PREDICT, "temperature": 0,
                    "stream": False})
    elapsed = time.time() - started
    usage = d.get("usage") or {}
    # Same rule as ollama_once: a reply carrying no usage block reports an
    # UNREPORTED completion count, never 0. MEASURED 2026-12-02: {"} ->
    # decode_tokens 0.
    dec_n = usage.get("completion_tokens")
    # A reply can spend its entire budget in `reasoning_content` and return no
    # answer text. MEASURED 2026-12-06 on the 3090's 8090 llama.cpp lane:
    # max_tokens 24/32/128 -> content "" with finish_reason "length" and 122
    # completion tokens billed; max_tokens 512 -> content "4" after 25 s. The
    # tokens were really generated, so decode_tok_s is a real measurement -- but
    # the row said nothing about whether the lane ANSWERED, so a router reading
    # this receipt saw an 11,530 tok/s lane and would send it work it cannot do.
    # On the answer axis absent is not zero: no text is not an empty answer, it
    # is no answer, and it is not a usable lane.
    choice = (d.get("choices") or [{}])[0] or {}
    msg = choice.get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    answer_chars = len(content) if isinstance(content, str) else None
    reasoning_chars = len(reasoning) if isinstance(reasoning, str) else None
    return {
        "decode_tok_s": (dec_n / elapsed
                        if (dec_n is not None and elapsed) else None),
        "prefill_tok_s": None,
        "load_s": None,
        "decode_tokens": dec_n,
        "prefill_tokens": usage.get("prompt_tokens"),
        "wall_s": elapsed,
        "cost": usage.get("cost"),
        "answer_chars": answer_chars,
        "reasoning_chars": reasoning_chars,
        "finish_reason": choice.get("finish_reason"),
        "answer_state": ("unreported" if answer_chars is None
                         else ("answered" if answer_chars
                               else ("budget_spent_thinking"
                                     if reasoning_chars else "empty"))),
    }


def measure(lane, reps):
    name, base, model, kind = lane
    row = {"lane": name, "model": model, "kind": kind}
    if kind == "ollama":
        res = ollama_residency(base)
        row["residency"] = res
        # Three states, not two: the probe failed, the probe answered and the
        # server holds nothing, the probe answered with models loaded.
        row["residency_state"] = ("unprobed" if res is None
                                  else ("loaded" if res else "empty"))
    samples, error = [], None
    for _ in range(reps):
        try:
            if kind == "ollama":
                samples.append(ollama_once(base, model))
            else:
                samples.append(openai_once(base, model))
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
            break
        except Exception as exc:                   # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            break
    if error:
        row["error"] = error
        return row
    # `is not None`, not truthiness: a REAL 0.0 tok/s is a measurement, and
    # `if s.get(...)` filtered it out as falsy. MEASURED 2026-12-02: a server
    # reporting eval_count 0 over a real 2.0 s duration produced samples of
    # 0.0 and the row came back with NO decode_tok_s at all, rendering as the
    # same dash a lane that was never measured renders as. The renderer below
    # deliberately keeps a measured-zero branch ("a measured 0.0 tok/s is a
    # measurement and must not render as the same dash a missing sample
    # renders as") -- this filter made that branch unreachable. Two defects,
    # one thumb: the absent count was promoted to a measured 0.0, and the
    # real measured 0.0 was demoted to absent.
    dec = [s["decode_tok_s"] for s in samples
           if s.get("decode_tok_s") is not None]
    pre = [s["prefill_tok_s"] for s in samples
           if s.get("prefill_tok_s") is not None]
    if dec:
        row["decode_tok_s"] = statistics.median(dec)
        row["decode_min"] = min(dec)
        row["decode_max"] = max(dec)
        # Drift is the spread across reps; an effect the size of the drift is
        # not a measurement.
        row["drift_pct"] = (100.0 * (max(dec) - min(dec)) / statistics.median(dec)
                            if statistics.median(dec) else None)
    if pre:
        row["prefill_tok_s"] = statistics.median(pre)
    row["reps"] = len(samples)
    return row


def render(rows):
    out = []
    out.append("| lane | model | decode tok/s | drift | prefill tok/s | on GPU |")
    out.append("|---|---|---|---|---|---|")
    for r in rows:
        if r.get("error"):
            out.append(f"| {r['lane']} | {r['model']} | **FAILED** | — | — | "
                       f"{r['error'][:60]} |")
            continue
        state = r.get("residency_state")
        res = r.get("residency")
        if state == "unprobed":
            gpu = "unmeasured (/api/ps failed)"
        elif res is None and not state:
            # Legacy row with no state: unknown, not measured-at-zero.
            gpu = "unmeasured"
        elif not res:
            gpu = "none loaded"
        else:
            hit = [m for m in res if m["name"] == r["model"]]
            if not hit:
                gpu = "not loaded"
            elif hit[0].get("pct_on_gpu") is None:
                # size or size_vram was never sent: no percentage exists.
                gpu = "size not reported"
            else:
                gpu = f"{hit[0]['pct_on_gpu']:.0f}% ({hit[0]['vram_gb']:.2f} GB)"
        drift = (f"{r['drift_pct']:.1f}%" if r.get("drift_pct") is not None
                 else "—")
        # `is not None`, because a measured 0.0 tok/s is a measurement and
        # must not render as the same dash a missing sample renders as.
        dec = (f"{r['decode_tok_s']:.1f}" if r.get("decode_tok_s") is not None
               else "—")
        pre = (f"{r['prefill_tok_s']:.0f}" if r.get("prefill_tok_s") is not None
               else "—")
        out.append(f"| {r['lane']} | {r['model']} | {dec} | {drift} | {pre} | {gpu} |")
    # A rate with no answer is not a usable lane. Said under the table rather
    # than in a new column, so a reader quoting the tok/s figure cannot miss it.
    silent = [r["lane"] for r in rows
              if r.get("answer_state") in ("empty", "budget_spent_thinking")]
    if silent:
        out.append("")
        out.append("generated tokens but returned NO answer text: "
                   + ", ".join(silent)
                   + " -- a decode rate with no answer is not a usable lane")
    unreported = [r["lane"] for r in rows if r.get("answer_state") == "unreported"]
    if unreported:
        out.append("")
        out.append("answer text not reported by the server: "
                   + ", ".join(unreported)
                   + " -- unanswered, not measured-empty")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = [measure(lane, args.reps) for lane in LANES]
    table = render(rows)
    print(table)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# Local lane bench\n\n")
            fh.write(f"reps={args.reps}, num_predict={NUM_PREDICT}, "
                     "temperature=0, seed=42\n\n")
            fh.write(table + "\n\n")
            fh.write("```json\n" + json.dumps(rows, indent=2) + "\n```\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
