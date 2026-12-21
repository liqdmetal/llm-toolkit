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
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request

# The lanes, as probed. `kind` decides how the rate is obtained.
#
# BOTH LOCAL CARDS SERVE vLLM NOW, and this roster said ollama. MEASURED
# 2026-12-09 through the real endpoints: the 5090 answers `/v1/models` as
# `q27b-int4` (W4A16 safetensors) and decodes at 54.1 tok/s; the 3090
# answers as `q27b-fast` and decodes at 49.4 tok/s (drift 3.0%). Their ollama
# daemons still run and are now STARVED -- the 3090's `qwen3.5:27b` holds
# 0.27 GB of 19.45 GB on the GPU and decodes at 2.9 tok/s because vLLM pins
# 22.6 of the card's 24.5 GiB. So an ollama row here measures the leftover
# process, not the card, and reports the two fastest machines on this desk as
# slow. Worse, both vLLM lanes are key-gated, so the old roster made the bench
# print **FAILED** for two serving cards -- the same word a crashed daemon
# renders as, while the routing doc of the time (comms-lane/ROUTING.md, removed
# since) already stated that a 401 is not a down lane.
#
# Addresses stay RFC 5737 placeholders because this file is committed and the
# real LAN addresses are redacted by design. The override is the idiom
# `fleet_probe` already uses, so a measurement can name the host it dialled
# without the repo carrying it.
LANE_URL_ENV_PREFIX = "BENCH_LANE_URL_"
LANE_KEY_ENV_PREFIX = "BENCH_LANE_KEY_"

# RFC 5737 TEST-NET blocks. A committed file cannot carry the real addresses, so
# the roster above holds these and an environment override supplies the truth.
# A dial to one of them can never answer, because no host is there to answer.
#
# MEASURED 2026-12-10 through the real render(), with no override set:
#
#   | l5090-vllm | q27b-int4 | **FAILED** | -- | -- | URLError: <urlopen ... |
#   | l3090-vllm | q27b-fast | **FAILED** | -- | -- | URLError: <urlopen ... |
#
# Both lanes were UNCONFIGURED on this machine, not down. The table printed the
# one word a configured lane that crashed prints, so a router reading it cannot
# tell "there is no address here" from "the host is dead" -- and the remedy
# differs: set a variable versus fix a box. That is the same collapse the 401
# arm above already refuses, one state further out.
RFC5737_PREFIXES = ("http://203.0.113.", "https://203.0.113.",
                    "http://198.51.100.", "https://198.51.100.",
                    "http://192.0.2.", "https://192.0.2.")


def is_testnet_placeholder(base):
    """True when `base` is a redacted stand-in rather than a real endpoint."""
    return str(base).startswith(RFC5737_PREFIXES)


def lane_override(lane_name):
    """The variable a caller sets to point this lane at a real host."""
    return lane_env_name(lane_name, LANE_URL_ENV_PREFIX)

LANES = [
    # name,          base url,                        model,            kind
    ("nous",         "http://127.0.0.1:8099",         "upstage/solar-mini-4-5", "openai"),
    ("l5090-vllm",   "http://203.0.113.10:8081",     "q27b-int4",      "openai"),
    ("l3090-vllm",   "http://203.0.113.11:8080",     "q27b-fast",      "openai"),
]


def lane_env_name(lane_name, prefix):
    """`l5090-vllm` -> `BENCH_LANE_URL_L5090_VLLM`. Same shape as fleet_probe."""
    return prefix + lane_name.upper().replace("-", "_")


def lane_target(lane):
    """(base, api_key) for one lane, with the env override applied.

    The key is read from the environment and never written into the receipt: a
    vLLM lane behind `--api-key` answers 401 without it, and a receipt carrying
    the key would be the one file nobody expects to hold a credential.
    """
    name, base, _model, _kind = lane
    base = (os.environ.get(lane_env_name(name, LANE_URL_ENV_PREFIX)) or base).rstrip("/")
    key = (os.environ.get(lane_env_name(name, LANE_KEY_ENV_PREFIX)) or "").strip() or None
    return base, key

# One deterministic prompt. Short, so prefill is dominated by the model, and
# long output, so decode noise averages out.
PROMPT = ("Write exactly ten numbered lines. Each line must be a single short "
          "sentence about hash functions. Do not add any other text.")
NUM_PREDICT = 128


def _post(url, payload, timeout=300, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers)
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
    # receipt. Same rule the removed shape.py stated for its usage dict and
    # fleet_probe stated for residency: absent is not zero.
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


def openai_once(base, model, api_key=None):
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
                    "stream": False}, api_key=api_key)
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


def vllm_residency(base, api_key=None):
    """The KV pool a vLLM engine leaves room for, or None if it did not answer.

    vLLM publishes no `/api/ps` and no `size_vram`, so the ollama question has
    no vLLM answer at all. Returning None here means THE PROBE FAILED, and the
    caller keeps that apart from "engine reports no weights" -- the pre-existing
    rows collapsed both into "unmeasured", so a vLLM lane could never be shown
    to be on its card by any instrument this stack owned.

    What vLLM does publish is `/metrics`: `num_gpu_blocks` and the KV dtype come
    off `vllm:cache_config_info` and `kv_cache_usage_perc` off its own gauge.
    MEASURED 2026-12-09 on both live lanes: 5090 728 metric lines, 128 gpu
    blocks, KV nvfp4; 3090 763 lines, 98 gpu blocks, KV int4_per_token_head.
    """
    headers = {}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    try:
        req = urllib.request.Request(base + "/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", "replace")
    except Exception:                              # noqa: BLE001
        return None
    out = {}
    m = re.search(r'vllm:cache_config_info\{[^}]*num_gpu_blocks="(\d+)"', body)
    if m:
        out["num_gpu_blocks"] = int(m.group(1))
    m = re.search(r'vllm:cache_config_info\{[^}]*[^_a-z]cache_dtype="([^"]+)"', body)
    if m:
        out["kv_cache_dtype"] = m.group(1)
    m = re.search(r"vllm:kv_cache_usage_perc\{[^}]*\}\s+([0-9.eE+-]+)", body)
    if m:
        out["kv_cache_usage_perc"] = float(m.group(1))
    m = re.search(r'vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)', body)
    if m:
        out["requests_running"] = float(m.group(1))
    return out or None


def concurrent_round(base, model, concurrency, api_key=None):
    """Fire `concurrency` requests at once and report AGGREGATE throughput.

    The aggregate is total tokens over the round's own wall clock, NOT the sum
    of the per-request rates. Summing rates is the trap: two requests that each
    ran at 45 tok/s for 2.8 s overlapped, so they delivered 89 tok/s together
    and not 90 added to a serial timeline. When concurrency really is parallel
    the two agree closely and the error hides; when the server serialises them
    the summed figure doubles a rate nobody ever saw.

    MEASURED 2026-12-09 on the 3090's vLLM lane (`q27b-fast`, 2 reps each,
    128 max_tokens): c=1 48.5, c=2 89.9, c=4 168.2, c=8 170.9 aggregate tok/s,
    while the per-request rate fell 48.5 -> 45.0 -> 42.1 -> 31.4. So the fleet's
    throughput lever is FOUR-WIDE CONCURRENCY, worth ~3.5x, and it saturates at
    four: c=4 and c=8 are within 1.6% of each other and the extra four requests
    only add latency. A single-stream figure is not this lane's capacity, which
    is why every previous bench here understated both local cards.
    """
    results = [None] * concurrency

    def worker(i):
        try:
            results[i] = openai_once(base, model, api_key=api_key)
        except Exception as exc:                   # noqa: BLE001
            results[i] = {"error": f"{type(exc).__name__}: {exc}"}

    started = time.time()
    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - started

    ok = [r for r in results if r and not r.get("error")]
    # `is not None`: a request that reported no token count contributes nothing
    # to a total, but it must not be counted as a zero-token success either.
    counted = [r for r in ok if r.get("decode_tokens") is not None]
    total = sum(r["decode_tokens"] for r in counted)
    per = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s") is not None]
    return {
        "concurrency": concurrency,
        "wall_s": wall,
        "ok": len(ok),
        "failed": concurrency - len(ok),
        "uncounted": len(ok) - len(counted),
        "total_tokens": total,
        "agg_tok_s": (total / wall) if (wall and counted) else None,
        "per_req_median": statistics.median(per) if per else None,
        "answered": sum(1 for r in ok if r.get("answer_state") == "answered"),
    }


def measure_concurrency(lane, levels, reps):
    """Aggregate throughput per stated concurrency, with the arm's own drift."""
    name, _base, model, kind = lane
    base, api_key = lane_target(lane)
    row = {"lane": name, "model": model, "base_url": base,
           "auth": "key" if api_key else "none", "arms": []}
    if is_testnet_placeholder(base):
        row["unconfigured"] = True
        row["error"] = ("no address: the roster entry is an RFC 5737 "
                        "placeholder and %s is unset" % lane_override(name))
        return row
    for c in levels:
        rounds = [concurrent_round(base, model, c, api_key=api_key)
                  for _ in range(reps)]
        agg = [r["agg_tok_s"] for r in rounds if r.get("agg_tok_s") is not None]
        arm = {"concurrency": c, "reps": len(rounds),
               "failed": sum(r["failed"] for r in rounds),
               "uncounted": sum(r["uncounted"] for r in rounds)}
        if agg:
            arm["agg_tok_s"] = statistics.median(agg)
            arm["agg_min"] = min(agg)
            arm["agg_max"] = max(agg)
            med = statistics.median(agg)
            # Drift beside the effect. An effect the size of the drift is not a
            # measurement, and this is the number that decides that.
            arm["drift_pct"] = (100.0 * (max(agg) - min(agg)) / med) if med else None
        per = [r["per_req_median"] for r in rounds
               if r.get("per_req_median") is not None]
        if per:
            arm["per_req_median"] = statistics.median(per)
        row["arms"].append(arm)
    return row


def render_concurrency(rows):
    out = ["| lane | concurrency | agg tok/s | drift | per-req tok/s | failed |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("unconfigured"):
            out.append(f"| {r['lane']} | — | — | — | — | — "
                       f"(not configured: set {lane_override(r['lane'])}) |")
            continue
        for a in r.get("arms", []):
            agg = (f"{a['agg_tok_s']:.1f}" if a.get("agg_tok_s") is not None
                   else "—")
            drift = (f"{a['drift_pct']:.1f}%" if a.get("drift_pct") is not None
                     else "—")
            per = (f"{a['per_req_median']:.1f}" if a.get("per_req_median") is not None
                   else "—")
            out.append(f"| {r['lane']} | {a['concurrency']} | {agg} | {drift} | {per} | {a['failed']} |")
    return "\n".join(out)


def measure(lane, reps):
    name, _base, model, kind = lane
    base, api_key = lane_target(lane)
    row = {"lane": name, "model": model, "kind": kind,
           "base_url": base, "auth": "key" if api_key else "none"}
    if is_testnet_placeholder(base):
        # NOT FAILED, and nothing was dialled. There is no host to dial.
        row["unconfigured"] = True
        row["error"] = ("no address: the roster entry is an RFC 5737 "
                        "placeholder and %s is unset" % lane_override(name))
        return row
    if kind == "ollama":
        res = ollama_residency(base)
        row["residency"] = res
        # Three states, not two: the probe failed, the probe answered and the
        # server holds nothing, the probe answered with models loaded.
        row["residency_state"] = ("unprobed" if res is None
                                  else ("loaded" if res else "empty"))
    else:
        # A FOURTH state, and the reason is this fleet: vLLM publishes no
        # weight residency at all. Rendering that as "unmeasured" would blame
        # the probe for a fact the engine never exposes, so a vLLM lane could
        # never be shown to be on its card by any instrument this stack owned.
        # What vLLM does publish is the KV pool its weights leave room for.
        res = vllm_residency(base, api_key)
        row["residency"] = res
        row["residency_state"] = ("engine_reports_no_weights"
                                  if res is not None else "unprobed")
    samples, error, unauthorized = [], None, False
    for _ in range(reps):
        try:
            if kind == "ollama":
                samples.append(ollama_once(base, model))
            else:
                samples.append(openai_once(base, model, api_key=api_key))
        except urllib.error.HTTPError as exc:
            # A 401 PROVES THE PORT IS ALIVE. The routing doc (removed since)
            # stated this rule for the 5090 lane and this file contradicted it: a keyed lane
            # rendered as **FAILED**, the same word a crashed daemon renders
            # as, so the bench called two serving cards dead.
            unauthorized = exc.code in (401, 403)
            error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
            break
        except Exception as exc:                   # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            break
    if error:
        row["error"] = error
        if unauthorized:
            row["unauthorized"] = True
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
        if r.get("unconfigured"):
            # Three causes, three words. Nothing was dialled here, so this is
            # not the FAILED arm and not the needs-a-key arm.
            out.append(f"| {r['lane']} | {r['model']} | **not configured** | "
                       f"— | — | set {lane_override(r['lane'])} |")
            continue
        if r.get("error"):
            # TWO CAUSES, TWO WORDS -- and the arm below was DEAD CODE, which made
            # both render as a third thing entirely. The 401 fix inserted its
            # `continue` BEFORE the FAILED arm, so a genuine failure fell through
            # to the residency block and rendered as the cell a HEALTHY lane with
            # nothing loaded renders as. MEASURED 2026-12-09 at bec12cd2 through
            # the real render():
            #
            #   lane          probe               rendered on-GPU cell
            #   l3090-vllm    connection refused  engine reports no weights
            #   ollama-3090   timed out           none loaded
            #
            # and the error text appeared NOWHERE in the table. A lane that never
            # answered was indistinguishable from one that answered and holds
            # nothing -- different facts, opposite fixes: retry the lane versus
            # dispatch nowhere.
            if r.get("unauthorized"):
                # Not FAILED and not down: the port answered and refused us.
                out.append(f"| {r['lane']} | {r['model']} | **needs a key** | — | — | "
                           "lane is UP, no credential supplied |")
            else:
                out.append(f"| {r['lane']} | {r['model']} | **FAILED** | — | — | "
                           f"{r['error'][:60]} |")
            continue
        state = r.get("residency_state")
        res = r.get("residency")
        if state == "engine_reports_no_weights":
            blocks = (res or {}).get("num_gpu_blocks")
            dtype = (res or {}).get("kv_cache_dtype")
            gpu = ("engine reports no weights; "
                   + (f"{blocks} gpu blocks" if blocks else "no block count")
                   + (f", KV {dtype}" if dtype else ""))
        elif state == "unprobed":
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
    ap.add_argument("--concurrency", default="",
                    help="comma-separated concurrency levels, e.g. 1,2,4,8")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.concurrency:
        levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
        crows = [measure_concurrency(lane, levels, args.reps) for lane in LANES]
        table = render_concurrency(crows)
        print(table)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write("# Local lane throughput at stated concurrency\n\n")
                fh.write(f"reps={args.reps}, num_predict={NUM_PREDICT}, "
                         "temperature=0\n\n")
                fh.write(table + "\n\n")
                fh.write("```json\n" + json.dumps(crows, indent=2) + "\n```\n")
            print(f"\nwrote {args.out}")
        return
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
