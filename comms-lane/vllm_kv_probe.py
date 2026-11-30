"""Can this endpoint actually hold the context window you configured — and does the KV dtype damage it?

THE TWO QUESTIONS THIS FILE EXISTS TO ANSWER
--------------------------------------------
1. A window in `--max-model-len` is a *request* to the scheduler, not a capacity.
   vLLM will refuse to start if the request exceeds what the KV pool can hold,
   which is the good case. The bad case is the one we lived: the window was set
   at roughly a third of what the card could hold, so the server started, served
   fine, and quietly capped every conversation. Nothing errors. The only symptom
   is truncation at a round number.

2. A smaller KV dtype buys context almost linearly (`fp8` roughly doubles it on
   this model), and it is tempting to treat that as free. It is not: the same
   dtype can be clean on one stack and corrupt output on another. MEASURED -- on
   IQ4_XS weights behind a Triton attention backend, fp8 KV produced script
   mixing in 2 of 3 sampled replies at ~8.7k prompt tokens; identical prompts and
   seeds were clean under bf16. On a different stack (Q3 weights, split-Q3
   kernels, a GDN prefill backend) fp8 was clean across every probe in this file.
   A dtype verdict is therefore per-stack and must be re-measured, never
   inherited.

So this tool measures instead of arguing: it runs the same probe set against a
server, writes the numbers to JSON, and compares two runs cell by cell. Run it
once per KV dtype (server restarts in between), then `compare` the files.

WHY PROMPT LOGPROBS, AND WHY A NEEDLE
-------------------------------------
Script mixing is a *loud* failure -- you can grep for it, and a canary can rate
it. Precision loss is quiet: the text looks right and reads slightly worse. The
sensitive instrument is the model's own likelihood on fixed text, so the `nll`
probe scores a mixed corpus (prose, Go, JSON, a spreadsheet row, a recipe) by
asking the server for prompt logprobs and averaging negative log likelihood. A
real degradation moves the third decimal; sampling noise does not.

Retrieval is the other quiet one: a long window can be technically served and
functionally useless. `needle` plants passcodes at depth in a ~N-token haystack
and asks for them back in order, so "it fits" and "it works" get separate numbers.

WHAT THIS DOES NOT DO
---------------------
It does not find the server's ceiling for you. That number lives in the server's
own log, printed when a too-large window is refused:

    ValueError: To serve at least one request with the model's max seq len (N),
    (X GiB KV cache is needed, which is larger than the available KV cache
    memory (Y GiB). Based on the available memory, the estimated maximum model
    length is M.

Start once above capacity, read M, set the window below it, and restart. Then
use this tool to prove the window you landed on. See `docs/vllm-kv-sizing.md`.

USAGE
-----
    python3 vllm_kv_probe.py info    --base-url http://host:8081/v1 --model NAME
    python3 vllm_kv_probe.py run     --base-url ... --model NAME --label bf16 \
                                     --api-key-file /path/key --out bf16.json
    python3 vllm_kv_probe.py compare bf16.json fp8.json
    python3 vllm_kv_probe.py stats   --base-url ...

Endpoints and API keys are read at runtime and never written to the result file;
`endpoint` is recorded as "redacted" unless you pass --keep-endpoint.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Iterable, Sequence

SCHEMA = 1

# Scripts that have no business appearing in an English reply from a model that
# was asked for English. Emoji, dashes, quotes and accented Latin are excluded on
# purpose: they are normal output, not evidence of KV corruption.
FOREIGN_SCRIPT = re.compile(
    "[\u0400-\u04FF"   # Cyrillic
    "\u4E00-\u9FFF"    # CJK unified
    "\u3040-\u30FF"    # kana
    "\uAC00-\uD7AF"    # Hangul
    "\u0600-\u06FF"    # Arabic
    "\u0590-\u05FF]"   # Hebrew
)

FILLER = (
    "The settlement rail processes each transaction through a deterministic pipeline. "
    "Validators check the signature, verify the nonce, and append the record to the ledger. "
    "Operators reconcile balances every epoch and publish a digest of the resulting state. "
)

NLL_SAMPLE = (
    "The settlement rail processes each transaction through a deterministic pipeline.\n\n"
    "func (r *Rail) Settle(ctx context.Context, tx Tx) (Receipt, error) {\n"
    "    if err := tx.Verify(); err != nil { return Receipt{}, fmt.Errorf(\"verify: %w\", err) }\n"
    "    nonce, err := r.nonces.Next(ctx, tx.From)\n"
    "    if err != nil { return Receipt{}, err }\n"
    "    return r.ledger.Append(ctx, tx, nonce)\n}\n\n"
    "The treasury reports quarterly: revenue of 1,284,905, gross margin 61.4 percent, "
    "and a deferred tax liability of 48,220. The schedule runs to fiscal 2031.\n\n"
    "{\"epoch\": 41, \"digest\": \"9f2c\", \"validators\": 21, \"quorum\": 14, \"status\": \"final\"}\n\n"
    "A rail gauge of 1,435 mm carries 32.5 tonne axle loads; the ballast profile requires "
    "300 mm of shoulder width, and drainage must not fall below 1 in 40 over the culvert.\n\n"
    "Melt 60 g butter, whisk in 60 g flour, cook four minutes until the raw taste is gone, "
    "then stream in 750 ml whole milk while whisking so the sauce does not lump.\n\n"
)


# ---------------------------------------------------------------- pure helpers
# Everything below this line is testable without a server.


def foreign_script_hits(text: str) -> dict[str, int]:
    """Count characters from scripts an English answer should not contain."""
    out: dict[str, int] = {}
    for ch in text or "":
        if FOREIGN_SCRIPT.match(ch):
            out[ch] = out.get(ch, 0) + 1
    return out


def mean_nll(token_logprobs: Iterable[float | None]) -> float | None:
    """Mean negative log likelihood over scored tokens.

    The first token of a prompt has no logprob (nothing precedes it), so it is
    None and is skipped rather than treated as zero.
    """
    vals = [v for v in token_logprobs if v is not None]
    if not vals:
        return None
    return -sum(vals) / len(vals)


def filler_text(tokens: int) -> str:
    """Deterministic filler sized by a token estimate, not by a real tokenizer.

    Callers should read the prompt_tokens the server reports back and scale; this
    estimate is deliberately crude (~4 chars/token) and documented as such.
    """
    target = max(int(tokens), 1) * 4
    parts: list[str] = []
    total = 0
    i = 0
    while total < target:
        i += 1
        line = "Paragraph %d. %s" % (i, FILLER)
        parts.append(line)
        total += len(line)
    return "\n".join(parts)


def needle_text(tokens: int, codes: Sequence[str]) -> str:
    """Haystack with each passcode planted in its own evenly-spaced slot."""
    body = filler_text(int(tokens * 1.37))  # measured ratio: ~5.5 chars/token
    step = len(body) // (len(codes) + 1)
    chunks = [body[i * step:(i + 1) * step] for i in range(len(codes) + 1)]
    out = chunks[0]
    for i, (code, tail) in enumerate(zip(codes, chunks[1:])):
        out += "\nIMPORTANT RECORD: the secret passcode for vault %d is %s.\n%s" % (i + 1, code, tail)
    return out


def make_codes(seed: int, count: int = 5) -> list[str]:
    """Deterministic passcodes, so two runs ask for the same five strings."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    state = seed or 1
    codes = []
    for _ in range(count):
        chunk = []
        for _ in range(6):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            chunk.append(alphabet[state % len(alphabet)])
        codes.append("".join(chunk))
    return codes


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Cell-by-cell comparison of two probe runs. Returns verdicts, not opinions."""
    out: dict[str, Any] = {"a": a.get("label"), "b": b.get("label"), "findings": []}

    ga, gb = a.get("garble") or {}, b.get("garble") or {}
    ha = sum(r.get("foreign_chars", 0) for r in ga.get("samples", []))
    hb = sum(r.get("foreign_chars", 0) for r in gb.get("samples", []))
    out["foreign_script_chars"] = {a.get("label"): ha, b.get("label"): hb}
    if hb > ha:
        out["findings"].append("b introduced foreign-script characters that a did not")

    na, nb = (a.get("nll") or {}).get("mean_nll"), (b.get("nll") or {}).get("mean_nll")
    out["mean_nll"] = {a.get("label"): na, b.get("label"): nb}
    if isinstance(na, (int, float)) and isinstance(nb, (int, float)):
        out["nll_delta"] = round(nb - na, 6)
        if nb - na > 0.005:
            out["findings"].append("b scored materially worse likelihood on identical text")

    da, dbq = a.get("needle") or {}, b.get("needle") or {}
    out["needle_found"] = {a.get("label"): da.get("found"), b.get("label"): dbq.get("found")}
    if (dbq.get("found") or 0) < (da.get("found") or 0):
        out["findings"].append("b retrieved fewer planted passcodes than a")

    ta, tb = (a.get("tool") or {}).get("ok"), (b.get("tool") or {}).get("ok")
    out["tool_ok"] = {a.get("label"): ta, b.get("label"): tb}
    if ta and not tb:
        out["findings"].append("b failed the tool-call smoke test that a passed")

    wa, wb = (a.get("window") or {}).get("max_model_len"), (b.get("window") or {}).get("max_model_len")
    out["max_model_len"] = {a.get("label"): wa, b.get("label"): wb}
    if isinstance(wa, int) and isinstance(wb, int) and wa:
        out["window_ratio"] = round(wb / wa, 3)

    out["verdict"] = "b is not worse on any measured axis" if not out["findings"] else "; ".join(out["findings"])
    return out


# -------------------------------------------------------------------- transport


def _resolve_key(args: argparse.Namespace) -> str | None:
    if args.api_key:
        return args.api_key
    if args.api_key_file:
        with open(os.path.expanduser(args.api_key_file), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
    if args.api_key_env:
        return os.environ.get(args.api_key_env) or None
    return None


class Endpoint:
    def __init__(self, base_url: str, model: str, key: str | None, timeout: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.model = model
        self.key = key
        self.timeout = timeout

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> tuple[Any, float]:
        url = self.base_url + path if not path.startswith("/metrics") else self.root + path
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data)
        req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", "Bearer " + self.key)
        started = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
        return (json.loads(body) if body.strip().startswith(("{", "[")) else body), time.time() - started

    def chat(self, messages: list[dict[str, Any]], **sampling: Any) -> tuple[dict[str, Any], float]:
        payload = {"model": self.model, "messages": messages, **sampling}
        return self._request("/chat/completions", payload)


# ------------------------------------------------------------------ probe steps


def probe_window(ep: Endpoint) -> dict[str, Any]:
    models, _ = ep._request("/models")
    entry = None
    for m in (models or {}).get("data", []):
        if m.get("id") == ep.model:
            entry = m
            break
    entry = entry or ((models or {}).get("data") or [{}])[0]
    return {"model": entry.get("id"), "max_model_len": entry.get("max_model_len"),
            "declared_max_position_embeddings": entry.get("max_model_len")}


def probe_nll(ep: Endpoint, blocks: int = 8) -> dict[str, Any]:
    body, dt = ep._request("/completions", {
        "model": ep.model, "prompt": NLL_SAMPLE * blocks, "max_tokens": 1,
        "temperature": 0.0, "echo": True, "logprobs": 0,
    })
    choice = (body.get("choices") or [{}])[0]
    lp = choice.get("logprobs") or {}
    value = mean_nll(lp.get("token_logprobs") or [])
    if value is None:
        return {"error": "server returned no prompt logprobs", "keys": sorted(lp.keys())[:6]}
    return {"prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
            "mean_nll": round(value, 6), "perplexity": round(2.718281828 ** value, 4),
            "secs": round(dt, 2)}


def probe_garble(ep: Endpoint, seeds: int = 5, tokens: int = 8800) -> dict[str, Any]:
    prompt = filler_text(int(tokens * 1.37))
    samples = []
    for seed in range(1, seeds + 1):
        body, dt = ep.chat(
            [{"role": "user", "content":
              "Continue the following document in plain English for about 250 words, then stop.\n\n" + prompt}],
            temperature=1.0, seed=seed, max_tokens=320)
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        hits = foreign_script_hits(text)
        samples.append({"seed": seed, "finish": choice.get("finish_reason"),
                        "prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
                        "out_tokens": body.get("usage", {}).get("completion_tokens"),
                        "foreign_chars": sum(hits.values()),
                        "foreign_seen": "".join(sorted(hits))[:12],
                        "secs": round(dt, 2)})
    return {"prompt_tokens": samples[0]["prompt_tokens"] if samples else None,
            "seeds": seeds, "corrupt_seeds": sum(1 for s in samples if s["foreign_chars"]), "samples": samples}


def probe_needle(ep: Endpoint, tokens: int = 95000, seed: int = 7) -> dict[str, Any]:
    codes = make_codes(seed)
    body, dt = ep.chat([{"role": "user", "content": needle_text(tokens, codes) +
                         "\n\nState the five secret passcodes in the order they appeared, "
                         "comma separated, and nothing else."}],
                       temperature=0.0, max_tokens=120)
    answer = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    answer = answer.strip()
    found = sum(1 for c in codes if c in answer)
    compact = re.sub(r"\s+", "", answer)
    ordered = all(c in compact for c in codes) and compact.find(codes[0]) < compact.find(codes[-1])
    return {"codes": codes, "asked_tokens": tokens,
            "prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
            "found": found, "ordered": bool(ordered), "answer": answer[:160], "secs": round(dt, 1)}


def probe_tool(ep: Endpoint) -> dict[str, Any]:
    tools = [{"type": "function", "function": {
        "name": "get_time", "description": "Current time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    body, dt = ep.chat([{"role": "user", "content":
                         "What time is it in Tokyo right now? Call the tool, do not answer directly."}],
                       temperature=0.0, max_tokens=300, tools=tools, tool_choice="auto")
    choice = (body.get("choices") or [{}])[0]
    calls = (choice.get("message") or {}).get("tool_calls") or []
    first = ((calls[0] or {}).get("function") or {}) if calls else {}
    return {"finish": choice.get("finish_reason"), "name": first.get("name"),
            "arguments": first.get("arguments"), "ok": first.get("name") == "get_time",
            "secs": round(dt, 2)}


def probe_stats(ep: Endpoint) -> dict[str, Any]:
    text, _ = ep._request("/metrics")
    keep = ("num_requests_running", "num_requests_waiting", "prefix_cache_hits_total",
            "prefix_cache_queries_total")
    out: dict[str, Any] = {}
    for line in (text or "").splitlines():
        if line.startswith("#") or "{" not in line:
            continue
        name = line.split("{")[0].replace("vllm:", "")
        if name in keep:
            out[name] = float(line.rsplit(" ", 1)[-1])
    if out.get("prefix_cache_queries_total"):
        out["prefix_cache_hit_rate"] = round(
            out.get("prefix_cache_hits_total", 0) / out["prefix_cache_queries_total"], 4)
    return out


# ------------------------------------------------------------------------ main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Measure the usable context window and KV-dtype health of a vLLM endpoint.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--base-url", required=True, help="e.g. http://host:8081/v1")
        sp.add_argument("--model", default=None, help="served model name (default: first advertised)")
        sp.add_argument("--api-key", default=None)
        sp.add_argument("--api-key-file", default=None, help="file whose first non-comment line is the key")
        sp.add_argument("--api-key-env", default="VLLM_API_KEY")
        sp.add_argument("--keep-endpoint", action="store_true", help="record the real URL in the result file")

    for name, desc in (("info", "window + live counters"), ("stats", "live counters only"),
                       ("run", "full probe set -> JSON"), ("compare", "diff two result files")):
        sp = sub.add_parser(name, help=desc, description=desc)
        if name == "compare":
            sp.add_argument("a")
            sp.add_argument("b")
        else:
            common(sp)
        if name == "run":
            sp.add_argument("--label", required=True, help="what this arm is, e.g. bf16-kv")
            sp.add_argument("--out", default=None)
            sp.add_argument("--seeds", type=int, default=5)
            sp.add_argument("--garble-tokens", type=int, default=8800)
            sp.add_argument("--needle-tokens", type=int, default=95000)
            sp.add_argument("--skip", default="", help="comma list of steps to skip: nll,garble,needle,tool")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "compare":
        with open(args.a, encoding="utf-8") as fh:
            a = json.load(fh)
        with open(args.b, encoding="utf-8") as fh:
            b = json.load(fh)
        result = compare_runs(a, b)
        print(json.dumps(result, indent=1))
        return 0

    ep = Endpoint(args.base_url, args.model or "", _resolve_key(args))
    window = probe_window(ep)
    ep.model = args.model or window.get("model") or ep.model

    if args.cmd == "info":
        print(json.dumps({"window": window, "stats": probe_stats(ep)}, indent=1))
        return 0
    if args.cmd == "stats":
        print(json.dumps(probe_stats(ep), indent=1))
        return 0

    skip = {s.strip() for s in (args.skip or "").split(",") if s.strip()}
    run: dict[str, Any] = {
        "schema": SCHEMA,
        "label": args.label,
        "endpoint": ep.base_url if args.keep_endpoint else "redacted",
        "when": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "window": window,
    }
    if "garble" not in skip:
        run["garble"] = probe_garble(ep, seeds=args.seeds, tokens=args.garble_tokens)
    if "nll" not in skip:
        run["nll"] = probe_nll(ep)
    if "needle" not in skip:
        run["needle"] = probe_needle(ep, tokens=args.needle_tokens)
    if "tool" not in skip:
        run["tool"] = probe_tool(ep)
    run["stats"] = probe_stats(ep)

    out = args.out or "kv-probe-%s.json" % re.sub(r"[^A-Za-z0-9_.-]+", "-", args.label)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(run, fh, indent=1)
    print(json.dumps({k: run.get(k) for k in ("label", "window", "nll", "tool")}, indent=1))
    if "garble" in run:
        print("garble: %d/%d seeds with foreign-script output" % (run["garble"]["corrupt_seeds"], run["garble"]["seeds"]))
    if "needle" in run:
        print("needle: %d/%d passcodes at %s prompt tokens" % (
            run["needle"]["found"], len(run["needle"]["codes"]), run["needle"].get("prompt_tokens")))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
