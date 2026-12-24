"""Generate HumanEval+ / MBPP+ answers from GGUF arms, one llama-server at a time.

    python3 code_eval.py --bin DIR --problems problems.jsonl --out DIR --draft D.gguf \
        --arm q5_k_m=/path/a.gguf --arm iq4_xs=/path/b.gguf [--limit 10]

Every arm gets the same prompts, greedy decoding, reasoning effort, token limit and
drafter: the drafter alone changes greedy text on this model, so it must never differ
between arms. Requests are sequential because batching changes greedy output too.
Answers are appended as they arrive; rerun the same command to resume. A changed
setting refuses to resume rather than mixing two runs. Nothing here executes model code.

A model on another engine is scored through a server that is already running:

    python3 code_eval.py --port 18451 --served --api-key-json server-config.json \
        --template-kwargs '{"enable_thinking": true}' --arm qwen4_think=SERVED-MODEL-NAME ...
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ASK = ("Please provide a self-contained Python script that solves the following problem "
       "in a markdown code block:\n```python\n{}\n```")


def call(port, path, body=None, timeout=900, key=""):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def pick(problems, limit):
    """Evenly spaced tasks from each set, so a small sample is not just the easy start."""
    if not limit:
        return problems
    out = []
    for ds in sorted({p["set"] for p in problems}):
        rows = [p for p in problems if p["set"] == ds]
        n = min(limit, len(rows))
        out += [rows[i * len(rows) // n] for i in range(n)]
    return out


def start(a, model, log):
    env = dict(os.environ, LD_LIBRARY_PATH=f"{a.bin}:/usr/local/cuda/lib64")
    cmd = [f"{a.bin}/llama-server", "-m", model, "-md", a.draft, "--spec-type", "draft-dflash2",
           "--spec-draft-n-max", "15", "--jinja", "-ngl", "99", "-c", "32768", "-np", "1", "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0", "--threads", "8", "--host", "127.0.0.1", "--port", str(a.port)]
    p = subprocess.Popen(cmd, cwd=a.bin, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited {p.returncode}")
        try:
            if call(a.port, "/health", timeout=2).get("status") == "ok":
                return p
        except OSError:
            pass
        time.sleep(1)
    stop(p)
    raise RuntimeError("llama-server not ready in 180 s")


def stop(p):
    p.terminate()
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft", default="")
    ap.add_argument("--arm", action="append", required=True, help="name=model.gguf")
    ap.add_argument("--limit", type=int, default=0, help="tasks per set; 0 = all")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--port", type=int, default=18471)
    ap.add_argument("--served", action="store_true", help="the server on --port is already up; arm value = model name")
    ap.add_argument("--api-key-json", help="JSON file with an api_key field; never printed")
    ap.add_argument("--template-kwargs", type=json.loads, help="replaces reasoning_effort for this model")
    a = ap.parse_args()
    if not a.served and not (a.bin and a.draft):
        ap.error("--bin and --draft are required unless --served")
    key = json.loads(Path(a.api_key_json).read_text())["api_key"] if a.api_key_json else ""
    kwargs = a.template_kwargs if a.template_kwargs is not None else {"reasoning_effort": a.effort}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = pick([json.loads(x) for x in open(a.problems, encoding="utf-8")], a.limit)
    failed = 0
    for spec in a.arm:
        name, model = spec.split("=", 1)
        raw, meta = out / f"{name}.raw.jsonl", out / f"{name}.meta.json"
        if a.served:
            cfg = {"model": model, "served_port": a.port, "template_kwargs": kwargs,
                   "max_tokens": a.max_tokens, "limit": a.limit, "ask": ASK}
        else:
            lib = Path(a.bin, "libllama.so").resolve()
            cfg = {"model": model, "model_bytes": os.path.getsize(model), "draft": a.draft, "lib": str(lib),
                   "effort": a.effort, "max_tokens": a.max_tokens, "limit": a.limit, "ask": ASK}
        if meta.exists() and json.loads(meta.read_text()) != cfg:
            sys.exit(f"{meta} was written with other settings; use a new --out")
        meta.write_text(json.dumps(cfg, indent=1))
        done = {json.loads(x)["task_id"] for x in raw.read_text(encoding="utf-8").splitlines()} if raw.exists() else set()
        todo = [p for p in problems if p["task_id"] not in done]
        if not todo:
            continue
        t0, toks, errors = time.time(), 0, 0
        with open(out / f"{name}.server.log", "a") as log, open(raw, "a", encoding="utf-8") as fh:
            srv = None if a.served else start(a, model, log)
            try:
                if srv:
                    maps = {x.split()[-1] for x in open(f"/proc/{srv.pid}/maps") if "libllama.so" in x}
                    if maps != {str(lib)}:
                        sys.exit(f"wrong libllama loaded: {maps}, wanted {lib}")
                for p in todo:
                    t = time.time()
                    try:
                        r = call(a.port, "/v1/chat/completions", {"model": model,
                            "messages": [{"role": "user", "content": ASK.format(p["prompt"].strip())}],
                            "temperature": 0, "seed": 1, "max_tokens": a.max_tokens, "cache_prompt": False,
                            "chat_template_kwargs": kwargs}, key=key)
                        if a.served and r.get("model") != model:
                            sys.exit(f"server answered as {r.get('model')!r}, wanted {model!r}")
                    except OSError as exc:   # not recorded, so a rerun retries it
                        errors += 1
                        print(name, p["task_id"], "ERROR", exc, flush=True)
                        if (srv and srv.poll() is not None) or errors > 5:
                            break
                        continue
                    c = r["choices"][0]
                    n = r["usage"]["completion_tokens"]
                    toks += n
                    fh.write(json.dumps({"set": p["set"], "task_id": p["task_id"],
                                         "content": c["message"].get("content") or "",
                                         "reasoning": c["message"].get("reasoning_content") or "",
                                         "finish_reason": c["finish_reason"], "tokens": n,
                                         "seconds": round(time.time() - t, 2)}) + "\n")
                    fh.flush()
            finally:
                if srv:
                    stop(srv)
        failed += errors
        print(f"ARM {name}: {len(todo) - errors}/{len(todo)} tasks, {toks} tokens, {time.time() - t0:.0f} s, "
              f"{errors} errors", flush=True)
        time.sleep(3)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
