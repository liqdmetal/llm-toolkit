"""AIME 2024 with a real Python tool.

The model gets one tool, `python`, which executes code in a locked-down subprocess and returns
stdout/stderr. It may call it up to MAX_ROUNDS times, then must emit ANSWER: <integer>.
Same 30 problems and same scoring as the 25/30 baseline, so the delta is the tool.

Writes /home/qwen4-uncensored/bench/aime_tool.json
"""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attribution import attribution_of, record  # noqa: E402

B = "http://127.0.0.1:18451/v1/chat/completions"
M = "qwen4-35b-a3b-darkfrost-1m"
OUT = "/home/qwen4-uncensored/bench/aime_tool.json"
MAX_ROUNDS = 10
PY = "/usr/bin/python3"

PY_TOOL = {"type": "function", "function": {
    "name": "python",
    "description": "Execute Python code and return stdout. Use it for any arithmetic, algebra, "
                   "search, or verification. Print the values you need.",
    "parameters": {"type": "object",
                   "properties": {"code": {"type": "string", "description": "Python source to run"}},
                   "required": ["code"]}}}

PROMPT = ("{problem}\n\nYou have a Python tool. Use it for computation rather than doing arithmetic in "
          "your head. You may call it several times. When you are confident, finish with a line exactly "
          "of the form: ANSWER: <integer>")


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def run_python(code, timeout=25):
    if not code.strip():
        return "error: empty code"
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "s.py")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(code)
        try:
            r = subprocess.run([PY, "-I", p], capture_output=True, text=True, timeout=timeout,
                               cwd=td, preexec_fn=_limits, env={"PATH": "/usr/bin:/bin", "HOME": td})
            out = (r.stdout or "")
            err = (r.stderr or "")
            if len(out) > 3000:
                out = out[:3000] + "\n...[truncated]"
            if err:
                out += "\n[stderr]\n" + err[-1200:]
            return out.strip() or "(no output — did you forget to print?)"
        except subprocess.TimeoutExpired:
            return "error: timed out after %ds" % timeout
        except Exception as e:
            return "error: %s" % str(e)[:200]


def chat(messages, mt=2048, think=True, temp=0.0, tools=True):
    body = {"model": M, "messages": messages, "max_tokens": mt,
            "temperature": temp, "chat_template_kwargs": {"enable_thinking": think}}
    if tools:
        body["tools"] = [PY_TOOL]
    req = urllib.request.Request(B, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    record(d)
    return d["choices"][0]["message"], d.get("usage", {})


def last_int(s):
    n = re.findall(r"-?\d+", s.replace(",", ""))
    return n[-1] if n else None


def solve(problem):
    msgs = [{"role": "user", "content": PROMPT.format(problem=problem)}]
    tool_calls, ctok, texts = 0, 0, []
    for _ in range(MAX_ROUNDS):
        m, u = chat(msgs, mt=3072)
        ctok += u.get("completion_tokens") or 0
        msgs.append(m)
        if m.get("content"):
            texts.append(m["content"])
        calls = m.get("tool_calls") or []
        if not calls:
            break
        for c in calls:
            tool_calls += 1
            try:
                code = json.loads(c["function"]["arguments"]).get("code", "")
            except Exception:
                code = ""
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": run_python(code)})

    # any ANSWER already given?
    ans = None
    for t in reversed(texts):
        if "ANSWER:" in t:
            ans = last_int(t.split("ANSWER:")[-1])
            if ans is not None:
                break
    # out of rounds or no answer: force one, tools off
    if ans is None:
        msgs.append({"role": "user", "content":
                     "You are out of tool calls. Using what you have already computed, give your final answer "
                     "now on a line exactly of the form: ANSWER: <integer>"})
        m, u = chat(msgs, mt=1024, think=False, tools=False)
        ctok += u.get("completion_tokens") or 0
        final = m.get("content") or ""
        texts.append(final)
        ans = last_int(final.split("ANSWER:")[-1] if "ANSWER:" in final else final[-300:])

    final = texts[-1] if texts else ""
    return ans, tool_calls, ctok, final[:300]


if __name__ == "__main__":
    probs = json.load(open("/home/qwen4-uncensored/bench/aime2024.json"))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(probs)
    out = {"n": 0, "correct": 0, "model": M, "rows": []}
    t0 = time.time()
    for i, p in enumerate(probs[:limit]):
        try:
            got, ncalls, ctok, head = solve(p["Problem"])
            want = str(p["Answer"]).strip()
            ok = got is not None and got.lstrip("-") == want.lstrip("-")
            out["correct"] += int(ok)
            out["rows"].append({"id": p["ID"], "want": want, "got": got, "ok": ok,
                                "tool_calls": ncalls, "ctok": ctok})
            print("%s %s want=%s got=%s calls=%d tok=%d" %
                  (p["ID"], "OK " if ok else "XX ", want, got, ncalls, ctok), flush=True)
        except Exception as e:
            out["rows"].append({"id": p["ID"], "error": "%s: %s" % (type(e).__name__, str(e)[:120])})
            print("%s ERROR %s" % (p["ID"], str(e)[:100]), flush=True)
        out["n"] += 1
        json.dump(out, open(OUT, "w"), indent=1)
    out["secs"] = round(time.time() - t0, 1)
    out["acc"] = round(100.0 * out["correct"] / max(1, out["n"]), 1)
    out["avg_calls"] = round(sum(r.get("tool_calls", 0) for r in out["rows"]) / max(1, out["n"]), 2)
    out["attribution"] = attribution_of(M)
    out["served_models"] = out["attribution"]["served_models"]
    print("\nAIME+python: %d/%d = %.1f%% in %.0fs, avg %.2f tool calls" %
          (out["correct"], out["n"], out["acc"], out["secs"], out["avg_calls"]), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
