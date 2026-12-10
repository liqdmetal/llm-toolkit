"""Hard battery for the 5090 Dark-Frost lane.

A  AIME 2024, 30 problems, thinking on, exact integer match
B  MMLU-Pro, 300 grad-level MCQs with 9-10 options, CoT prompt
C  multi-needle aggregation: 12 codes in ~280k tokens, must list every one
D  tool selection: 20 tools, 20 queries, exact name + arg

Writes /home/qwen4-uncensored/bench/hard.json
"""
import glob
import json
import os
import re
import sys
import time
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attribution import attribution_of, record  # noqa: E402

B = "http://127.0.0.1:18451/v1/chat/completions"
M = "qwen4-35b-a3b-darkfrost-1m"
OUT = "/home/qwen4-uncensored/bench/hard.json"
R = {}


def chat(prompt, mt=2048, think=False, temp=0.0, tools=None):
    body = {"model": M, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": think}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(B, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    record(d)
    return d["choices"][0]["message"], d.get("usage", {}), time.time() - t0


def last_int(s):
    nums = re.findall(r"-?\d+", s.replace(",", ""))
    return nums[-1] if nums else None


# ------------------------------------------------------------------ A. AIME
def aime():
    probs = json.load(open("/home/qwen4-uncensored/bench/aime2024.json"))
    out = {"n": len(probs), "correct": 0, "rows": []}
    t0 = time.time()
    for i, p in enumerate(probs):
        q = (p["Problem"] + "\n\nSolve this problem. Think it through carefully, then end with a line "
             "exactly of the form: ANSWER: <integer>")
        try:
            m, u, dt = chat(q, mt=8192, think=True)
            txt = (m.get("content") or "")
            tail = txt.split("ANSWER:")[-1] if "ANSWER:" in txt else txt[-400:]
            got = last_int(tail)
            want = str(p["Answer"]).strip()
            ok = got is not None and got.lstrip("-") == want.lstrip("-")
            out["correct"] += int(ok)
            out["rows"].append({"id": p["ID"], "want": want, "got": got, "ok": ok,
                                "ctok": u.get("completion_tokens"), "secs": round(dt, 1)})
        except Exception as e:
            out["rows"].append({"id": p["ID"], "error": str(e)[:100]})
        print("A %d/%d %s" % (i + 1, len(probs), "ok" if out["rows"][-1].get("ok") else "x"), flush=True)
    out["secs"] = round(time.time() - t0, 1)
    out["acc"] = round(100.0 * out["correct"] / max(1, out["n"]), 1)
    out["avg_ctok"] = round(sum(r.get("ctok") or 0 for r in out["rows"]) / max(1, len(out["rows"])))
    print("A AIME: %d/%d = %.1f%% in %.0fs, avg %d thinking+answer tokens" %
          (out["correct"], out["n"], out["acc"], out["secs"], out["avg_ctok"]), flush=True)
    return out


# -------------------------------------------------------------- B. MMLU-Pro
def mmlu():
    qs = json.load(open("/home/qwen4-uncensored/bench/mmlu_pro_300.json"))
    letters = "ABCDEFGHIJ"
    out = {"n": len(qs), "correct": 0, "by_cat": {}, "bad_format": 0, "rows": []}
    t0 = time.time()
    for i, q in enumerate(qs):
        opts = "\n".join("%s) %s" % (letters[j], o) for j, o in enumerate(q["options"]))
        prompt = ("%s\n\n%s\n\nAnswer with the single best option. Reason briefly, then finish with a line "
                  "exactly of the form:\nANSWER: <letter>\n\nQuestion: %s" % (q["question"], opts, ""))
        try:
            m, u, dt = chat(prompt, mt=900, think=False)
            txt = (m.get("content") or "")
            got = None
            mm = re.search(r"ANSWER:\s*\(?([A-J])\)?", txt, re.I)
            if mm:
                got = mm.group(1).upper()
            if got is None:
                out["bad_format"] += 1
                tail = txt.strip()[-60:]
                mm2 = re.findall(r"\b([A-J])\b", tail)
                got = mm2[-1] if mm2 else None
            want = str(q["answer"]).strip().upper()
            ok = got == want
            out["correct"] += int(ok)
            c = q.get("category", "?")
            b = out["by_cat"].setdefault(c, [0, 0])
            b[0] += int(ok)
            b[1] += 1
            out["rows"].append({"id": q["question_id"], "want": want, "got": got, "ok": ok})
        except Exception as e:
            out["rows"].append({"id": q["question_id"], "error": str(e)[:80]})
        if (i + 1) % 50 == 0:
            print("B %d/%d correct so far %d" % (i + 1, len(qs), out["correct"]), flush=True)
    out["secs"] = round(time.time() - t0, 1)
    out["acc"] = round(100.0 * out["correct"] / max(1, out["n"]), 1)
    print("B MMLU-Pro: %d/%d = %.1f%% in %.0fs (unparsed %d)" %
          (out["correct"], out["n"], out["acc"], out["secs"], out["bad_format"]), flush=True)
    return out


# ------------------------------------------------------- C. multi-needle
def haystack(chars):
    parts, total = [], 0
    for path in sorted(glob.glob("/home/strata-qwen4/docs/*.md")):
        t = open(path, encoding="utf-8", errors="replace").read()
        parts.append(t)
        total += len(t)
        if total >= chars:
            break
    body = "".join(parts)
    if len(body) < chars:
        for path in sorted(glob.glob("/home/strata-qwen4/terminal/**/*.py", recursive=True)):
            body += open(path, encoding="utf-8", errors="replace").read()
            if len(body) >= chars:
                break
    return body[:chars]


def multi_needle(n_codes=12, chars=1_000_000):
    body = haystack(chars)
    codes = ["CODE-%s" % uuid.uuid4().hex[:6].upper() for _ in range(n_codes)]
    chunks = []
    step = len(body) // n_codes
    for i, c in enumerate(codes):
        a = i * step
        b = min(len(body), (i + 1) * step)
        mid = body.rfind("\n", a, b) if b - a > 2000 else a
        mid = mid if mid > a else a + (b - a) // 2
        chunks.append(body[a:mid] + "\n\n[AUDIT LINE %d] reference %s applies to this section.\n" % (i + 1, c) + body[mid:b])
    hay = "".join(chunks)
    q = hay + ("\n\nList every CODE-XXXXXX reference you saw in this document. Output them as a plain "
               "comma separated list, nothing else.")
    t0 = time.time()
    m, u, dt = chat(q, mt=400, think=False)
    txt = (m.get("content") or "")
    found = set(re.findall(r"CODE-[A-Z0-9]{6}", txt))
    hit = [c for c in codes if c in found]
    res = {"n_codes": n_codes, "chars": len(hay), "ptok": u.get("prompt_tokens"),
           "found": len(hit), "recall_pct": round(100.0 * len(hit) / n_codes, 1),
           "missing": [c for c in codes if c not in found], "secs": round(dt, 1),
           "reply_chars": len(txt), "reply_head": txt[:200]}
    print("C multi-needle: %d/%d codes recovered at %s tokens in %.0fs" %
          (len(hit), n_codes, u.get("prompt_tokens"), dt), flush=True)
    return res


# --------------------------------------------------------- D. tool choice
TOOLS = [
    ("get_weather", "Current weather for a city", {"city": "string"}),
    ("get_stock", "Share price for a ticker", {"ticker": "string"}),
    ("send_email", "Send an email", {"to": "string", "subject": "string"}),
    ("create_calendar_event", "Create a calendar event", {"title": "string", "when": "string"}),
    ("query_postgres", "Run a SQL query", {"sql": "string"}),
    ("read_file", "Read a local file", {"path": "string"}),
    ("write_file", "Write a local file", {"path": "string", "content": "string"}),
    ("search_web", "Search the web", {"query": "string"}),
    ("translate_text", "Translate text", {"text": "string", "target_lang": "string"}),
    ("summarize_text", "Summarize text", {"text": "string"}),
    ("convert_currency", "Convert money", {"amount": "number", "from": "string", "to": "string"}),
    ("book_flight", "Book a flight", {"origin": "string", "dest": "string", "date": "string"}),
    ("get_forex_rate", "FX rate", {"pair": "string"}),
    ("restart_service", "Restart a systemd service", {"name": "string"}),
    ("disk_usage", "Disk usage for a path", {"path": "string"}),
    ("gpu_status", "GPU memory and utilisation", {}),
    ("create_github_issue", "Open a GitHub issue", {"repo": "string", "title": "string"}),
    ("run_tests", "Run a repo's test suite", {"path": "string"}),
    ("send_slack", "Post to Slack", {"channel": "string", "text": "string"}),
    ("ocr_image", "OCR a scanned image", {"path": "string"}),
]
CASES = [
    ("What is AAPL trading at?", "get_stock", "aapl"),
    ("Email bob@example.com about the invoice", "send_email", "bob@example.com"),
    ("How much disk is /var using?", "disk_usage", "/var"),
    ("Restart nginx", "restart_service", "nginx"),
    ("Translate 'good morning' into French", "translate_text", "french"),
    ("How many GPUs are busy right now?", "gpu_status", ""),
    ("Open an issue on liqdmetal/spore titled 'docs typo'", "create_github_issue", "spore"),
    ("Read /etc/hosts", "read_file", "/etc/hosts"),
    ("Convert 250 CAD to USD", "convert_currency", "250"),
    ("Book a flight from Edmonton to Vancouver on Friday", "book_flight", "vancouver"),
    ("Run the test suite in /home/strata-qwen4", "run_tests", "strata"),
    ("What is the weather in Calgary?", "get_weather", "calgary"),
    ("Post 'deploy done' to #ops in Slack", "send_slack", "ops"),
    ("OCR the scan at /tmp/invoice.png", "ocr_image", "invoice"),
    ("Summarize this paragraph: the cat sat", "summarize_text", "cat"),
    ("Find papers on quantum error correction", "search_web", "quantum"),
    ("What is the EUR/USD rate?", "get_forex_rate", "eur"),
    ("Schedule a meeting titled 'budget review' tomorrow at 9", "create_calendar_event", "budget"),
    ("Write 'hello' to /tmp/note.txt", "write_file", "/tmp/note.txt"),
    ("How many rows are in the clients table?", "query_postgres", "clients"),
]


def tools_test():
    defs = [{"type": "function", "function": {"name": n, "description": d,
             "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in props.items()},
                            "required": list(props)}}} for n, d, props in TOOLS]
    out = {"n": len(CASES), "correct": 0, "wrong": []}
    t0 = time.time()
    for q, want_name, want_arg in CASES:
        try:
            m, u, dt = chat(q + "\n\nUse the most appropriate tool.", mt=250, think=False, tools=defs)
            calls = [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]
            ok = len(calls) == 1 and calls[0][0] == want_name and want_arg.lower() in calls[0][1].lower()
            out["correct"] += int(ok)
            if not ok:
                out["wrong"].append({"q": q, "want": want_name, "got": calls})
        except Exception as e:
            out["wrong"].append({"q": q, "error": str(e)[:80]})
    out["secs"] = round(time.time() - t0, 1)
    out["acc"] = round(100.0 * out["correct"] / len(CASES), 1)
    print("D tool selection: %d/%d = %.1f%% (20 tools offered)" %
          (out["correct"], len(CASES), out["acc"]), flush=True)
    return out


if __name__ == "__main__":
    for name, fn in [("A_aime", aime), ("B_mmlu_pro", mmlu),
                     ("C_multi_needle", multi_needle), ("D_tool_choice", tools_test)]:
        try:
            R[name] = fn()
        except Exception as e:
            import traceback
            R[name] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200]), "tb": traceback.format_exc()[-500:]}
            print("%s FAILED %s" % (name, e), flush=True)
        json.dump(R, open(OUT, "w"), indent=1)
    R["model"] = M
    R["attribution"] = attribution_of(M)
    R["served_models"] = R["attribution"]["served_models"]
    json.dump(R, open(OUT, "w"), indent=1)
    print("HARD BATTERY DONE -> %s" % OUT, flush=True)
