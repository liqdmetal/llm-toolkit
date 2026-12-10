"""MMLU-Pro, balanced 20 per category (280 total). Same prompt format as the first run."""
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attribution import attribution_of, record  # noqa: E402

B = "http://127.0.0.1:18451/v1/chat/completions"
M = "qwen4-35b-a3b-darkfrost-1m"
qs = json.load(open("/home/qwen4-uncensored/bench/mmlu_pro_balanced.json"))
letters = "ABCDEFGHIJ"
out = {"n": len(qs), "correct": 0, "model": M, "by_cat": {}, "bad_format": 0, "rows": []}
t0 = time.time()

for i, q in enumerate(qs):
    opts = "\n".join("%s) %s" % (letters[j], o) for j, o in enumerate(q["options"]))
    prompt = ("%s\n\n%s\n\nAnswer with the single best option. Reason briefly, then finish with a line "
              "exactly of the form:\nANSWER: <letter>" % (q["question"], opts))
    body = {"model": M, "messages": [{"role": "user", "content": prompt}], "max_tokens": 900,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(B, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        record(d)
        txt = d["choices"][0]["message"].get("content") or ""
        mm = re.search(r"ANSWER:\s*\(?([A-J])\)?", txt, re.I)
        got = mm.group(1).upper() if mm else None
        if got is None:
            out["bad_format"] += 1
            tail = re.findall(r"\b([A-J])\b", txt.strip()[-60:])
            got = tail[-1] if tail else None
        want = str(q["answer"]).strip().upper()
        ok = got == want
        out["correct"] += int(ok)
        b = out["by_cat"].setdefault(q["category"], [0, 0])
        b[0] += int(ok)
        b[1] += 1
        out["rows"].append({"cat": q["category"], "want": want, "got": got, "ok": ok})
    except Exception as e:
        out["rows"].append({"cat": q["category"], "error": str(e)[:80]})
    if (i + 1) % 40 == 0:
        print("%d/%d correct %d" % (i + 1, len(qs), out["correct"]), flush=True)

out["secs"] = round(time.time() - t0, 1)
out["acc"] = round(100.0 * out["correct"] / max(1, out["n"]), 1)
out["attribution"] = attribution_of(M)
out["served_models"] = out["attribution"]["served_models"]
print("MMLU-Pro balanced: %d/%d = %.1f%% in %.0fs (unparsed %d)" %
      (out["correct"], out["n"], out["acc"], out["secs"], out["bad_format"]), flush=True)
for k, v in sorted(out["by_cat"].items(), key=lambda x: -x[1][1]):
    print("  %-20s %3d/%3d %5.1f%%" % (k, v[0], v[1], 100.0 * v[0] / v[1]), flush=True)
json.dump(out, open("/home/qwen4-uncensored/bench/mmlu_balanced_result.json", "w"), indent=1)
