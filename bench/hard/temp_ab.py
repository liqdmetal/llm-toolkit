"""Temperature A/B: does sampling at T change the scores, or only the speed?

Runs on the 5090 from /home/qwen4-uncensored/bench. Greedy once, then REPS runs at T, for
  - AIME 2024 (30 problems, thinking on; same prompt and scoring as hard_battery.py)
  - HumanEval (164; humaneval_score.py gen/score, the fixed scorer that keeps the prompt)
Sampling is random: one run at T proves nothing, so the spread across REPS is the result.
With n=30, one AIME problem is 3.3 points; read differences of 1-2 problems as noise.

usage: temp_ab.py [T=0.8] [REPS=3]
"""
import json
import subprocess
import sys
import time

sys.path.insert(0, "/home/qwen4-uncensored/bench")
import hard_battery as H  # noqa: E402

D = "/home/qwen4-uncensored/bench"
URL = "http://127.0.0.1:18451/v1"
PY = sys.executable


def aime(temp):
    probs = json.load(open(D + "/aime2024.json"))
    ok_ids, toks, t0 = [], 0, time.time()
    for p in probs:
        q = (p["Problem"] + "\n\nSolve this problem. Think it through carefully, then end with a line "
             "exactly of the form: ANSWER: <integer>")
        try:
            m, u, _ = H.chat(q, mt=8192, think=True, temp=temp)
            txt = m.get("content") or ""
            tail = txt.split("ANSWER:")[-1] if "ANSWER:" in txt else txt[-400:]
            got = H.last_int(tail)
            want = str(p["Answer"]).strip()
            if got is not None and got.lstrip("-") == want.lstrip("-"):
                ok_ids.append(p["ID"])
            toks += u.get("completion_tokens") or 0
        except Exception as e:  # a failed request is a miss, and it is recorded
            print("  aime error", p["ID"], str(e)[:80], flush=True)
    return {"correct": len(ok_ids), "n": len(probs), "ok_ids": ok_ids,
            "avg_ctok": round(toks / len(probs)), "secs": round(time.time() - t0)}


def humaneval(temp, tag):
    out = "%s/tempab-he-%s.json" % (D, tag)
    subprocess.run([PY, D + "/humaneval_score.py", "gen", "--url", URL, "--model", H.M,
                    "--problems", D + "/HumanEval.jsonl.gz", "--temperature", str(temp),
                    "--out", out], check=True, stdout=subprocess.DEVNULL)
    r = subprocess.run([PY, D + "/humaneval_score.py", "score", "--problems",
                        D + "/HumanEval.jsonl.gz", out], capture_output=True, text=True)
    head = json.loads(r.stdout.splitlines()[0])
    fails = [l.split()[0] for l in r.stdout.splitlines()[1:] if l.strip()]
    return {"score": head["score"], "pass_at_1": head["pass_at_1"], "fails": fails}


def main():
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    res = {"temperature": T, "aime": {}, "humaneval": {}}
    arms = [("greedy", 0.0)] + [("t%s-%d" % (T, i + 1), T) for i in range(reps)]
    for tag, temp in arms:
        res["humaneval"][tag] = humaneval(temp, tag)
        print("HE", tag, res["humaneval"][tag]["score"], flush=True)
        json.dump(res, open(D + "/temp_ab.json", "w"), indent=1)
    for tag, temp in arms:
        res["aime"][tag] = aime(temp)
        a = res["aime"][tag]
        print("AIME", tag, "%d/%d" % (a["correct"], a["n"]), "avg_ctok", a["avg_ctok"], "%ds" % a["secs"], flush=True)
        json.dump(res, open(D + "/temp_ab.json", "w"), indent=1)
    print("TEMP-AB-DONE", flush=True)


if __name__ == "__main__":
    main()
