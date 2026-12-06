import json, sys
sys.path.insert(0, "bench")
import qwen4_bench_suite as S

def run(url, model, repair=True):
    ok = sem = repaired = 0
    bad = []
    for prompt, expect, args, alt in S.TOOL_CASES:
        msgs = [{"role":"system","content":S.TOOLS},{"role":"user","content":prompt}]
        r = S.chat(url, model, msgs, max_tokens=800)
        text = r.get("content") or r.get("text") or ""
        strict, acc = S._score_case(expect, args, alt, S._calls(text), text)
        if not strict and repair:
            m2 = msgs + [{"role":"assistant","content":text},
                         {"role":"user","content":"Reply again with only the JSON object, no prose."}]
            t2 = (S.chat(url, model, m2, max_tokens=600).get("content") or "")
            s2, a2 = S._score_case(expect, args, alt, S._calls(t2), t2)
            if s2:
                strict, acc, repaired = True, True, repaired + 1
        ok += strict; sem += acc
        if not strict: bad.append(prompt[:40])
    n = len(S.TOOL_CASES)
    print("%s | strict %d/%d | acceptable %d/%d | fixed by retry %d" % (model, ok, n, sem, n, repaired))
    for b in bad: print("  miss:", b)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
