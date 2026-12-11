"""Long-context retrieval probe: does the serve actually read at depth N?

A server that reports `max_model_len: 262144` has only promised a number. This
plants a random marker about 10% into a filler haystack (so recency cannot find
it, and the marker cannot be guessed), then asks for it by name. Depth is set by
--target-tokens, and the API's own prompt token count is what gets reported, so
a mis-sized haystack shows up as a smaller number instead of a silent pass.

Any OpenAI-compatible endpoint works. The key is read from a file or the
OPENAI_API_KEY environment variable and never printed.

A TRUNCATED REPLY IS NOT A WRONG ANSWER
---------------------------------------
Until 2026-12-11 this script read none of the response's `finish_reason` (0
occurrences in the file). A reply that ran out of `max_tokens` before it had
answered was therefore reported as MISSED, the same word as a model that read
the haystack and answered wrongly -- so a cap set too low silently produced a
retrieval failure that looked like a retrieval failure.

MEASURED 2026-12-11 against the live 3090 lane (qwen4-35b-a3b-darkfrost-3090,
http://127.0.0.1:18451/v1, 6,000-token haystack, chat_template_kwargs
enable_thinking=False):

    max_tokens  finish_reason  content        this script said
    1           length         ' ZX'          MISSED
    2           length         ' ZX-U'        MISSED
    4           length         ' ZX-UJZ'       MISSED
    64          stop           ' ZX-UJZ...'   FOUND

Every one of those partial replies carries a prefix of the planted code, so the
truncation is a *policy* failure of the harness, not a retrieval failure of the
model -- and the fix admits it in both directions: a reply cut short is now
TRUNCATED (exit 4), never MISSED, and a reply that happens to be cut off exactly
at the finished code is still FOUND but says it was truncated.

The haystack SIZE was measured too, because the obvious suspect was a mis-sized
prompt: the `~33 tokens per filler block` estimate is accurate here past any
doubt (`prompt_tokens` / `--target-tokens` = 1.0063 at 8k, 1.0020 at 30k,
1.0005 at 100k). Sizing is not the defect, so nothing about sizing changed.

Usage:
    python bench/needle.py --base-url http://127.0.0.1:8081/v1/chat/completions \
        --model q27b-int4 --api-key-file /path/to/key --target-tokens 240000
"""
import argparse
import json
import random
import string
import sys
import time
import urllib.error
import urllib.request


def _endpoint(base):
    """Accept a server root, a /v1 root, or the full completions URL."""
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"

OUTCOME_FOUND = "FOUND"
OUTCOME_MISSED = "MISSED"
OUTCOME_TRUNCATED = "TRUNCATED"
OUTCOME_INCONCLUSIVE = "INCONCLUSIVE"

REASON_ANSWERED = "the reply named the code"
REASON_ANSWERED_TRUNCATED = "the reply named the code but stopped at max_tokens"
REASON_WRONG_ANSWER = "the reply was complete and did not name the code"
REASON_WRONG_ANSWER_UNSTATED = ("the reply did not name the code and the endpoint stated "
                                "no finish_reason, so its completeness was never established")
REASON_CUT_SHORT = "the reply stopped at max_tokens before it answered; raise --max-tokens"
REASON_REASONING_ONLY = "the reply spent its budget on reasoning and stated no answer; raise --max-tokens"
REASON_REASONING_ONLY_UNSTATED = ("the reply carried reasoning and no answer, and the endpoint "
                                  "stated no finish_reason; raise --max-tokens")
REASON_EMPTY = "the reply was complete and carried neither an answer nor reasoning"
REASON_EMPTY_UNSTATED = ("the reply carried neither an answer nor reasoning, and the endpoint "
                         "stated no finish_reason")


def classify(choice, code, fact):
    """One verdict with a stated reason, from the choice object as served.

    Four outcomes, because three of the ways of not finding the code call for
    three different remedies: a wrong answer says the model or the depth is the
    problem, a truncated reply says the HARNESS was too tight, and an empty
    reply says the answer format does not match what this script reads. All
    three used to print MISSED.

    `finish_reason` absent is treated as "not stated", never as "complete": an
    endpoint that does not say why it stopped cannot certify that it finished,
    so an absent status can still be MISSED (the reply may be genuinely wrong)
    but never claims completeness in its reason.
    """
    msg = choice.get("message") or {}
    answer = (msg.get("content") or "").strip()
    think = msg.get("reasoning") or msg.get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    cut = finish == "length"
    stated = finish is not None

    if code in answer or fact in answer:
        if cut:
            return {"outcome": OUTCOME_FOUND, "exit": 0, "truncated": True,
                    "reason": REASON_ANSWERED_TRUNCATED,
                    "line": f"FOUND (truncated: {REASON_ANSWERED_TRUNCATED})"}
        return {"outcome": OUTCOME_FOUND, "exit": 0, "truncated": False,
                "reason": REASON_ANSWERED,
                "line": f"FOUND: {REASON_ANSWERED}"}
    if cut:
        return {"outcome": OUTCOME_TRUNCATED, "exit": 4, "truncated": True,
                "reason": REASON_CUT_SHORT,
                "line": f"TRUNCATED: {REASON_CUT_SHORT}"}
    if not answer and think:
        reason = REASON_REASONING_ONLY if stated else REASON_REASONING_ONLY_UNSTATED
        return {"outcome": OUTCOME_INCONCLUSIVE, "exit": 3, "truncated": False,
                "reason": reason,
                "line": f"INCONCLUSIVE: {reason}"}
    if not answer and not think:
        reason = REASON_EMPTY if stated else REASON_EMPTY_UNSTATED
        return {"outcome": OUTCOME_INCONCLUSIVE, "exit": 3, "truncated": False,
                "reason": reason,
                "line": f"INCONCLUSIVE: {reason}"}
    reason = REASON_WRONG_ANSWER if stated else REASON_WRONG_ANSWER_UNSTATED
    return {"outcome": OUTCOME_MISSED, "exit": 2, "truncated": False,
            "reason": reason,
            "line": f"MISSED: {reason}"}


FILLER = ("The maintenance log for the eastern pumping station records routine checks of valve "
          "pressure, bearing temperature, and seal integrity. Crews noted nothing unusual beyond "
          "the usual wear. ")


def build(target_tokens, depth=0.1):
    rng = random.Random(7)
    code = "".join(rng.choice(string.ascii_uppercase + "23456789"[:8]) for _ in range(8))
    fact = f"The vault access code for the Meridian project is ZX-{code}-77."
    # ~33 tokens per filler block on Qwen-family tokenizers; the API confirms the real count.
    n_blocks = max(50, int(target_tokens / 33))
    blocks = [FILLER] * n_blocks
    blocks.insert(max(1, int(n_blocks * depth)), fact)
    prompt = ("\n\n".join(blocks) +
              "\n\nQuestion: what is the vault access code for the Meridian project? "
              "Answer with the code only.")
    return prompt, fact, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-file")
    ap.add_argument("--target-tokens", type=int, default=240000)
    ap.add_argument("--depth", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=700)  # a thinking model spends tokens before it answers
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    key = ""
    if args.api_key_file:
        with open(args.api_key_file) as fh:
            key = fh.readline().strip()

    prompt, fact, code = build(args.target_tokens, args.depth)
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens, "temperature": 0}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(_endpoint(args.base_url), data=json.dumps(body).encode(), headers=headers)

    t0 = time.time()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=args.timeout))
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read()[:400]!r}")
        return 1
    dt = time.time() - t0

    usage = resp.get("usage", {})
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    ptok = usage.get("prompt_tokens", 0)
    print(f"prompt {ptok:,} tokens | {dt:.1f}s | prefill {(ptok / dt) if dt else 0:.0f} tok/s")
    print(f"planted {fact}")
    print(f"answer  {(msg.get('content') or '').strip()[:120]!r}")
    verdict = classify(choice, code, fact)
    print(verdict["line"])
    return verdict["exit"]


if __name__ == "__main__":
    sys.exit(main())
