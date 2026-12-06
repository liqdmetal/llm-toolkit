"""Long-context retrieval probe: does the serve actually read at depth N?

A server that reports `max_model_len: 262144` has only promised a number. This
plants a random marker about 10% into a filler haystack (so recency cannot find
it, and the marker cannot be guessed), then asks for it by name. Depth is set by
--target-tokens, and the API's own prompt token count is what gets reported, so
a mis-sized haystack shows up as a smaller number instead of a silent pass.

Any OpenAI-compatible endpoint works. The key is read from a file or the
OPENAI_API_KEY environment variable and never printed.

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
    msg = resp["choices"][0]["message"]
    think = msg.get("reasoning") or msg.get("reasoning_content") or ""
    answer = (msg.get("content") or "").strip()
    ptok = usage.get("prompt_tokens", 0)
    print(f"prompt {ptok:,} tokens | {dt:.1f}s | prefill {(ptok / dt) if dt else 0:.0f} tok/s")
    print(f"planted {fact}")
    print(f"answer  {answer[:120]!r}")
    if not answer and think:
        print(f"INCONCLUSIVE: {len(think)} chars of reasoning and no answer; raise --max-tokens")
        return 3
    if code in answer or fact in answer:
        print("FOUND")
        return 0
    print("MISSED")
    return 2


if __name__ == "__main__":
    sys.exit(main())
