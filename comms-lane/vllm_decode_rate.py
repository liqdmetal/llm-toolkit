"""A decode rate measured over the whole request is not a decode rate.

THE DISCREPANCY THIS SETTLES
----------------------------
Two figures for "single-stream speed" on the same endpoint disagreed by 40%:

    476.3 tok/s   recorded after the served-dtype fix (bf16)
    285.7 tok/s   measured again later, same model, same card, temperature 0

Both were quoted as the endpoint's speed. Both were wrong in the same way: each
divided TOTAL completion tokens by TOTAL wall time, so each included the time
before the first token existed.

MEASURED 2026-11-29 (Qwen2.5-0.5B-Instruct bf16, vLLM 0.34.0, turbo):

    max_tokens   wall      tokens   tokens/wall
    32           0.086 s   32       372.1
    256          0.484 s   256      528.4
    --------------------------------------------------------
    delta        0.398 s   224      562.1  <- DECODE, TTFT cancelled
    TTFT intercept                    0.029 s

The naive ratios move with the run length (372 at 32 tokens, 528 at 256) because
a FIXED setup cost is spread over a varying denominator. The delta between two
lengths cancels that fixed cost exactly, which is the only way to get a decode
rate from wall-clock timings without a streaming client.

WHY BOTH OLD FIGURES LOOKED PLAUSIBLE
-------------------------------------
A short run understates decode badly (32 tokens: 372 vs a true 562, a 34% error)
because TTFT is a larger fraction of a smaller total. A long run approaches the
true rate from below but never reaches it. So two honest people measuring
different lengths on the same endpoint will disagree, and neither number is
wrong in its own terms -- which is exactly how a 40% gap survives in a record.

THE RULE THIS FILE ENFORCES
---------------------------
A single-stream speed claim must name WHICH quantity it is:
  * `decode_tok_s`     -- the delta method above, TTFT excluded;
  * `tokens_per_wall`  -- the whole request, TTFT included, and then it must
                          state the max_tokens it was measured at, because the
                          number is meaningless without it.
Conflating them is how this lab quoted 285 and 476 for one machine.

EXIT CODES -- ONE PER REMEDY
----------------------------
A dead endpoint, a refused request and an unparseable body were one uncaught
traceback with rc 1 and ZERO bytes on stdout, so a wrapper could not tell "the
lane is down" from "the measurement was bad". MEASURED 2026-12-10 against a
refused 5080 connection. Each cause now prints its own line and returns its own
code:

    0  measured
    1  refused by the arithmetic (`decode_rate` said why: same token count, or
       the longer run was not slower)
    2  UNREACHABLE   -- nothing served the base URL; the lane is down
    3  HTTP_ERROR    -- the endpoint answered and refused (status, model, auth)
    4  UNPARSEABLE   -- the endpoint answered with something that is not a
                        completions body (wrong path, proxy, HTML error page)
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.error
import urllib.request

#: Exit codes, one per remedy. See the module docstring.
EXIT_MEASURED = 0
EXIT_REFUSED = 1
EXIT_UNREACHABLE = 2
EXIT_HTTP_ERROR = 3
EXIT_UNPARSEABLE = 4

#: ONE WORD FOR "START THE DAEMON" AND "THE ADDRESS IS WRONG". MEASURED
#: 2026-12-04 on DESKTOP-V52NF2O against raw-socket truth: a refused port
#: (WinError 10061), an unresolvable host (gaierror 11001) and a blackholed
#: address (TimeoutError) all reached measure() as `unreachable`, so the one
#: word headed three opposite remedies. The class name is KEPT as the
#: fallback, so an inner type this table does not know still reports
#: something rather than being folded into a cause it is not.
_CONNECT_CAUSE = {
    "ConnectionRefusedError": "connection_refused",
    "ConnectionResetError": "connection_reset",
    "ConnectionAbortedError": "connection_aborted",
    "gaierror": "dns_resolution_failed",
    "herror": "dns_resolution_failed",
    "TimeoutError": "connect_timed_out",
    "socket.timeout": "connect_timed_out",
    "SSLError": "tls_failed",
    "SSLCertVerificationError": "tls_certificate_rejected",
}


def connect_cause(exc: BaseException) -> str:
    """Which connection failure this was, not the type urllib wrapped."""
    inner = getattr(exc, "reason", None)
    if inner is None:
        return type(exc).__name__
    return _CONNECT_CAUSE.get(type(inner).__name__, type(inner).__name__)


class MeasureFailure(Exception):
    """A request that produced no usable reply, with the cause named.

    `cause` is one of "unreachable", "http_error", "unparseable" -- never the
    transport exception's class name, because URLError is both a refusal and a
    timeout and the two do not share a remedy.

    THAT SENTENCE DESCRIBED THE FIX AND THE CODE DID THE OPPOSITE. All three
    of those reach `cause == "unreachable"`, so the word named the FAMILY and
    nothing named the member. `connect_cause` now carries the member
    (connection_refused / dns_resolution_failed / connect_timed_out / ...)
    while `cause` keeps the family word, because the exit code table and every
    existing caller read it. A failure with no connect_cause prints the bare
    family word rather than inventing one.
    """

    CODES = {
        "unreachable": EXIT_UNREACHABLE,
        "http_error": EXIT_HTTP_ERROR,
        "unparseable": EXIT_UNPARSEABLE,
    }

    def __init__(self, cause: str, detail: str,
                 connect_cause: str | None = None) -> None:
        self.cause = cause
        self.connect_cause = connect_cause
        self.detail = detail
        super().__init__("%s: %s" % (cause, detail))

    def label(self) -> str:
        """The cause as an operator should read it.

        A refusal and a timeout are both `unreachable` and are not the same
        problem, so when the member is known it is printed beside the family.
        """
        if self.connect_cause:
            return "%s (%s)" % (self.cause, self.connect_cause)
        return self.cause

    @property
    def exit_code(self) -> int:
        return self.CODES[self.cause]


def measure(base_url: str, model: str, prompt: str, max_tokens: int,
            runs: int, timeout: float) -> tuple[float, int]:
    """Median (wall seconds, completion tokens) over `runs` identical requests."""
    walls: list[float] = []
    tokens = 0
    url = base_url.rstrip("/") + "/v1/completions"
    for completed in range(runs):
        payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                   "temperature": 0.0}
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        started = time.monotonic()
        # HTTPError subclasses URLError, so it is caught first: a refusal by
        # status code and a refusal to connect are different remedies.
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise MeasureFailure(
                "http_error",
                "HTTP %s from %s after %d of %d run(s) -- the endpoint "
                "answered and refused, so this is a request, model or auth "
                "fault and NOT a dead lane" % (exc.code, url, completed, runs),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            member = connect_cause(exc)
            raise MeasureFailure(
                "unreachable",
                "%s [%s] -- nothing served %s (%d of %d run(s) completed), "
                "so no rate exists to read into a zero; probe the lane first"
                % (exc, member, url, completed, runs),
                connect_cause=member,
            ) from exc
        try:
            body = json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError as exc:
            raise MeasureFailure(
                "unparseable",
                "%s answered %d B that is not a completions body (%s) after %d "
                "of %d run(s) -- wrong path or a proxy page, not a slow model"
                % (url, len(raw), exc, completed, runs),
            ) from exc
        walls.append(time.monotonic() - started)
        tokens = (body.get("usage") or {}).get("completion_tokens") or tokens
    return statistics.median(walls), tokens


def decode_rate(short: tuple[float, int], long: tuple[float, int]) -> dict:
    """Decode rate and TTFT from two run lengths.

    `short` and `long` are (wall, tokens). The decode rate is the slope between
    them; the intercept is the fixed cost, which is TTFT plus scheduling.

    REFUSES to produce a number when the two runs produced the SAME token count:
    a zero delta has no slope, and dividing by it would either crash or invent an
    infinite rate. That is a misconfigured measurement, not a fast endpoint.
    """
    short_wall, short_tokens = short
    long_wall, long_tokens = long
    delta_tokens = long_tokens - short_tokens
    delta_wall = long_wall - short_wall
    if delta_tokens <= 0:
        return {"decode_tok_s": None, "ttft_s": None,
                "refusal": "no_slope",
                "reason": "the two runs produced the same token count, so there "
                          "is no slope to measure"}
    if delta_wall <= 0:
        return {"decode_tok_s": None, "ttft_s": None,
                "refusal": "timing_unusable",
                "reason": "the longer run was not slower, so the timing is "
                          "unusable (clock or scheduling fault)"}
    rate = delta_tokens / delta_wall
    return {
        "decode_tok_s": round(rate, 1),
        # The intercept: how long the shorter run took beyond the decode it did.
        "ttft_s": round(short_wall - short_tokens / rate, 3),
        "delta_tokens": delta_tokens,
        "delta_wall_s": round(delta_wall, 3),
        "naive_short": round(short_tokens / short_wall, 1),
        "naive_long": round(long_tokens / long_wall, 1),
        "refusal": None,
        "reason": None,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description="Measure decode rate with TTFT cancelled by differencing.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt",
                        default="Write six sentences about why authenticated "
                                "envelopes matter, then stop.")
    parser.add_argument("--short", type=int, default=32)
    parser.add_argument("--long", type=int, default=256)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    try:
        short = measure(args.base_url, args.model, args.prompt, args.short,
                        args.runs, args.timeout)
        long = measure(args.base_url, args.model, args.prompt, args.long,
                       args.runs, args.timeout)
    except MeasureFailure as failure:
        # To STDOUT, not stderr: a wrapper that reads only stdout must still be
        # told which remedy applies, and this line is the whole result.
        print("  UNMEASURED (%s): %s" % (failure.label(), failure.detail))
        return failure.exit_code
    result = decode_rate(short, long)

    print("  max_tokens %-4d wall %.3fs tokens %d  naive %.1f tok/s"
          % (args.short, short[0], short[1], result.get("naive_short") or 0))
    print("  max_tokens %-4d wall %.3fs tokens %d  naive %.1f tok/s"
          % (args.long, long[0], long[1], result.get("naive_long") or 0))
    print()
    if result["decode_tok_s"] is None:
        print("  UNMEASURED (%s): %s" % (result["refusal"], result["reason"]))
        return EXIT_REFUSED
    print("  DECODE      %.1f tok/s  (TTFT cancelled; %d tokens in %.3fs)"
          % (result["decode_tok_s"], result["delta_tokens"],
             result["delta_wall_s"]))
    print("  TTFT        ~%.3fs" % result["ttft_s"])
    print()
    print("  The two naive figures differ by %.0f%% and NEITHER is the decode"
          % (abs(result["naive_long"] - result["naive_short"])
             / result["decode_tok_s"] * 100))
    print("  rate; quote one only with its max_tokens attached.")
    return EXIT_MEASURED


if __name__ == "__main__":
    sys.exit(main())
