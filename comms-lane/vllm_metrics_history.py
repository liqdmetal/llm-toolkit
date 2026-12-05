"""Sample a vLLM endpoint's metrics into JSONL history, because /metrics is cumulative.

WHY THIS EXISTS, STATED AS THE MEASURED LOSS
--------------------------------------------
Every counter vLLM exposes on /metrics is CUMULATIVE SINCE PROCESS START: there is
no per-minute history, no preemption log, and the INFO log carries no per-request
line. When this lab went looking for what happened during a window of garbled
replies, the answer was unrecoverable in three separate ways at once:

  * `num_preemptions_total` was a single number with no timestamp, so "did it
    preempt during the bad window" could not be asked after the fact.
  * the metrics endpoint was read once, by hand, so there was no previous sample
    to subtract from.
  * the log is overwritten on the next launch, so a restart erased the window.

A cumulative counter is not evidence of anything without a second reading. This
tool takes the second reading, on a cadence, and keeps it.

WHAT IT RECORDS
---------------
One JSONL line per sample: wall clock, a monotonic elapsed, and the deltas against
the previous sample for every counter, plus the gauges as read. Delta is the whole
point -- `num_preemptions_total` going 0 -> 3 between two samples is an event;
3 is just a number.

THE HONEST LIMITS, WHICH THE OUTPUT STATES RATHER THAN HIDES
-----------------------------------------------------------
1. A processes COUNTER RESET is not a zero delta. If vLLM restarts between two
   samples every cumulative counter falls to a smaller value. This tool reports
   `counter_reset: true` and refuses to emit a negative delta, because a restart
   reported as "-1904 tokens" would be a measurement of nothing. A restart is
   itself the most useful thing a sampler can catch: it wipes the KV cache and
   the log.
2. A MISSED SAMPLE is not a quiet window. If an endpoint is unreachable for three
   intervals, that gap is recorded as an UNREACHABLE line, never skipped -- a
   sample with no line would read as "nothing happened".
3. Gauges are instants, not averages. `num_requests_running` read once a minute
   says nothing about the second between reads; it is recorded as a point sample
   and labelled a gauge so nobody averages it by accident.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_INTERVAL = 10.0

#: Counters whose DELTA is the event. `_total`/`_sum`/`_count` suffixes are
#: cumulative in Prometheus by convention; the buckets are cumulative too and are
#: skipped because a histogram's useful summary is its sum/count pair, not 14
#: re-encoded thresholds.
COUNTER_SUFFIXES = ("_total", "_sum", "_count")

#: Gauges: current value, meaningless to difference.
GAUGE_NAMES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
)


def parse(text: str) -> dict[str, float]:
    """Every vllm series, summed per metric name (labels dropped).

    Summing across label sets is right for a TOTAL and wrong for a per-model
    breakdown, so the caller gets one number per metric; a deployment serving
    several models should sample this per model instead.
    """
    totals: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        name = parts[0].split("{", 1)[0]
        if not name.startswith("vllm:") or name.endswith("_bucket"):
            continue
        try:
            value = float(parts[1])
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        totals[name] = totals.get(name, 0.0) + value
    return totals


def classify(name: str) -> str:
    if name in GAUGE_NAMES:
        return "gauge"
    if name.endswith(COUNTER_SUFFIXES):
        return "counter"
    return "other"


def diff(previous: dict[str, float] | None, current: dict[str, float]) -> dict:
    """Deltas for counters, values for gauges, and a reset flag.

    A counter that went DOWN means the process restarted. That is reported once,
    as `counter_reset`, and NO delta is emitted for that sample: emitting
    `max(0, cur-prev)` would hide the restart behind a plausible zero.

    A counter that DISAPPEARED is not a counter that went down. `current.get(name,
    0.0)` read a vanished series as a reading of zero, so any scrape that returned
    fewer label sets than the one before it -- a model unloaded mid-run, a scrape
    truncated part-way, a reader that dropped a non-finite value -- was published
    as "the server restarted between samples". Those are opposite diagnoses: a
    restart means discard the window, a vanished series means this one metric has
    no reading while the rest of the window still counts. Vanished names are
    therefore recorded in `counters_vanished` and never folded into
    `counter_reset`, which now requires a series that is still present and lower.
    """
    gauges = {n: current.get(n) for n in GAUGE_NAMES if n in current}
    if previous is None:
        return {"counters": {}, "gauges": gauges, "counter_reset": False,
                "counters_vanished": []}
    counters_vanished = sorted(
        name for name, value in previous.items()
        if classify(name) == "counter" and name not in current)
    # A reset is a counter that is STILL PRESENT and lower. A vanished series is
    # reported separately, because absence is not a reading of zero.
    reset = any(current[name] < previous[name]
                for name in previous
                if classify(name) == "counter" and name in current)
    counters: dict[str, float] = {}
    if not reset:
        for name, value in current.items():
            if classify(name) != "counter":
                continue
            before = previous.get(name)
            if before is None:
                continue  # appeared mid-run: no baseline, so no delta
            counters[name] = value - before
    return {"counters": counters,
            "gauges": gauges,
            "counter_reset": reset,
            "counters_vanished": counters_vanished}


#: The `reason` a connection failure publishes. ONE CAUSE PER REMEDY.
#:
#: MEASURED 2026-12-04 on DESKTOP-V52NF2O at blob 0088b693: `sample_once`
#: published `type(exc).__name__`, and for every connection failure urllib
#: raises the SAME wrapper type `URLError`, so three mutually exclusive
#: situations all wrote the identical string `URLError` into the history:
#:
#:     http://127.0.0.1:8000/metrics          refused (errno 10061)  -> 'URLError'
#:     http://no-such-host....invalid/metrics DNS getaddrinfo failed  -> 'URLError'
#:     http://10.255.255.1:8000/metrics       connect timed out      -> 'URLError'
#:
#: The remedies are opposite and only one is ever right: a refused port means
#: the daemon is DOWN (start it), a DNS failure means the ADDRESS is wrong (no
#: amount of restarting helps), and a timeout means the host is unreachable or
#: overloaded (check the route and the load). `URLError` also collides with no
#: diagnosis at all: it is the wrapper's name, i.e. "something in urllib
#: failed", which is true of all three and therefore tells an operator nothing.
#:
#: This is the axis the tool exists for -- a sampler that reports WHY it could
#: not read is the whole point of recording an UNREACHABLE line instead of
#: skipping the interval -- so the cause is unwrapped from `URLError.reason`,
#: which is where urllib keeps the real exception.
#:
#: The wrapper name is KEPT as the fallback for an inner type not named here,
#: so an unrecognised failure still reports something rather than being folded
#: into a known cause it is not.
_CAUSE_BY_INNER_TYPE = {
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


def failure_cause(exc: BaseException) -> str:
    """Name the cause of a failed read, not the wrapper urllib raised it in.

    Returns one of the `_CAUSE_BY_INNER_TYPE` values, or the inner type's own
    name when it is not one this table knows, or the outer type's name when the
    exception carries no inner cause at all (a bare `TimeoutError`/`OSError`
    raised before urllib wrapped anything, which is a real path here because
    the `except` below catches those types directly too).
    """
    inner = getattr(exc, "reason", None)
    if inner is None:
        return type(exc).__name__
    inner_name = type(inner).__name__
    known = _CAUSE_BY_INNER_TYPE.get(inner_name)
    if known:
        return known
    # An `ssl.SSLError` reaches here as `ssl.SSLError` in some builds and as a
    # bare `OSError` with an ssl errno in others; the table above covers the
    # named form, and an unnamed one keeps its own name rather than borrowing
    # a cause it was not measured to have.
    if inner_name in ("OSError", "error") and getattr(inner, "errno", None):
        return "os_error_%s" % inner.errno
    return inner_name


def sample_once(metrics_url: str, timeout: float) -> tuple[dict[str, float] | None, str | None]:
    """Read the endpoint. Returns (values, None) or (None, why-it-failed)."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return None, "http_%d" % exc.code
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, failure_cause(exc)
    values = parse(body)
    if not values:
        # An endpoint that answers 200 with no vllm: series is NOT a quiet
        # endpoint; it is the wrong endpoint or a different exporter.
        return None, "no_vllm_series"
    return values, None


def _declared_offline(url):
    """The owner's reason this host is deliberately down, or None.

    Imported lazily and by path, the same way `fleet_probe.not_lane_reason`
    does it, so this instrument cannot fail to report a fleet fact because a
    sibling module is mid-edit. An import failure returns None, which reads as
    "no declared stop" -- the safe direction, because the caller then reports
    only the connection cause it actually measured.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import shape as _shape
    except Exception:                                        # noqa: BLE001
        return None
    getter = getattr(_shape, "declared_offline_reason", None)
    return getter(url) if getter else None


def summarize(records: list[dict]) -> dict:
    """What a reader needs from a history: restarts, preemptions, and coverage."""
    reachable = [r for r in records if r.get("status") == "sampled"]
    unreachable = [r for r in records if r.get("status") == "unreachable"]
    resets = [r for r in reachable if r.get("counter_reset")]
    # A vanished series is not a restart and must not be summarised as one, but it
    # must still be counted: a metric that stopped being exported silently zeroes
    # every preemption and request figure below it for the rest of the window.
    vanished = sum(len(r.get("counters_vanished") or []) for r in reachable)
    preemptions = sum(r.get("counters", {}).get("vllm:num_preemptions_total", 0.0)
                      for r in reachable)
    requests = sum(r.get("counters", {}).get("vllm:request_success_total", 0.0)
                   for r in reachable)
    return {
        "samples": len(records),
        "sampled": len(reachable),
        "unreachable": len(unreachable),
        "counter_resets": (len(resets) if reachable else None),
        # A ZERO OVER ZERO SUCCESSFUL READS IS NOT A MEASUREMENT.
        #
        # MEASURED 2026-12-12 against the stopped 5080 endpoint
        # (`--interval 5 --samples 2`, connection refused twice):
        #
        #     sampled 0, unreachable 2, counter_resets 0 over 7s
        #     preemptions in window 0, requests 0, per-request None
        #
        # `counter_resets: 0` is the field this tool exists to publish -- a
        # restart between samples is the single most important event in a
        # window. Over zero successful reads it does not mean "no restart"; it
        # means "never looked", and the two have opposite responses (re-verify
        # the lane vs. diagnose an exporter). The same applies to the
        # preemption and request totals, which are sums over an empty set.
        #
        # `sampled` does distinguish them, but a consumer reads a key, not the
        # sentence around it: anything testing `counter_resets == 0` for health
        # is told the lane is clean by a window that measured nothing.
        #
        # So the unmeasured state is named in the value itself. `None` is the
        # only zero-adjacent answer that cannot be misread as a reading, and
        # `readings` states which case this is without requiring the reader to
        # cross-reference `sampled`. `--read` already treats a history with no
        # samples as unusable; this makes the live summary agree with it.
        "readings": "measured" if reachable else "unmeasured_no_reads",
        "preemptions_in_window": preemptions if reachable else None,
        "requests_in_window": requests if reachable else None,
        "counter_series_disappeared": vanished if reachable else None,
        # The distinction that matters: no preemptions in a window where nothing
        # was served is not "no preemptions under load".
        "preemptions_per_request": (preemptions / requests) if requests else None,
        "window_seconds": (records[-1]["t"] - records[0]["t"]) if len(records) > 1 else 0,
    }


#: A sampler is DEAD long before a reader notices, because a dead sampler and a
#: quiet endpoint write the same thing: nothing new. Measured 2026-12-08: the
#: overnight recorder stopped at sample 181 and the file sat untouched for 102
#: minutes while `summarize()` still returned counter_resets=0, preemptions=0 --
#: a clean-looking report of a window that had ENDED. Two intervals of silence is
#: already a missed sample by this tool's own rule; this threshold is generous so
#: an ordinary scheduling hiccup does not cry wolf.
STALE_AFTER_INTERVALS = 3


def load_history(path: str) -> tuple[list[dict], list[str]]:
    """Read a jsonl history back, keeping only sample records.

    Returns (records, problems). A malformed line is REPORTED, never skipped in
    silence: a file whose tail is half-written would otherwise summarise as a
    shorter clean history, which is the absent-vs-zero defect on the reader side.

    Summary lines written by main() carry a "summary" key and no "t"; they are
    excluded from the timeline but counted, so a reader knows they were there.
    """
    records: list[dict] = []
    problems: list[str] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    problems.append("line %d is not JSON (%s)" % (number, error.msg))
                    continue
                if not isinstance(record, dict):
                    problems.append("line %d is not an object" % number)
                    continue
                if "summary" in record:
                    continue  # a summary line, not a sample
                if "t" not in record:
                    problems.append("line %d has no timestamp" % number)
                    continue
                records.append(record)
    except FileNotFoundError:
        problems.append("no such history file: %s" % path)
    return records, problems


def staleness(records: list[dict], now: float | None = None,
              interval: float = DEFAULT_INTERVAL) -> dict:
    """How long since the last sample, and whether that silence is a dead recorder.

    A high `unreachable` count is a MEASURED outage and speaks for itself. A stale
    file is the other thing: nothing was written at all, so no sample says the
    endpoint is fine and no sample says it is down. Reporting only the counters in
    that case describes a window that has already ended.
    """
    if not records:
        return {"last_sample_age_s": None, "stale": True,
                "stale_reason": "history holds no samples at all"}
    now = time.time() if now is None else now
    age = now - records[-1]["t"]
    limit = interval * STALE_AFTER_INTERVALS
    return {
        "last_sample_age_s": round(age, 1),
        "stale": age > limit,
        "stale_reason": (None if age <= limit else
                         "no sample for %.0fs (limit %.0fs at a %.0fs interval): "
                         "the SAMPLER stopped, so the counters below describe a "
                         "window that ended and say nothing about the endpoint "
                         "now" % (age, limit, interval)),
    }


def _shown(value):
    """A counter this window never observed prints as UNMEASURED, not 0.

    MEASURED 2026-12-12 against the stopped 5080 endpoint: the live summary
    printed `counter_resets 0` over two refused connections, because the sum
    over an empty set of samples is 0 and `%g`/`%d` render it as a reading. A
    reader testing `counter_resets == 0` for health was told the lane was clean
    by a window that looked at nothing.
    """
    return "UNMEASURED" if value is None else ("%g" % value)


def report_history(path: str, now: float | None = None,
                   interval: float = DEFAULT_INTERVAL) -> dict:
    """Everything a reader needs from a finished history, including its freshness."""
    records, problems = load_history(path)
    result = summarize(records)
    result.update(staleness(records, now=now, interval=interval))
    result["problems"] = problems
    result["path"] = path
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample vLLM metrics into history.")
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--out", default="vllm-metrics.jsonl")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL)
    parser.add_argument("--samples", type=int, default=0,
                        help="stop after N samples (0 = run until interrupted)")
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--read", metavar="PATH", default=None,
                        help="summarise an existing history file instead of "
                             "sampling; reports staleness and malformed lines")
    args = parser.parse_args(argv)

    if args.read is not None:
        result = report_history(args.read, interval=args.interval)
        print("  history: " + str(result["path"]))
        print("  samples %d, sampled %d, unreachable %d, counter_resets %s over %.0fs"
              % (result["samples"], result["sampled"], result["unreachable"],
                 _shown(result["counter_resets"]), result["window_seconds"]))
        print("  preemptions %s, requests %s, per-request %s"
              % (_shown(result["preemptions_in_window"]),
                 _shown(result["requests_in_window"]),
                 _shown(result["preemptions_per_request"])))
        for problem in result["problems"]:
            print("  PROBLEM " + problem)
        if result["stale"]:
            print("  STALE: " + str(result["stale_reason"]))
            return 1
        print("  fresh: last sample %.0fs ago" % result["last_sample_age_s"])
        return 0

    previous = None
    records: list[dict] = []
    started = time.time()
    index = 0
    try:
        while True:
            index += 1
            values, failure = sample_once(args.metrics_url, args.timeout)
            record = {"t": time.time(), "elapsed_s": round(time.time() - started, 1),
                      "i": index}
            if values is None:
                record.update({"status": "unreachable", "reason": failure})
            else:
                record.update({"status": "sampled", **diff(previous, values)})
                previous = values
            records.append(record)
            with open(args.out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            if record["status"] == "unreachable":
                print("  %5.1fs  UNREACHABLE (%s)" % (record["elapsed_s"], failure))
            elif record.get("counter_reset"):
                print("  %5.1fs  COUNTER RESET -- the server restarted between samples"
                      % record["elapsed_s"])
            elif record.get("counters_vanished"):
                # Deliberately not the line above: a series that stopped being
                # exported says nothing about whether the server restarted.
                print("  %5.1fs  SERIES DISAPPEARED (%s) -- not a restart; this "
                      "metric has no reading"
                      % (record["elapsed_s"],
                         ", ".join(record["counters_vanished"])))
            else:
                c = record["counters"]
                print("  %5.1fs  req+%-4.0f prompt+%-6.0f gen+%-6.0f preempt+%-3.0f running=%s"
                      % (record["elapsed_s"],
                         c.get("vllm:request_success_total", 0.0),
                         c.get("vllm:prompt_tokens_total", 0.0),
                         c.get("vllm:generation_tokens_total", 0.0),
                         c.get("vllm:num_preemptions_total", 0.0),
                         record["gauges"].get("vllm:num_requests_running")))

            if args.samples and index >= args.samples:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass

    result = summarize(records)
    print()
    print("  sampled %d, unreachable %d, counter_resets %s over %.0fs"
          % (result["sampled"], result["unreachable"],
             _shown(result["counter_resets"]), result["window_seconds"]))
    print("  preemptions in window %s, requests %s, per-request %s"
          % (_shown(result["preemptions_in_window"]),
             _shown(result["requests_in_window"]),
             _shown(result["preemptions_per_request"])))
    if not result["sampled"]:
        print("  UNMEASURED: %d sample(s) attempted and NONE read the endpoint, "
              "so the counters above were never observed -- this is not a clean "
              "window" % result["samples"])
    # A DECLARED STOP IS NOT AN OUTAGE. MEASURED 2026-12-13 on DESKTOP-V52NF2O:
    # with :8000 stopped by the owner's own words, this instrument printed
    #
    #     sampled 0, unreachable 2, counter_resets UNMEASURED over 4s
    #     2.0s UNREACHABLE (connection_refused)
    #
    # -- the identical reading a crashed daemon gives. The remedies are
    # opposite: one says start nothing, the other says restart the server.
    offline = _declared_offline(args.metrics_url)
    result["declared_offline"] = offline
    if offline and not result["sampled"]:
        print("  DECLARED OFFLINE (not a fault, do not restart): %s" % offline)
    elif offline:
        # Both facts at once: the host is excluded AND it answered.
        print("  [!] this endpoint is DECLARED OFFLINE yet %d sample(s) read "
              "it -- it was started against the exclusion: %s"
              % (result["sampled"], offline))
    with open(args.out, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"summary": result}) + "\n")
    # A LIVE RUN THAT SAMPLED NOTHING IS NOT A SUCCESSFUL RUN.
    #
    # This path used to `return 0` unconditionally, so a sampler that
    # observed ZERO successful reads -- endpoint refused, wrong port,
    # exporter missing -- exited 0, and any wrapper, cron job or CI step
    # reading 0 as "the lane is fine" was told the fleet was healthy
    # during an outage. MEASURED 2026-12-09 against a down 5080 in one
    # session: vllm_canary.py exited 1 while this tool exited 0, for the
    # SAME refused connection.
    #
    # The condition is `sampled == 0`, not `unreachable > 0`. A window
    # that read the endpoint and then lost it DID measure something, and
    # its summary already carries the split; only a run with no successful
    # read at all has nothing to report. This mirrors the `--read` path,
    # which already treats a history with no samples as unusable.
    # The exit code is the ONLY change: every printed line and the JSON
    # summary are byte-identical, so existing readers see what they saw.
    if result["samples"] and not result["sampled"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
