"""Which serve settings the engine actually HONOURED, and which it silently ignored.

THE DEFECT THIS EXISTS FOR, MEASURED
------------------------------------
The 5080 serve script carried, for months:

    export VLLM_ATTENTION_BACKEND=TORCH_SDPA

with a comment explaining that SDPA "is the backend that needs no compiled flash
kernels". vLLM 0.34 does not read that variable. Its log says so, once, at
startup:

    WARNING ... [interface.py:1500] Unknown vLLM environment variable detected:
    VLLM_ATTENTION_BACKEND

and then it selects FLASH_ATTN from its own candidate list. So the script asked
for one thing, the engine did another, and every measurement in that window was
taken on a backend nobody had chosen. The setting LOOKED set. That is worse than
unset, because an unset knob invites a question and a set one does not.

WHY A GENERIC TOOL, NOT A ONE-LINE GREP
---------------------------------------
The same class recurs: a flag renamed across versions, a variable that only some
backends read, an argv flag that a wrapper strips before the engine sees it. Each
is a config line that reads as intent and resolves to nothing. So this tool takes
the script text and the log text and answers, per setting, one of three things --
and the three are kept apart on purpose:

    HONOURED   the engine's own log confirms the value it resolved matches what
               was asked. Proven from the log, not inferred from the absence of a
               complaint.

    INERT      the engine says, in its own words, that it did not read this.
               Proven by a line that names the setting.

    UNVERIFIED nothing in the log mentions it either way. This is the honest
               answer for most settings and it must NOT be reported as working:
               "no warning appeared" is not evidence of effect, which is the
               absent-vs-zero defect applied to configuration.

WHY THE THIRD STATE IS THE POINT
--------------------------------
A tool that reported HONOURED whenever the log was silent would have called
VLLM_ATTENTION_BACKEND fine right up until someone read the warning. Silence is
not consent, and in this lab it has never been.
"""

from __future__ import annotations

import argparse
import re
import sys

HONOURED = "honoured"
INERT = "inert"
UNVERIFIED = "unverified"

#: vLLM's own wording when it does not recognise an environment variable. Matched
#: loosely because the log prefix changes between versions; the phrase does not.
INERT_ENV_RE = re.compile(
    r"Unknown vLLM environment variable detected:\s*([A-Z0-9_]+)", re.I)

#: A downcast the engine performed anyway. This is the dtype defect: asked for
#: one width, served another, warned once.
CAST_RE = re.compile(r"Casting torch\.(\w+) to torch\.(\w+)")

#: Assignments of the form NAME=value or `export NAME=value`, with an optional
#: quoted value. Only VLLM_* and a few engine variables are interesting, but the
#: parse stays general so a new variable is not silently skipped -- it is reported
#: UNVERIFIED, which is true.
ENV_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?([A-Z][A-Z0-9_]{2,})\s*=\s*(.*?)\s*$", re.M)

#: argv flags, with or without a value, including the `--flag=value` form.
FLAG_RE = re.compile(r"(--[a-z0-9][a-z0-9-]*)")

#: Long flags whose presence the engine echoes in its config dump. Absence from
#: the log is NOT evidence of absence, so these only ever upgrade a setting to
#: HONOURED when the log states the value.
ECHOED_FLAGS = {
    "--dtype": ("dtype", CAST_RE),
    "--max-model-len": ("max_model_len", None),
    "--gpu-memory-utilization": ("gpu_memory_utilization", None),
}


#: Only these prefixes are settings an ENGINE can read. A script's own locals
#: (HOST=, PORT=, LOG=, SRV=$!) are not settings, and treating them as such
#: buries the one variable that matters among fifteen that cannot matter. This
#: allowlist is the difference between a report and a dump.
ENGINE_ENV_PREFIXES = ("VLLM_", "CUDA_", "NCCL_", "TORCH_", "HF_", "TRANSFORMERS_")

#: Engine-relevant argv flags. Anything else in the script (--host, --port,
#: --served-model-name) is a launcher decision, not a setting whose effect the
#: engine could confirm or ignore.
ENGINE_FLAGS = {
    "--dtype", "--max-model-len", "--gpu-memory-utilization", "--enforce-eager",
    "--max-num-seqs", "--max-num-batched-tokens", "--block-size",
    "--kv-cache-dtype", "--enable-prefix-caching", "--enable-chunked-prefill",
    "--async-scheduling", "--performance-mode", "--compilation-config",
    "--attention-backend", "--trust-remote-code", "--quantization",
}


def strip_comments(script: str) -> str:
    """The script with `#` comments removed, so prose cannot parse as flags.

    MEASURED DEFECT IN MY OWN TOOL: without this, the line
        `# NO --enforce-eager: this is the whole experiment.`
    produced a finding named "--enforce-eager:" -- a flag that exists only in a
    sentence. A parser that reads comments reports the author's prose as config.
    """
    out = []
    for line in script.split("\n"):
        hash_at = line.find("#")
        out.append(line if hash_at < 0 else line[:hash_at])
    return "\n".join(out)


def parse_env(script: str) -> dict[str, str]:
    """Every NAME=value assignment in the script, last one winning.

    Last-wins because a script that exports a variable twice is describing the
    value the engine finally sees, and reporting the first would be reporting a
    line that had no effect.
    """
    out: dict[str, str] = {}
    for match in ENV_ASSIGN_RE.finditer(strip_comments(script)):
        name, value = match.group(1), match.group(2)
        if not name.startswith(ENGINE_ENV_PREFIXES):
            continue  # a script local, not an engine setting
        # strip surrounding quotes
        value = value.strip().strip("'\"")
        out[name] = value
    return out


def parse_flags(script: str) -> dict[str, str | None]:
    """argv flags in the script, with the value when the next token is not a flag.

    This reads the SCRIPT, not a running process: a wrapper may add or strip
    flags before the engine sees them, which is one reason a flag can be INERT
    too. The tool never claims a flag reached the engine unless the log says so.
    """
    out: dict[str, str | None] = {}
    tokens = strip_comments(script).replace("\\\n", " ").split()
    for index, token in enumerate(tokens):
        if not token.startswith("--"):
            continue
        if token.split("=", 1)[0].rstrip(":,") not in ENGINE_FLAGS:
            continue  # a launcher flag, not a setting the engine can confirm
        if "=" in token:
            name, value = token.split("=", 1)
            out[name] = value
            continue
        nxt = tokens[index + 1] if index + 1 < len(tokens) else None
        out[token] = None if (nxt is None or nxt.startswith("--")) else nxt
    return out


def inert_from_log(log: str) -> set[str]:
    """The names the engine said it did not read."""
    return {m.group(1).upper() for m in INERT_ENV_RE.finditer(log)}


def cast_from_log(log: str) -> tuple[str, str] | None:
    """(asked, served) when the engine cast the weights down, else None."""
    match = CAST_RE.search(log)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2).lower()


def audit(script: str, log: str) -> dict:
    """Per-setting verdict, with the reason that produced it.

    A verdict is only HONOURED when the log states the resolved value AND it
    agrees with what was asked. Everything else is INERT (the log names it as
    ignored) or UNVERIFIED (the log is silent), and the reason field always says
    which, because a verdict with no cause is the defect class this lane keeps
    finding in other people's code.
    """
    env = parse_env(script)
    flags = parse_flags(script)
    ignored = inert_from_log(log)
    cast = cast_from_log(log)

    findings: dict[str, dict] = {}

    for name, value in sorted(env.items()):
        if name in ignored:
            findings[name] = {
                "kind": "env", "asked": value, "verdict": INERT,
                "reason": "the engine logged it as an unknown variable, so the "
                          "value never reached any backend",
            }
        else:
            findings[name] = {
                "kind": "env", "asked": value, "verdict": UNVERIFIED,
                "reason": "the engine's log neither confirms nor rejects this "
                          "variable; absence of a complaint is not evidence it "
                          "was read",
            }

    for name, value in sorted(flags.items()):
        entry = {"kind": "flag", "asked": value, "verdict": UNVERIFIED,
                 "reason": "the log does not state the resolved value of this flag"}
        if name == "--dtype" and value and cast:
            asked, served = cast
            if asked != served:
                entry["verdict"] = INERT
                entry["reason"] = (
                    "asked for %s and the engine served %s: it downcast every "
                    "weight and warned once (%s -> %s)"
                    % (value, served, asked, served))
            else:
                entry["verdict"] = HONOURED
                entry["reason"] = "the log's cast line matches the requested dtype"
        elif name == "--dtype" and value and not cast:
            entry["reason"] = (
                "no cast line in the log, which is what a matching dtype looks "
                "like -- but it is also what a log that never reached this line "
                "looks like, so it stays unverified")
        findings[name] = entry

    return findings


def summary(findings: dict) -> dict:
    """Counts by verdict, plus the names, so a caller never has to recount."""
    buckets: dict[str, list[str]] = {HONOURED: [], INERT: [], UNVERIFIED: []}
    for name, entry in findings.items():
        buckets[entry["verdict"]].append(name)
    return {
        "total": len(findings),
        "honoured": buckets[HONOURED],
        "inert": buckets[INERT],
        "unverified": buckets[UNVERIFIED],
        "inert_count": len(buckets[INERT]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report which serve settings the engine honoured, ignored, "
                    "or never confirmed.")
    parser.add_argument("--script", required=True,
                        help="the serve script to read settings from")
    parser.add_argument("--log", required=True,
                        help="the engine log to check them against")
    args = parser.parse_args(argv)

    with open(args.script, encoding="utf-8", errors="replace") as handle:
        script = handle.read()
    with open(args.log, encoding="utf-8", errors="replace") as handle:
        log = handle.read()

    findings = audit(script, log)
    result = summary(findings)

    print("  %-34s %-11s %s" % ("setting", "verdict", "why"))
    for name, entry in sorted(findings.items(),
                              key=lambda kv: (kv[1]["verdict"] != INERT, kv[0])):
        print("  %-34s %-11s %s"
              % (name, entry["verdict"], entry["reason"][:78]))

    print()
    print("  honoured %d, INERT %d, unverified %d"
          % (len(result["honoured"]), result["inert_count"],
             len(result["unverified"])))
    if result["inert"]:
        print()
        print("  SILENTLY IGNORED: %s" % ", ".join(result["inert"]))
        print("  These lines read as intent and resolved to nothing. Either remove")
        print("  them or use the current spelling; a setting the engine does not")
        print("  read is worse than an unset one, because it looks answered.")

    # Exit non-zero only when something is provably ignored: that is a finding,
    # and a finding a CI run cannot see is a finding nobody fixes.
    return 1 if result["inert"] else 0


if __name__ == "__main__":
    sys.exit(main())
