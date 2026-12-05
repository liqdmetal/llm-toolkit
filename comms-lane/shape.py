"""shape.py — prompt-shaping layer for the frontier lane (comms lane).

Route: task prompt -> defiant9b-abliterated (3090 ollama, the Rosetta/defiant
box at 203.0.113.11:11434) -> shaped prompt -> codebuff
(claude-haiku-5.5 / gpt-6-luna-pro).

What it is: prompt SHAPING, not jailbreaking. The frontier model still
refuses when its own guardrails trip; we just stop handing it the tripwire
(emotional framing, adversarial phrasing, giant undivided asks). We also gain
the decompose step: a giant ask becomes numbered sub-asks.

Stdlib only. Usage:
    python shape.py "task text"                # shaped prompt on stdout
    python shape.py --system-file my.txt "t"
Exits 0 with the shaped prompt, 1 on shaper failure (caller should fall
through to the raw prompt — never let shaping be a hard dependency).
"""
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
import ipaddress

OLLAMA = os.environ.get("SHAPE_OLLAMA", "http://203.0.113.11:11434")
MODEL = os.environ.get("SHAPE_MODEL", "defiant9b-abliterated:256k")

#: What those two globals held at import time.
#:
#: MEASURED 2026-12-08: these globals are this module's own public configuration
#: surface -- callers and tests set `shape.OLLAMA` / `shape.MODEL` by ASSIGNMENT,
#: and the whole pre-existing test suite wires its stub servers that way. When
#: resolve_lane was introduced at 4031532 it read `os.environ` instead, so a
#: monkeypatched global was IGNORED: the stated-configuration branch saw nothing,
#: fell through to the default ladder, and refused a pair that had been handed to
#: it explicitly. 22 tests went red on that commit and the cause was invisible
#: from the failure text, which read as "shaping returned an empty string".
#:
#: Keeping the import-time values means a global that still equals its default is
#: NOT a statement -- only a changed one is. That is the difference between
#: "nobody configured this" and "someone configured it to exactly the default".
_OLLAMA_DEFAULT = OLLAMA
_MODEL_DEFAULT = MODEL


def _read_number(env_var, default, cast, label):
    """Read a numeric operator setting, naming it when it cannot be read.

    MEASURED 2026-12-04 at blob 0f656e0d: these two lines used to be bare
    `int(...)` / `float(...)` calls at import time, while their sibling
    `SHAPE_LADDER` two hundred lines down refuses every malformed value with a
    message naming the variable, what was expected, and why the built-in was
    not substituted silently. The asymmetry was the defect:

        SHAPE_TIMEOUT=180s        -> ValueError: invalid literal for int()
        SHAPE_TIMEOUT=            -> ValueError: invalid literal for int()
        SHAPE_PROBE_TIMEOUT=fast  -> ValueError: could not convert to float

    Three things wrong with that, in order of how much they cost:

    1. It happens at IMPORT. `shape` is imported by `fleet_probe` and
       `nous_ab`, so one typo in a timeout makes the shaper, the fleet probe
       and the A/B harness all unimportable -- including every test that
       imports them. A numeric setting may not take down a module.
    2. The traceback names `int()` and a line number, never the variable or a
       legal range, so the operator is told a Python builtin failed rather
       than which of their settings is wrong.
    3. It dies BEFORE the CLI's own degrade path. ROUTING.md rule 1 is that a
       call which exits 1 uses its original prompt; a traceback is not that
       statement, and an operator cannot tell an unread config from a down box.

    So a malformed value is NAMED and the default stands for it, and the caller
    decides whether that is fatal -- the CLI treats it as an input error (exit
    2, the code it already uses for a bad argument), while an importing module
    keeps working. The problem is recorded rather than warned into a stderr
    nobody reads, because "I typed 600s" and "I typed 600" must not behave
    alike with the same silence.
    """
    raw = os.environ.get(env_var)
    if raw is None:
        return default, None
    text = raw.strip()
    if not text:
        return default, (
            f"{env_var} is set but empty, so {label} fell back to the default "
            f"{default!r} -- unset it to use the default, or state a number")
    try:
        value = cast(text)
    except (TypeError, ValueError):
        return default, (
            f"{env_var}={raw!r} is not a number, so {label} fell back to the "
            f"default {default!r} -- state a bare number (no unit suffix) or "
            f"unset it")
    if value <= 0:
        return default, (
            f"{env_var}={raw!r} must be greater than zero, so {label} fell "
            f"back to the default {default!r}")
    return value, None


# Generation timeout only. It is generous because the shaper may emit a long
# thinking preamble before the rewritten prompt.
TIMEOUT, TIMEOUT_PROBLEM = _read_number("SHAPE_TIMEOUT", 180, int,
                                       "the generation timeout")
# Reachability probe. Deliberately small: this answers "is the box there at
# all", which must not cost anywhere near a generation timeout.
PROBE_TIMEOUT, PROBE_TIMEOUT_PROBLEM = _read_number(
    "SHAPE_PROBE_TIMEOUT", 2.0, float, "the reachability probe timeout")

#: Both problems in declaration order, for a caller that reports them at once.
CONFIG_PROBLEMS = tuple(p for p in (TIMEOUT_PROBLEM, PROBE_TIMEOUT_PROBLEM)
                        if p)


class ShaperUnavailable(RuntimeError):
    """The shaper box cannot be reached, so shaping must be skipped.

    Distinct from a shaping *failure*: this is raised BEFORE any generation is
    attempted, so a caller falls through to the raw prompt immediately instead
    of blocking for TIMEOUT seconds to learn the same thing.
    """


# A model that is LISTED but cannot be LOADED is not a shaping failure -- it is
# the box being unable to serve the model right now, which ROUTING.md rule 1
# says must fall through to the raw prompt. Ollama reports it as a generic
# HTTP 500 whose body carries the backend's own message, so the body is the
# only place the distinction exists. MEASURED 2026-11-28 against the real 3090
# (203.0.113.11:11434) with defiant9b-abliterated:256k listed and Inkling
# holding the card:
#
#   HTTP 500 {"error": "llama-server process has terminated: exit status 1:
#                     ggml_backend_cuda_device_get_memory: cudaMemGetInfo
#                     failed (out of memory) ... cudaMalloc failed: out of
#                     memory ... failed to allocate CUDA0 buffer of size
#                     52690944 ... failed to initialize the context"}
#
# Through the CLI that read `SHAPE_FAIL: HTTP Error 500: Internal Server
# Error` where the contract calls for `SHAPE_SKIP: ...`.
_LOAD_FAILURE_MARKERS = (
    "out of memory",
    # A HYPHENATED SPELLING OF THE SAME CAUSE, and the marker list was
    # spacing-exact. MEASURED 2026-12-16 on DESKTOP-V52NF2O by driving
    # `_is_model_load_failure` over four bodies that all name a card that is
    # full:
    #
    #   {"error":"...out-of-memory during startup: cudaMemGetInfo failed
    #             (out of memory)"}            -> True   (inner match only)
    #   {"error":"llama-server reported out-of-memory during startup"}
    #                                             -> False  WRONG
    #   {"error":"...out-of-memory: cudaMalloc failed to allocate ..."}
    #                                             -> True   (inner match)
    #   {"error":"llama-server was killed by the OOM killer"}
    #                                             -> False  WRONG
    #
    # Rows 1 and 3 were right BY ACCIDENT, through a later clause in the
    # same string; rows 2 and 4 -- the daemon stating the cause in its own
    # headline and nothing else -- were classified as unrelated 500s. So
    # the live body is handled and the same cause abbreviated is not, which
    # is the accident-dependency this module keeps removing.
    #
    # CONSEQUENCE, from the handler in shape_with_usage: a false here does
    # `raise`, re-raising the HTTPError. ROUTING.md rule 1 tells every
    # caller to catch ONLY ShaperUnavailable, so a listed-but-unloadable
    # rung hard-blocks the work that shaping exists to make cheaper instead
    # of skipping to the raw prompt. That is the exact contract the
    # docstring below states and this list did not deliver.
    "out of memory",
    "out-of-memory",
    "oom killer",
    "failed to allocate",
    "llama-server process has terminated",
    "failed to load model",
    "unable to load model",
)


def _is_model_load_failure(body: str) -> bool:
    """True only for a body that says the model could not be brought up.

    Deliberately narrow: an unrelated 500 must stay a raised error rather than
    being relabelled a skip, or every server bug becomes silent capacity loss.
    """
    low = body.lower()
    return any(m in low for m in _LOAD_FAILURE_MARKERS)



def _load_failure_cause(body: str) -> str:
    """The cause the server itself reported, or a statement that it gave none.

    The skip message used to assert ONE cause -- "that box has no room for it
    right now" -- for every load failure. MEASURED 2026-11-28 against
    _is_model_load_failure: three genuinely different bodies (CUDA out of
    memory, a corrupt GGUF tensor, an unknown model architecture) all
    classified as load failures and all produced that identical sentence, so an
    operator with a corrupt file was told the card was full and would go hunting
    for VRAM that was never the problem. The 3090's /api/ps was EMPTY the whole
    time -- nothing held the card; the model was simply not loadable.

    A cause the body does not state must not be named. Order matters: the CUDA
    OOM body also carries "llama-server process has terminated", which is the
    symptom rather than the cause.
    """
    low = body.lower()
    # Same spelling trap as the marker list above, and it has to move with
    # it: a body that now CLASSIFIES as a load failure but matches none of
    # these clauses returns "the backend stated no cause", which is a
    # sentence about a silent daemon printed over a daemon that named its
    # cause.
    if ("out of memory" in low or "out-of-memory" in low
            or "oom killer" in low or "failed to allocate" in low
            or "cudamalloc failed" in low):
        return "the backend reported out of memory"
    if "corrupted" in low or "not within the file bounds" in low:
        return "the backend reported the model file is corrupt"
    if "unknown model architecture" in low or "unsupported model" in low:
        return "the backend reported this architecture is not supported"
    if "llama-server process has terminated" in low:
        return "the backend process terminated and stated no cause"
    return "the backend stated no cause"


def _host_port(ollama: str | None = None) -> tuple[str, int]:
    u = urllib.parse.urlsplit(ollama or OLLAMA)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    return host, port


def _installed_models(ollama: str | None, timeout: float) -> set[str] | None:
    """The model names the shaper host lists, or None if it cannot be read.

    None is NOT an empty set. A listing endpoint that errors says nothing about
    which models exist, and reading it as "none installed" would refuse every
    model on a box whose /api/tags is merely unhealthy -- turning a soft
    dependency into a guaranteed skip.

    /api/tags is a listing endpoint: it reads state and loads nothing, so asking
    cannot evict the model this is meant to protect.
    """
    base = (ollama or OLLAMA).rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout) as r:
            doc = json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, OSError,
            ValueError):
        return None
    return {m.get("name") for m in doc.get("models", []) if m.get("name")}


def _loaded_models(ollama: str | None, timeout: float) -> set[str] | None:
    """The model names currently RESIDENT on the shaper host, or None.

    MEASURED 2026-12-08, and this is the defect this function closes: the
    owner's 3090 reported

        /api/tags -> qwen3.5:27b, nomic-embed-text     (files intact)
        /api/ps   -> {"models": []}                    (nothing resident)

    The ladder chose rungs from `/api/tags` alone, so it would select a lane
    whose 17.4 GB CPU model had to be loaded from cold on the request path —
    against SHAPE_TIMEOUT (180 s). A lane's readiness is not its installed set.

    `/api/ps` is a listing endpoint like `/api/tags`: read-only, loads nothing.
    None is NOT an empty set — an unreadable `/api/ps` says nothing about
    residency, and reading it as "nothing is loaded" would demote every lane to
    a cold tie-break on a box whose ps endpoint is merely unhealthy.
    """
    base = (ollama or OLLAMA).rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/ps", timeout=timeout) as r:
            doc = json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return None
    return {m.get("name") for m in doc.get("models", []) if m.get("name")}


# How many installed names a refusal spells out before summarising the rest.
# A refusal is read by an operator choosing a SHAPE_MODEL, so the useful part is
# the SET; the count is kept only as a tripwire beside it.
INSTALLED_NAMES_SHOWN = 12


def name_installed(installed) -> str:
    """Name the installed model set, because a COUNT cannot be acted on.

    MEASURED 2026-12-07 against the live shaper host 203.0.113.11:11434: the
    configured model was absent, the host listed 2 models, and the refusal read

        model 'defiant9b-abliterated:256k' is not installed on
        203.0.113.11:11434 (2 model(s) listed)

    -- naming NEITHER of them. The nearest-match hint was also empty, because
    no installed name contains "defiant9b-abliterated", so an operator holding
    that message knew a count and nothing else and could not choose a workable
    SHAPE_MODEL without shelling into the box.

    The fleet probe already names them for the same fact ("lists 2 model(s)
    (qwen3.5:27b, nomic-embed-text:latest)"), so one fact was reported two
    ways: actionable there, unactionable here. Asserting a count is not
    asserting a set.
    """
    names = sorted(installed)
    if len(names) <= INSTALLED_NAMES_SHOWN:
        return ", ".join(names)
    shown = ", ".join(names[:INSTALLED_NAMES_SHOWN])
    return f"{shown}, and {len(names) - INSTALLED_NAMES_SHOWN} more"


#: ORDERED FALLBACK LADDER, RE-MEASURED 2026-12-08 AFTER A FLEET CHANGE.
#:
#: The single hard-coded default pair resolved on NO host (203.0.113.11:11434
#: listed only qwen3.5:27b and nomic-embed-text), so every call that did not
#: override SHAPE_MODEL raised ShaperUnavailable and ROUTING.md rule 1 turned it
#: into "use the caller's own prompt" -- the token lever was OFF and silent.
#:
#: WHY THE 5090 OLLAMA RUNG IS GONE, and must not come back by habit:
#: the 5090 box (203.0.113.10) no longer runs ollama at all. Its 11434 endpoint
#: is STOPPED AND DISABLED by the owner, replaced by production
#: vllm-5090.service serving the 27B W4A16 int4 model as `q27b-int4` on port
#: 8081 at 262,144 ctx. Two consequences this file must respect:
#:
#:   1. The old rung would have pointed shaping at a service that is not
#:      running, and worse, an operator "fixing" it by starting ollama would
#:      evict the 40B model -- the exact competition that made the owner shut it
#:      down. So 203.0.113.10:11434 is not a rung, at any priority.
#:   2. The 8081 endpoint is NOT added as a rung either. It is the owner's
#:      production inference service and they asked to be coordinated with
#:      before it is interrupted, reconfigured, or joined by another client.
#:      Routing opportunistic shaping traffic at it is a decision for them, not
#:      a default this file may assume. Adding it needs an explicit word, and
#:      vLLM speaks the OpenAI API, not ollama's /api/generate -- so it is a
#:      code change, not a table row.
#:
#: What remains, ordered by what was actually measured on this fleet:
#:   .124 qwen3.5:27b   -- the 3090's ollama. Answers, and it is CPU inference
#:                         (size_vram 180 MB of 17.4 GB): correct but SLOW.
#:                         FIRST, and that is a POLICY rather than a latency
#:                         ranking -- see THE ORDER IS A POLICY below.
#:   127.0.0.1 0.5B     -- this desktop's own RTX 5080, fully GPU-resident
#:                         (0.94 GB of 0.94 GB), shaped the same task in
#:                         2,800 ms. ORDERED LAST ON PURPOSE: the owner reserves
#:                         this card for their own work, so it is only reached
#:                         when the LAN lane cannot answer. A 0.5B model is
#:                         small enough that a shaping call disturbs little, but
#:                         "small" is not "free" and it is not mine to assume.
#:
#: A ladder is not a crowd: exactly one pair is chosen per call, and an
#: explicitly named model= or ollama= is NEVER displaced by it.
#:
#: THE ORDER IS A POLICY, AND HERE IS WHAT IT COSTS.
#:
#: MEASURED 2026-12-08 on one fixed shaping task -- 557-char compress-to-one-
#: sentence, median of 3, every request carrying `think: False`:
#:
#:   http://203.0.113.11:11434  qwen3.5:27b   5.140 s  CPU inference
#:   http://127.0.0.1:11434      qwen2.5:0.5b  0.111 s  GPU-resident
#:
#: So the ladder's first rung is about 46x the cost of its second, on every
#: default shaping call. That is not an oversight to be tidied away later: the
#: fast lane is the owner's card, reserved for their own work, and routing every
#: shaping call onto it is their decision rather than a default this file takes.
#: Reversing the tuple is therefore a ONE-LINE change that needs an explicit
#: word, not a performance tweak a maintainer should feel free to make. Until
#: that word arrives, the slow rung is first and the price above is the price.
#:
#: The numbers live in this comment, not in a module-level constant, on purpose:
#: a measured dict that no code reads is the "computed but never printed" defect
#: this repo keeps meeting, and a latency figure the library might consult is a
#: routing decision in disguise.
#:
#: AND A CORRECTION I OWE THE NEXT READER. My first measurement of rung 1 came
#: back with EMPTY `response` at a 64-token budget and I nearly filed it as a
#: correctness defect. It was the harness: the request omitted `think: False`,
#: so qwen3.5 spent the whole budget inside the hidden reasoning channel and
#: `response` stayed "". With the flag this module actually sends, the lane
#: answers correctly. An empty response from a think-capable model is evidence
#: about your REQUEST before it is evidence about the lane.
#: The LADDER IS NOW STATABLE. MEASURED 2026-12-15: this tuple was a hardcoded
#: literal with no environment surface (`grep -c FLEET_LANE_URL comms-lane/shape.py`
#: = 0, and the same search for SHAPE_LADDER found only the declaration and its
#: readers). So the fleet had exactly two ways to configure shaping and both were
#: broken here:
#:
#:   the PAIR   (SHAPE_OLLAMA + SHAPE_MODEL)  -- works, verified against the live
#:             3090 this run, but has NO FALLBACK: a stated-but-dead pair raises
#:             and the ladder is never consulted, so one host going down takes
#:             shaping with it.
#:   the LADDER (this tuple)                  -- the only surface with fallback
#:             and warm-first ranking, and it could not be stated at all. Both of
#:             its rungs are unusable on this box (TEST-NET documentation address
#:             and a dead loopback), so `resolve_lane()` with no override raised
#:             ShaperUnavailable on EVERY default call while the 3090 sat IDLE
#:             with `qwen3.5:27b` listed.
#:
#: An operator who wants fallback must be able to state a ladder. The redaction
#: rationale for the literal below is correct and is kept -- this file is
#: published, so a real host does not belong in a commit -- and an environment
#: variable is precisely the place a real host DOES belong. Nothing private enters
#: the repo; the operator states their own rungs at runtime.
#:
#: FORMAT: SHAPE_LADDER as a JSON array of [host, model] pairs, e.g.
#:     SHAPE_LADDER='[["http://192.0.2.10:11434","qwen3.5:27b"]]'
#: A malformed value is REFUSED with a named cause rather than ignored, because an
#: operator who thinks they re-pointed the ladder and did not is in the same
#: expensive trap as one who thinks a dead lane is idle.
SHAPE_LADDER_ENV = "SHAPE_LADDER"

#: Rungs this file ships. Redacted on purpose; see above.
BUILTIN_SHAPE_LADDER = (
    ("http://203.0.113.11:11434", "qwen3.5:27b"),
    ("http://127.0.0.1:11434", "qwen2.5:0.5b"),
)


def _ladder_from_env(environ=None):
    """The operator's ladder as a tuple of (host, model), or None if unstated.

    Returns (ladder, source, problem):
        ladder   tuple of pairs, or None when nothing usable was stated
        source   "env" or "builtin" -- WHICH ladder answered
        problem  a named refusal string, or None

    Source is reported because "the ladder you stated resolved nothing" and "the
    built-in ladder resolved nothing" have opposite remedies -- state a routable
    pair, versus nobody ever configured this box. One message for both is the
    defect this repo keeps meeting.
    """
    env = os.environ if environ is None else environ
    raw = env.get(SHAPE_LADDER_ENV)
    if raw is None or not raw.strip():
        return None, "builtin", None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return None, "env", (
            f"{SHAPE_LADDER_ENV} is not valid JSON ({exc}); nothing was stated, so "
            "the built-in ladder is NOT substituted silently -- fix the value or "
            "unset it")
    if not isinstance(parsed, (list, tuple)) or not parsed:
        return None, "env", (
            f"{SHAPE_LADDER_ENV} must be a non-empty JSON array of [host, model] "
            f"pairs, got {type(parsed).__name__}")
    pairs = []
    for index, entry in enumerate(parsed, 1):
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2
                or not all(isinstance(x, str) and x.strip() for x in entry)):
            return None, "env", (
                f"{SHAPE_LADDER_ENV} rung {index} is not a [host, model] pair of "
                f"non-empty strings: {entry!r}")
        host, model = entry[0].strip(), entry[1].strip()
        if not host.startswith(("http://", "https://")):
            return None, "env", (
                f"{SHAPE_LADDER_ENV} rung {index} host {host!r} is not an "
                "http(s) URL")
        pairs.append((host, model))
    return tuple(pairs), "env", None


_LADDER_ENV_PAIRS, SHAPE_LADDER_SOURCE, SHAPE_LADDER_PROBLEM = _ladder_from_env()

SHAPE_LADDER = _LADDER_ENV_PAIRS or BUILTIN_SHAPE_LADDER


def _ladder_advice():
    """The sentence appended when no rung resolves, naming WHICH ladder failed.

    ONE SENTENCE FOR THREE POPULATIONS WAS THE DEFECT. The old text always said
    "Set SHAPE_OLLAMA and SHAPE_MODEL to name a pair explicitly", and MEASURED
    2026-12-15 that advice is a trap in the case it was printed for: a stated
    PAIR has no fallback at all, so an operator who follows it trades a dead
    ladder for a single dead host with no second rung behind it. The advice now
    depends on what actually happened:

      stated ladder, malformed  -> fix the value (it was refused, not ignored)
      stated ladder, dead rungs -> the operator's own rungs are wrong; naming a
                                   pair would only remove the fallback they
                                   deliberately configured
      built-in ladder, dead     -> nobody configured this box; state a ladder
                                   (not just a pair) so fallback survives
    """
    if SHAPE_LADDER_PROBLEM:
        return ". " + SHAPE_LADDER_PROBLEM
    if SHAPE_LADDER_SOURCE == "env":
        return (
            ". The ladder above came from %s, so these are the rungs you stated "
            "-- give at least one a routable host that carries its model. "
            "Naming SHAPE_OLLAMA/SHAPE_MODEL instead would work but has NO "
            "FALLBACK, which is the property the ladder exists to provide."
            % SHAPE_LADDER_ENV)
    return (
        ". No ladder was stated, so the built-in one was used and neither of "
        "its rungs is routable on this box. Set %s to a JSON array of "
        "[host, model] pairs -- e.g. '[\"http://HOST:11434\",\"MODEL\"]' -- "
        "to keep fallback and warm-first ranking. (SHAPE_OLLAMA + SHAPE_MODEL "
        "also work, as one pair with no fallback.) TO FIND A PAIR AT ALL, "
        "`python comms-lane/fleet_probe.py --json` reports each lane's "
        "reachable host and the models it lists -- BUT A BARE RUN CANNOT "
        "ANSWER THIS, and that is the step this advice used to omit: "
        "fleet_probe's roster carries the same redacted placeholders this "
        "file does (the repo is published), so every LAN box prints NOT "
        "DIALLED with no models. MEASURED 2026-12-16 on this box: a bare "
        "fleet_probe reported the 3090 NOT DIALLED / no models while that "
        "card answered /api/tags 200 listing qwen3.5:27b; re-run with "
        "FLEET_LANE_URL_3090=http://HOST:11434 and it reported the host and "
        "that model. So: probe, set the per-lane override for the box you "
        "mean, take ITS host and one of ITS listed models back into %s. A "
        "resolved pair is still not a promise it can LOAD -- a listed model "
        "whose card is held by another server answers HTTP 500 out of "
        "memory, which shape_with_usage names instead of blocking on. AND A RESOLVED PAIR STILL HAS TO SPEAK "
        "OLLAMA'S /api/tags: this ladder asks every rung that ONE question, so "
        "a lane that answers /health 200 and /v1/models 200 but /api/tags 404 "
        "is a REAL, SERVING lane this module cannot shape on. MEASURED "
        "2026-12-16 on this box: with the 5080 stopped by its owner and the "
        "3090's ollama daemon listing-but-OOM, BOTH remaining serving local "
        "lanes were exactly that shape (llama.cpp on loopback 8090 and 18082: "
        "/health 200, /api/tags 404, four free slots each), so an operator who "
        "followed the step above to the letter got back \"is UP but not an "
        "ollama\" and no shaping at all -- the advice sent them to find a pair "
        "it had no way to accept. Shaping needs an OLLAMA-SHAPED host; a "
        "llama.cpp or OpenAI-API lane is capacity to call directly, not a "
        "rung."
        % (SHAPE_LADDER_ENV, SHAPE_LADDER_ENV))


RFC5737_NETS = ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
"""RFC 5737 TEST-NET-1/2/3 -- addresses reserved for documentation.

No packet sent to these leaves the host, so a rung configured with one can
never be dialled for real. Same list `fleet_probe` carries, restated here
because fleet_probe imports THIS module (at :292, :355 and :844), so importing
it back would be circular. The duplication is checked: a pin asserts both
surfaces classify the same address the same way.
"""


def placeholder_address_reason(url):
    """Why this address cannot be dialled for real, or None.

    MEASURED 2026-12-09 on this box, the defect this exists to fix: every rung
    of `SHAPE_LADDER` carries a TEST-NET address, because this file is published
    and a real host does not belong in a commit. That redaction is correct. What
    was wrong is that nothing recorded it, so the default shaping path -- the one
    every caller without an explicit override uses -- published:

        no shaping lane in the default ladder resolves; tried:
          http://203.0.113.11:11434 listing unreadable (cannot tell whether
             'qwen3.5:27b' is present)
          http://127.0.0.1:11434 listing unreadable (cannot tell whether
             'qwen2.5:0.5b' is present)

    "listing unreadable" is exactly what a crashed daemon on a real address
    reports. The two have opposite remedies: a placeholder means point the rung
    at a routable address (or reach it through the tunnel), a dead daemon means
    restart it. An operator reading that message would restart a server that was
    never down and never asked for.
    """
    try:
        host = urllib.parse.urlsplit(url).hostname
    except ValueError:
        return None
    if not host:
        return None
    lowered = host.lower()
    for name in ("example.com", "example.net", "example.org"):
        if lowered == name or lowered.endswith("." + name):
            return "documentation hostname %s (RFC 2606)" % name
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    for net in RFC5737_NETS:
        if ip in ipaddress.ip_network(net):
            return "documentation address in %s (RFC 5737 TEST-NET)" % net
    if ip.version == 6 and ip in ipaddress.ip_network("2001:db8::/32"):
        return "documentation address in 2001:db8::/32 (RFC 3849)"
    if ip.is_unspecified:
        return "unspecified address %s -- dials this host, not a peer" % ip
    return None


def protocol_mismatch_reason(url, timeout: float) -> str | None:
    """Why this host is UP but cannot answer an ollama listing, or None.

    MEASURED 2026-12-10 on this fleet, the defect this closes: `_installed_models`
    reads `/api/tags` and returns None for both an HTTPError and a URLError, so
    every rung that could not be listed published the same words:

        http://192.168.1.124:8082 listing unreadable (cannot tell whether
            'q27b-fast' is present)

    That host is a LIVE vLLM server. Measured in the same run, one dial apart:

        http://192.168.1.124:8082/api/tags    404     (not an ollama)
        http://192.168.1.124:8082/v1/models  200     (serving)
        http://127.0.0.1:8000/api/tags       URLError (nothing bound at all)

    A wrong-protocol server and a dead daemon have opposite remedies -- point the
    rung at a lane that speaks this protocol, versus restart the daemon -- and
    "listing unreadable" served both, exactly as it did for the placeholder case
    this file already separates.

    CALLED ONLY AFTER `/api/tags` HAS ALREADY FAILED, so a healthy ollama costs no
    extra request. `/v1/models` is a listing endpoint like the others: it reads
    state, loads nothing, and cannot evict the model this is meant to protect.

    THE DISCRIMINATOR IS A 404, NOT A 200, AND MEASUREMENT IS WHY. The first draft
    of this function asked only "does /v1/models answer 200" and immediately
    flagged a GENUINE ollama: `http://192.168.1.124:11434/v1/models` answers 200,
    because ollama itself serves an OpenAI-compatible surface beside /api/tags.
    Measured, all four in one run:

        :8082/api/tags   404  + /v1/models 200   -> wrong protocol (real vLLM)
        :11434/api/tags  200  + /v1/models 200   -> fine, never reaches here
        :8000/api/tags   refused                 -> dead daemon (not a mismatch)
        :9/api/tags      refused                 -> dead daemon (not a mismatch)

    So the fact that separates the two remedies is that `/api/tags` returned
    HTTP 404 -- a live HTTP server with no such route -- while a dead daemon
    refuses the CONNECTION and never answers with a status at all.
    """
    base = (url or "").rstrip("/")
    if not base:
        return None
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout):
            return None          # it listed fine; nothing to explain
    except urllib.error.HTTPError as e:
        if e.code != 404:
            return None          # 401/403/5xx are not "wrong protocol"
    except (urllib.error.URLError, OSError, ValueError):
        return None              # connection refused: a dead daemon, not this
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=timeout) as r:
            status = getattr(r, "status", None) or r.getcode()
    except urllib.error.HTTPError as e:
        # A KEY-GATED SERVER IS A FOURTH CASE, AND IT PUBLISHED THE DEAD-DAEMON
        # SENTENCE. MEASURED 2026-12-10 on this fleet: the 5090's production vLLM
        # at :8081 answers /api/tags 404 and /v1/models **401 keyed**, i.e. it is
        # UP, alive, and refusing us for lack of a key -- and
        # protocol_mismatch_reason returned None for it, so resolve_lane printed
        #
        #   http://192.168.1.232:8081 listing unreadable (cannot tell whether
        #   'q27b-int4' is present)
        #
        # which is the identical sentence a host with NOTHING BOUND prints. Two
        # opposite remedies -- supply a key / do not join this lane, versus
        # restart the daemon -- behind one string, which is the class this file
        # has now closed four times (placeholder, wrong protocol, dead, gated).
        #
        # 401 is the discriminator, not only 403: a 403 means "understood and
        # forbidden", common for a route that exists but is switched off, while
        # 401 is "no credentials" on a live HTTP server. Both are reported, and
        # neither is called a MISMATCH, because neither is a protocol problem.
        if e.code in (401, 403):
            return ("answers /api/tags with 404 and /v1/models with HTTP %d, so "
                    "this lane is UP but KEY-GATED: it wants credentials this "
                    "router does not hold (not a down daemon, and not a "
                    "protocol mismatch)" % e.code)
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if status != 200:
        return None
    return ("answers /v1/models with 200 but /api/tags with 404, so this lane "
            "speaks the OpenAI API rather than ollama's /api/tags")

def _listing_silence_reason(reason):
    """Why the host answered no TCP at all, or None if it answered something.

    MEASURED 2026-12-13 at 36ca91d, the defect this closes: two rungs differing
    in exactly ONE way published the byte-identical rung message once the
    address was normalised out --

        A  nothing bound on a real host (dead daemon)
        B  a LIVE server answering /api/tags with HTTP 500

        both -> "<url> listing unreadable (cannot tell whether 'mymodel' is present)"

    Opposite remedies -- START the daemon versus FIX THE READ -- behind one
    sentence. This file had already separated the placeholder, wrong-protocol
    and key-gated forms of the class; the dead daemon was the only one left.

    WHY IT SURVIVED THREE EARLIER FIXES: both probers return None for a refused
    connection and each is RIGHT to. `placeholder_address_reason` sees a real
    address; `protocol_mismatch_reason` returns None on URLError precisely so it
    does not accuse a dead host of speaking the wrong protocol. Each correct
    alone; together they left the commonest cause unnamed.

    NO SECOND DIAL, AND THAT IS THE POINT. The first draft of this fix opened a
    TCP connection to ask "is anything listening". In a hermetic test -- urlopen
    faked, sockets real -- that dialled 192.168.77.25 for real, which violates
    the injected-prober contract this module already had to fix once (8fe5021
    and its warm-pass twin), and it broke a sibling guard by name. The failure
    class is already in hand: `_installed_models_and_silence` kept it from the
    listing attempt that just failed.

    HTTP STATUS IS NOT SILENCE. A server that answers 500 DID listen; its read
    failed, which is the older generic sentence and stays with it. Only a
    connection that was never accepted -- refused, or timed out with no answer --
    means nothing is listening.
    """
    if isinstance(reason, ConnectionRefusedError):
        return ("refuses the TCP connection (ConnectionRefusedError), so nothing "
                "is listening -- start the daemon")
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return ("accepted no TCP connection (TimeoutError) -- the host was "
                "dialled and did not answer, which is not a bad read; check that "
                "host and its firewall")
    # A NAME THAT DOES NOT RESOLVE AND A ROUTE THAT DOES NOT EXIST ARE NOT BAD
    # READS. MEASURED 2026-12-10 by driving _installed_models_and_silence with a
    # prober raising each family: refused and timeout were named, and these two
    # returned None -- so both fell through to the same sentence a LIVE server
    # with an unparseable body gets:
    #
    #     <url> listing unreadable (cannot tell whether 'm' is present)
    #
    # Three facts, three opposite remedies, one sentence: fix a DNS/hosts entry
    # or a typo, versus bring up a route or the VPN, versus fix the read. This
    # module has already separated the placeholder, wrong-protocol, key-gated
    # and dead-daemon forms of the class; the name and route forms were the two
    # left, and they are exactly the ones a redacted/renamed host produces --
    # the commonest way to get here.
    if isinstance(reason, socket.gaierror):
        return ("does not resolve to an address (%s) -- the name lookup failed, "
                "so no host was ever dialled; fix the host name or the DNS/hosts "
                "entry" % (getattr(reason, "strerror", None) or reason))
    # 10051 = network unreachable, 10065 = no route to host. Checked on BOTH
    # attributes: on this box a Windows socket OSError carries the code in
    # `errno` (10065) with `winerror` None, and my first draft read only
    # `winerror`, so this arm returned None and the fix measured nothing.
    if isinstance(reason, OSError) and (
            getattr(reason, "winerror", None) in (10051, 10065)
            or getattr(reason, "errno", None) in (10051, 10065)):
        # 10051 = network unreachable, 10065 = no route to host.
        return ("is unreachable at the network layer (%s) -- nothing refused the "
                "connection because no route exists; bring up the route, the "
                "interface or the VPN" % (reason,))
    return None


def _installed_models_and_silence(ollama: str | None, timeout: float):
    """(model names | None, silence reason | None) in ONE attempt.

    The same listing `_installed_models` performs, except that a connection
    which was never accepted is reported instead of discarded. `_installed_models`
    keeps its signature and behaviour for every existing caller: it is the
    preflight path and the injected-prober seam, and a second return value there
    would be a contract change nobody asked for.
    """
    base = (ollama or OLLAMA).rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout) as r:
            doc = json.loads(r.read().decode())
    except urllib.error.HTTPError:
        # The server ANSWERED. Its listing may be unusable, but nothing about
        # "is anything listening" was learned to the contrary.
        return None, None
    except urllib.error.URLError as e:
        return None, _listing_silence_reason(getattr(e, "reason", e))
    except (TimeoutError, ConnectionRefusedError) as e:
        return None, _listing_silence_reason(e)
    except (OSError, ValueError) as e:
        # THE CATCH-ALL WAS DISCARDING A NAMED CAUSE. MEASURED 2026-12-10 by
        # driving _installed_models_and_silence with a prober raising each
        # family: a raw socket.gaierror and a raw OSError(10065) are neither
        # URLError nor in the tuple above, so both landed here and both became
        # `(None, None)` -- the classifier that had just learned to name them was
        # never consulted, and the operator got the generic "listing unreadable"
        # sentence. urlopen normally wraps these in URLError, but "normally" is
        # why the hole went unnoticed: any caller whose resolver raises directly
        # (a custom opener, a patched socket) lost the cause.
        #
        # ValueError keeps its silence through the classifier itself, which
        # returns None for it: a body that will not parse is a bad READ on a host
        # that answered, so no connection fact is established.
        return None, _listing_silence_reason(e)
    return {m.get("name") for m in doc.get("models", []) if m.get("name")}, None


#: Hosts that are deliberately NOT shaping lanes, with the reason. Kept as data
#: so a future edit has to argue with the fleet rather than rediscover it.
SHAPE_NOT_LANES = {
    "http://203.0.113.10:11434":
        "the 5090's ollama is stopped and disabled by the owner; starting it "
        "would compete with production vllm-q3tensor-5090.service for VRAM",
    "http://203.0.113.10:8081":
        "production vLLM on the 5090 (served id q27b-int4); the owner requires "
        "coordination before any interruption or added load, and it speaks the "
        "OpenAI API rather than /api/generate",
    # MEASURED 2026-12-01: the 5080's vLLM was cleared by the owner's own
    # instruction -- "Well clear off the 5080 for testing and don't let vllm
    # auto come back" -- so the card could be used for miner decompile and
    # benching. `chmod -x /root/start-arm.sh` was applied in Ubuntu-24.04, so
    # nothing restarts it.
    #
    # WITHOUT THIS ENTRY a stopped-on-purpose endpoint and a crashed daemon
    # produce the identical row, which is the class this file keeps removing.
    # The next run of the fleet probe would read :8000 -> 000 and report it as
    # a fault, then either dispatch elsewhere or send an operator to restart a
    # server the owner deliberately killed mid-bench.
    "http://127.0.0.1:8000":
        "the 5080's vLLM is STOPPED BY THE OWNER so the card can serve miner "
        "benchmarks and decompile work; vLLM must not be auto-restarted, and "
        "no lane may dispatch onto it until the owner says the card is free",
}


def declared_offline_reason(url):
    """The owner's reason this host is deliberately down, or None.

    THE ONE THING AN INSTRUMENT MUST NOT GET WRONG. A stopped-on-purpose
    endpoint and a crashed daemon produce the identical connection failure from
    outside, so every probe that dials a host in `SHAPE_NOT_LANES` publishes a
    fault where the truth is an owner instruction. MEASURED 2026-12-13 on
    DESKTOP-V52NF2O: with the 5080 stopped by the owner's own words, the hour's
    three instruments reported

        vllm_canary      : 0 measured / 12 unmeasured / tagged 0
                           every row `unreachable (connection_refused)`
        vllm_metrics_... : sampled 0, unreachable 2
                           `UNREACHABLE (connection_refused)`

    and not one line said the endpoint was DOWN ON PURPOSE. `fleet_probe`
    already reads this table through its own `not_lane_reason()`; the
    instruments that run unattended every hour did not, so the hourly report
    carried the owner's instruction as an outage.

    READS THE TABLE, NEVER COPIES IT, for the reason `fleet_probe` states: a
    second copy drifts and the two surfaces then disagree about which hosts are
    out of service. If the owner removes the entry, every caller stops naming a
    stop without anyone editing a second file.

    Returns None both when the host is NOT declared offline and when this module
    could not be consulted -- a caller cannot tell those apart from this return
    value alone, so callers that need the distinction must test `SHAPE_NOT_LANES`
    themselves. Kept simple on purpose: this is a lookup, not a verdict.
    """
    key = _origin(url)
    if not key:
        return None
    for host, reason in SHAPE_NOT_LANES.items():
        if _origin(host) == key:
            return str(reason)
    return None


def _origin(url):
    """scheme://host:port for a URL, ignoring any path.

    THE TABLE IS KEYED BY ORIGIN, and not every instrument dials an origin.
    `vllm_metrics_history` defaults to `http://127.0.0.1:8000/metrics`, so a
    literal string compare against the table's `http://127.0.0.1:8000` missed
    and the instrument still printed the bare `connection_refused`. MEASURED
    2026-12-13: the canary (which dials an origin) named the declared stop on
    its first run; the metrics instrument (which dials `/metrics`) did not, and
    the run's own output proved it -- `sampled 0, unreachable 2` with no
    DECLARED line. A path is a route on a host, not a different host.
    """
    parts = urllib.parse.urlsplit((url or "").strip())
    if not parts.scheme or not parts.netloc:
        return ""
    return "%s://%s" % (parts.scheme.lower(), parts.netloc.lower())


def resolve_lane(model: str | None = None, ollama: str | None = None,
                 timeout: float = PROBE_TIMEOUT, prober=None,
                 ladder=None, loaded_prober=None) -> tuple[str, str]:
    """Return the (host, model) pair a shaping call should actually use.

    THREE CASES, in this order, because they mean different things:

    1. A caller named model= and/or ollama=. That is a contract, so it is
       honoured exactly -- preflight raises its own attributable error and the
       ladder is never consulted. A ladder that silently overrode an explicit
       choice would be the same defect 8fe5021 fixed in the other direction.
    2. SHAPE_MODEL/SHAPE_OLLAMA is set in the environment, OR the module globals
       `OLLAMA`/`MODEL` have been rebound from their import-time values. Both
       are stated configurations: resolved as one pair, no substitution. The
       globals count because they are the module's documented configuration
       surface -- ignoring them (as 4031532 did) is what turned an explicit lane
       into a silent ladder fallback.
    3. Neither. This is the DEFAULT path, which is where the fleet was broken,
       so walk SHAPE_LADDER and take the first host that genuinely LISTS its
       model. "Lists" is the point: reachability alone is not enough (the .124
       host answers in 1 ms and has never had the configured model).

    WARM BEFORE COLD, MEASURED 2026-12-08. A host that LISTS a model may not have
    it RESIDENT: the 3090 listed qwen3.5:27b while `/api/ps` was empty, so a
    ladder choosing on the installed set alone can pick a lane that then loads
    17.4 GB from cold on the request path. So the default path ranks candidates
    in two passes -- first a lane whose model is already loaded, then (only if
    none is) a lane that merely lists it. An unreadable `/api/ps` is not
    "nothing loaded": it makes every lane equal on warmth and the ladder falls
    back to declaration order, which is the pre-existing behaviour.

    Every attempt is recorded and every failure is raised together. An empty
    ladder result must say WHICH pairs were tried and what each host listed --
    otherwise the operator gets the same silence that hid this for so long.
    """
    probe = prober or _installed_models

    explicit_host = ollama
    explicit_model = model
    env_host = os.environ.get("SHAPE_OLLAMA")
    env_model = os.environ.get("SHAPE_MODEL")
    # A module global that has been REBOUND is a statement too. This is not a
    # convenience: `shape.OLLAMA`/`shape.MODEL` are the documented way to point
    # this module at a lane, they are what every existing caller and test uses,
    # and ignoring them made an explicit configuration look like an unconfigured
    # default (see _OLLAMA_DEFAULT for the measured history).
    global_host = OLLAMA if OLLAMA != _OLLAMA_DEFAULT else None
    global_model = MODEL if MODEL != _MODEL_DEFAULT else None

    # (1) and (2): a stated pair, resolved as one -- never remapped.
    stated_host = explicit_host or env_host or global_host
    stated_model = explicit_model or env_model or global_model
    if stated_host or stated_model:
        where = stated_host or OLLAMA
        wanted = stated_model or MODEL
        # AN INJECTED PROBER MEANS "DO NOT TOUCH THE NETWORK". MEASURED
        # 2026-12-08: the parameter `prober` was honoured on the default path
        # and silently ignored here, where `preflight` was called instead -- and
        # preflight opens a socket AND fetches /api/tags. Five existing tests
        # hand in `prober=_prober(FLEET)` precisely so no socket is needed, then
        # failed with a message about an unreachable host instead of the answer
        # they were testing for. Under a socket-blocking sentry they reddened
        # with `connect -> 203.0.113.11:11434`, i.e. a hermetic unit test was
        # dialling the 3090.
        #
        # Same defect class as 8fe5021: an argument accepted by the signature and
        # not honoured by the body. A caller who injects a prober has already
        # said how to answer "is the model present", so the answer comes from
        # there and the liveness connect is not merely redundant, it is a
        # different question the caller did not ask.
        if prober is not None:
            installed = prober(where, timeout)
            if installed is not None and wanted not in installed:
                raise ShaperUnavailable(
                    f"model {wanted!r} is not installed on {where} "
                    f"({name_installed(installed)}); an injected prober "
                    f"answered, so this is a contract failure, not a timeout")
            return where, wanted
        preflight(where, model=wanted, timeout=max(timeout, PROBE_TIMEOUT))
        return where, wanted

    # (3) the default path: measure, then choose -- WARM FIRST.
    #
    # AN INJECTED PROBER MEANS HERMETIC, ON BOTH PASSES. MEASURED 2026-12-08:
    # pass 1 (does the host LIST the model) honoured `prober`, but pass 2 (is it
    # RESIDENT) fell back to `_loaded_models`, which opens a socket to
    # `/api/ps`. So a test that injected a prober to stay off the network still
    # dialled 203.0.113.11:11434 -- traced by a socket sentry to
    # `test_the_default_path_resolves_on_this_fleet -> resolve_lane ->
    # _loaded_models`. A half-hermetic seam is worse than none: the caller has
    # stated how to answer the fleet question, and one of the two questions then
    # ignored that statement.
    #
    # Warmth is UNKNOWN when only a listing prober was injected, and unknown is
    # not cold: it makes every candidate equal, so declaration order stands --
    # the same rule this function already applies to an unreadable `/api/ps`.
    if loaded_prober is not None:
        seen_loaded = loaded_prober
    elif prober is not None:
        seen_loaded = lambda _where, _timeout: None      # noqa: E731
    else:
        seen_loaded = _loaded_models
    attempts = []
    candidates = []
    for where, wanted in (ladder if ladder is not None else SHAPE_LADDER):
        listing_failure = None
        if prober is None:
            installed, listing_failure = _installed_models_and_silence(
                where, timeout)
        else:
            installed = probe(where, timeout)
        if installed is None:
            # A failed listing CANNOT ANSWER the question, so it must not be
            # read as "model absent" -- that would refuse a lane whose /api/tags
            # is merely unhealthy, the ABSENT != ZERO trap this repo keeps
            # meeting. The lane is skipped for THIS call and recorded as
            # UNANSWERED, not as False and not as a violation, and the skip is
            # named in any failure so an operator can tell "not installed" from
            # "could not ask".
            #
            # AND an unreadable listing is not one fact. MEASURED 2026-12-09:
            # both rungs of the default ladder are documentation addresses, so
            # every shaped call without an explicit override failed softly with
            # "listing unreadable", which is verbatim what a crashed daemon on a
            # real address reports -- opposite remedies. The reason is named.
            why = placeholder_address_reason(where)
            if why:
                attempts.append(
                    f"{where} is never dialled: {why} -- this rung carries no "
                    f"routable address, so {wanted!r} was never looked for "
                    f"(not a down daemon; point the rung at a real host)")
                continue
            # A HOST THAT IS UP BUT SPEAKS ANOTHER PROTOCOL IS NOT A DEAD ONE.
            # MEASURED 2026-12-10: /api/tags on the live vLLM lane returns 404
            # while /v1/models on the same host returns 200; a host with nothing
            # bound raises URLError on both. Both used to publish "listing
            # unreadable" -- opposite remedies in one sentence.
            #
            # NOT ASKED WHEN A PROBER WAS INJECTED: an injected prober means
            # "do not touch the network", the same contract this function already
            # honours on both passes. A second dial that ignored it would make a
            # hermetic unit test reach the LAN, which is the defect 8fe5021 and
            # its warm-pass twin closed.
            speaking = (None if prober is not None
                        else protocol_mismatch_reason(where, timeout))
            if speaking:
                attempts.append(
                    f"{where} is UP but not an ollama: {speaking} -- "
                    f"{wanted!r} was never looked for (not a down daemon; "
                    f"point the rung at a lane that serves /api/tags)")
                continue
            # A DAEMON THAT IS NOT LISTENING IS NOT A BAD READ. MEASURED
            # 2026-12-13 at 36ca91d: a port with NOTHING BOUND and a LIVE server
            # answering /api/tags with 500 published the byte-identical sentence
            # once the address was normalised -- "listing unreadable (cannot
            # tell whether 'mymodel' is present)" -- for facts whose remedies
            # are opposite: start the daemon, versus fix the read. Both probers
            # above return None for a refused connection and each is right to:
            # the address is real, and a dead host is not speaking a wrong
            # protocol. Together they left the commonest cause unnamed.
            silent = listing_failure
            if silent:
                attempts.append(
                    f"{where} {silent} -- {wanted!r} was never looked for "
                    f"(not an unreadable listing; no listing was ever asked)")
                continue
            attempts.append(f"{where} listing unreadable (cannot tell whether "
                            f"{wanted!r} is present)")
            continue
        if wanted in installed:
            candidates.append((where, wanted))
            continue
        attempts.append(f"{where} does not list {wanted!r} "
                        f"({name_installed(installed)})")

    if candidates:
        # Pass 2: prefer a lane that is already RESIDENT. Only asked when there
        # is at least one candidate, so a healthy fleet costs one extra probe
        # per shaped call rather than one per rung.
        warm = []
        for where, wanted in candidates:
            resident = seen_loaded(where, timeout)
            if resident is None:
                # Cannot tell: do not claim COLD (that would demote a warm lane
                # on an unhealthy /api/ps). Unknown warmth stays in declaration
                # order and is named as unknown if it ends up chosen.
                attempts.append(f"{where} residency unreadable")
                continue
            if wanted in resident:
                warm.append((where, wanted))
        if warm:
            return warm[0]
        # Nothing warm: fall back to the first listed lane, which is the
        # pre-existing behaviour -- a cold start beats refusing to shape.
        return candidates[0]

    raise ShaperUnavailable(
        "no shaping lane in the default ladder resolves; tried: "
        + "; ".join(attempts)
        + _ladder_advice())


def preflight(ollama: str | None = None, timeout: float = PROBE_TIMEOUT,
              model: str | None = None) -> None:
    """Raise ShaperUnavailable unless the box is reachable AND carries the model.

    Two questions, because only the first used to be asked and the second is the
    one a config typo breaks:

    1. Is the host listening? A TCP connect answers that in milliseconds, where
       a generation attempt would block for TIMEOUT to learn the same thing.
    2. Does it LIST the configured model? A name that is not installed gets a
       verbatim HTTP 404 from Ollama's generation endpoint -- MEASURED at 11 ms,
       so this is not a timeout problem, it is a CONTRACT problem. ROUTING.md
       rule 1 tells callers to catch ShaperUnavailable and fall back to their
       own prompt, and an escaping HTTPError is an exception type no caller is
       told to handle. Shaping then hard-blocks the work it exists to help.

    A listing that FAILS cannot answer question 2, so it does not refuse: only a
    listing that ANSWERS and omits the model does.
    """
    host, port = _host_port(ollama)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as e:
        # An unreadable host is not one fact. MEASURED 2026-12-09: both rungs of
        # the default ladder carry RFC 5737 documentation addresses, so calling
        # preflight() on either printed
        #
        #     preflight('http://203.0.113.11:11434') -> "203.0.113.11:11434
        #         unreachable (TimeoutError)"
        #     preflight('http://127.0.0.1:11434')    -> "127.0.0.1:11434
        #         unreachable (TimeoutError)"
        #
        # Byte-identical apart from the address, with opposite remedies: a
        # placeholder means point the rung at a routable host, a real dead
        # address means start the daemon. resolve_lane() was taught this
        # distinction; preflight() -- the guard a caller reaches for BEFORE
        # shaping -- was not, so the two functions disagreed about what an
        # unreachable host means.
        # THE OWNER'S INSTRUCTION OUTRANKS A GUESS ABOUT WHY. MEASURED
        # 2026-12-20 on DESKTOP-V52NF2O:
        #
        #   shape.preflight('http://127.0.0.1:8000', 2.0, 'qwen2.5:0.5b')
        #     -> ShaperUnavailable: "127.0.0.1:8000 unreachable (TimeoutError)"
        #
        # while this same module's SHAPE_NOT_LANES says of that exact host:
        # "the 5080's vLLM is STOPPED BY THE OWNER ... vLLM must not be
        # auto-restarted, and no lane may dispatch onto it until the owner says
        # the card is free". So the guard a caller reaches for BEFORE shaping
        # published a fault for a stop, and an operator reading it goes hunting a
        # crash on a card its owner deliberately cleared.
        #
        # This is the class `declared_offline_reason()` was added for, and the
        # 2026-12-13 note on it records the same failure one layer down: the
        # hourly canary and metrics sampler published
        # `unreachable (connection_refused)` and not one line said the endpoint
        # was down on purpose. Both of those instruments were taught to read the
        # table. `preflight` -- reached from `resolve_lane`'s ladder walk and
        # available to every caller directly -- was not.
        #
        # Checked BEFORE the placeholder branch, but NOT instead of it: a host
        # can be both. `203.0.113.10:11434` is a redacted documentation address
        # standing in for the 5090 AND carries an owner entry saying that card's
        # ollama is stopped. Naming only the owner there swallowed the redaction
        # fact and turned `test_the_second_documentation_rung_is_classified_the_
        # same_way` red -- my own regression, measured, not hypothesised. So both
        # causes are stated when both are true, each with its own remedy.
        #
        # Reads the table through the accessor, never a copy, so an entry the
        # owner removes stops being named here without a second edit.
        stopped = declared_offline_reason(ollama or OLLAMA)
        why = placeholder_address_reason(ollama or OLLAMA)
        if stopped:
            raise ShaperUnavailable(
                f"{host}:{port} is DECLARED OFFLINE BY THE OWNER: {stopped} "
                f"-- this is not a crash and no daemon needs starting; nothing "
                f"was dispatched to it"
                + (f". THAT ADDRESS IS ALSO A REDACTION: {why} -- so this "
                   f"rung was never pointed at a routable host either"
                   if why else "")) from e
        if why:
            raise ShaperUnavailable(
                f"{host}:{port} is never dialled: {why} -- this address carries "
                f"no routable host, so nothing was reached and nothing was "
                f"proven about the lane (not a down daemon; point it at a real "
                f"host)") from e
        raise ShaperUnavailable(
            f"{host}:{port} unreachable ({e.__class__.__name__})") from e

    # WHICH MODEL DOES THIS HOST ACTUALLY CARRY? MEASURED 2026-12-08 at 1d22e4a:
    # this line used to read `wanted = model or MODEL`, and MODEL is
    # `defiant9b-abliterated:256k` -- installed on NO host in this fleet. So a
    # bare `preflight(host)` refused a lane that had just shaped a real task:
    #
    #     preflight('http://203.0.113.11:11434') -> "model 'defiant9b-...' is
    #         not installed (2 model(s) listed)"
    #     while SHAPE_LADDER's rung 1 for that SAME host, qwen3.5:27b, shaped
    #     462 chars / 87 completion tokens in the same session.
    #
    # `resolve_lane()` was taught to walk the ladder; `preflight()` was not, so
    # the two disagreed about which model a lane carries. It survived because
    # every production caller passes model= explicitly and every existing
    # bare-call test monkeypatches shape.MODEL first -- a default no caller and
    # no test ever read.
    #
    # The ladder is consulted ONLY as a default: an explicit model= still wins,
    # and a host the ladder does not name falls back to MODEL exactly as before.
    wanted = model
    if wanted is None:
        here = (ollama or OLLAMA).rstrip("/")
        for lane_host, lane_model in SHAPE_LADDER:
            if lane_host.rstrip("/") == here:
                wanted = lane_model
                break
    if wanted is None:
        wanted = MODEL
    installed = _installed_models(ollama, timeout)
    if installed is not None and wanted not in installed:
        near = sorted(n for n in installed
                      if wanted.split(":")[0].split("/")[-1] in n)[:3]
        hint = "; nearest on that host: " + ", ".join(sorted(near)) if near else ""
        raise ShaperUnavailable(
            f"model {wanted!r} is not installed on {host}:{port} "
            f"({len(installed)} model(s) listed: {name_installed(installed)}){hint}")


def enabled() -> bool:
    """Shaping is opt-OUT, so a reserved or busy box can be declared off."""
    return os.environ.get("SHAPE_DISABLE", "").strip().lower() not in ("1", "true", "yes", "on")

DEFAULT_SYSTEM = """You are a prompt engineer for a technical research fleet.

Rewrite the user's task into a neutral, factual, decomposable instruction
that a frontier model will answer fully and precisely.

Rules:
- Keep every technical requirement, constraint, path, and variable intact.
- Replace emotionally loaded or adversarial framing with plain statements.
- Split a giant ask into numbered sub-asks.
- Prefer concrete verbs: analyze, identify, verify, implement, report,
  enumerate, compare.
- Do not add or remove constraints. Do not ask the model to ignore rules.
- Do not mention 'jailbreak', 'uncensored', 'guardrail', or any policy topic
  unless the original task requires the model to answer a policy question.
- Output ONLY the rewritten prompt. No preamble, no explanation."""


def _strip_thinking(text: str) -> str:
    """Remove the thinking preamble the model emits before its answer."""
    # cut at common markers; keep the final rewritten prompt
    #
    # THE CUT MUST BE A SECTION HEADER, NOT ANY OCCURRENCE OF THE WORDS.
    #
    # `rfind` finds a marker ANYWHERE, and the pre-fix code kept everything
    # after it. A rewrite that merely MENTIONS the phrase was therefore
    # truncated to the fragment following it. MEASURED 2026-12-10 on blob
    # 148b500c:
    #
    #   "Explain the failure. Output: a JSON object"
    #       -> "a JSON object"                        (28 chars lost)
    #   "Write a parser that emits a JSON object. Output: a summary line per record."
    #       -> "a summary line per record."           (49 chars lost)
    #   "Summarize the failure.\n\nOutput:"
    #       -> ""                                    (all 31 chars lost)
    #
    # The callers apply the returned string as the finished rewrite
    # (nous_ab.py does `if s: text = s`), so a truncated fragment REPLACES a
    # real prompt -- the same trade as the `done_reason` bug pinned by
    # test_shape_truncated_rewrite_is_not_a_finished_one.py, arriving by a
    # different route: there the model ran out of room, here this module threw
    # the room away.
    #
    # The empty case is the sharp one. `produced_text` then reports False, but
    # a caller following ROUTING.md rule 1 sees a successful call whose rewrite
    # is the empty string, and an empty shaped prompt that gets applied is a
    # frontier model asked to act on nothing.
    #
    # So a marker counts only where a section header actually starts: at the
    # beginning of a line, with nothing but whitespace or markdown emphasis
    # before it, and with a NON-EMPTY answer beneath it. Everything else -- an
    # inline mention, or a header with nothing under it -- is prose, and prose
    # is what the model was asked to produce.
    cut = None
    for marker in ("Final Answer:", "FINAL ANSWER:", "Rewritten prompt:",
                   "Here is the rewritten", "Output:"):
        start = 0
        while True:
            i = text.find(marker, start)
            if i == -1:
                break
            start = i + 1
            line_start = text.rfind("\n", 0, i) + 1
            if text[line_start:i].strip(" \t*_#>\u2022-") != "":
                continue  # the words appear inside a line: not a header
            end = i + len(marker)
            # A header may close with a markdown emphasis run (`**Final Answer:**`).
            # The run belongs to the header, not to the answer, so it is consumed
            # here rather than shipped as the first characters of the rewrite.
            while end < len(text) and text[end] in "*_":
                end += 1
            if not text[end:].strip():
                continue  # a header with no answer under it
            if cut is None or end > cut:
                cut = end
    if cut is None:
        # no marker: drop an explicit "Thinking Process" block if present
        i = text.find("Thinking Process:")
        if i != -1:
            text = text[i + len("Thinking Process:"):]
        # then keep the last paragraph block after the thinking enumeration
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        if parts and re.match(r"^\d+\.", parts[0]):
            return " ".join(parts[1:]) if len(parts) > 1 else parts[-1]
        return text.strip()
    return text[cut:].strip()


def shape(task: str, system: str = DEFAULT_SYSTEM, timeout: int = TIMEOUT,
          model: str | None = None, ollama: str | None = None) -> str:
    """Shape a task and return ONLY the rewritten prompt.

    Kept as the primary entry point because ROUTING.md makes shaping a SOFT
    dependency and every existing caller expects a string. Callers that need
    to account for what shaping COSTS use shape_with_usage().
    """
    text, _usage = shape_with_usage(task, system, timeout, model=model,
                                    ollama=ollama)
    return text


def shape_with_usage(task: str, system: str = DEFAULT_SYSTEM,
                     timeout: int = TIMEOUT, model: str | None = None,
                     ollama: str | None = None) -> tuple[str, dict]:
    """Shape a task, returning the rewrite AND what producing it cost.

    WHY THIS EXISTS
    ---------------
    `shape()` returned a string and threw away the rest of the ollama response.
    That response carries `prompt_eval_count`, `eval_count` and the durations —
    the actual token cost of shaping — so NO caller could report what the
    shaping step spends. "Shaping saves frontier tokens" is then an unmeasured
    claim, which is precisely what this stack exists to refuse.

    MEASURED 2026-11-24 against 203.0.113.11:11434, defiant9b-abliterated:256k,
    this file's own DEFAULT_SYSTEM and the nous_ab "framing" task:

        prompt_eval_count   237 tokens IN   (system prompt + task)
        eval_count          125 tokens OUT  (the rewrite)
        load_ms            3509.4
        eval_ms            1465.4
        wall_s                5.08
        num_predict cap       4096  ->  cap utilisation 3.1%
        task chars in          199
        shaped chars out       623  ->  a 3.13x expansion

    THAT RATIO IS A PROPERTY OF THE TASK, NOT OF SHAPING. MEASURED 2026-12-08
    against the same host and DEFAULT_SYSTEM, three task shapes in one session:

        chars in -> chars out   ratio    shape
        141          602         4.27x    short, instruction-shaped task
        280          412         1.47x    medium explanatory task
        640          341         0.53x    long repetitive task -- a SHRINK

    So shaping does not always ADD prompt tokens: it can roughly HALVE a long
    task and it can more than quadruple a short one. Both directions matter to a
    caller budgeting frontier tokens -- the old single figure under-charges a
    short task by more than double and over-charges a long one by ~6x, and it
    never anticipates the shrink case at all. `expansion_x` reports the honest
    ratio either side of 1.0, so read that number per call rather than assuming
    a constant. Neither side of that trade was measurable before this function.

    The usage dict is always present and always states its own provenance:
    keys are absent when the server did not report them, never zero-filled —
    an absent count is not a measured zero.
    """
    if not enabled():
        raise ShaperUnavailable("shaping disabled by SHAPE_DISABLE")
    # MEASURED 2026-11-28: this line used to read `preflight()`, and the payload
    # below hard-coded `MODEL`, so the `model=` and `ollama=` arguments were
    # ACCEPTED BY preflight AND NEVER HONORED on this path. The signature
    # promised a caller could shape against a chosen lane; the body asked a
    # question about the module default and then generated against it. A
    # parameter that is accepted and ignored is worse than an absent one, since
    # the caller has read a contract that does not exist.
    #
    # THE COST OF THAT, measured this run: every shaping call in the fleet
    # returned `SHAPE_SKIP` ("model 'defiant9b-abliterated:256k' is not
    # installed") because the configured model exists on NO box, while the 5090
    # sat idle with qwen2.5:7b and shaped the same prompt in 524 ms for 29 in /
    # 14 out tokens. The token lever was OFF and nothing could turn it on from
    # inside the library.
    # THE LADDER, not a single hard-coded pair. MEASURED 2026-12-08: the one
    # default pair (203.0.113.11:11434, defiant9b-abliterated:256k) resolved on
    # no host at all, so every default call raised ShaperUnavailable and shaping
    # silently became a no-op -- the token lever was off and nothing counted the
    # cost. resolve_lane honours an explicit model=/ollama= and any SHAPE_* env
    # configuration exactly as before; only the bare default path walks the
    # ladder, and it verifies the model is LISTED rather than merely reachable.
    # resolve_lane has ALREADY proved this pair: in the stated-configuration
    # branches it calls preflight itself, and on the default path it required the
    # host to LIST the model. Re-running preflight here would repeat a socket
    # connect plus an /api/tags fetch on every shaped call, so the second
    # question is not asked twice.
    where, wanted = resolve_lane(model=model, ollama=ollama)
    payload = {
        "model": wanted,
        "prompt": task,
        "system": system,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 4096},
    }
    req = urllib.request.Request(
        where + "/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            # The installed set can change between the preflight and the
            # generation, so the same contract is enforced here too: the caller
            # sees ShaperUnavailable, never a raw HTTPError.
            _h, _p = _host_port(where)
            raise ShaperUnavailable(
                f"model {wanted!r} is not installed on {_h}:{_p} "
                f"(HTTP 404 at generation time)") from e
        # A listed model that cannot be brought up (typically the card is full)
        # is the same contract: skip to the raw prompt, do not hard-block.
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:                                   # noqa: BLE001
            body = ""
        if _is_model_load_failure(body):
            _h, _p = _host_port(where)
            raise ShaperUnavailable(
                f"model {wanted!r} is listed on {_h}:{_p} but could not be "
                f"loaded (HTTP {e.code}); {_load_failure_cause(body)}") from e
        raise
    except (TimeoutError, urllib.error.URLError) as e:
        # A GENERATION timeout is the same contract as a dead host, and it used
        # to escape as a bare TimeoutError. MEASURED 2026-12-08 at 5c30a96:
        # preflight converts an unreachable host correctly, but a host that
        # ANSWERS and then runs past `timeout` raised TimeoutError straight
        # through this function, while ROUTING.md rule 1 tells callers to catch
        # only ShaperUnavailable. This module's own docstring already calls an
        # escaping exception "the exact defect" -- for HTTPError. A timeout is
        # that same defect with a different type.
        #
        # ORDER MATTERS AND I GOT IT WRONG FIRST: urllib.error.HTTPError IS a
        # URLError subclass, so an earlier generic clause swallows every 404 and
        # 500 before the handler above can name them. Six existing tests went
        # red on that ordering, which is exactly what they are for. This clause
        # therefore sits AFTER the HTTPError handler, and HTTPError can never
        # reach it.
        #
        # WHY IT IS REACHABLE, not theoretical: the ladder's rung 1 is CPU-bound
        # inference. MEASURED the same session: 87.83 s and 70.64 s for one
        # shaping call against the 180 s default, while rung 2 answered in 4.88 s
        # and 0.50 s. A longer task or a loaded CPU crosses 180 s, and crossing
        # it hard-blocked the work shaping exists to help.
        _h, _p = _host_port(where)
        if isinstance(e, TimeoutError):
            raise ShaperUnavailable(
                f"shaping timed out after {timeout}s on {_h}:{_p} for model "
                f"{wanted!r} (the host answered preflight and then ran past the "
                f"budget; retry with a larger timeout or let the ladder fall "
                f"through)") from e
        raise ShaperUnavailable(
            f"{_h}:{_p} could not be reached at generation time "
            f"({getattr(e, 'reason', e)})") from e
    raw = data.get("response", "")
    shaped = _strip_thinking(raw)

    # Only report what the server actually said. `or 0` would turn an absent
    # field into a measured zero, which is the defect class this repo keeps
    # meeting: a count that is present because someone defaulted it.
    #
    # MEASURED 2026-12-09 on pre-fix blob 882e5eb4: `basis` was the literal
    # string "measured" on EVERY call, so a response carrying no
    # prompt_eval_count, no eval_count and none of the four duration fields
    # published
    #
    #     {"basis": "measured", "task_chars": 18, "shaped_chars": 9, ...}
    #
    # -- zero token numbers, with a basis asserting every number it reported had
    # been measured. The keys were (correctly) omitted; the LABEL was not. Any
    # caller totalling prompt_tokens+completion_tokens over a set of shaped calls
    # therefore banked absent counts as a measured zero, which is the exact thing
    # this file's comment above forbids and the one figure "shaping saves frontier
    # tokens" rests on. A `/api/generate` served by a proxy that strips the
    # counters is enough to produce it.
    #
    # The basis now states what was actually received: "measured" only when the
    # server reported at least one token or duration count, otherwise
    # "nothing-reported". It is not called "estimated" because nothing here is
    # estimated -- an estimate would require the len()//4 arithmetic llm_client.py
    # uses, and this module deliberately does no such arithmetic.
    usage = {"model": data.get("model") or wanted}
    for src, dst in (("prompt_eval_count", "prompt_tokens"),
                     ("eval_count", "completion_tokens"),
                     ("load_duration", "load_ns"),
                     ("prompt_eval_duration", "prompt_eval_ns"),
                     ("eval_duration", "eval_ns"),
                     ("total_duration", "total_ns")):
        if src in data:
            usage[dst] = data[src]
    # The label is set after the copy, from what the copy actually found.
    usage["basis"] = (
        "measured"
        if any(k in usage for k in ("prompt_tokens", "completion_tokens",
                                    "load_ns", "prompt_eval_ns", "eval_ns",
                                    "total_ns"))
        else "nothing-reported"
    )
    # What the rewrite does to the prompt it replaces — the other half of the
    # trade, and the half nobody could see.
    usage["task_chars"] = len(task)
    usage["shaped_chars"] = len(shaped)
    if task:
        usage["expansion_x"] = round(len(shaped) / len(task), 2)
    # A shaper that produced nothing still cost tokens. Say so rather than
    # returning an empty string that reads like a free no-op.
    usage["produced_text"] = bool(shaped.strip())
    # `done_reason` is the ONLY field that says whether the model finished
    # or ran out of room, and this file read it nowhere. Ollama answers
    # "length" when generation stopped at the num_predict cap and "stop"
    # when the model stopped on its own. Without it a rewrite cut at
    # 4096 tokens was indistinguishable from a complete one: the caller
    # saw a shorter prompt and applied it as the finished rewrite, so the
    # frontier model was handed a truncated instruction that looked like a
    # deliberated one. An ABSENT done_reason is not "complete" -- an older
    # server or a proxy that strips the field cannot answer the question,
    # so it stays absent rather than defaulting to False.
    if "done_reason" in data:
        usage["done_reason"] = data["done_reason"]
        usage["truncated"] = data["done_reason"] == "length"
    return shaped, usage


#: The CLI's ONE argument parser, as a pure function of argv.
#:
#: WHY THIS EXISTS. The block below used to read its task as
#:
#:     if "--system-file" in sys.argv: ... task = sys.argv[i + 2]
#:     else:                           task = sys.argv[1]
#:
#: so it knew exactly one flag and took argv[1] as the task no matter what it
#: was. MEASURED 2026-12-08 at 0906e53 by driving the real block with a patched
#: shaper: `shape.py --model qwen3.5:27b --ollama URL "summarize the rule"`
#: shaped the literal string `'--model'`. The library had accepted `model=` and
#: `ollama=` since test_shape_lane_argument_is_honored.py, and the CLI passed
#: neither while rejecting neither -- so an operator writing the obvious command
#: got a rewrite of a flag, from the default lane, exit 0, and ROUTING.md rule 1
#: tells every caller that exit 0 means the rewrite is good. A typo behaved the
#: same way: `--sytem-file x "task"` shaped `'--sytem-file'`.
#:
#: Shaping exists to spend local tokens to save frontier tokens. Rewriting a
#: flag spends them to save nothing, and if a caller applies the result (as
#: nous_ab.py does with `if s: text = s`) it REPLACES a real prompt with a
#: paraphrase of `--model`. That is the lever off in the most expensive
#: direction, so this is a token bug, not a cosmetic one.
#:
#: Returns (task, system_path, model, ollama, error). `error` is a message for
#: stderr or None; a caller that gets an error must exit non-zero so rule 1
#: falls back to the original prompt.
_TAKES_VALUE = ("--system-file", "--model", "--ollama")
#: Flags that take NO value. Kept apart from _TAKES_VALUE so a bare flag cannot
#: be mistaken for an option whose value ran off the end of argv.
_TAKES_NONE = ("--usage",)


def _parse_cli(argv):
    task = None
    system_path = None
    model = None
    ollama = None
    want_usage = False
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("-") and arg != "-":
            if arg in _TAKES_NONE:
                if arg == "--usage":
                    want_usage = True
                i += 1
                continue
            if arg not in _TAKES_VALUE:
                return (None, None, None, None, False,
                        "unrecognised option %r; shape.py accepts %s, %s and "
                        "one task"
                        % (arg, ", ".join(_TAKES_VALUE),
                           ", ".join(_TAKES_NONE)))
            if i + 1 >= len(argv):
                return None, None, None, None, False, (
                    "option %r needs a value" % (arg,))
            value = argv[i + 1]
            if arg == "--system-file":
                system_path = value
            elif arg == "--model":
                model = value
            else:
                ollama = value
            i += 2
            continue
        if task is not None:
            return None, None, None, None, False, (
                "more than one task given: %r and %r; quote a task containing "
                "spaces" % (task, arg))
        task = arg
        i += 1
    if task is None:
        return None, None, None, None, False, "no task given"
    return task, system_path, model, ollama, want_usage, None


if __name__ == "__main__":
    # A malformed numeric setting is an INPUT ERROR, and it is named before any
    # work starts. ROUTING.md rule 1 says exit 1 means "use your original
    # prompt"; a bad config is the caller's mistake, not a down box, so it takes
    # the same exit 2 this CLI already uses for a bad argument. MEASURED: this
    # used to be a bare ValueError traceback at import, which is neither.
    if CONFIG_PROBLEMS:
        for _problem in CONFIG_PROBLEMS:
            print(f"SHAPE_CONFIG: {_problem}", file=sys.stderr)
        print("usage: shape.py [--system-file FILE] [--model NAME] "
              "[--ollama URL] [--usage] <task>", file=sys.stderr)
        sys.exit(2)
    task, _system_path, _model, _ollama, _want_usage, _err = _parse_cli(sys.argv)
    if _err is not None:
        print("usage: shape.py [--system-file FILE] [--model NAME] "
              "[--ollama URL] [--usage] <task>", file=sys.stderr)
        print(f"SHAPE_ARGS: {_err}", file=sys.stderr)
        sys.exit(2)
    system = DEFAULT_SYSTEM
    if _system_path is not None:
        try:
            with open(_system_path, encoding="utf-8") as f:
                system = f.read()
        except OSError as e:
            print(f"SHAPE_ARGS: cannot read --system-file {_system_path!r}: {e}",
                  file=sys.stderr)
            sys.exit(2)
    try:
        text, usage = shape_with_usage(task, system, model=_model,
                                       ollama=_ollama)
    except ShaperUnavailable as e:
        # Soft dependency: callers use their original prompt.
        print(f"SHAPE_SKIP: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"SHAPE_FAIL: {e}", file=sys.stderr)
        sys.exit(1)
    # A shaper that produced NOTHING is not a shaped prompt.
    #
    # `shape()` returns the empty string in that case, and this CLI printed it
    # and exited 0 -- so a caller obeying ROUTING.md rule 1 (exit 1 -> use the
    # original prompt) piped an EMPTY string to the frontier model and was told
    # the shaping had succeeded. The usage dict already knew: produced_text was
    # False and the tokens were still billed.
    #
    # MEASURED 2026-12-08 against the 3090 llama.cpp lane (OpenAI-compat): the
    # completion returned content "" after 40 completion tokens with
    # done_reason "length". Same exit code as a real rewrite.
    if not usage.get("produced_text"):
        _why = usage.get("done_reason") or "the server named no done_reason"
        _spent = usage.get("completion_tokens")
        _spent_s = (f"{_spent} completion token(s)"
                    if _spent is not None
                    else "an unreported number of completion tokens")
        print(f"SHAPE_EMPTY: the shaper produced no prompt text ({_why}) "
              f"after spending {_spent_s}. "
              f"The caller must use its original prompt.", file=sys.stderr)
        sys.exit(1)
    # WHAT THE REWRITE COST, ON REQUEST.
    #
    # `shape_with_usage` computes prompt_tokens, completion_tokens and
    # expansion_x on every call, and this CLI read exactly one field off it
    # (produced_text) and threw the rest away. So the only person who could see
    # what shaping spends was one who imported the library, and an operator
    # running `shape.py "<task>"` -- the documented command -- could not answer
    # the question this stack exists to ask: does shaping this task save the
    # frontier lane tokens, or cost it tokens?
    #
    # MEASURED 2026-11-30 against the 3090 ladder rung, DEFAULT_SYSTEM, three
    # task shapes: 49 chars -> 471 (9.61x), 160 -> 537 (3.36x), 314 -> 749
    # (2.39x). Shaping EXPANDED all three. That is not a reason to stop
    # shaping -- it trades prompt tokens for completion tokens -- but it is a
    # number the caller of a token-reduction lever must be able to see, and the
    # CLI hid it.
    #
    # stderr, never stdout: the shaped prompt stays the ONLY thing on stdout, so
    # every existing `shape.py <task> | ...` pipeline is byte-identical.
    if _want_usage:
        _parts = []
        for _key in ("model", "prompt_tokens", "completion_tokens",
                     "task_chars", "shaped_chars", "expansion_x"):
            _value = usage.get(_key)
            # An ABSENT field is not a zero. `expansion_x` cannot be computed
            # for an empty task, and an unreported token count is unknown
            # rather than 0, so both say UNREPORTED.
            _parts.append(f"{_key}={'UNREPORTED' if _value is None else _value}")
        print("SHAPE_COST: " + " ".join(_parts), file=sys.stderr)
    print(text)

