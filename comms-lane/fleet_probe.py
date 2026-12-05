"""fleet_probe.py — one row per lane, measured rather than assumed.

Why this exists: ROUTING.md routes work by lane, but nothing in this repo could
answer "is that lane actually up, and does it have the model the policy names?".
Both failures look identical from the router's side — work goes out, nothing
comes back — and both end with the same expensive default: a billed frontier
lane. The probe turns that into a number per lane.

Measured 2026-11-24, which is the first thing this tool established:

    5090 ollama (203.0.113.10:11434)   3 models: 7b-qwen-q4, qwen2.5:7b,
                                                  llama3.2-vision
    3090 ollama (203.0.113.11:11434)   7 models incl. defiant9b-abliterated:256k
    nous portal (127.0.0.1:8099)      410 models, 0.27 s

ROUTING.md rule 1 routes "reasoning-heavy / sensitive" work to "q38 jumbo,
defiant abliterated, Qwen heretic on the 5090". Two of those three are not on
the box it names, so that row cannot execute as written. This tool is what makes
that statement checkable instead of a doc that drifts.

Deliberately cheap: /api/tags and /v1/models list installed models and load
none. Probing must never evict a resident model or start a generation, because a
probe that perturbs what it measures is worse than no probe.

Stdlib only. Usage:
    python fleet_probe.py            # one row per lane
    python fleet_probe.py --json     # machine-readable
Exit 0 whether lanes are up or down: a down lane is data, not an error of the
probe. Only a broken probe exits non-zero.
"""
import ipaddress
import json
import os
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

# (label, base_url, kind). kind decides which listing endpoint answers.
#
# q38 is a llama.cpp server on the SAME HOST as the 5090's ollama daemon, and it
# is a separate lane on purpose: measured 2026-11-26, the 5090's /api/ps answered
# {"models":[]} (ollama idle) while http://203.0.113.10:8081/health answered 200
# with `Server: llama.cpp` and a model loaded. Asking only the ollama question
# reported that box as IDLE while it was serving -- the exact fall-through to a
# billed lane this tool exists to catch.
LANES = [
    ("nous", "http://127.0.0.1:8099", "openai"),
    ("5090", "http://203.0.113.10:11434", "ollama"),
    ("q38", "http://203.0.113.10:8081", "llamacpp"),
    ("3090", "http://203.0.113.11:11434", "ollama"),
    # The 3090 runs TWO servers, exactly like the 5090 does, and asking only its
    # ollama daemon read the box as idle while llama.cpp served Inkling on it.
    # MEASURED 2026-11-28: /api/ps answered {"models":[]} (so "IDLE 0/7") and a
    # 3-token /api/generate died in 4.0 s with "cudaMemGetInfo failed (out of
    # memory)" because Inkling held the card, while the tunnel below --
    # ssh -L 18082:127.0.0.1:8082 to the 3090 -- answered {"status":"ok"} to
    # /health. Reporting a serving lane as idle is the fall-through to a billed
    # lane this tool exists to prevent, and it is the same defect the 5090 got
    # fixed for in test_fleet_llamacpp_lane.py, one box over.
    ("3090-inkling", "http://127.0.0.1:18082", "llamacpp"),
    # The 3090 runs a THIRD server and it was invisible to this roster entirely.
    # MEASURED 2026-11-28: loopback 8090 is an ssh tunnel --
    #   ssh -fN -i ...\a3090_ed25519 -L 8090:127.0.0.1:8090 a3090@203.0.113.11
    # (PID 7824, netstat) -- and it answers keyless with a model loaded:
    #   /health 200 {"status":"ok"}, /v1/models 200 -> /home/<user>/mm/defiant-vision.gguf,
    #   /slots 4 slots, 0 busy, n_ctx 4096 each.
    # So the same box printed "3090 UP 7 installed, IDLE 0/7 loaded" while a
    # llama.cpp server on it held defiant-vision. Same defect as the 5090's
    # ollama-beside-llama.cpp (2026-11-26) and the 3090's ollama-beside-Inkling
    # (2026-11-28), a third daemon later: asking one kind of daemon and printing
    # the answer as the box's state.
    ("3090-defiant", "http://127.0.0.1:8090", "llamacpp"),
]

# A lane reached through an SSH tunnel answers on LOOPBACK, but the machine it
# measures is the FAR END. Without this map the 3090 is counted twice -- once
# serving (as 127.0.0.1) and once idle-with-7-installed (as 203.0.113.11) --
# and the two readings disagree about the same card in the expensive direction:
# the idle half invites a shaping dispatch onto a card that then fails to load.
# Attribute a tunnel to its far end; that is the only attribution under which
# "one host = one GPU" is true.
TUNNEL_HOSTS = {
    "http://127.0.0.1:18082": "203.0.113.11",
    # Its sibling on the same far end. Both tunnels answer on loopback and both
    # measure the 3090; without this the box is counted three times -- idle on
    # its ollama daemon, serving Inkling, serving defiant-vision -- and the
    # idle third is what a router would act on.
    "http://127.0.0.1:8090": "203.0.113.11",
}

TIMEOUT = 6.0

# Optional per-lane API key. Some llama.cpp servers on this fleet key-gate
# BOTH /v1/models and /slots and answer 401 without one. MEASURED 2026-11-29 by
# reading all three local lanes keyless:
#
#     q38           /health 200   /v1/models 401   /slots 401
#     3090-inkling  /health 200   /v1/models 401   /slots 401
#     3090-defiant  /health 200   /v1/models 200   /slots 200
#
# So /health is the only keyless read, and it answers exactly one bit: a model
# is loaded. Spare capacity lives in /slots, which two of the three loaded
# servers will not surrender without a key. Before this, `fleet_probe` had no
# way to send one, so those two lanes printed `slots UNKNOWN` on every run
# forever -- capacity that demonstrably exists and is never measured, while the
# router reads unknown as "do not dispatch there" and falls through to a billed
# lane. That is the exact expensive default this tool exists to prevent.
#
# The key is read from the environment and never stored in the row. The row
# records WHICH variable supplied it (`key_source`), never its value, because a
# report that prints a secret to a terminal and into --json is a leak that
# outlives the run.
LANE_KEY_ENV = "FLEET_LANE_API_KEY"          # fallback for every lane
LANE_KEY_ENV_PREFIX = "FLEET_LANE_API_KEY_"   # per-lane override

# The ADDRESS knob. The roster above has to carry redacted addresses because
# this file is published, and `placeholder_address_reason` makes that redaction
# VISIBLE -- but it does not make the lane ROUTABLE: there was no way to point a
# lane at the machine it actually lives on without editing a published file, so
# every run of this probe against the real fleet reported three local machines
# as DOWN (or, after the placeholder fix, as NOT MEASURED). Not measured and
# down are different, but both are useless to a router.
#
# Same shape as the key knob on purpose: per-lane first, and the value is never
# written into a row (`url` carries the address that was actually dialled, and
# `address_source` records WHICH variable supplied it, never anything else).
# An override that is not a usable http(s) URL is REFUSED with a named cause
# rather than silently ignored, because a router that thinks it re-pointed a
# lane and did not is in the same expensive trap as one that thinks a dead lane
# is idle.
LANE_URL_ENV_PREFIX = "FLEET_LANE_URL_"       # per-lane address override


# Why a `/slots` read failed, as distinct CAUSES. The report named one cause
# for all of them and it was the wrong one in most arms. MEASURED 2026-12-03 by
# driving the shipped `main()` over six error texts on one gated lane:
#
#     401 Unauthorized        -> "no API key configured; set FLEET_LANE_API_KEY_Q38"
#     timeout                 -> the same sentence
#     500 Internal Server Err -> the same sentence
#     403 Forbidden           -> the same sentence
#     200 but not a slot list -> the same sentence
#     404 Not Found           -> the same sentence
#
# A key cannot fix a timeout, a 500, a missing endpoint or a payload of the
# wrong SHAPE, and an operator who sets a variable because the report told them
# to, reruns, and gets the identical sentence has been sent to fix a thing that
# was never wrong. The report exists to say which action turns an unread figure
# into a measurement, so it has to name the cause it ACTUALLY saw.
SLOTS_CAUSE_AUTH = "auth"
SLOTS_CAUSE_TIMEOUT = "timeout"
SLOTS_CAUSE_HTTP = "http"
SLOTS_CAUSE_SHAPE = "shape"
SLOTS_CAUSE_UNREACHABLE = "unreachable"
SLOTS_CAUSE_UNKNOWN = "unreadable"


def slots_cause(err):
    """Which cause a recorded `/slots` failure names.

    Classified from the text `probe()` records (`"<Type>: <message>"`), because
    the row shape is what every existing caller and test fixture speaks. An
    unrecognised failure is `unreadable`, which claims nothing.
    """
    t = err or ""
    if "401" in t or "403" in t or "Unauthorized" in t or "Forbidden" in t:
        return SLOTS_CAUSE_AUTH
    if "timed out" in t or "timeout" in t.lower():
        return SLOTS_CAUSE_TIMEOUT
    if "HTTP Error" in t or "HTTPError" in t:
        return SLOTS_CAUSE_HTTP
    if "not a list" in t or "ValueError" in t or "KeyError" in t:
        return SLOTS_CAUSE_SHAPE
    if "URLError" in t or "OSError" in t or "Connection" in t:
        return SLOTS_CAUSE_UNREACHABLE
    return SLOTS_CAUSE_UNKNOWN


def key_env_name(label):
    """The environment variable that may hold an API key for this lane."""
    slug = "".join(c if c.isalnum() else "_" for c in label).upper()
    return LANE_KEY_ENV_PREFIX + slug


RFC5737_NETS = ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
"""RFC 5737 TEST-NET-1/2/3 -- addresses reserved for documentation.

No packet sent to these leaves the host, so they can never be dialled for
real: a lane configured with one is not a down machine, it is a lane nobody
has given a routable address yet.
"""


def placeholder_address_reason(base_url):
    """Why this lane's address cannot be dialled for real, or None.

    The roster in `LANES` carries TEST-NET addresses on purpose -- this file is
    published, and a real host or WAN address does not belong in a commit. That
    redaction is correct. What was NOT correct is that nothing recorded it: a
    lane at `203.0.113.11:11434` answers nothing on any machine, so the probe
    reported it `DOWN` with a timeout, which is exactly what a crashed daemon
    on a real address reports.

    MEASURED 2026-12-08 on this box: the probe published `3090 DOWN  URLError:
    <urlopen error timed out>` while `curl http://<the real 3090>:11434/api/tags`
    answered **200**, and `18082` -- the ssh tunnel to that same card -- answered
    200 too. So the box was serving and the probe said the box was unreachable.

    `reachable: False` from a placeholder address therefore means "never
    dialled the real machine", whose remedy is to point the lane at its real
    address or reach it through the tunnel -- and not "the machine is down",
    whose remedy is to restart it. Those are opposite actions, so the row has to
    say which one it is.
    """
    try:
        host = urlsplit(base_url).hostname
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


HOSTED_KINDS = ("openai",)
"""Kinds that are a HOSTED portal rather than a local daemon.

A hosted portal has no residency notion at all: there is no /api/ps to answer,
so "is a model loaded on it" is not a question that applies. A LOCAL daemon that
could not be reached reaches the same all-None row shape for the opposite
reason. `reachable` and this tuple are what keep the two apart.
"""


def not_lane_reason(url):
    """The owner's reason this host is NOT an opportunistic lane, or None.

    READ FROM `shape.SHAPE_NOT_LANES`, NEVER COPIED. The routing stack already
    records two hosts as out of scope for automatic dispatch, with the owner's own
    words attached: the 5090's stopped ollama, and 203.0.113.10:8081 -- which is
    now the production 40B vLLM. A second copy of that table here would drift,
    and the two surfaces would then disagree about which hosts a router may
    dispatch onto, which is the one question both exist to answer.

    MEASURED 2026-12-08 against the live fleet, and this is the defect it fixes.
    `fleet_probe` declared that host as `("q38", "http://203.0.113.10:8081",
    "llamacpp")` and learned nothing from 4031532:

        server header     : server: uvicorn          (vLLM, not llama.cpp)
        /slots            : HTTP 404                 (BECAUSE it is not llama.cpp)
        /metrics          : HTTP 200
        /v1/models        : HTTP 401 -> {"error":"Unauthorized"}

    and rendered

        q38  UP  ? installed, serving 1, slots UNKNOWN
        [2] ... busy count could not be read ... q38, 3090-inkling -- no API key
            configured; set FLEET_LANE_API_KEY_Q38 (or one shared ...)

    Two defects in one row. The lane was described by the wrong KIND, so the 404
    read as an unreadable count instead of as "this port does not speak /slots at
    all". And the hint sent an operator to set an API key for a lane whose real
    state is "the owner requires coordination before any added load" -- an action
    that cannot help, which is the same class as the auth-vs-404 conflation this
    line already fixed once.

    The guard is deliberately NOT a hardcoded skip: if the owner ever removes the
    entry from SHAPE_NOT_LANES, this probe starts counting the lane again without
    anyone editing two files.
    """
    key = (url or "").rstrip("/")
    try:
        # Imported lazily and by path for the reason shaper_capacity gives: a
        # probe must not fail because a sibling module is mid-edit.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import shape as _shape
    except Exception:                                        # noqa: BLE001
        # An unreadable exclusion table means the QUESTION was not answered. It
        # is NOT "no exclusions" -- inventing that would start counting a
        # production service as spare capacity, which is the expensive direction
        # this probe exists to prevent. None keeps the lane in the report with
        # its normal measurement.
        return None
    table = getattr(_shape, "SHAPE_NOT_LANES", None) or {}
    for host, reason in table.items():
        if host.rstrip("/") == key:
            return str(reason)
    return None


def key_for(label):
    """(key, source_var) for a lane; (None, None) when nothing is configured.

    Per-lane first, then the shared fallback. Returns the variable NAME as well
    as the value so a caller can say which knob to turn without ever printing
    the secret itself.
    """
    for name in (key_env_name(label), LANE_KEY_ENV):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip(), name
    return None, None


def owner_excluded_hosts_no_row_can_report(lanes=None):
    """Owner-excluded hosts that NO roster row can ever report on.

    `not_lane_reason()` is called with a roster row's own `base_url`, so an
    entry in `SHAPE_NOT_LANES` that matches no row is read by no code path at
    all: the fact is stored and nothing consults it. MEASURED 2026-12-09
    against this module's own roster and table --

        LANES urls                        6 rows
        SHAPE_NOT_LANES keys              3
        keys matching NO roster row       ['http://127.0.0.1:8000']

    That one is the 5080's vLLM, which the owner stopped on purpose so the
    card could serve miner benching: "clear off the 5080 for testing and don't
    let vllm auto come back". It is deliberately NOT in LANES, because the
    probe never dials a host the owner has taken out of service. With no
    consumer the outcome is the class this file keeps removing: a
    stopped-on-purpose endpoint and a crashed daemon are indistinguishable from
    outside, so a later run reading :8000 -> 000 would report the owner's own
    instruction as a fault, and an operator would be sent to restart a server
    that was killed on purpose mid-bench.

    Naming them is the whole point. An exclusion nobody prints is
    indistinguishable from an exclusion nobody recorded, and the table's own
    docstring records reasons precisely so a router can read them.

    Returns ``[(host, reason), ...]`` sorted by host; ``[]`` when every entry
    is reachable through some row. An UNREADABLE table returns ``None``, not
    ``[]``: the question was not answered, and reporting "no unreportable
    exclusions" would be the fabricated-clean direction. Same convention as
    ``not_lane_reason`` above, which returns None for the same reason.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import shape as _shape
    except Exception:                                        # noqa: BLE001
        return None
    table = getattr(_shape, "SHAPE_NOT_LANES", None) or {}
    roster = {(row[1] or "").rstrip("/") for row in (lanes or LANES)}
    out = [(host, str(reason)) for host, reason in table.items()
           if (host or "").rstrip("/") not in roster]
    out.sort()
    return out


def url_env_name(label):
    """The environment variable that may override this lane's address."""
    slug = "".join(c if c.isalnum() else "_" for c in label).upper()
    return LANE_URL_ENV_PREFIX + slug


def url_for(label, default):
    """(url, source_var, refusal) for a lane.

    ``source_var`` is the NAME of the variable that supplied the address, or
    None when the roster's own default was used. ``refusal`` is a reason the
    override was not applied, or None.

    A refusal is NOT silently skipped. An address that is not an http(s) URL is
    the shape a typo takes, and falling back to the published placeholder would
    report the lane NOT MEASURED while the operator believes they fixed it --
    the same silent-substitution defect this module keeps removing. A refusal is
    returned so the caller can publish it.
    """
    name = url_env_name(label)
    val = (os.environ.get(name) or "").strip()
    if not val:
        return default, None, None
    try:
        parts = urlsplit(val)
    except ValueError as exc:
        return default, name, "unparseable address: %s" % exc
    if parts.scheme not in ("http", "https"):
        return default, name, ("scheme %r is not http or https; got %r"
                               % (parts.scheme or "", val))
    if not parts.netloc:
        return default, name, "address names no host: %r" % val
    return val, name, None


def _request(url, timeout=TIMEOUT, key=None):
    """An open urlopen response, carrying the key when one was configured."""
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    return urllib.request.urlopen(req, timeout=timeout)


def _get(url, timeout=TIMEOUT, key=None):
    with _request(url, timeout, key) as r:
        return json.loads(r.read().decode())


def _status_and_json(url, timeout=TIMEOUT, key=None):
    """Return (http_status, parsed_json_or_None); never raise on 4xx/5xx.

    `_get` raises through urllib on an HTTP error, which is right for a listing
    endpoint that must deliver data. llama.cpp's readiness signal is the
    opposite: a 503 IS the answer (model still loading), so the status has to be
    readable rather than exceptional.
    """
    try:
        with _request(url, timeout, key) as r:
            raw, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        return e.code, None
    try:
        return status, json.loads(raw.decode())
    except ValueError:
        return status, None


def list_models(base_url, kind, timeout=TIMEOUT, key=None):
    """The model names a lane reports. Raises on anything that is not a listing.

    Returns None where the lane CANNOT answer the question, which is different
    from [] (it answered, nothing installed). llama.cpp's /v1/models is key-gated
    on this fleet and answers 401, so a count of 0 there would be a fabricated
    absence -- the same defect this probe exists to catch, one field over.
    """
    base = base_url.rstrip("/")
    if kind == "ollama":
        doc = _get(base + "/api/tags", timeout, key)
        return [m["name"] for m in doc.get("models", [])]
    if kind == "openai":
        doc = _get(base + "/v1/models", timeout, key)
        return [m["id"] for m in doc.get("data", [])]
    if kind == "llamacpp":
        status, doc = _status_and_json(base + "/v1/models", timeout, key)
        if status in (401, 403):
            return None  # key-gated: unknown, never "none installed"
        if status != 200:
            raise ValueError("llamacpp /v1/models answered HTTP %s" % status)
        return [m["id"] for m in (doc or {}).get("data", [])]
    raise ValueError("unknown lane kind: %r" % (kind,))


def list_resident(base_url, kind, timeout=TIMEOUT, key=None):
    """Models the lane currently has LOADED and able to answer right now.

    Returns a list, or None where the question does not apply. Ollama answers
    /api/ps; a hosted OpenAI-shaped portal has no equivalent notion, so it gets
    None ("not applicable") rather than [] ("nothing loaded") -- the two must
    not be confused, which is the whole point of this function.

    /api/ps is a listing endpoint like /api/tags: it reads state and loads
    nothing, so probing cannot evict the model it is measuring.

    llama.cpp answers /health instead: 200 when a model is loaded and serving,
    503 during its load window. That is a readiness signal, not a name list, and
    the name is not recoverable without the key -- so a ready server reports ONE
    resident whose name is marked unknown rather than inventing one.
    """
    base = base_url.rstrip("/")
    if kind == "ollama":
        doc = _get(base + "/api/ps", timeout, key)
        return [m.get("name") or m.get("model") or "?"
                for m in doc.get("models", [])]
    if kind == "llamacpp":
        status, _doc = _status_and_json(base + "/health", timeout, key)
        if status == 200:
            # Ready. The model NAME is behind the key gate, so it is stated as
            # unknown instead of guessed.
            return _loaded_names(base, timeout, key)
        if status == 503:
            return []  # loading: up, but no capacity yet
        raise ValueError("llamacpp /health answered HTTP %s" % status)
    return None


def _loaded_names(base, timeout, key):
    """The name(s) a ready llama.cpp-shaped lane actually reports, or the marker.

    READ, NOT ASSUMED. The name used to be published as UNREADABLE unconditionally
    -- "<loaded; name key-gated>" -- on the reasoning that llama.cpp's /v1/models
    is key-gated so the name is not recoverable. MEASURED 2026-12-01 against the
    3090 vLLM lane on 127.0.0.1:18082: the server answers /health 200 AND
    /v1/models 200 keyless on loopback with {"data":[{"id":"q27b-fast"}]}, while
    this function published

        resident = ['<loaded; name key-gated>']

    So a probe that could read the name said it could not. That is the same
    absent-vs-fabricated-absence class this module exists to catch, one field
    over: `models` carried ['q27b-fast'] and `resident` carried a denial.

    The marker is KEPT for the case it was written for -- a lane that answers
    /health but refuses the listing (401/403) -- so a genuinely key-gated lane
    still reports unknown rather than inventing a name. Any other failure also
    keeps the marker: a listing that errored is not evidence of nothing loaded.
    """
    try:
        names = list_models(base, "llamacpp", timeout, key)
    except Exception:
        return ["<loaded; name key-gated>"]
    if names:
        return list(names)
    return ["<loaded; name key-gated>"]


def read_slots(base_url, kind, timeout=TIMEOUT, key=None):
    """(total_slots, busy_slots) for a llama.cpp server; None where N/A.

    Residency answers "is a model loaded", which is what ``serving`` means. It
    does NOT answer "is this server busy right now": a loaded server with every
    slot free renders identically to a saturated one. MEASURED 2026-11-28 --
    the defiant-vision tunnel answered ``/slots`` with 4 slots, 0 busy, while
    this probe printed ``serving 1`` and nothing else. That is spare capacity
    the fleet report could not see, which is the expensive direction for the
    goal this tool serves: work gets dispatched to a billed lane because the
    local one looked as busy as it can.

    ``/slots`` is a STATE READ. It lists the server's in-flight work and starts
    none, so it satisfies the standing rule that a probe must not perturb what
    it measures. It is also KEY-GATED on some boxes: measured 2026-11-28, q38
    (127.0.0.1:8081 by way of the .232 host) answered 401 and the Inkling
    tunnel (18082) answered 401, while the defiant-vision tunnel (8090)
    answered. A 401 is NOT "no slots" and NOT "0 busy" -- it is "could not
    ask", and the caller must render it as unknown rather than as a measured
    zero. Raising is how this function says so; the caller decides the wording.
    """
    slots, _ctx, _n = read_slot_state(base_url, kind, timeout, key)
    return slots


def read_slot_detail(base_url, kind, timeout=TIMEOUT, key=None):
    """One `/slots` read -> every field the report needs, from ONE read.

    Added because the report needs a fourth fact (`parked`) and the module's own
    rule forbids getting it with a second read: "probing must never perturb what
    it measures, and two reads of a live server can disagree with each other".
    So this carries the three existing fields plus the new one out of the same
    single HTTP GET, and `read_slot_state` stays a thin wrapper over it -- its
    tuple shape is unchanged, which is what keeps the dozen existing callers and
    their tests honest.

    `parked` is the slots whose busy flag is CLEAR but which still hold a task:
    an `id_task` the server has assigned, and prompt tokens it has ingested but
    not advanced. MEASURED 2026-12-04 against the live fleet, nine reads over ~40
    seconds of `3090-defiant` (127.0.0.1:8090), every read identical:

        slot0-2  is_processing false, id_task None
        slot3    is_processing false, id_task 158, n_prompt_tokens 19,
                 n_prompt_tokens_processed 0

    while `fleet_probe` printed `3090-defiant 0/4 ..., MEASURED spare capacity`.
    That is the sharpest form of this repo's standing class: not a zero standing
    in for an absence, but a MAXIMUM standing in for an unmeasured slot. The
    busy flags say what a slot is doing; they do not say whether it is FREE, and
    a slot holding an assigned task is not evidence of freedom.

    It is deliberately NOT counted as busy. Whether that task is reserved work
    about to prefill or state left behind by a finished one cannot be decided
    from this document, and inventing either answer would be the same defect in
    the opposite direction. It is reported as its own named state, so the spare
    capacity figure and the fact that qualifies it travel together.

    `id_task` is compared with `>= 0` rather than tested for presence: a build
    that reports `-1` for an idle slot must not read as holding task 0.
    """
    if kind != "llamacpp":
        # Same N/A discipline as read_slot_state: an ollama lane has no /slots
        # notion at all, and that is not a failed read.
        return {"slots": None, "slot_ctx": None, "slot_ctx_slots": None,
                "parked": None}
    base = base_url.rstrip("/")
    doc = _get(base + "/slots", timeout, key)
    if not isinstance(doc, list):
        raise ValueError("/slots answered %s, not a list" % type(doc).__name__)
    busy = 0
    contexts = []
    parked = []
    for slot in doc:
        if not isinstance(slot, dict):
            continue
        processing = bool(slot.get("is_processing")
                          or slot.get("is_processing_prompt"))
        if processing:
            busy += 1
        n_ctx = slot.get("n_ctx")
        if isinstance(n_ctx, int) and n_ctx > 0:
            contexts.append(n_ctx)
        if not processing:
            task = slot.get("id_task")
            if isinstance(task, int) and task >= 0:
                parked.append({"slot": slot.get("id"), "id_task": task,
                               "prompt_tokens": slot.get("n_prompt_tokens"),
                               "processed": slot.get(
                                   "n_prompt_tokens_processed")})
    return {"slots": (len(doc), busy),
            "slot_ctx": min(contexts) if contexts else None,
            "slot_ctx_slots": len(contexts),
            "parked": parked}


#: The smallest context any slot offers, or None when the server stated none.
#: Named so the render path has one place to ask instead of reading the row key
#: ad hoc in three of them.
def _park_note(row):
    """` [slot N holds task M -- not counted busy, not counted free]`, or "".

    Hoisted to module level on 2026-12-05. It was a closure inside the spare-
    capacity branch, which meant the PARTIAL branch three lines below it could
    not call it and quietly used arithmetic instead. A qualifier that only one
    of two adjacent claims is allowed to consult is not a shared fact; it is a
    paragraph. The partial line's defect below is exactly what that scoping
    bought.
    """
    parked = row.get("parked")
    if not parked:
        return ""
    tasks = ", ".join(
        "slot %s holds task %s" % (p.get("slot"), p.get("id_task"))
        for p in parked)
    return " [%s -- not counted busy, not counted free]" % tasks


def _free_slots(row):
    """Slots that are neither counted busy nor PARKED, or None if unread.

    The one place the free figure is computed, so the arithmetic cannot drift
    away from the qualifier again. `parked` slots are subtracted because a slot
    holding an assigned task is not evidence of freedom -- the same rule the
    spare line follows.

    None (not 0) when /slots was never read: a key-gated lane has no free-slot
    figure at all, and 0 would be a fabricated saturation.
    """
    slots = row.get("slots")
    if not isinstance(slots, tuple) or not slots:
        return None
    total, busy = slots[0], slots[1]
    return total - busy - len(row.get("parked") or [])


def _ctx_suffix(row):
    """`", n_ctx <N>"` when this lane's context was MEASURED, else nothing.

    COVERAGE, not just the figure. MEASURED 2026-12-03, driving
    read_slot_state over five /slots documents: a 4-slot server where ONE slot
    stated n_ctx=4096 produced the identical suffix to a server where all four
    did -- `, n_ctx 4096`. The figure was a real reading; the sentence implied
    it described the whole server. llama.cpp assigns a request to whichever slot
    is free, so the context a caller can rely on is the least ANY slot offers,
    and a min taken over one of four slots is a claim about that slot only. A
    router told "n_ctx 4096" on a server whose other three slots were never
    described has been told the measurement's value and not its scope, which is
    the same defect class as the missing figure this function was written for:
    a real number reported without the fact that decides whether it can be used.

    A fully-covered server renders exactly as before, because that reading IS
    complete and adding words to it would be noise on the common case. A partly
    covered one says how many slots stated a context, so the number and its
    scope travel together.

    WHY THE SUMMARY LINES NEED THIS, measured 2026-12-02: `fleet_probe` printed

        [1] loaded local server(s) with every slot free (MEASURED spare
            capacity: 3090-defiant 0/4)

    and that one certified-free lane answered `/slots` with `n_ctx=4096` on all
    four slots, while `shape.py`'s default shaper model is
    `defiant9b-abliterated:256k` -- 262,144 tokens. So the ONLY lane in the
    fleet whose busy count is readable was certified as spare capacity while
    being 64x too small to hold the policy's own default prompt. A router that
    trusted the line would send the work, hit a context-exceeded failure, and
    fall through to the billed frontier lane -- the exact outcome this probe
    exists to prevent, arrived at THROUGH the probe's own certificate. The
    number was not wrong; it was incomplete.

    An unstated `n_ctx` prints nothing at all. Absent is not 4096 and not 0: a
    server that does not say must not be given a figure, or the field becomes a
    guess on the two lanes whose `/slots` is key-gated and on any server run
    with an older build that omits the key.
    """
    ctx = row.get("slot_ctx")
    if ctx is None:
        return ""
    covered = row.get("slot_ctx_slots")
    slots = row.get("slots")
    total = slots[0] if isinstance(slots, tuple) and slots else None
    if covered is None or total is None or covered >= total:
        # Fully covered, or the total is unknown -- in the second case there is
        # no denominator to state, and inventing one would be a fabricated
        # figure in the field that exists to stop fabricated figures.
        return f", n_ctx {ctx}"
    return f", n_ctx {ctx} ({covered} of {total} slots stated a context)"


def read_slot_state(base_url, kind, timeout=TIMEOUT, key=None):
    """One `/slots` read -> ``((total, busy), slot_ctx, ctx_slots)``.

    `read_slots` is kept as the `(total, busy)` shorthand every existing caller
    and test uses; this is the same single HTTP read with the context carried
    instead of discarded. One read, not two: probing must never perturb what it
    measures, and two reads of a live server can disagree with each other.

    `slot_ctx` is the SMALLEST `n_ctx` across slots, because llama.cpp assigns a
    request to whichever slot is free -- so the context a caller can actually
    rely on is the least any slot offers. Reporting the largest would certify
    capacity that a prompt can still fail to fit inside. The aggregate is a
    choice, and a silent choice is how a figure turns into an unfalsifiable
    claim, so the basis is stated here rather than left to the reader.

    `ctx_slots` is HOW MANY slots stated an `n_ctx` at all, because a minimum
    over one slot and a minimum over four are different facts and the tuple
    could not tell them apart. MEASURED 2026-12-03: one measured slot out of
    four yielded the same ``slot_ctx`` as four measured slots. The count is
    returned rather than folded into a boolean so a consumer can say "1 of 4"
    instead of only "partial".
    """
    if kind != "llamacpp":
        # THREE values, not two. `(total, busy)` is N/A for an ollama lane and
        # so is the coverage count -- but a two-value return in a
        # three-value function raises ValueError at the unpack, and probe()'s
        # except turns that into a slots_error: an ollama lane, whose /slots
        # question does not apply, would report as an attempted-and-failed
        # read. Caught by the both-trees control that pins N/A against error
        # (tests/test_fleet_slots_are_not_residency.py).
        return None, None, None
    detail = read_slot_detail(base_url, kind, timeout, key)
    return detail["slots"], detail["slot_ctx"], detail["slot_ctx_slots"]


def _host_of(url):
    """The MACHINE a lane lives on, not the daemon it reaches.

    Two daemons on one host are one GPU. Measured 2026-11-26: the 5090's ollama
    (”:11434”) and q38's llama.cpp (":8081") are both 203.0.113.10, so
    counting daemons as capacity described one loaded card as two idle lanes.
    """
    key = url.rstrip("/")
    if key in TUNNEL_HOSTS:
        return TUNNEL_HOSTS[key]
    try:
        return urlsplit(url).hostname or url
    except ValueError:
        return url


def host_capacity(rows):
    """Idle capacity per MACHINE, and the daemons whose idleness is misleading.

    A lane's ``serving`` flag answers "is this daemon holding a loaded model".
    Capacity answers "is this GPU free". They come apart whenever one host runs
    two inference servers, and they come apart in the expensive direction: an
    idle ollama daemon on a host whose llama.cpp server has a model loaded reads
    as spare capacity and invites a dispatch onto a busy card.

    Returns (hosts, free, shared, unread_hosts):
      hosts        every host with at least one local daemon
      free         hosts where nothing is serving and at least one daemon answered
      shared       lanes that are idle on a host that is already serving
      unread_hosts hosts where no daemon could answer residency at all
    """
    by_host = {}
    for r in rows:
        # A HOSTED lane has no residency notion (`resident` and
        # `resident_error` both None because the question does not apply). A
        # DOWN lane reaches the same two Nones for the opposite reason: nothing
        # was read because nothing answered. MEASURED 2026-12-03 at 297081a --
        # this one predicate collapsed both, so a local lane that never
        # responded was skipped as if it were hosted and its host appeared in
        # NO line of the report: not free, not shared, not unread.
        #
        # `reachable` is the field that separates them, and it is the right one:
        # it is False exactly when the probe could not get an answer, which is
        # the fact being reported.
        # A HOSTED portal is never local capacity, whether it answered or not.
        # Checked BEFORE the unreachable branch: nous timing out is a hosted
        # lane in trouble, not a local daemon whose residence could not be
        # established, and reporting it as the latter would name a local host
        # that does not exist.
        if r.get("kind") in HOSTED_KINDS:
            continue
        if not r["reachable"]:
            # Not asked -> the host's capacity is UNKNOWN, which is the
            # `unread_hosts` bucket below, not silence.
            by_host.setdefault(_host_of(r["url"]), []).append(r)
            continue
        if r["resident"] is None and r["resident_error"] is None:
            continue  # hosted: no residency notion, not part of local capacity
        by_host.setdefault(_host_of(r["url"]), []).append(r)
    free, shared, unread_hosts = [], [], []
    for host, lanes in by_host.items():
        busy = any(x["serving"] for x in lanes)
        answered = any(x["resident"] is not None for x in lanes)
        if not busy and answered:
            free.append(host)
        if not answered:
            unread_hosts.append(host)
        for x in lanes:
            if busy and x["resident"] is not None and not x["serving"]:
                shared.append(x["lane"])
    return by_host, free, shared, unread_hosts


def shaper_capacity(rows, ollama=None, model=None):
    """Does the lane ROUTING.md rule 1 sends frontier work THROUGH carry its model?

    ``shape.py`` sits in front of every shaped frontier call, and the shaping
    host is the 3090's ollama. That pair was the one lane this probe never
    asked about, so a host that dropped or renamed the model left the policy
    row unexecutable while every probed lane still read UP -- and "the frontier
    call is shaped first" is a claim about a lane nobody checked.

    MEASURED 2026-12-07: ``shape.OLLAMA`` = http://203.0.113.11:11434 and
    ``shape.MODEL`` = defiant9b-abliterated:256k, while that host's /api/tags
    answered only [qwen3.5:27b, nomic-embed-text]. So ``shape()`` raised
    ShaperUnavailable on EVERY default call and the report read
    "[6/6] lanes reachable".

    Returns a dict; ``carried`` is True, False or None, and None means the
    question could not be answered -- never "not installed". That is the same
    distinction ``list_models`` documents and the one this module keeps
    meeting: an unreadable listing is not an empty one.
    """
    out = {"host": None, "model": None, "carried": None, "lane": None,
           "reason": None, "how": None, "label": None}
    try:
        # Imported lazily and by path: shape.py lives beside this file, and a
        # probe must not fail because a sibling module is mid-edit.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import shape as _shape
    except Exception as exc:                                # noqa: BLE001
        out["reason"] = ("shape.py could not be imported (%s), so the shaping "
                         "pair was NOT established" % type(exc).__name__)
        return out
    # A STATED pair (cases 1 and 2 of resolve_lane) versus the DEFAULT ladder
    # (case 3). The distinction is the whole fix: this function used to read
    # `shape.OLLAMA`/`shape.MODEL` unconditionally, and those are the module's
    # IMPORT-TIME globals. MEASURED 2026-12-08: they still read
    #
    #     shape.MODEL = 'defiant9b-abliterated:256k' on 203.0.113.11:11434
    #     globals still at default: True True
    #
    # while shape.py's SHAPE_LADDER had moved to rung 1
    # ('http://203.0.113.11:11434', 'qwen3.5:27b') and `shape.py "<task>"`
    # returned a rewrite in ONE call, exit 0. So the report said
    #
    #     [shaper] ... through 'defiant9b-abliterated:256k': ... 'is not one of
    #     them'
    #
    # i.e. the token lever is OFF, on a box where it was measurably ON. A
    # monitor that cries wolf about a healthy lane is worse than no monitor: it
    # sends someone to "repair" a working lane, and it teaches the reader to
    # discount the very line that must be believed when it is real.
    host_default = getattr(_shape, "_OLLAMA_DEFAULT", None)
    model_default = getattr(_shape, "_MODEL_DEFAULT", None)
    g_host = getattr(_shape, "OLLAMA", None)
    g_model = getattr(_shape, "MODEL", None)
    # A global still equal to its import-time value is NOT a statement -- that
    # is resolve_lane's own rule, quoted here so the two cannot drift.
    if host_default is not None and g_host == host_default:
        g_host = None
    if model_default is not None and g_model == model_default:
        g_model = None

    stated_host = ollama or os.environ.get("SHAPE_OLLAMA") or g_host
    stated_model = model or os.environ.get("SHAPE_MODEL") or g_model

    if stated_host or stated_model:
        host = stated_host or getattr(_shape, "OLLAMA", "")
        want = stated_model or getattr(_shape, "MODEL", "")
        out["how"] = "stated"
        out["host"], out["model"] = host, want
        verdict, detail, listed, lane = _pair_verdict(rows, host, want)
        out["carried"], out["lane"] = verdict, lane
        if verdict is True:
            return out
        out["reason"] = detail
        if listed is not None:
            out["listed"] = listed
        return out

    # (3) the DEFAULT path. shape.py walks SHAPE_LADDER, so this must walk the
    # same list in the same order against the rows it already measured. No
    # socket is opened here: an unprobed rung is UNMEASURED, never absent.
    out["how"] = "ladder"
    ladder = tuple(getattr(_shape, "SHAPE_LADDER", ()))
    if not ladder:
        out["reason"] = ("shape.py exposes no SHAPE_LADDER, so which pair the "
                         "default path would use was NOT established")
        return out
    out["label"] = " -> ".join(m for _h, m in ladder)
    attempts, negatives, unmeasured = [], 0, 0
    for host, want in ladder:
        verdict, detail, listed, lane = _pair_verdict(rows, host, want)
        if verdict is True:
            out["host"], out["model"] = host, want
            out["carried"], out["lane"] = True, lane
            return out
        attempts.append(detail)
        if verdict is None:
            unmeasured += 1
        else:
            negatives += 1
            if listed is not None:
                out["listed"] = listed
    out["host"], out["model"] = ladder[0][0], ladder[0][1]
    # ABSENT requires EVERY rung answered. One rung ruling its model out says
    # nothing while another rung was never measured -- folding that into False
    # is the same ABSENT != ZERO error this module keeps meeting, on the
    # ladder axis instead of the listing axis.
    if negatives and not unmeasured:
        out["carried"] = False
        out["reason"] = ("no rung of shape.py's default ladder resolves: "
                         + "; ".join(attempts))
    else:
        out["carried"] = None
        out["reason"] = ("whether the default ladder resolves was NOT "
                         "established: " + "; ".join(attempts))
    return out


def _pair_verdict(rows, host, model):
    """Is `model` on `host`? True / False / None, plus a sentence and the lane.

    None means the question could not be answered -- host absent from the probed
    rows, host down, or listing gated -- and is never folded into False.

    A PLACEHOLDER ADDRESS IS ITS OWN CAUSE, checked BEFORE `reachable`.

    MEASURED 2026-12-14 at a15248c, one live run of this probe over the real
    roster. shape.py's ladder rung 1 is http://203.0.113.11:11434, an RFC 5737
    TEST-NET address, so `probe()` marks its row

        address_is_placeholder        True
        address_placeholder_reason    documentation address in 203.0.113.0/24
                                      (RFC 5737 TEST-NET)
        unreachable_cause             placeholder_address

    and the report's own section [3] says of those rows, correctly, "configured
    address is a placeholder, so no real machine was dialled". But the [shaper]
    line for the SAME host -- emitted from this function -- read

        shaping host http://203.0.113.11:11434 (3090) did not answer --
        URLError: <urlopen error timed out> -- so whether it carries
        'qwen3.5:27b' was NOT established

    Two opposite accounts of one event in one report: "never dialled" and "dialled
    and timed out". The second is the one an operator acts on, and it is false --
    the 3090 was never contacted at that address, because that address is not the
    3090. Chasing it means chasing a slow host that does not exist, while the
    real reason the token lever is off (the ladder points at a documentation
    address) is stated a few lines away and reads as unrelated.

    The distinction the row already carries is the fix: a placeholder is not a
    dead host, exactly as "never probed" is not "probed and found empty".
    """
    key = host.rstrip("/")
    row = next((r for r in rows
                if (r.get("url") or "").rstrip("/") == key), None)
    if row is None:
        # THREE causes land on `row is None`, and they have opposite remedies.
        #
        # MEASURED 2026-12-20 on DESKTOP-V52NF2O. shape.py's SHAPE_LADDER rung 2
        # is (http://127.0.0.1:11434, qwen2.5:0.5b). That address is THIS box's
        # own ollama -- `netstat -ano` -> pid 53680 `ollama.exe`, and its
        # /api/tags answered with TWO models:
        #
        #     127.0.0.1:11434 -> ['qwen2.5:0.5b', 'qwen2.5:7b']
        #     192.168.1.124:11434 (the 3090) -> ['nomic-embed-text:latest',
        #                                         'qwen3.5:27b']
        #
        # Different machines, different model sets, and rung 2's model is
        # PRESENT. So "whether it carries 'qwen2.5:0.5b' was NOT established" was
        # wrong in a way that matters: it is establishable, by one dial. The
        # report folded that into the same sentence as a documentation address,
        # which no dial can ever settle -- so an operator reading "not
        # established" could not tell "the token lever is inert and the reason
        # is the roster" from "this address is a placeholder and the reason is
        # the ladder".
        #
        # It is still None, not True and not False: the roster genuinely has no
        # row, so no lane measured it, and guessing from a daemon I happened to
        # dial by hand would put an unmeasured fact into a measured report.
        if _is_loopback_self(key):
            return (None,
                    "shaping host %s is THIS machine's own loopback, so its "
                    "model set IS establishable by one dial -- but no roster "
                    "row names it, so no lane measured it and whether it "
                    "carries %r was NOT established. This is not a placeholder "
                    "address and not an unreachable host: the roster does not "
                    "dial loopback, because a daemon on this box loads onto "
                    "the card the owner has reserved. Add a LANES row only "
                    "with the owner's word that the card is free"
                    % (key, model), None, None)
        return (None,
                "%s is not one of the probed lanes, so whether it carries %r "
                "was NOT established" % (key, model), None, None)
    lane = row.get("lane")
    if row.get("address_is_placeholder"):
        return (None,
                "shaping host %s (%s) was NEVER DIALLED -- %s -- so whether it "
                "carries %r is not a property of any real machine"
                % (key, lane, row.get("address_placeholder_reason")
                   or "placeholder address", model), None, lane)
    if not row.get("reachable"):
        return (None,
                "shaping host %s (%s) did not answer -- %s -- so whether it "
                "carries %r was NOT established"
                % (key, lane, row.get("error"), model), None, lane)
    models = row.get("models")
    if models is None:
        return (None,
                "shaping host %s could not be listed, so whether it carries "
                "%r was NOT established" % (key, model), None, lane)
    if model in models:
        return (True, None, None, lane)
    return (False,
            "shaping host %s lists %d model(s) (%s) and %r is not one of them"
            % (key, len(models), ", ".join(models[:6]), model),
            list(models), lane)





def _is_loopback_self(url):
    """True when `url`'s host is THIS machine's own loopback address.

    A loopback address is a real machine -- the one running the probe -- so a
    model question against it CAN be answered. That is the opposite of a
    documentation address, and the two must not share a sentence.

    TUNNEL HOSTS ARE EXCLUDED ON PURPOSE. `TUNNEL_HOSTS` maps
    `127.0.0.1:18082` and `127.0.0.1:8090` to a FAR end: those answer on
    loopback but measure the 3090. Claiming "THIS machine" for them would be
    the same false-locality error this helper exists to prevent, one box over.
    """
    key = (url or "").rstrip("/")
    if key in TUNNEL_HOSTS:
        return False
    try:
        host = urlsplit(key).hostname or ""
    except ValueError:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def probe(label, base_url, kind, timeout=TIMEOUT, key=None):
    """One lane's state. Never raises: a failure IS the measurement.

    ``key`` is optional and, when given, is sent as a bearer token on every
    read. The row records the NAME of the variable that supplied it and never
    the value, so a report can say "this lane was read with a key" without
    writing a secret into a terminal scrollback or a --json file.
    """
    started = time.time()
    key_src = key_for(label)[1] if key else None
    placeholder = placeholder_address_reason(base_url)
    try:
        models = list_models(base_url, kind, timeout, key)
        # Reachable says the process answers; residency says it can serve now.
        # A lane with 7 models installed and none loaded is UP and IDLE, and
        # reporting only "7 models" made those two states identical.
        try:
            resident = list_resident(base_url, kind, timeout, key)
            resident_error = None
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                ValueError, KeyError) as exc:
            resident, resident_error = None, "%s: %s" % (type(exc).__name__, exc)
        try:
            _detail = read_slot_detail(base_url, kind, timeout, key)
            slots = _detail["slots"]
            slot_ctx = _detail["slot_ctx"]
            slot_ctx_slots = _detail["slot_ctx_slots"]
            parked = _detail["parked"]
            slots_error = None
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                ValueError, KeyError) as exc:
            slots, slot_ctx, slot_ctx_slots, parked, slots_error = \
                None, None, None, None, "%s: %s" % (type(exc).__name__, exc)
        return {
            "lane": label,
            "url": base_url,
            # The lane KIND travels on the row so a consumer can tell a hosted
            # portal from a local daemon without re-reading LANES -- and so it
            # can do that on a DOWN lane, where residency says nothing.
            "kind": kind,
            "reachable": True,
            "models": models,
            "model_count": None if models is None else len(models),
            "resident": resident,
            "resident_count": None if resident is None else len(resident),
            "serving": None if resident is None else bool(resident),
            "resident_error": resident_error,
            "slots": slots,
            "slots_error": slots_error,
            # The cause travels WITH the row so the summary never has to
            # re-guess it from a prose sentence, and so --json carries it too.
            "slots_cause": (None if slots_error is None
                            else slots_cause(slots_error)),
            "slot_ctx": slot_ctx,
            # How many slots stated an n_ctx. The figure above is a min over
            # these, so 1 and 4 describe very different servers. None when
            # /slots was never read (a 401, a timeout) -- no read, no count.
            "slot_ctx_slots": slot_ctx_slots,
            # Slots whose busy flag is clear but which still HOLD a task. The
            # spare-capacity line used to certify this lane as free capacity
            # while one slot held an assigned task -- see read_slot_detail.
            "parked": parked,
            "key_source": key_src,
            "latency_ms": round((time.time() - started) * 1000),
            "error": None,
            # Whether this lane's address is a documentation placeholder, and
            # why. Carried on the UP row too: the row schema must not depend on
            # the outcome, and a placeholder address that happens to answer
            # (a local mock, a tunnel bound nearby) is still not a real peer.
            "address_is_placeholder": placeholder is not None,
            "address_placeholder_reason": placeholder,
            # Present on the UP row as None for the same reason slot_cause is:
            # this module's own parity pin asserts a row's SHAPE must not depend
            # on whether the lane happened to answer
            # (test_a_down_row_and_an_up_row_carry_the_same_keys). A down-only
            # key would re-introduce exactly the defect that pin exists for.
            "unreachable_cause": None,
            # The owner's reason this host is out of scope for dispatch, or None.
            # Carried on the row so --json names it too: a router reading the
            # machine surface must see the same exclusion the human line prints.
            "not_lane": not_lane_reason(base_url),
        }
    except (urllib.error.URLError, urllib.error.HTTPError, OSError,
            ValueError, KeyError) as exc:
        return {
            "lane": label,
            "url": base_url,
            "kind": kind,
            "reachable": False,
            # None, NOT []. A down lane could not answer the listing question at
            # all, so it does not know that nothing is installed. MEASURED
            # 2026-12-03 at 297081a: probe() against a closed port and probe()
            # against a live server answering {"models": []} produced
            # BYTE-IDENTICAL models/model_count -- both []/0 -- so `--json`, the
            # machine-readable surface, could not tell a dead lane from an empty
            # live one. The human renderer was safe only because it prints
            # r["error"] and `continue`s before touching these keys; the JSON
            # consumer has no such guard.
            # This is the contract list_models() already documents: "Returns
            # None where the lane CANNOT answer the question, which is different
            # from [] (it answered, nothing installed)". The failure path was
            # the one branch that broke the module's own stated rule.
            "models": None,
            "model_count": None,
            "resident": None,
            "resident_count": None,
            "serving": None,
            "resident_error": None,
            "slots": None,
            "slots_error": None,
            # Carried on the down row too, so the row schema does not depend on
            # whether the lane happened to answer. MEASURED 2026-12-03: this key
            # was present on every up row and ABSENT on every down row, so a
            # consumer did `row["slots_cause"]` and got a KeyError on exactly the
            # lanes it most needed to explain.
            "slots_cause": None,
            "slot_ctx": None,
            "slot_ctx_slots": None,
            # Carried on the down row too, for the reason slot_ctx_slots is: a
            # consumer reading row["parked"] must not get a KeyError on exactly
            # the lanes it most needs to explain.
            "parked": None,
            "key_source": key_src,
            "latency_ms": round((time.time() - started) * 1000),
            "error": "%s: %s" % (type(exc).__name__, exc),
            "address_is_placeholder": placeholder is not None,
            "address_placeholder_reason": placeholder,
            # WHY this lane could not be read. A placeholder address was never
            # dialled against the real machine, so its `reachable` False is not
            # a statement about that machine at all.
            "unreachable_cause": ("placeholder_address" if placeholder
                                  else "connect_failed"),
            # Carried here too, so the row schema does not depend on whether the
            # lane answered -- the same contract slot_cause and parked follow.
            "not_lane": not_lane_reason(base_url),
        }


def probe_all(lanes=LANES, timeout=TIMEOUT):
    """One row per lane, resolving each lane's own key (or none).

    The key is resolved per lane here rather than passed down from main(), so a
    caller that builds its own lane list still gets the same behaviour, and so
    the environment is read at probe time instead of at import.
    """
    rows = []
    for label, url, kind in lanes:
        resolved, source, refusal = url_for(label, url)
        row = probe(label, resolved, kind, timeout, key_for(label)[0])
        row["address_source"] = source
        row["address_refusal"] = refusal
        rows.append(row)
    return rows


def _annotate_hosts(rows):
    """Attach the MACHINE each local lane lives on to the row itself.

    The rendered report has carried machine attribution since 2026-11-26, and
    ``test_fleet_host_capacity.py`` pins that it corrects the lane count down
    to the machine count. ``--json`` -- the surface a ROUTER reads, not a
    human -- carried none of it: no row named its host, so a consumer had to
    re-derive one from ``url``, and ``url`` is the DAEMON.

    MEASURED 2026-12-05 against the live fleet: re-deriving from ``url`` split
    the 3090 into two machines -- ``203.0.113.11`` for its ollama daemon and
    ``127.0.0.1`` for the Inkling and defiant-vision TUNNELS that reach the
    same card -- so the fleet read as 3 machines instead of 2, and the idle
    ollama daemon beside two serving servers read as idle capacity on a free
    host. That is the expensive direction: a router dispatches onto a busy
    GPU, which is the reading this tool exists to prevent in prose and was
    still publishing in machine form.

    ``host_serving`` is a property of the MACHINE, so it is stated even on a
    row whose own daemon is idle -- that is the whole point of the field. A
    hosted portal runs somewhere we cannot name, so its ``host`` is ``None``
    rather than a loopback address: naming one would count a bill as a
    machine. Absent is not zero here either -- ``None`` means "no machine
    claim", never "machine 0".
    """
    by_host, _free, shared, _unread = host_capacity(rows)
    serving_hosts = {h for h, lanes in by_host.items()
                     if any(x["serving"] for x in lanes)}
    idle_on_busy = set(shared)
    for r in rows:
        if r.get("kind") in HOSTED_KINDS:
            r["host"] = None
            r["host_serving"] = None
            r["idle_daemon_on_serving_host"] = None
            continue
        host = _host_of(r["url"])
        r["host"] = host
        r["host_serving"] = host in serving_hosts
        r["idle_daemon_on_serving_host"] = r["lane"] in idle_on_busy
    return rows


def main(argv):
    as_json = "--json" in argv
    rows = probe_all()
    if as_json:
        print(json.dumps(_annotate_hosts(rows), indent=2))
        return 0
    width = max(len(r["lane"]) for r in rows)
    for r in rows:
        if not r["reachable"]:
            # A PLACEHOLDER ADDRESS WAS NEVER DIALLED, SO IT IS NOT "DOWN".
            # MEASURED 2026-12-03 on this box, one report, two opposite
            # accounts of one event: the table printed
            #     3090   DOWN  URLError: <urlopen error timed out>
            # while section [3] below printed
            #     3090   documentation address in 203.0.113.0/24 (RFC 5737)
            #            TEST-NET
            # under "NOT MEASURED -- ... so no real machine was dialled".
            # Both cannot be true. The row already carries the distinction
            # (`unreachable_cause`, `address_placeholder_reason`); the table
            # simply never read it, so the first line an operator reads says
            # "restart that daemon" and the last line says "no daemon was
            # asked". Opposite remedies, and the loud one was wrong.
            #
            # The `error` string is NOT suppressed: on a placeholder row it is
            # the real dial failure (a timeout), and hiding it would mean
            # claiming nothing was attempted. What changes is the verdict word
            # in front of it.
            if r.get("unreachable_cause") == "placeholder_address":
                print("  %-*s NOT DIALLED  %s -- %s"
                      % (width, r["lane"],
                         r.get("address_placeholder_reason")
                         or "placeholder address", r["error"]))
            else:
                print("  %-*s DOWN  %s" % (width, r["lane"], r["error"]))
            continue
        # model_count is None where the lane cannot answer the listing question
        # (a key-gated /v1/models). Rendering that as 0 would report a
        # fabricated absence, which is the defect this probe exists to catch.
        count = "? installed" if r["model_count"] is None \
            else "%d installed" % r["model_count"]
        if r["resident"] is None:
            serving = "hosted"
        elif r["serving"]:
            serving = "serving %d" % r["resident_count"]
            # "serving" says a model is LOADED. It does not say the server is
            # busy, and those two came apart in the direction that costs money:
            # a loaded server with every slot free looked exactly like a
            # saturated one. State the slots when they were read; when the read
            # was refused (key-gated) say UNKNOWN rather than print nothing,
            # because silence there reads as "no spare capacity".
            if r.get("slots") is not None:
                slots_total, slots_busy = r["slots"]
                serving += ", %d/%d slots busy" % (slots_busy, slots_total)
            elif r.get("slots_error"):
                serving += ", slots UNKNOWN"
        else:
            serving = "IDLE 0/%s loaded" % (
                "?" if r["model_count"] is None else r["model_count"])
        print("  %-*s UP    %s, %s, %d ms"
              % (width, r["lane"], count, serving, r["latency_ms"]))
        if r["resident_error"]:
            print("  %-*s       residency unknown: %s"
                  % (width, r["lane"], r["resident_error"]))
    # A HEADLINE THAT PUTS NEVER-DIALLED LANES IN ITS DENOMINATOR READS AS A
    # DEAD FLEET. `up/len(rows)` counted a placeholder row as a lane that was
    # measured and did not answer, because `reachable` is False for both.
    #
    # MEASURED 2026-12-20 on DESKTOP-V52NF2O, one live run over the real roster:
    #
    #   [3/6] lanes reachable
    #   [3] lane(s) NOT MEASURED -- configured address is a placeholder ...
    #       5090, q38, 3090
    #
    # Three lanes were dialled and all three answered. The headline said three
    # of SIX, and the three it counted against the fleet were addresses no real
    # machine owns -- the same report's section [3] says in words that they were
    # never dialled. So the number an operator reads first reports a half-dead
    # fleet whose missing half does not exist, which is the expensive direction
    # here: it invites treating live local capacity as unavailable and falling
    # through to a billed lane.
    #
    # Same class this file already fixes one layer down -- a placeholder address
    # is not a dead host, exactly as "never probed" is not "probed and found
    # empty". The denominator now counts the lanes that were actually dialled,
    # and the never-dialled remainder is stated beside it rather than counted as
    # failure. A roster with no placeholder keeps the exact old sentence, so
    # every existing pin's `[N/N] lanes reachable` still means what it meant.
    _never_dialled = [r for r in rows
                      if r.get("unreachable_cause") == "placeholder_address"]
    _measured = [r for r in rows if r not in _never_dialled]
    up = sum(1 for r in _measured if r["reachable"])
    if _never_dialled:
        print("[%d/%d] lanes reachable (%d never dialled: %s)"
              % (up, len(_measured), len(_never_dialled),
                 ", ".join(r["lane"] for r in _never_dialled)))
    else:
        print("[%d/%d] lanes reachable" % (up, len(rows)))
    # AN EXCLUSION NOBODY PRINTS IS INDISTINGUISHABLE FROM ONE NOBODY RECORDED.
    # `not_lane_reason()` takes a roster row's own base_url, so a table entry
    # matching no row is read by no code path: stored and never consulted.
    # MEASURED 2026-12-09, the table held exactly one such key -- the 5080's
    # vLLM, stopped on the owner's instruction so the card could serve miner
    # benching. Printing it is not decoration: it is the difference between
    # "the owner took this endpoint out of service" and "something died", which
    # have opposite remedies, and the report had no way to say the first.
    unseen = owner_excluded_hosts_no_row_can_report()
    if unseen is None:
        # The table could not be read, so the QUESTION was not answered. An
        # empty list here would read as "no exclusions outside the roster",
        # which is the fabricated-clean direction this module keeps refusing.
        print("[!] owner-excluded host(s) could not be checked -- shape.py "
              "unreadable, so no exclusion outside the roster is claimed")
    elif unseen:
        print("[%d] owner-excluded host(s) OUTSIDE the roster -- not dialled, "
              "so no row above can report them: %s"
              % (len(unseen), ", ".join(host for host, _ in unseen)))
        for host, reason in unseen:
            print("  %-*s       %s" % (width, host, reason))
    # A lane whose configured address is a documentation placeholder was never
    # dialled against the real machine, so it must not be counted among lanes
    # that were measured and found down. `.get` on purpose: a caller that builds
    # its own rows (every test that stubs probe_all) predates these keys, and a
    # missing key must mean "not stated", not KeyError and not "measured down".
    unresolved = [r for r in rows
                  if r.get("unreachable_cause") == "placeholder_address"]
    if unresolved:
        print("[%d] lane(s) NOT MEASURED -- configured address is a "
              "placeholder, so no real machine was dialled: %s"
              % (len(unresolved), ", ".join(r["lane"] for r in unresolved)))
        for r in unresolved:
            print("  %-*s       %s" % (width, r["lane"],
                                        r["address_placeholder_reason"]))
    # The number that was invisible before: local capacity that is up and
    # doing nothing. A reachable-but-idle lane is the expensive default this
    # tool exists to expose, because the router falls through to a billed one.
    #
    # `resident` is None for TWO different situations and they must not be
    # filtered together: a hosted lane has no residency notion at all, while a
    # LOCAL lane whose /api/ps failed is a lane that could not be asked. Building
    # the denominator from `resident is not None` dropped the second kind, so a
    # local lane that answered /api/ps and then failed rendered as if it were
    # not in the fleet -- the count got SMALLER and HEALTHIER than the truth.
    # A lane that never answered is a LOCAL lane whose residency could not be
    # established -- not an absent lane. MEASURED 2026-12-03 at 297081a: with
    # the predicate below, a fleet of one live hosted lane plus two dead local
    # lanes produced no local-capacity line at all, because `local` came out
    # empty and the whole host block is nested in `if local:`. The fleet read
    # smaller and healthier than the truth, which is the expensive direction
    # for a report whose job is to keep work off billed lanes.
    # Hosted portals are excluded by KIND rather than by the all-None shape,
    # because a down lane wears that same shape.
    #
    # LANES THE OWNER DECLARED OUT OF SCOPE ARE EXCLUDED FROM CAPACITY, and named
    # rather than dropped. MEASURED 2026-12-08: 203.0.113.10:8081 is the
    # production 40B vLLM (uvicorn; /slots 404, /metrics 200) and the owner
    # requires coordination before any added load. Counting it in "local lanes
    # SERVING" invites exactly the dispatch it forbids, and printing its 404 as
    # "busy count could not be read" told an operator to set an API key for a
    # production service -- an action that cannot help.
    not_lanes = [r for r in rows if r.get("not_lane")]
    local = [r for r in rows
             if r.get("kind") not in HOSTED_KINDS
             and not r.get("not_lane")
             and (r["resident"] is not None or r["resident_error"] is not None
                  or not r["reachable"])] 
    # A COMPUTED EXCLUSION THAT IS NEVER PRINTED IS THE DEFECT IT EXCLUDES. This
    # list was first written and left unrendered -- the same class this lane
    # convicted in another repo the same day (a field carrying a fact that no
    # consumer reads). The lane is out of the CAPACITY count because including it
    # invites the dispatch the owner forbids; it is out of the SILENCE too,
    # because a fleet that simply omits a serving host reads as a smaller fleet.
    # Named with the owner's own reason, taken from the table rather than retyped.
    if not_lanes:
        print("[%d] host(s) EXCLUDED from capacity by owner policy: %s"
              % (len(not_lanes),
                 "; ".join("%s [%s] -- %s"
                           % (r["lane"], r.get("url"), r["not_lane"])
                           for r in not_lanes)))
    idle = [r for r in local if r["resident"] is not None and not r["serving"]]
    unread = [r for r in local if r["resident"] is None]
    # THREE OPPOSITE REMEDIES WORE ONE PHRASE, and the same report gave one of
    # these lanes the OPPOSITE account a few lines above it. "residency unread"
    # was computed from `resident is None` alone, which is true when the
    # address was never a real machine, when the daemon is dead, and when the
    # daemon answered but /api/ps failed -- and their fixes are, in order: name
    # a real address, start the daemon, fix the read. MEASURED 2026-12-03 at
    # a1117d0 against the run's own row shapes: the 3090 was printed under
    # "residency unread" while section [3] of the SAME report listed it under
    # "NOT MEASURED -- configured address is a placeholder, so no real machine
    # was dialled", and 3090-defiant was printed there while its own table row
    # read DOWN -- URLError actively refused. A reader told to go look at the
    # /api/ps read would restart nothing on a card whose daemon was fine and
    # would rewrite an address that was only ever a placeholder.
    # The bucket stays (it is what keeps these lanes out of the SERVING
    # numerator); each cause inside it is now named separately, and an
    # unrecognised cause stays unclassified rather than being folded into any
    # of them.
    def _unread_cause(r):
        if r.get("unreachable_cause") == "placeholder_address":
            return "never_dialled"
        if not r["reachable"]:
            return "daemon_dead"
        if r.get("resident_error") is not None:
            return "residency_read_failed"
        return "unclassified"
    if local:
        detail = ", ".join(r["lane"] for r in idle) or "none"
        if unread:
            by_cause = {}
            for r in unread:
                by_cause.setdefault(_unread_cause(r), []).append(r["lane"])
            parts = []
            for cause, word in (
                    ("never_dialled", "never dialled -- placeholder address"),
                    ("daemon_dead", "daemon dead -- the address was dialled and "
                                    "refused: start it"),
                    ("residency_read_failed", "reachable but /api/ps failed: "
                                              "fix the read"),
                    ("unclassified", "residency unread, cause unstated")):
                if by_cause.get(cause):
                    parts.append("%s (%s)" % (word, ", ".join(by_cause[cause])))
            detail += "; residency unread: " + "; ".join(parts)
        print("[%d/%d] local lanes SERVING (idle: %s)"
              % (len(local) - len(idle) - len(unread), len(local), detail))
        # MEASURED spare capacity, which is not the same claim as the host line
        # below. A loaded llama.cpp server whose /slots answered 0 busy is a
        # server that CAN take work right now -- the model is loaded, so it
        # cannot fail to load the way the host line warns about. Only lanes
        # whose /slots was actually READ appear here; a key-gated lane is not
        # counted as full, and not counted as free either.
        # `serving` is load-bearing here, not decoration. MEASURED 2026-11-29:
        # a server answering /health 503 (still loading) also answers /slots
        # 200 with every slot free, so this line announced "every slot free"
        # for a server that could not yet take a single request -- the
        # overstatement in the same direction as the missing partial line, and
        # the reason both arms of this predicate are pinned.
        spare = [r for r in local
                 if r.get("slots") is not None and r.get("serving")
                 and r["slots"][0] > 0 and r["slots"][1] == 0]
        if spare:
            # A QUALIFIED certificate. MEASURED 2026-12-04 against the live
            # fleet: the one lane this line certified was `3090-defiant 0/4`,
            # while slot 3 held `id_task 158` with 19 prompt tokens ingested and
            # 0 processed, unchanged over nine reads across ~40 seconds. The
            # busy flags were true and the word "every slot free" was still an
            # overstatement, because a slot holding an assigned task is not
            # evidence of freedom. This is the same defect as the missing
            # partial line and the n_ctx scope note: a real number reported
            # without the fact that decides whether it can be used.
            #
            # The wording states the reservation and does NOT call the slot
            # busy. Which of the two it is -- reserved work about to prefill, or
            # state left behind by a finished task -- cannot be decided from the
            # /slots document, and picking either would be the same defect
            # facing the other way. The number and its qualifier travel
            # together; a lane with no parked slot renders exactly as before.
            # THE HEADLINE AND THE BRACKET MUST MAKE THE SAME CLAIM. MEASURED
            # 2026-12-05 against the live fleet, this line printed
            #
            #   [1] loaded local server(s) with every slot free (MEASURED
            #       spare capacity: 3090-defiant 0/4, n_ctx 4096 [slot 3 holds
            #       task 158 -- not counted busy, not counted free])
            #
            # -- the sentence claimed EVERY SLOT FREE in the same breath as its
            # own bracket reported a slot holding an assigned task. The paren
            # was written to refuse that choice; the headline made it anyway.
            # A qualifier that contradicts the claim it qualifies is decoration,
            # and this is the same shape as the parked note itself: the figure
            # was right and the sentence around it was not.
            #
            # The claim the busy flags actually support is that no slot was
            # COUNTED busy, so that is what the headline says wherever a spare
            # lane carries a parked slot. "every slot free" is kept for the
            # fleet where it is literally true: a qualifier that appears
            # everywhere says nothing, so the clean render must not move.
            # A ZERO-FREE LANE IS NOT SPARE CAPACITY. MEASURED 2026-12-07
            # against the live fleet: `3090-defiant` answered (4 slots, 0 counted
            # busy) with all four slots holding assigned tasks, so its honest
            # free count is 4 - 0 - 4 = 0. It was still printed as
            #
            #   ... (MEASURED spare capacity: 3090-defiant 0/4 busy [4 parked])
            #
            # and every term of that sentence invites the dispatch the tool
            # exists to prevent: the line is filed under CAPACITY, the figure
            # reads `0/4` with "busy" as its only noun, and the head count says
            # one loaded server is spare. A router reading it sends work to a
            # card with no free slot. The older fix in this branch taught the
            # headline to stop claiming "every slot free"; it left the request
            # line still called spare capacity, which is the same defect one
            # step further from the words.
            #
            # The split keeps the two claims apart instead of hedging both:
            # a lane with at least one genuinely free slot stays on the
            # spare-capacity line, and a lane with no free slot moves to its own
            # line that says the capacity was NOT established. Neither lane is
            # silently dropped -- manufacturing silence while removing a false
            # figure is not a fix, and the parked slots are still named.
            has_free = [r for r in spare if _free_slots(r) > 0]
            zero_free = [r for r in spare if _free_slots(r) == 0]
            if has_free:
                any_parked = any(r.get("parked") for r in has_free)
                print(("[%d] loaded local server(s) with no slot counted busy "
                       "(MEASURED spare capacity: %s)" if any_parked else
                       "[%d] loaded local server(s) with every slot free (MEASURED "
                       "spare capacity: %s)")
                      % (len(has_free), ", ".join(
                          "%s 0/%d busy%s%s" % (r["lane"],
                                                 r["slots"][0],
                                                 _ctx_suffix(r),
                                                 _park_note(r))
                          for r in has_free)))
            if zero_free:
                # `0 free` is a measured ZERO here, not an unread field: /slots
                # answered and every slot it listed holds an assigned task.
                print(("[%d] loaded local server(s) with NO free slot despite no "
                       "busy flag (capacity NOT established: %s)")
                      % (len(zero_free), ", ".join(
                          "%s %d/%d free%s%s" % (r["lane"],
                                                 _free_slots(r),
                                                 r["slots"][0],
                                                 _ctx_suffix(r),
                                                 _park_note(r))
                          for r in zero_free)))
        # PARTIAL capacity is capacity too. MEASURED 2026-11-29: a loaded
        # llama.cpp server answering (4, 1) -- three slots free, one busy --
        # matched NO line in this report, because the predicate above demands
        # EVERY slot free. To a router the summary then reads identically to a
        # saturated server, which is precisely the fall-through to a billed
        # lane this tool exists to prevent. The model is resident either way,
        # so a partial server carries the same guarantee the all-free line is
        # built on: it cannot fail to load. Only lanes whose /slots was READ
        # appear here; a 401 lane is neither partial nor full.
        # A PARKED SLOT IS NOT A FREE SLOT HERE EITHER. MEASURED 2026-12-05 by
        # driving main() over a synthetic llama.cpp server: 4 slots, slot 0
        # busy, slot 1 holding id_task 158 with its busy flag CLEAR, slots 2-3
        # free. The line printed
        #
        #   [1] loaded local server(s) with free slots (MEASURED partial
        #       capacity: part 3/4 free)
        #
        # -- 3 free, from `total - busy`, never asking whether any of the
        # remainder were parked. The spare line directly above was taught on
        # 2026-12-04 that a slot holding an assigned task is not evidence of
        # freedom, and this line three below it kept the arithmetic that says
        # it is: the same figure, the same fleet, the same read.
        #
        # It matters in the direction that costs money. 3/4 free invites a
        # dispatch; the honest 2/4 free (with the third slot named as parked)
        # is a different routing decision. Same defect class as the missing
        # partial line and the n_ctx scope note: a real number reported without
        # the fact that decides whether it can be used. And the same shape as
        # the 12-05 headline fix -- a qualifier the neighbouring sentence was
        # allowed to ignore is decoration.
        #
        # The predicate itself is unchanged (`total - busy > 0` and `busy > 0`),
        # deliberately: narrowing it to the honest free count would drop a lane
        # whose remaining slots are ALL parked out of the summary entirely, and
        # manufacturing a new silence while fixing a false figure is not a fix.
        # Such a lane now prints `0/N free` with its parked slots named, which
        # is the true statement.
        partial = [r for r in local
                   if r.get("slots") is not None and r.get("serving")
                   and r["slots"][0] - r["slots"][1] > 0 and r["slots"][1] > 0]
        if partial:
            print("[%d] loaded local server(s) with free slots (MEASURED "
                  "partial capacity: %s)"
                  % (len(partial), ", ".join(
                      "%s %d/%d free%s%s" % (r["lane"],
                                              _free_slots(r),
                                              r["slots"][0],
                                              _ctx_suffix(r),
                                              _park_note(r))
                      for r in partial)))
        gated = [r for r in local
                 if r.get("slots") is None and r.get("slots_error")
                 and r.get("serving")]
        if gated:
            # Name the KNOB, not just the gap. MEASURED 2026-11-29: q38 and the
            # Inkling tunnel both answer 401 on /v1/models AND /slots, so this
            # line printed on every run for two loaded servers forever. A
            # report that says "unknown" and not "unknown because no key was
            # configured, set FLEET_LANE_API_KEY_Q38" is a report that never
            # tells the operator the one action that would turn it into a
            # measurement.
            # THREE states here, not two. MEASURED 2026-11-29: with NO key
            # configured the line blamed the missing key; with a WRONG key
            # configured it said nothing at all, so "you never set the
            # variable" and "you set it and the server rejected it" -- the
            # two failures an operator must distinguish, because one is fixed
            # by setting a variable and the other by correcting its value --
            # rendered identically. The second is the worse one to be silent
            # about: the operator has done the thing the report asked and the
            # report stops talking, which reads as success.
            # EVERY LANE'S OWN KNOB, and only the cause that was measured.
            # Two defects lived in the three lines this replaces:
            #
            # 1. It hinted `key_env_name(unnamed[0])` -- the FIRST unnamed lane
            #    only. MEASURED 2026-12-03 with q38 and 3090-inkling both 401:
            #    the line read "set FLEET_LANE_API_KEY_Q38 or FLEET_LANE_API_KEY"
            #    while the second lane needs FLEET_LANE_API_KEY_3090_INKLING,
            #    which appeared nowhere. The operator sets the one knob printed,
            #    reruns, and 3090-inkling is still dark with the identical
            #    sentence printed again -- the report asks for an action it
            #    cannot accept.
            # 2. It blamed the missing key for every failure. A timeout, a 500,
            #    a 404 and a wrong-shaped payload all got the same sentence; see
            #    the SLOTS_CAUSE_* block above for the six-arm measurement.
            #
            # Grouped by cause so a lane is never explained by a cause it did
            # not have. `auth` is the only bucket where a key is the fix.
            by_cause = {}
            for r in gated:
                c = r.get("slots_cause") or slots_cause(r.get("slots_error"))
                by_cause.setdefault(c, []).append(r)
            hints = []
            authrows = by_cause.pop(SLOTS_CAUSE_AUTH, [])
            unnamed = [r["lane"] for r in authrows if not r.get("key_source")]
            if unnamed:
                # The PHRASE "no API key configured" is load-bearing: two
                # sibling pins assert it, and it is TRUE for this bucket -- an
                # auth refusal with no key set really is an unconfigured key.
                # My first version replaced it and broke both, which is the
                # over-broad-guard mistake in reverse: the fix widened the
                # CAUSE analysis and needlessly changed wording that was right.
                # Every unnamed lane's own knob, then the shared fallback.
                knobs = ", ".join(key_env_name(l) for l in unnamed)
                hints.append("no API key configured; set %s (or one shared %s)"
                             % (knobs, LANE_KEY_ENV))
            for r in authrows:
                if r.get("key_source"):
                    hints.append("%s sent %s and the server refused it"
                                 % (r["lane"], r["key_source"]))
            # Everything else is NOT a key problem, and saying so is the point:
            # an operator must not be sent to set a variable that cannot help.
            for cause, rs in sorted(by_cause.items()):
                lanes = ", ".join(r["lane"] for r in rs)
                why = {
                    SLOTS_CAUSE_TIMEOUT: "the server did not answer /slots in time",
                    SLOTS_CAUSE_HTTP: "the server answered /slots with an HTTP error",
                    SLOTS_CAUSE_SHAPE: "the server answered /slots with a payload that is not a slot list",
                    SLOTS_CAUSE_UNREACHABLE: "the server could not be reached",
                    SLOTS_CAUSE_UNKNOWN: "the /slots read failed for an unrecognised reason",
                }.get(cause, "the /slots read failed")
                hints.append("%s: %s -- no API key fixes this (%s)"
                             % (lanes, why, rs[0].get("slots_error")))
            hint = (" -- " + "; ".join(hints)) if hints else ""
            print("[%d] serving local lane(s) whose busy count could not be "
                  "read (not counted as free): %s%s"
                  % (len(gated), ", ".join(r["lane"] for r in gated), hint))
        # The lane count above is DAEMONS. Capacity is MACHINES, and the two
        # differ whenever one host runs more than one inference server --
        # measured 2026-11-26, the 5090's ollama and q38's llama.cpp are both
        # 203.0.113.10, so an idle ollama daemon beside a loaded llama.cpp
        # server rendered as spare capacity on a card that was already busy.
        # That reading is the expensive direction: it invites a dispatch onto
        # a busy GPU. So state the machine count too, and name the lanes whose
        # idleness is an artifact of which daemon was asked.
        by_host, free, shared, unread_hosts = host_capacity(rows)
        if by_host:
            host_word = "host" if len(by_host) == 1 else "hosts"
            # NOT "idle capacity". This probe deliberately never starts a
            # generation, so the strongest fact it can establish is that no
            # daemon on the host is SERVING right now. Capacity is a
            # different claim, and they came apart in the expensive
            # direction: MEASURED 2026-11-26, the 3090 answered
            # {"models":[]} to /api/ps while every generation on it died
            # "cudaMemGetInfo failed (out of memory)" because inkling held
            # the card. This line called that box "[1/2] idle capacity", and
            # a router reading it dispatches into a host that cannot load,
            # gets nothing back, and falls through to the billed lane this
            # tool exists to keep it off. State what was measured and name
            # the limit beside it.
            line = ("[%d/%d] local %s with no daemon serving "
                    "(capacity NOT established: a listed model can still "
                    "fail to load)") % (len(free), len(by_host), host_word)
            notes = []
            if shared:
                notes.append("idle daemons on a busy host: " + ", ".join(shared))
            if unread_hosts:
                notes.append("residency unread on: " + ", ".join(
                    sorted(unread_hosts)))
            if notes:
                line += " (" + "; ".join(notes) + ")"
            print(line)

    # ROUTING.md rule 1 sends shaped frontier work through shape.py's configured
    # pair, and that pair was the only lane this report never asked about.
    # Printed only when there is something to say, so a healthy shaper leaves
    # the report byte-identical to before this check existed.
    shaper = shaper_capacity(rows)
    if shaper["carried"] is not True:
        # Name the PAIR the policy would actually use. On the default path that
        # is shape.py's ladder, not one model, so a single %r would misdescribe
        # the thing that failed to resolve. MEASURED 2026-12-08: the report used
        # to print the import-time global 'defiant9b-abliterated:256k' while
        # shape.py walked a ladder whose rung 1 (qwen3.5:27b) was present and
        # shaping worked -- a false alarm about a healthy lane.
        subject = shaper.get("label") or shaper["model"]
        print("[shaper] ROUTING.md rule 1 routes shaped frontier calls through "
              "%r: %s" % (subject, shaper["reason"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
