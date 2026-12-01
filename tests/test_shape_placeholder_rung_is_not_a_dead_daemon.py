"""A rung that carries no routable address is not a rung whose daemon died.

MEASURED 2026-12-09 on this box, pre-fix blob 2a0e2d98, by running it:

    resolve_lane()   # no model=, no ollama=, no SHAPE_* in the environment
    ->  ShaperUnavailable: no shaping lane in the default ladder resolves; tried:
          http://203.0.113.11:11434 listing unreadable (cannot tell whether
             'qwen3.5:27b' is present)
          http://127.0.0.1:11434 listing unreadable (cannot tell whether
             'qwen2.5:0.5b' is present)

Every rung of `SHAPE_LADDER` carries a TEST-NET address, deliberately: this file
is published and a real host or WAN address does not belong in a commit. That
redaction is correct. What was wrong is that nothing recorded it, so the phrase
"listing unreadable" -- which is exactly what a crashed daemon on a real address
reports -- was also what a rung that can never be dialled reported. The two have
opposite remedies: point the rung at a routable address, versus restart a server.
An operator following that message would restart a daemon that was never down.

ROUTING.md rule 1 makes shaping a SOFT dependency, so this refusal is not an
error anyone sees; it becomes "use the caller's own prompt". Shaping therefore
costs nothing and SAVES nothing, and because it fails softly nothing counts what
its absence costs. The defect is invisible and total: every shaped call without
an explicit override silently skipped, and the skip blamed the wrong thing.

The message is now two facts instead of one:

    http://203.0.113.11:11434 is never dialled: documentation address in
    203.0.113.0/24 (RFC 5737 TEST-NET) -- this rung carries no routable address,
    so 'qwen3.5:27b' was never looked for (not a down daemon; point the rung at
    a real host)

WHAT THIS PINS
--------------
1. A documentation address is classified as one, and a real address is not. The
   second half matters more than the first: blaming a live host for being a
   placeholder would hide a genuinely dead local daemon, which is the same
   defect pointing the other way.
2. The refusal names the placeholder cause and does NOT say "listing unreadable"
   for a rung that was never dialled.
3. A real address whose listing genuinely fails STILL says "listing unreadable".
   Without this arm the fix could be "stop saying unreadable", which would be
   worse than the defect.
4. `shape` and `fleet_probe` classify the same address the same way. The list is
   duplicated because fleet_probe imports shape and importing it back would be
   circular; this arm is what keeps the copy honest.
"""
import os
import re
import subprocess
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "comms-lane"))

import shape  # noqa: E402

#: `fleet_probe` is NOT imported here, and that is deliberate. MEASURED
#: 2026-12-09: importing it at module scope in this file turned three unrelated
#: tests red in full-suite order -- test_pool_startup_is_outside_the_coverage
#: _window, test_short_fully_concurrent_batch_is_accepted, and
#: test_a_load_failure_names_the_host_it_tried. Every one of them passed alone
#: and passed beside this file's assertions; the suite went back to its single
#: pre-existing failure the moment this import was removed. A pin that damages
#: the suite it joins is worse than the defect it documents, so the RFC 5737
#: list is read from the sibling's SOURCE below instead of executing the module.
FLEET_PROBE = os.path.join(REPO_ROOT, "comms-lane", "fleet_probe.py")


def _fleet_probe_nets():
    """The RFC 5737 list as `fleet_probe` literally declares it.

    Read from source rather than imported: this compares the VALUES the two
    surfaces act on, and executes nothing that could disturb another test.
    """
    src = open(FLEET_PROBE, encoding="utf-8").read()
    m = re.search(r"^RFC5737_NETS\s*=\s*\(([^)]*)\)", src, re.M)
    assert m, "fleet_probe no longer declares RFC5737_NETS; re-point this arm"
    return tuple(re.findall(r"[\"']([^\"']+)[\"']", m.group(1)))

#: `comms-lane/shape.py` at de137c3, before this fix. A LITERAL blob, never
#: `HEAD:` -- `HEAD:` becomes the fix the moment this is committed.
PRE_FIX_SHAPE = "2a0e2d98"


def _blob(sha):
    return subprocess.run(
        ["git", "-C", REPO_ROOT, "cat-file", "blob", sha],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout


def _module_from(source, name):
    mod = types.ModuleType(name)
    mod.__dict__["__file__"] = os.path.join(REPO_ROOT, "comms-lane", "shape.py")
    previous = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        exec(compile(source, "<" + name + ">", "exec"), mod.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return mod


def _dead(_host, _timeout):
    """A listing that could not be read. `None` is not `[]` -- see the pin's
    own docstring: None means the question could not be asked."""
    return None


# ----------------------------------------------------------- the classification

@pytest.mark.parametrize("url,needle", [
    ("http://203.0.113.11:11434", "RFC 5737"),
    ("http://203.0.113.10:8081", "RFC 5737"),
    ("http://192.0.2.7:11434", "RFC 5737"),
    ("http://198.51.100.9:11434", "RFC 5737"),
    ("http://[2001:db8::1]:11434", "RFC 3849"),
    ("http://example.com:11434", "RFC 2606"),
])
def test_a_documentation_address_is_named_as_one(url, needle):
    reason = shape.placeholder_address_reason(url)
    assert reason is not None, "%s was not recognised as a placeholder" % url
    assert needle in reason


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434",
    "http://192.168.1.124:11434",
    "http://10.0.0.5:11434",
    "http://172.16.4.4:11434",
    "http://localhost:11434",
])
def test_a_real_address_is_not_called_a_placeholder(url):
    """The dangerous direction: a live host blamed for being unroutable would
    hide a genuinely dead daemon behind the wrong remedy."""
    assert shape.placeholder_address_reason(url) is None, (
        "%s is a real address but was reported as documentation" % url)


def test_an_unspecified_address_dials_this_host_not_a_peer():
    reason = shape.placeholder_address_reason("http://0.0.0.0:11434")
    assert reason is not None and "unspecified" in reason


def test_the_two_surfaces_agree_about_every_reserved_net():
    """`shape` restates the RFC 5737 list because `fleet_probe` imports it and a
    circular import is not an option. A copy that drifts would let the shaper and
    the probe disagree about which hosts a router may dispatch onto -- and the
    probe's answer decides NOT MEASURED versus DOWN.

    Compared as VALUES against the sibling's own source, so this holds without
    importing a module that damages other tests' state.
    """
    mine = set(shape.RFC5737_NETS)
    theirs = set(_fleet_probe_nets())
    assert mine == theirs, (
        "the RFC 5737 lists have drifted apart: shape=%r fleet_probe=%r"
        % (sorted(mine), sorted(theirs)))
    # And every net on that shared list is actually classified by the classifier.
    for net in sorted(mine):
        probe_ip = net.rsplit(".", 1)[0] + ".7"
        reason = shape.placeholder_address_reason("http://%s:11434" % probe_ip)
        assert reason is not None and net in reason, (
            "%s is on the shared list but was not classified: %r"
            % (net, reason))


# --------------------------------------------------------------- the refusal

def test_the_refusal_names_the_placeholder_cause():
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=_dead)
    text = str(ei.value)
    assert "is never dialled" in text, text
    assert "RFC 5737" in text, text


def test_the_refusal_does_not_call_a_placeholder_an_unreadable_listing():
    """The measured defect: this exact phrase, for a rung no packet can reach."""
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=_dead)
    text = str(ei.value)
    for url in ("http://203.0.113.11:11434",):
        assert not any(
            line.startswith(url) and "listing unreadable" in line
            for line in text.replace("; ", "\n").split("\n")), (
            "a placeholder rung was still reported as an unreadable listing: %r"
            % text)


def test_a_real_address_that_cannot_be_read_still_says_unreadable():
    """Counter-arm. Without this the fix could be 'stop saying unreadable',
    which would erase the one case where that phrase is correct."""
    ladder = (("http://192.168.1.124:11434", "defiant9b"),)
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=_dead, ladder=ladder)
    text = str(ei.value)
    assert "listing unreadable" in text, text
    assert "is never dialled" not in text, text


def test_the_refusal_still_names_every_rung_it_tried():
    """Pre-existing promise this fix must not break: an operator has to see
    which lanes were attempted."""
    with pytest.raises(shape.ShaperUnavailable) as ei:
        shape.resolve_lane(timeout=1.0, prober=_dead)
    text = str(ei.value)
    for host, _model in shape.SHAPE_LADDER:
        assert host in text, "the refusal did not name %s" % host


# ------------------------------------------------------------ negative control

def test_control_pre_fix_blob_calls_a_placeholder_an_unreadable_listing():
    """Load-bearing control. The pre-fix source, executed by value, reports a
    never-dialled TEST-NET rung with the same phrase a dead daemon reports."""
    pre = _module_from(_blob(PRE_FIX_SHAPE), "_shape_before_placeholder")

    # The pre-fix module has no way to name the cause at all.
    assert not hasattr(pre, "placeholder_address_reason"), (
        "control is vacuous: the pre-fix blob already carries the helper, so "
        "re-pin the blob")

    with pytest.raises(pre.ShaperUnavailable) as ei:
        pre.resolve_lane(timeout=1.0, prober=_dead)
    pre_text = str(ei.value)

    assert "listing unreadable" in pre_text, (
        "control is vacuous: the pre-fix blob no longer reports the unreadable "
        "phrase, so this pin would pass even if the defect returned: %r"
        % pre_text)
    assert "is never dialled" not in pre_text
    assert "RFC 5737" not in pre_text

    # And the fixed module says the opposite for the same input.
    with pytest.raises(shape.ShaperUnavailable) as ei2:
        shape.resolve_lane(timeout=1.0, prober=_dead)
    assert "is never dialled" in str(ei2.value)


def test_control_pre_fix_blob_still_refuses_rather_than_resolving():
    """The blob and the fixed source must agree where nothing is ambiguous, or
    the control is measuring a rewritten file rather than one defect."""
    pre = _module_from(_blob(PRE_FIX_SHAPE), "_shape_before_placeholder_2")
    fleet = {host: {model} for host, model in pre.SHAPE_LADDER}
    prober = lambda host, _t: fleet.get(host)                     # noqa: E731
    a = pre.resolve_lane(timeout=1.0, prober=prober)
    b = shape.resolve_lane(timeout=1.0, prober=prober)
    assert a == b, "a resolvable ladder resolved differently: %r vs %r" % (a, b)
