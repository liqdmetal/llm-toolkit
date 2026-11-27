"""`--json` published a fleet a router could not route on.

THE DEFECT THIS PINS
--------------------
The rendered report has carried MACHINE attribution since 2026-11-26, and
``test_fleet_host_capacity.py`` pins that its host line corrects the lane count
down to the machine count. ``--json`` -- the surface a ROUTER reads, not a human
-- carried none of it. No row named its host, so a consumer had to re-derive one
from ``url``, and ``url`` is the DAEMON.

MEASURED 2026-12-05 against the live fleet by re-deriving exactly as a consumer
must::

    203.0.113.10   serving=True   lanes=['5090', 'q38']
    203.0.113.11   serving=False  lanes=['3090']
    127.0.0.1       serving=True   lanes=['3090-inkling', '3090-defiant']

Three machines for a two-machine fleet, and the 3090's idle ollama daemon
beside two serving servers on the SAME card read as idle capacity on a FREE
host. That is the expensive direction: a router dispatches onto a busy GPU, gets
nothing, and falls through to the billed lane this tool exists to keep it off.

The tool already knew better. Its own text report printed, in the same run::

    (idle daemons on a busy host: 5090, 3090)

...and its ``host_capacity()`` returned that fact. ``main()`` computed it, used
it for prose, and threw it away before serialising. So this is not a missing
measurement; it is a measurement withheld from the one consumer that acts
without a human reading a sentence first.

WHAT THE FIX DOES
-----------------
Every ``--json`` row now carries three fields:

  host                         the MACHINE, from ``_host_of`` (tunnel-aware)
  host_serving                 whether ANY daemon on that machine is serving
  idle_daemon_on_serving_host  this lane is idle on a machine that is serving

``host_serving`` is a property of the MACHINE, so it is stated even on a row
whose own daemon is idle -- that is the field's entire purpose. A hosted portal
runs somewhere this tool cannot name, so its three fields are ``None``: naming a
loopback address for a billed portal would count a bill as a machine. ``None``
means "no machine claim", never "machine 0" -- absent is not zero here either.

The live fleet after the fix reports 2 machines, both serving, with both idle
daemons flagged.

HOW THE ARMS ARE SPLIT
----------------------
  TestGuard               ``--json`` must name the machine and the host's serving
                          state. Fails pre-fix BY VALUE: the pre-fix tree
                          serialises the same rows with no ``host`` field at all.
  TestCounterArms         must stay GREEN on BOTH trees: a hosted portal gets no
                          machine claim, two genuinely separate idle hosts are
                          two machines, and a lone serving host is not reported
                          as idle-on-busy.
  TestNegativeControl     materialises ``fleet_probe`` from the PINNED pre-fix
                          blob and shows the same rows serialising with no host
                          attribution, so the guard is not measuring its own
                          stub.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANE_DIR = ROOT / "comms-lane"

sys.path.insert(0, str(LANE_DIR))
import fleet_probe  # noqa: E402

# The document BEFORE the fix, pinned by SHA rather than by `!= HEAD`: a
# comparison against HEAD stops being a negative control the moment the fix is
# committed, because HEAD then moves onto the fixed tree and the arm can only
# fail by ABSENCE (a missing attribute), which is not a measurement.
PREFIX_BLOB = "ef3b2a05f9173dbfe2c785f7da622294512e9704"


def _row(lane, url, *, resident=None, model_count=0, serving=False,
         kind="ollama", reachable=True, slots=None, error=None):
    """One row in the shape ``probe_all`` returns."""
    return {
        "lane": lane, "url": url, "kind": kind, "reachable": reachable,
        "models": ([] if resident is not None else None),
        "model_count": model_count, "resident": resident,
        "resident_count": (len(resident) if resident is not None else None),
        "serving": serving, "resident_error": None, "latency_ms": 1,
        "error": error, "slots": slots, "slots_cause": None,
        "slots_error": None, "parked": None, "slot_ctx": None,
        "slot_ctx_slots": None, "key_source": None,
    }


H5090 = "http://203.0.113.10:11434"
HQ38 = "http://203.0.113.10:8081"
H3090 = "http://203.0.113.11:11434"
TUNNEL_INKLING = "http://127.0.0.1:18082"
TUNNEL_DEFIANT = "http://127.0.0.1:8090"


def _json(module, rows, monkeypatch):
    """Run ``main(["--json"])`` with ``probe_all`` stubbed, return parsed rows."""
    monkeypatch.setattr(module, "probe_all", lambda *a, **k: rows)
    saved, buf = sys.stdout, io.StringIO()
    try:
        sys.stdout = buf
        rc = module.main(["--json"])
    finally:
        sys.stdout = saved
    assert rc == 0
    return json.loads(buf.getvalue())


def _live_shape():
    """The real fleet of 2026-12-05: two machines, both serving."""
    return [
        _row("nous", "http://127.0.0.1:8099", kind="openai", reachable=True,
             resident=None),
        _row("5090", H5090, resident=[], model_count=3),
        _row("q38", HQ38, resident=["<loaded; name key-gated>"],
             model_count=None, serving=True, kind="llamacpp"),
        _row("3090", H3090, resident=[], model_count=7),
        _row("3090-inkling", TUNNEL_INKLING, resident=["<loaded>"],
             model_count=None, serving=True, kind="llamacpp"),
        _row("3090-defiant", TUNNEL_DEFIANT, resident=["<loaded>"],
             model_count=None, serving=True, kind="llamacpp",
             slots=(4, 0)),
    ]


# ------------------------------------------------------------------ guards ---

class TestGuard:
    def test_every_local_row_names_the_machine_it_runs_on(self, monkeypatch):
        """THE GUARD. A router must not have to derive a machine from a daemon."""
        out = _json(fleet_probe, _live_shape(), monkeypatch)
        by_lane = {r["lane"]: r for r in out}
        assert by_lane["5090"]["host"] == "203.0.113.10", (
            "the 5090's ollama daemon lost its machine: %r"
            % (by_lane["5090"].get("host"),))
        assert by_lane["q38"]["host"] == "203.0.113.10", (
            "q38 is the SAME machine as the 5090's ollama: %r"
            % (by_lane["q38"].get("host"),))
        assert by_lane["3090-inkling"]["host"] == "203.0.113.11", (
            "a tunnel to the 3090 is the 3090, not loopback: %r"
            % (by_lane["3090-inkling"].get("host"),))

    def test_the_fleet_is_two_machines_not_three(self, monkeypatch):
        """THE CONSEQUENCE. Re-deriving from `url` split one card into two."""
        out = _json(fleet_probe, _live_shape(), monkeypatch)
        hosts = {r["host"] for r in out if r["host"]}
        assert hosts == {"203.0.113.10", "203.0.113.11"}, (
            "the fleet is 2 machines; --json describes %d (%r). A consumer "
            "re-deriving hosts from `url` counted the 3090 twice, once as its "
            "ollama daemon and once as the loopback tunnels that reach the "
            "same card." % (len(hosts), sorted(hosts)))

    def test_an_idle_daemon_on_a_serving_host_is_flagged(self, monkeypatch):
        """THE EXPENSIVE READING. Idle daemon, busy card, and --json must say so."""
        out = _json(fleet_probe, _live_shape(), monkeypatch)
        by_lane = {r["lane"]: r for r in out}
        for lane in ("5090", "3090"):
            assert by_lane[lane]["serving"] is False, (
                "precondition: that daemon holds no model")
            assert by_lane[lane]["host_serving"] is True, (
                "%s's HOST is serving another model and --json calls the host "
                "idle, which is the reading that invites a dispatch onto a busy "
                "GPU: %r" % (lane, by_lane[lane]))
            assert by_lane[lane]["idle_daemon_on_serving_host"] is True, (
                "%s was not flagged as an idle daemon on a busy host" % (lane,))

    def test_the_serving_lanes_are_not_flagged_as_idle(self, monkeypatch):
        out = _json(fleet_probe, _live_shape(), monkeypatch)
        by_lane = {r["lane"]: r for r in out}
        for lane in ("q38", "3090-inkling", "3090-defiant"):
            assert by_lane[lane]["idle_daemon_on_serving_host"] is False, (
                "a SERVING lane was published as an idle daemon on a busy host: "
                "%s" % (lane,))


# ---------------------------------------------------------------- controls ---

class TestCounterArms:
    """Must stay green on BOTH trees: they assert facts the pre-fix tree has."""

    def test_a_hosted_portal_gets_no_machine_claim(self, monkeypatch):
        """A billed portal is not a machine. Naming loopback would count it."""
        rows = [_row("nous", "http://127.0.0.1:8099", kind="openai",
                     resident=None)]
        out = _json(fleet_probe, rows, monkeypatch)
        assert out[0]["host"] is None, (
            "a hosted portal was given a machine (%r); naming loopback for a "
            "bill counts a bill as a machine" % (out[0].get("host"),))
        assert out[0]["host_serving"] is None, (
            "a hosted portal was given a serving state")
        assert out[0]["idle_daemon_on_serving_host"] is None, (
            "a hosted portal was given an idle-daemon state")

    def test_two_separate_idle_hosts_are_two_machines(self, monkeypatch):
        """Passes on both trees. A fix that always reported one host fails here."""
        rows = [
            _row("a", "http://10.0.0.1:11434", resident=[], model_count=2),
            _row("b", "http://10.0.0.2:11434", resident=[], model_count=5),
        ]
        out = _json(fleet_probe, rows, monkeypatch)
        hosts = {r["host"] for r in out}
        assert hosts == {"10.0.0.1", "10.0.0.2"}, (
            "two idle daemons on two machines must not collapse to one: %r"
            % (hosts,))
        for r in out:
            assert r["host_serving"] is False, (
                "an idle host was reported as serving: %s" % (r["lane"],))
            assert r["idle_daemon_on_serving_host"] is False, (
                "an idle daemon on an IDLE host was flagged as idle-on-busy: %s"
                % (r["lane"],))

    def test_a_lone_serving_host_is_not_flagged_idle(self, monkeypatch):
        rows = [_row("q", HQ38, resident=["<loaded>"], serving=True,
                     kind="llamacpp")]
        out = _json(fleet_probe, rows, monkeypatch)
        assert out[0]["host_serving"] is True
        assert out[0]["idle_daemon_on_serving_host"] is False, (
            "the only daemon on the host is serving; nothing is idle")


# --------------------------------------------------------- negative control ---

def _load_pinned(blob):
    """Materialise ``fleet_probe`` from a pinned blob, in its own name."""
    # encoding is explicit: this file's prose carries em dashes and arrows, and
    # text=True, encoding="utf-8" decodes with the Windows locale (cp1252) here, which dies with
    # UnicodeDecodeError on byte 0x9d inside a comment. A harness that cannot
    # read the tree it pins measures nothing.
    src = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-p", blob],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    name = "fleet_probe_prefix"
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(name, loader=None))
    mod.__file__ = "<%s>" % name
    sys.modules[name] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


class TestNegativeControl:
    def test_the_pinned_pre_fix_tree_publishes_no_host_attribution(
            self, monkeypatch):
        """Fails the guard BY VALUE: the same rows serialise without `host`."""
        pre = _load_pinned(PREFIX_BLOB)
        rows = _live_shape()
        out = _json(pre, rows, monkeypatch)

        assert "host" not in out[0], (
            "the pinned pre-fix blob already carries `host`, so this control is "
            "measuring the wrong tree")
        missing = [r["lane"] for r in out if "host" not in r]
        assert len(missing) == len(out), (
            "pre-fix --json rows unexpectedly carried a host: %r"
            % (sorted(r["lane"] for r in out if "host" in r),))

        # And the defect itself, by value: re-deriving as a consumer must.
        derived = {}
        for r in out:
            if r["kind"] in fleet_probe.HOSTED_KINDS:
                continue
            from urllib.parse import urlsplit
            derived.setdefault(urlsplit(r["url"]).hostname, []).append(r)
        assert len(derived) == 3, (
            "expected the pre-fix consumer to see 3 machines for this 2-machine "
            "fleet, saw %d (%r)" % (len(derived), sorted(derived)))
        free_hosts = [h for h, lanes in derived.items()
                      if not any(x["serving"] for x in lanes)]
        assert "203.0.113.11" in free_hosts, (
            "the pre-fix split should read the 3090's ollama daemon's loopback "
            "host as free while the card serves two models: %r" % (free_hosts,))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
