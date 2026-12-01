"""A lane on a documentation address was never dialled, so it is not "down".

`LANES` carries RFC 5737 TEST-NET addresses on purpose: this file is published,
and a real host or WAN address does not belong in a commit. That redaction is
correct and stays.

What was wrong is that nothing recorded it. `203.0.113.11:11434` cannot answer
on any machine, so the probe reported the lane `DOWN` with a `<urlopen error
timed out>` -- byte-identical to a crashed daemon on a real address.

MEASURED 2026-12-08 on this box: the probe published

    3090    DOWN  URLError: <urlopen error timed out>

while `curl http://<the real 3090>:11434/api/tags` answered **200**, and the
`127.0.0.1:18082` tunnel to that same card answered 200 too. The box was
serving and the probe said the box was unreachable.

Those two readings have OPPOSITE remedies:

  * a placeholder address means the lane was never pointed at a real machine
    -> set a routable address, or reach the card through its tunnel
  * a real address that timed out means the machine is not answering
    -> restart the daemon, check the network

So `placeholder_address_reason()` names the first kind, the row carries
`unreachable_cause`, and `main()` prints those lanes as NOT MEASURED rather
than letting them depress the reachable count as if they had been tried.

An arm below holds the line that a REAL private address (192.168.x, 127.0.0.1)
is NOT a placeholder -- a probe that called every non-routable address a
placeholder would hide a genuinely dead local daemon, which is the opposite
error and the expensive one.
"""

import importlib.util
import io
import json
import pathlib
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMS = ROOT / "comms-lane"
sys.path.insert(0, str(COMMS))

import fleet_probe  # noqa: E402

PREFIX_FILE = "comms-lane/fleet_probe.py"

#: The commit that still HAS the defect. An EXPLICIT blob sha, never ``HEAD``:
#: once this fix lands, ``HEAD:`` would point at the fixed source and the
#: control would prove nothing. Verified present and containing 0 occurrences
#: of "placeholder" before these arms run.
PRE_FIX_BLOB = "634c2d0928b3525898b2ed4f909d0d246bb59a9d"


def _load_from_blob(sha, name):
    source = subprocess.run(
        ["git", "cat-file", "blob", sha],
        cwd=str(ROOT), capture_output=True, check=True,
    ).stdout.decode("utf-8")
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="fleetprefix")) / "fleet_probe.py"
    tmp.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, tmp)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, source


# --------------------------------------------------------------------------- #
# The classifier itself
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("url,needle", [
    ("http://203.0.113.11:11434", "203.0.113.0/24"),
    ("http://203.0.113.10:8081", "203.0.113.0/24"),
    ("http://198.51.100.7:8090", "198.51.100.0/24"),
    ("http://192.0.2.5:8000", "192.0.2.0/24"),
    ("http://[2001:db8::1]:8000", "2001:db8::/32"),
])
def test_testnet_addresses_are_named_as_placeholders(url, needle):
    """Every RFC 5737 / RFC 3849 range, and the reason names the range."""
    reason = fleet_probe.placeholder_address_reason(url)
    assert reason is not None, f"{url} should be a placeholder"
    assert needle in reason, reason
    assert "RFC" in reason, reason


@pytest.mark.parametrize("url", [
    "http://192.168.1.124:11434",
    "http://192.168.1.232:8081",
    "http://127.0.0.1:18082",
    "http://127.0.0.1:8099",
    "http://10.0.0.5:8000",
])
def test_real_private_addresses_are_not_placeholders(url):
    """The opposite error: a dead local daemon must still read as dead."""
    assert fleet_probe.placeholder_address_reason(url) is None, (
        f"{url} is a real address; calling it a placeholder would hide a "
        f"genuinely dead daemon"
    )


def test_example_dot_com_is_a_placeholder():
    assert fleet_probe.placeholder_address_reason(
        "http://example.com:11434") is not None


def test_unspecified_address_is_named_because_it_dials_this_host():
    reason = fleet_probe.placeholder_address_reason("http://0.0.0.0:8000")
    assert reason is not None, reason
    assert "unspecified" in reason, reason


def test_a_url_with_no_host_is_not_called_a_placeholder():
    """A malformed URL is a different defect; do not mislabel it here."""
    assert fleet_probe.placeholder_address_reason("/health") is None


# --------------------------------------------------------------------------- #
# The row contract
# --------------------------------------------------------------------------- #

def test_probe_on_a_placeholder_says_so_and_says_why():
    """The headline arm: never dialled is not the same as down."""
    row = fleet_probe.probe("ph", "http://203.0.113.99:11434", "ollama",
                            timeout=1)
    assert row["reachable"] is False, row
    assert row["unreachable_cause"] == "placeholder_address", row
    assert row["address_is_placeholder"] is True, row
    assert "RFC 5737" in row["address_placeholder_reason"], row


def test_probe_on_a_real_dead_address_says_connect_failed():
    """The same `reachable: False`, a different cause, a different remedy."""
    row = fleet_probe.probe("dead", "http://127.0.0.1:1", "llamacpp",
                            timeout=1)
    assert row["reachable"] is False, row
    assert row["unreachable_cause"] == "connect_failed", row
    assert row["address_is_placeholder"] is False, row


# --------------------------------------------------------------------------- #
# The rendered line
# --------------------------------------------------------------------------- #

def _rows():
    """One placeholder lane and one real-but-dead lane, as probe() emits them.

    Built synthetically rather than by dialling, so this suite adds no socket
    waits to the timing-sensitive tests that run beside it in the full suite.
    The classifier's wiring to probe() is proved by the two arms above, which do
    dial; the summary arms only need rows of the right shape.
    """
    def row(lane, cause, **kw):
        base = {
            "lane": lane, "url": "http://127.0.0.1:1", "kind": "ollama",
            "reachable": False, "models": None, "model_count": None,
            "resident": None, "resident_count": None, "serving": None,
            "resident_error": None, "slots": None, "slots_error": None,
            "slots_cause": None, "slot_ctx": None, "slot_ctx_slots": None,
            "parked": None, "key_source": None, "latency_ms": 1,
            "error": "URLError: <urlopen error timed out>",
            "address_is_placeholder": cause == "placeholder_address",
            "address_placeholder_reason": (
                "documentation address in 203.0.113.0/24 (RFC 5737 TEST-NET)"
                if cause == "placeholder_address" else None),
            "unreachable_cause": cause, "not_lane": None,
        }
        base.update(kw)
        return base

    return [row("ph", "placeholder_address"), row("dead", "connect_failed")]


def test_summary_names_the_unmeasured_lane(monkeypatch):
    """The count line alone let a never-dialled lane read as a failed one."""
    rows = _rows()
    monkeypatch.setattr(fleet_probe, "probe_all", lambda *a, **k: rows)
    monkeypatch.setattr(fleet_probe, "_annotate_hosts", lambda r: r)
    out = io.StringIO()
    with redirect_stdout(out):
        fleet_probe.main([])
    text = out.getvalue()
    assert "NOT MEASURED" in text, text
    assert "203.0.113.0/24" in text, text


def test_summary_does_not_flag_a_lane_whose_rows_predate_these_keys(monkeypatch):
    """Every test that stubs probe_all builds rows without the new keys.

    A missing key must mean "not stated" -- not KeyError, and not "measured
    down". This arm is what keeps the fix from breaking the whole suite.
    """
    stale = [{"lane": "x", "url": "http://203.0.113.9:1", "kind": "ollama",
              "reachable": True, "models": ["m"], "model_count": 1,
              "resident": ["m"], "resident_count": 1, "serving": 1,
              "resident_error": None, "slots": None, "slots_error": None,
              "slots_cause": None, "slot_ctx": None, "slot_ctx_slots": None,
              "parked": None, "key_source": None, "latency_ms": 1,
              "error": None, "not_lane": None}]
    monkeypatch.setattr(fleet_probe, "probe_all", lambda *a, **k: stale)
    out = io.StringIO()
    with redirect_stdout(out):
        fleet_probe.main([])
    text = out.getvalue()
    assert "NOT MEASURED" not in text, (
        "a row without unreachable_cause must not be reported unmeasured"
    )


# --------------------------------------------------------------------------- #
# Negative control, BY VALUE
# --------------------------------------------------------------------------- #

def test_control_pre_fix_blob_has_no_placeholder_concept():
    """The old module cannot tell a documentation address from a dead host.

    A stash-and-rerun control cannot answer here: reverting the source leaves
    `placeholder_address_reason` absent entirely, so an arm would fail with
    AttributeError and prove nothing about the defect. The control has to run
    the OLD module and show it collapses both addresses into one cause.
    """
    pre, source = _load_from_blob(PRE_FIX_BLOB, "fleet_probe_prefix")
    assert "placeholder" not in source, (
        "the pinned pre-fix blob already mentions placeholders -- the control "
        "would pass for the wrong reason"
    )
    assert not hasattr(pre, "placeholder_address_reason"), (
        "the pinned blob already has the helper"
    )
    ph = pre.probe("ph", "http://203.0.113.99:11434", "ollama", timeout=1)
    dead = pre.probe("dead", "http://127.0.0.1:1", "llamacpp", timeout=1)
    # Both are "down" and neither row can say which kind of down it is.
    assert ph["reachable"] is False, ph
    assert dead["reachable"] is False, dead
    assert "unreachable_cause" not in ph, ph
    assert "unreachable_cause" not in dead, dead
    assert "address_is_placeholder" not in ph, ph
