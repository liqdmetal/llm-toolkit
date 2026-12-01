"""A REFUSAL THAT NAMED A COUNT INSTEAD OF THE SET.

`shape.preflight` refuses a shaped call when the configured model is not on the
shaper host. That refusal is read by an operator choosing a `SHAPE_MODEL`, so the
useful part of it is the SET of models the host actually has. It reported only a
count.

MEASURED 2026-12-07 against the live shaper host 203.0.113.11:11434:

    shape.MODEL      = 'defiant9b-abliterated:256k'
    shape.OLLAMA     = 'http://203.0.113.11:11434'
    /api/tags        = ['nomic-embed-text:latest', 'qwen3.5:27b']
    REFUSAL          = model 'defiant9b-abliterated:256k' is not installed on
                       203.0.113.11:11434 (2 model(s) listed)

It names NEITHER model. The nearest-match hint was empty too, because no
installed name contains 'defiant9b-abliterated', so the operand that was
supposed to help had nothing to say -- and the message reported a count.

THE SAME FACT WAS ALREADY REPORTED CORRECTLY ELSEWHERE. `fleet_probe.py` prints,
for that same host and that same listing:

    shaping host http://203.0.113.11:11434 lists 2 model(s) (qwen3.5:27b,
    nomic-embed-text:latest) and 'defiant9b-abliterated:256k' is not one of them

So one fact reached the operator two ways: actionable from the probe,
unactionable from the shaper -- and the shaper is the one that fires on every
shaped call. Asserting a count is not asserting a set.

WHAT THIS FILE PINS. The refusal must name the installed set, not just its size;
a large set is summarised but still names what it can; and the count stays
beside the names as a tripwire rather than being replaced.

STRUCTURE. The guard calls `preflight` against a stub listing and reads the
exception text, so it runs on the pinned pre-fix module as well as on the fixed
tree. The arm that must fail there fails BY VALUE (the message carries the count
and no name). `name_installed` is a symbol the fix ADDS, so the arm naming it is
kept in its own test -- putting it in the shared guard would make the pre-fix arm
die by AttributeError instead of by value, which measures the loader rather than
the defect.

The pin is a BLOB SHA, never HEAD:<path>: a pre-fix pin loaded from HEAD becomes
the fix the moment the fix is committed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

LANE = Path(__file__).resolve().parents[1] / 'comms-lane'
sys.path.insert(0, str(LANE))
REPO = Path(__file__).resolve().parents[1]  # the repo root, not C:/REPOS

import shape  # noqa: E402  (path set above)

# The committed (pre-fix) blob of comms-lane/shape.py.
PRE_FIX_SHAPE = '2f1dc928168111d902c4dd16914a3ba51b57621f'

WANTED = 'defiant9b-abliterated:256k'


class _TagsOnly:
    """Serves just /api/tags, which is all preflight reads."""

    def __init__(self, names):
        self.names = list(names)
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):                       # noqa: N802
                if self.path.startswith('/api/tags'):
                    body = json.dumps(
                        {'models': [{'name': n} for n in outer.names]}
                    ).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(('127.0.0.1', 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f'http://127.0.0.1:{self.port}'

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        return False


def _edited(monkeypatch, names, wanted):
    """Point the module at the stub host and the missing model."""
    monkeypatch.setattr(shape, 'OLLAMA', names)
    monkeypatch.setattr(shape, 'MODEL', wanted)


def _fixed_shape():
    """The FIXED tree's shape module, imported from the package under test."""
    return shape


def _pre_fix_shape():
    """The pinned PRE-FIX module, executed from the git blob."""
    source = subprocess.run(
        ['git', 'cat-file', 'blob', PRE_FIX_SHAPE],
        cwd=str(REPO), capture_output=True, text=True, encoding='utf-8', check=True,
    ).stdout
    # A pin that quietly acquired the fix would make this control vacuous.
    assert 'name_installed' not in source, (
        f'pre-fix pin {PRE_FIX_SHAPE[:8]} already carries name_installed; the '
        'control no longer measures the defect it was written for')
    assert 'model(s) listed)' in source, (
        f'pre-fix pin {PRE_FIX_SHAPE[:8]} does not carry the count-only refusal '
        'this control was written for')
    name = 'shape_count_only_prefix'
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f'<shape-prefix-{PRE_FIX_SHAPE[:8]}>', 'exec'),
         module.__dict__)
    return module


# ---------------------------------------------------------------------------
# THE GUARD. Fails on the pre-fix tree by value.
# ---------------------------------------------------------------------------


def _assert_refusal_names_the_set(mod, monkeypatch, installed):
    """THE GUARD, factored out so it can be driven against BOTH trees."""
    with _TagsOnly(installed) as url:
        monkeypatch.setattr(mod, 'OLLAMA', url)
        monkeypatch.setattr(mod, 'MODEL', WANTED)
        with pytest.raises(mod.ShaperUnavailable) as caught:
            mod.preflight(timeout=2.0)
    message = str(caught.value)

    for name_in_set in installed:
        assert name_in_set in message, (
            f'the refusal does not name {name_in_set!r}, which the host '
            f'actually lists; a count is not a set. Message: {message}')
    assert str(len(installed)) in message, (
        f'the refusal dropped the count tripwire; Message: {message}')


def test_a_refusal_names_the_models_the_host_lists(monkeypatch):
    _assert_refusal_names_the_set(_fixed_shape(), monkeypatch,
                                  ['nomic-embed-text:latest', 'qwen3.5:27b'])


def test_the_guard_fails_on_the_pinned_pre_fix_source(monkeypatch):
    """The control. Pre-fix the message carries the count and no name, so the
    guard raises BY VALUE rather than by a missing attribute."""
    with pytest.raises(AssertionError) as caught:
        _assert_refusal_names_the_set(
            _pre_fix_shape(), monkeypatch,
            ['nomic-embed-text:latest', 'qwen3.5:27b'])
    assert 'does not name' in str(caught.value), (
        f'the pre-fix tree failed for some other reason than an unnamed model: '
        f'{caught.value}')


# ---------------------------------------------------------------------------
# COUNTER-ARMS. Green on BOTH trees, so the fix cannot buy its pass by refusing
# everything or by changing what counts as a refusal.
# ---------------------------------------------------------------------------


def test_a_present_model_still_passes_preflight(monkeypatch):
    """The fix must not turn a valid route into a refusal."""
    with _TagsOnly(['nomic-embed-text:latest', WANTED]) as url:
        monkeypatch.setattr(shape, 'OLLAMA', url)
        monkeypatch.setattr(shape, 'MODEL', WANTED)
        shape.preflight(timeout=2.0)          # must not raise


def test_an_unreadable_listing_still_does_not_refuse(monkeypatch):
    """A listing that FAILS cannot answer 'is the model present', so it must
    not refuse -- otherwise a healthy box with a sick /api/tags skips every
    shaped call."""
    with _TagsOnly([WANTED]) as url:
        # Point at a port that serves nothing on /api/tags but is reachable.
        monkeypatch.setattr(shape, 'OLLAMA', url)
        monkeypatch.setattr(shape, 'MODEL', WANTED)
        monkeypatch.setattr(shape, '_installed_models', lambda *a, **k: None)
        shape.preflight(timeout=2.0)          # must not raise


def test_a_large_listing_summarises_but_still_names_some(monkeypatch):
    """A host with many models must not produce an unreadable wall, but the
    message must still carry real names."""
    many = [f'model-{i:02d}:latest' for i in range(20)]
    with _TagsOnly(many) as url:
        monkeypatch.setattr(shape, 'OLLAMA', url)
        monkeypatch.setattr(shape, 'MODEL', WANTED)
        with pytest.raises(shape.ShaperUnavailable) as caught:
            shape.preflight(timeout=2.0)
    message = str(caught.value)
    assert 'model-00:latest' in message
    assert f'and {len(many) - shape.INSTALLED_NAMES_SHOWN} more' in message
    assert len(message) < 600, f'the refusal grew into a wall: {len(message)} chars'


def test_name_installed_reads_as_a_set():
    """`name_installed` is added by the fix, so this arm is separate from the
    shared guard on purpose."""
    from shape import INSTALLED_NAMES_SHOWN, name_installed

    assert name_installed({'b:latest', 'a:latest'}) == 'a:latest, b:latest'
    assert name_installed(set()) == ''

    big = {f'n{i:02d}' for i in range(INSTALLED_NAMES_SHOWN + 5)}
    out = name_installed(big)
    assert out.startswith('n00')
    assert out.endswith(f'and 5 more')
