"""A card was full, the daemon said so in its own headline, and it graded as a
server bug.

THE DEFECT, MEASURED 2026-12-16 on DESKTOP-V52NF2O
-------------------------------------------------
`_is_model_load_failure()` substring-matches `_LOAD_FAILURE_MARKERS`, and every
marker was SPACING-EXACT. The 3090 on this box lists `qwen3.5:27b` and cannot
load it; its live 500 body is

    {"error":"llama-server reported out-of-memory during startup:
      ... cudaMemGetInfo failed (out of memory), returning 0/0 ..."}

Driven over four bodies that all name a full card:

    A  live body, inner "out of memory"              -> True
    B  same cause, headline only ("out-of-memory")   -> False   WRONG
    C  "...out-of-memory: cudaMalloc failed..."      -> True    ACCIDENT
    D  "llama-server was killed by the OOM killer"   -> False   WRONG

A and C are right only because a LATER clause in the same long string happens
to be spelled with spaces. Reduce the body to the daemon's own sentence -- what
a shorter or newer build emits -- and the same cause grades as an unrelated 500.

WHY THE FALSE IS EXPENSIVE. In `shape_with_usage`'s HTTPError handler:

    if _is_model_load_failure(body):
        raise ShaperUnavailable(...)   # caller skips to its own prompt
    raise                              # re-raises the raw HTTPError

ROUTING.md rule 1 tells every caller to catch ONLY `ShaperUnavailable`, so a
listed-but-unloadable rung HARD-BLOCKS the work shaping exists to make cheaper
instead of skipping to the raw prompt -- the contract the function's own
docstring states.

WHAT THIS PIN CLAIMS, AND WHAT IT DOES NOT
------------------------------------------
Claimed: the classifier reads the cause, not one spelling of it, and a body
whose only OOM wording is hyphenated raises ShaperUnavailable like its spaced
twin. Prices, latency and capacity claims are not made.

Not claimed: that "oom killer" is a load failure in every context. It is one
here because the process it names is the backend that would have served the
model; a body naming a DIFFERENT process is out of scope and unpinned.
"""
import io
import json
import os
import sys
import urllib.error

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "comms-lane"))

import shape  # noqa: E402

#: A BLOB id, read with `git cat-file blob`. Never `git show <blob>:path`, which
#: is a TREE lookup, and never a revision expression, which slides forward.
PRE_FIX_BLOB = "06b666242b700a1d788b9f8f5f7d1d7124b0f743"

BODIES = {
    "live": ('{"error":"llama-server reported out-of-memory during startup: '
             'ggml_backend_cuda_device_get_memory: cudaMemGetInfo failed '
             '(out of memory), returning 0/0"}'),
    "headline_only": ('{"error":"llama-server reported out-of-memory during '
                      'startup"}'),
    "hyphen_then_alloc": ('{"error":"llama-server reported out-of-memory: '
                          'cudaMalloc failed to allocate CUDA0 buffer"}'),
    "oom_killer": '{"error":"llama-server was killed by the OOM killer"}',
}

#: Two genuinely unrelated 500s. A repair that relabelled every 500 as a load
#: failure would pass every arm above while converting server faults into
#: silent capacity loss, which is the failure mode the marker list is narrow to
#: avoid.
UNRELATED = {
    "nil_map": '{"error":"internal: nil map dereference at runtime.go:412"}',
    "index": '{"error":"index out of range [7] with length 7"}',
}


@pytest.mark.parametrize("name", sorted(BODIES))
def test_every_oom_spelling_names_the_card(name):
    """All four are one cause and must read as one."""
    body = BODIES[name]
    assert shape._is_model_load_failure(body) is True, (
        "%r states the card is full and was not classified as a load failure"
        % name)
    assert shape._load_failure_cause(body) == (
        "the backend reported out of memory"), (
        "%r classified but the cause sentence is %r -- a body that classifies "
        "and matches no cause clause prints 'stated no cause' over a daemon "
        "that named its cause" % (name, shape._load_failure_cause(body)))


@pytest.mark.parametrize("name", sorted(UNRELATED))
def test_an_unrelated_500_stays_fatal(name):
    """NEGATIVE CONTROL. Without this, 'convert 500 to skip' converts every
    server fault into capacity loss nobody sees."""
    assert shape._is_model_load_failure(UNRELATED[name]) is False, (
        "%r is a server bug and was relabelled a capacity problem" % name)


class _Reply:
    """A urlopen return value: usable as a context manager with .read()."""

    def __init__(self, body):
        self._body = body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _stub_urlopen(gen_body):
    """Serve `/api/tags` normally and fail `/api/generate` like the 3090 does.

    MY FIRST DRAFT got this wrong and the arms measured the placeholder check
    instead: it raised the 500 for EVERY url, and pointed at 192.0.2.9 -- a
    TEST-NET documentation address, which `preflight()` refuses before any
    socket is opened. Both arms then failed with the TEST-NET sentence, a
    ShaperUnavailable that has nothing to do with the classifier. A stub must
    answer the questions the code path asks, not one of them.
    """
    tags = json.dumps({"models": [{"name": "qwen3.5:27b"}]}).encode()

    def fake(req, timeout=None, **kw):
        url = getattr(req, "full_url", str(req))
        if url.endswith("/api/tags"):
            return _Reply(tags.decode())
        if url.endswith("/api/ps"):
            return _Reply('{"models": []}')
        raise urllib.error.HTTPError(url, 500, "Internal Server Error", {},
                                     io.BytesIO(gen_body.encode()))

    return fake


def test_the_hyphenated_body_skips_instead_of_hard_blocking(monkeypatch):
    """THE CONTRACT ARM: what a caller following ROUTING.md rule 1 sees."""
    monkeypatch.setattr(shape.urllib.request, "urlopen",
                        _stub_urlopen(BODIES["headline_only"]))
    with pytest.raises(shape.ShaperUnavailable) as caught:
        shape.shape("summarize this", ollama="http://192.168.1.124:11434",
                    model="qwen3.5:27b")
    message = str(caught.value)
    assert "out of memory" in message, (
        "the skip must name the cause, not just the status: %s"
        % message[:200])
    assert "could not be loaded" in message, (
        "this must be the LOAD-FAILURE branch, not some other refusal: %s"
        % message[:200])


def test_an_unrelated_500_still_escapes(monkeypatch):
    """CONTROL for the arm above: the skip must not swallow a real fault."""
    monkeypatch.setattr(shape.urllib.request, "urlopen",
                        _stub_urlopen(UNRELATED["nil_map"]))
    with pytest.raises(urllib.error.HTTPError):
        shape.shape("summarize this", ollama="http://192.168.1.124:11434",
                    model="qwen3.5:27b")


def _pre_fix_module():
    """The pinned blob as a real module, so the control measures BY VALUE."""
    import subprocess

    proc = subprocess.run(
        ["git", "-C", ROOT, "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True)
    if proc.returncode != 0:
        pytest.fail("cannot read pinned blob %s: %s"
                    % (PRE_FIX_BLOB,
                       proc.stderr.decode("utf-8", "replace")[:200]))
    src = proc.stdout.decode("utf-8", "replace")
    if not src.strip():
        pytest.fail("pinned blob %s is empty" % PRE_FIX_BLOB)

    import importlib.util
    spec = importlib.util.spec_from_loader("shape_pre_fix", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["__name__"] = "shape_pre_fix"
    # This module computes host/port defaults at import but reads no __file__,
    # so unlike the sibling control it needs no synthetic path.
    sys.modules["shape_pre_fix"] = mod
    try:
        exec(compile(src, "<pre-fix shape>", "exec"), mod.__dict__)
    finally:
        sys.modules.pop("shape_pre_fix", None)
    return mod


def test_control_the_pre_fix_classifier_misses_the_hyphen():
    """NEGATIVE CONTROL, by value. Must fail for the DEFECT'S reasons."""
    pre = _pre_fix_module()

    # It must still be able to say YES, or the arm below is vacuous -- a blob
    # that classified nothing would "miss the hyphen" for the wrong reason.
    assert pre._is_model_load_failure(BODIES["live"]) is True, (
        "the pinned blob cannot classify ANY oom body, so it is not the "
        "pre-fix classifier and this control measures nothing")

    assert pre._is_model_load_failure(BODIES["headline_only"]) is False, (
        "the pinned blob already classifies the hyphenated body, so it is not "
        "the pre-fix artifact")
    assert pre._is_model_load_failure(BODIES["oom_killer"]) is False
    assert pre._load_failure_cause(BODIES["headline_only"]) != (
        "the backend reported out of memory")
