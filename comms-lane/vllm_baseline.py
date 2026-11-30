#!/usr/bin/env python3
"""Benchmark one OpenAI-compatible endpoint with explicit GPU evidence."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class ProductionLoadRefused(Exception):
    """Every endpoint requires explicit authorization before load."""


class ResidencyUnmeasured(Exception):
    """A speed cannot be reported without matched GPU residency evidence."""


class MetricsUnmeasured(Exception):
    """Server concurrency was requested but no sample can be matched to the batch."""


class BenchmarkError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def guard_endpoint(base_url, allow_load):
    url = urllib.parse.urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise BenchmarkError("base URL must be http(s), without credentials, query, or fragment")
    try:
        port = url.port or (443 if url.scheme == "https" else 80)
    except ValueError as exc:
        raise BenchmarkError("invalid endpoint port") from exc
    if not allow_load:
        raise ProductionLoadRefused("endpoint load requires explicit --allow-load")
    return url


def validate_residency(residency, engine=None, model=None):
    if not isinstance(residency, dict) or residency.get("measured") is not True:
        raise ResidencyUnmeasured("matched-model GPU residency was not measured")
    value = residency.get("vram_bytes")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ResidencyUnmeasured("matched-model GPU residency lacks a valid byte count")
    if not residency.get("source"):
        raise ResidencyUnmeasured("matched-model GPU residency lacks a source")
    if model is not None and residency.get("model") != model:
        raise ResidencyUnmeasured("residency is not associated with the requested model")
    if engine == "vllm" and (not residency.get("listener_pids") or not residency.get("gpu_processes")):
        raise ResidencyUnmeasured("vLLM residency lacks listener-to-GPU-process association")
    if engine == "ollama" and residency.get("source") != "ollama /api/ps matched model":
        raise ResidencyUnmeasured("Ollama residency lacks matched /api/ps evidence")
    return residency


def endpoint_url(base_url, path):
    base = base_url.rstrip("/")
    if base.endswith("/v1") and path.startswith("/v1/"):
        base = base[:-3]
    return base + path


def request(url, payload=None, api_key=None, timeout=300):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return OPENER.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout)


PROMETHEUS_GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting")


def metrics_url_for(base_url, metrics_url):
    """Metrics evidence must come from the origin that serves the endpoint."""
    endpoint = urllib.parse.urlsplit(base_url)
    metrics = urllib.parse.urlsplit(metrics_url)
    if metrics.scheme not in ("http", "https") or not metrics.hostname or metrics.username or metrics.password or metrics.query or metrics.fragment:
        raise BenchmarkError("metrics URL must be http(s), without credentials, query, or fragment")
    def origin(url):
        return (url.scheme, url.hostname.lower(), url.port or (443 if url.scheme == "https" else 80))
    if origin(metrics) != origin(endpoint):
        raise BenchmarkError("metrics URL must share the endpoint's scheme, host, and port")
    if metrics.path in ("", "/"):
        metrics = metrics._replace(path="/metrics")
    return urllib.parse.urlunsplit(metrics)


def parse_prometheus(text, names, model=None):
    """Parse gauges without ever mixing label sets.

    Per metric, either every series carries a model_name label (then only the
    requested model is used) or none does (then exactly one series is allowed).
    Labeled and unlabeled series for the same metric, or several unlabeled
    ones, cannot be attributed and are refused instead of summed.
    """
    series = {name: [] for name in names}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 2)
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        if name not in series:
            continue
        try:
            number = float(parts[1])
        except ValueError:
            continue
        if not math.isfinite(number) or number < 0:
            continue
        label = re.search(r'model_name="([^"]*)"', parts[0])
        series[name].append((label.group(1) if label else None, number))
    values = {}
    provenance = {}
    for name, rows in series.items():
        labeled = [row for row in rows if row[0] is not None]
        unlabeled = [row for row in rows if row[0] is None]
        if labeled and unlabeled:
            raise MetricsUnmeasured(f"server metrics mix labeled and unlabeled {name} series")
        if len(unlabeled) > 1:
            raise MetricsUnmeasured(f"server metrics expose several unlabeled {name} series")
        models = sorted({row[0] for row in labeled})
        if labeled and model is None and len(models) > 1:
            raise MetricsUnmeasured(f"server metrics name several models for {name}; a model is required")
        matched = labeled if labeled else unlabeled
        if model is not None and labeled:
            if model not in models:
                raise MetricsUnmeasured("server metrics do not name the requested model")
            matched = [row for row in labeled if row[0] == model]
        values[name] = sum(row[1] for row in matched) if matched else None
        provenance[name] = {"series_used": len(matched), "model_name_labeled": bool(labeled),
                            "models_seen": models if labeled else []}
    return {"values": values, "provenance": provenance}


def metrics_snapshot(metrics_url, model, api_key, timeout):
    """One read-only GET for the server's own request gauges."""
    with request(metrics_url, api_key=api_key, timeout=min(timeout, 10)) as response:
        text = response.read().decode("utf-8", "replace")
    parsed = parse_prometheus(text, PROMETHEUS_GAUGES, model)
    values = parsed["values"]
    if values["vllm:num_requests_running"] is None:
        raise MetricsUnmeasured("server metrics omitted vllm:num_requests_running")
    scopes = {name: parsed["provenance"][name]["model_name_labeled"]
              for name in PROMETHEUS_GAUGES if values[name] is not None}
    attribution = ("model-scoped" if all(scopes.values())
                   else "process-wide" if not any(scopes.values()) else "mixed")
    return {"running": values["vllm:num_requests_running"],
            "waiting": values["vllm:num_requests_waiting"],
            "provenance": parsed["provenance"], "attribution": attribution}


def ollama_residency(base_url, model, timeout):
    with request(endpoint_url(base_url, "/api/ps"), timeout=timeout) as response:
        body = json.load(response)
    models = body.get("models")
    if not isinstance(models, list):
        raise ResidencyUnmeasured("Ollama /api/ps omitted models")
    hits = [m for m in models if isinstance(m, dict) and model in (m.get("name"), m.get("model"))]
    if len(hits) != 1:
        raise ResidencyUnmeasured("Ollama model is not uniquely loaded in /api/ps")
    m = hits[0]
    total, vram = m.get("size"), m.get("size_vram")
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0 or isinstance(vram, bool) or not isinstance(vram, int) or vram < 0:
        raise ResidencyUnmeasured("Ollama /api/ps omitted model size or VRAM size")
    return {"measured": True, "source": "ollama /api/ps matched model", "model": model, "vram_bytes": vram, "model_bytes": total}


# Remote collection uses only fixed code plus validated integer arguments. A
# worker must descend from a process holding the endpoint's listening socket.
REMOTE_GPU_PROBE = r'''
import ipaddress,json,os,re,subprocess,sys
port=int(sys.argv[1]); index=int(sys.argv[2]); endpoint=ipaddress.ip_address(sys.argv[3])
interfaces=json.loads(subprocess.check_output(['ip','-json','address','show'],text=True,timeout=8))
addresses={ipaddress.ip_address(a['local']) for i in interfaces for a in i.get('addr_info',[]) if a.get('local')}
if endpoint not in addresses: raise RuntimeError('endpoint IP is not assigned to the GPU host')
def query(args):
 return subprocess.check_output(['nvidia-smi']+args,text=True,timeout=8).strip().splitlines()
gpu=query(['--query-gpu=index,uuid,name,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'])
gpu=[x.split(', ') for x in gpu if x.strip()]
g=[x for x in gpu if int(x[0]) == index]
if len(g)!=1: raise RuntimeError('GPU index not found')
g=g[0]
def number(x):
 try: return float(x)
 except ValueError: return None
memory=number(g[3])
out={'gpu_index':index,'gpu_uuid':g[1],'gpu_name':g[2], 'device_count':len(gpu), 'device_used_bytes':None if memory is None else int(memory*1048576), 'power_w':number(g[4]), 'temperature_c':number(g[5]), 'residency':None}
inodes=set()
for f in ['/proc/net/tcp','/proc/net/tcp6']:
 try:
  for line in open(f).read().splitlines()[1:]:
   x=line.split()
   address,hexport=x[1].split(':')
   if int(hexport,16)!=port or x[3]!='0A': continue
   raw=bytes.fromhex(address)
   if len(raw)==4: raw=raw[::-1]
   else: raw=b''.join(raw[i:i+4][::-1] for i in range(0,16,4))
   bound=ipaddress.ip_address(raw)
   bound4=getattr(bound,'ipv4_mapped',None)
   if bound.is_unspecified or bound==endpoint or bound4==endpoint: inodes.add(x[9])
 except FileNotFoundError: pass
parents={}; listeners=set()
if len(inodes)!=1: raise RuntimeError('endpoint listener missing or ambiguous')
for name in os.listdir('/proc'):
 if not name.isdigit(): continue
 pid=int(name)
 try:
  stat=open('/proc/%d/stat'%pid).read(); parents[pid]=int(stat[stat.rfind(')')+2:].split()[1])
  for fd in os.listdir('/proc/%d/fd'%pid):
   try:
    target=os.readlink('/proc/%d/fd/%s'%(pid,fd))
    if target.startswith('socket:[') and target[8:-1] in inodes: listeners.add(pid)
   except OSError: pass
 except (OSError,ValueError,IndexError): pass
def related(pid):
 seen=set()
 while pid and pid not in seen:
  if pid in listeners: return True
  seen.add(pid); pid=parents.get(pid,0)
 return False
apps=query(['--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'])
matched=[]
for row in apps:
 x=[v.strip() for v in row.split(',')]
 if len(x)!=3 or not x[0].isdigit() or x[1]!=g[1] or not related(int(x[0])): continue
 n=number(x[2])
 if n is None: raise RuntimeError('GPU process memory unavailable')
 matched.append({'pid':int(x[0]),'vram_bytes':int(n*1048576)})
if len(listeners)!=1: raise RuntimeError('endpoint listener process missing or ambiguous')
if matched:
 out['residency']={'measured':True,'source':'nvidia-smi GPU processes descended from endpoint listener', 'vram_bytes':sum(x['vram_bytes'] for x in matched),'listener_pids':sorted(listeners),'gpu_processes':matched}
print(json.dumps(out))
'''


def gpu_probe(url, gpu_host, gpu_index, timeout):
    if gpu_host is None:
        return None
    if gpu_index is None or gpu_index < 0:
        raise BenchmarkError("--gpu-index is required with --gpu-host")
    host = url.hostname
    if gpu_host == "local":
        try:
            local_endpoint = ipaddress.ip_address(host)
        except ValueError as exc:
            raise BenchmarkError("local GPU attribution requires a numeric loopback endpoint") from exc
        if not local_endpoint.is_loopback:
            raise BenchmarkError("local telemetry cannot attest to a remote endpoint")
        if os.name != "nt":
            endpoint_ip = str(local_endpoint)
            cmd = [sys.executable, "-c", REMOTE_GPU_PROBE, str(url.port or (443 if url.scheme == "https" else 80)), str(gpu_index), endpoint_ip]
        else:
            cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"]
    else:
        try:
            endpoint_ip = str(ipaddress.ip_address(host))
        except ValueError as exc:
            raise BenchmarkError("remote GPU attribution requires a numeric endpoint IP") from exc
        cfg = subprocess.run(["ssh", "-G", "--", gpu_host], capture_output=True, text=True, timeout=10, check=True)
        resolved = [line.split(None, 1)[1] for line in cfg.stdout.splitlines() if line.lower().startswith("hostname ")]
        try:
            config_ip = ipaddress.ip_address(resolved[0]) if len(resolved) == 1 else None
        except ValueError:
            config_ip = None
        if config_ip != ipaddress.ip_address(endpoint_ip):
            raise BenchmarkError("SSH host must resolve through ssh config to the endpoint IP")
        script = "python3 -c " + shlex.quote(REMOTE_GPU_PROBE) + " " + str(url.port or (443 if url.scheme == "https" else 80)) + " " + str(gpu_index) + " " + shlex.quote(endpoint_ip)
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", gpu_host, script]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=min(timeout, 15), check=True)
    if gpu_host == "local" and os.name == "nt":
        rows = [line.split(",") for line in result.stdout.splitlines()]
        rows = [[value.strip() for value in row] for row in rows]
        matches = [row for row in rows if len(row) == 6 and row[0].isdigit() and int(row[0]) == gpu_index]
        if len(matches) != 1:
            raise BenchmarkError("GPU index not found")
        row = matches[0]
        def number(value):
            try: return float(value)
            except ValueError: return None
        memory = number(row[3])
        return {"gpu_index": gpu_index, "gpu_uuid": row[1], "gpu_name": row[2], "device_count": len(rows), "device_used_bytes": None if memory is None else int(memory * 1048576), "power_w": number(row[4]), "temperature_c": number(row[5]), "residency": None}
    return json.loads(result.stdout)


def read_stream(base_url, model, prompt, max_tokens, api_key, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": max_tokens}
    start = time.monotonic()
    first = last = None
    content_chunks = 0
    usage = None
    finish_reason = None
    response_id = None
    seen_model = False
    done = False
    data = []
    with request(endpoint_url(base_url, "/v1/chat/completions"), payload, api_key, timeout) as response:
        def dispatch():
            nonlocal first, last, content_chunks, usage, finish_reason, response_id, done, seen_model
            if not data: return
            raw = "\n".join(data)
            data.clear()
            if raw == "[DONE]":
                done = True
                return
            event = json.loads(raw)
            if not isinstance(event, dict) or event.get("error"):
                raise BenchmarkError("endpoint returned an error event")
            event_id = event.get("id")
            if event_id is not None:
                if not isinstance(event_id, str) or not event_id:
                    raise BenchmarkError("response ID is invalid")
                if response_id is not None and event_id != response_id:
                    raise BenchmarkError("response ID changed during the stream")
                response_id = event_id
            if event.get("model") is not None:
                if event["model"] != model:
                    raise BenchmarkError("response model differs from requested model")
                seen_model = True
            if isinstance(event.get("usage"), dict): usage = event["usage"]
            choices = event.get("choices")
            if choices is None:
                choices = []
            if not isinstance(choices, list) or len(choices) > 1:
                raise BenchmarkError("stream has multiple or invalid choices")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise BenchmarkError("stream choice is invalid")
                index = choice.get("index")
                if index is not None and (isinstance(index, bool) or not isinstance(index, int) or index != 0):
                    raise BenchmarkError("stream choice index is not zero")
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise BenchmarkError("stream delta is invalid")
                reason = choice.get("finish_reason")
                if finish_reason is not None and (delta or reason is not None):
                    raise BenchmarkError("stream continued after finish")
                if any(delta.get(field) for field in ("content", "reasoning", "reasoning_content", "tool_calls")):
                    now = time.monotonic()
                    if first is None: first = now
                    last = now
                    content_chunks += 1
                if reason is not None:
                    if reason not in ("stop", "length"):
                        raise BenchmarkError("stream returned an unsupported finish reason")
                    finish_reason = reason
        for raw_line in response:
            line = raw_line.decode("utf-8", "strict").rstrip("\r\n")
            if not line:
                dispatch()
                if done: break
            elif line.startswith("data:"):
                part = line[5:]
                data.append(part[1:] if part.startswith(" ") else part)
        dispatch()
    end = time.monotonic()
    if response_id is None:
        raise BenchmarkError("stream omitted a response ID")
    if not done or finish_reason is None or first is None or last is None:
        raise BenchmarkError("stream did not produce a complete answer")
    if not isinstance(usage, dict):
        raise BenchmarkError("stream omitted token usage")
    p, o = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (p, o)):
        raise BenchmarkError("stream omitted valid prompt or completion token counts")
    if o == 0 or o > max_tokens:
        raise BenchmarkError("completion token count contradicts the output or token limit")
    return {"ttft_seconds": first-start, "prompt_tokens": p, "output_tokens": o, "decode_seconds": last-first, "request_seconds": end-start, "finish_reason": finish_reason, "content_chunks": content_chunks, "response_model_verified": seen_model, "_started": start, "_ended": end}


def request_overlap(results, declared):
    """Measure client in-flight overlap; ends precede starts at the same instant."""
    events = []
    for result in results:
        start, end = result["_started"], result["_ended"]
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise BenchmarkError("request interval is invalid")
        events.extend(((start, 1), (end, -1)))
    events.sort()
    active = peak = 0
    last = events[0][0]
    full_time = 0.0
    for instant, change in events:
        if active == declared:
            full_time += instant - last
        active += change
        peak = max(peak, active)
        last = instant
    if peak != declared:
        raise BenchmarkError("requests did not reach declared client concurrency")
    return peak, full_time


def coverage_fraction(full_time, window_seconds):
    """Fraction of a named window spent at exactly the declared concurrency."""
    if not math.isfinite(full_time) or not math.isfinite(window_seconds) or full_time < 0 or window_seconds <= 0:
        raise BenchmarkError("invalid concurrency coverage interval")
    return full_time / window_seconds


def concurrency_coverage(full_time, window_seconds):
    """Require most of the measured client window, including startup and tail, at load."""
    fraction = coverage_fraction(full_time, window_seconds)
    if fraction < 0.90:
        raise BenchmarkError("declared concurrency was sustained for less than 90% of the measured client window")
    return fraction


def summarize(results, telemetry, concurrency, wall_seconds, engine, model):
    residency = validate_residency(telemetry.get("residency"), engine, model)
    if not results or wall_seconds <= 0:
        raise BenchmarkError("benchmark has no completed requests")
    output_tokens = sum(x["output_tokens"] for x in results)
    decodes = [(x["output_tokens"]-1)/x["decode_seconds"] for x in results if x["output_tokens"] > 1 and x["decode_seconds"] > 0]
    return {"engine": engine, "model": model, "declared_concurrency": concurrency,
            "completed_requests": len(results), "wall_seconds": wall_seconds,
            "ttft_seconds_median": statistics.median(x["ttft_seconds"] for x in results),
            "prompt_tokens": sum(x["prompt_tokens"] for x in results), "output_tokens": output_tokens,
            "decode_tok_s_median_approx": statistics.median(decodes) if decodes else None,
            "throughput_output_tok_s": output_tokens/wall_seconds,
            "residency": residency, "gpu": telemetry.get("gpu"), "samples": results}


def run_benchmark(args):
    url = guard_endpoint(args.base_url, args.allow_load)
    metrics_url = metrics_url_for(args.base_url, args.metrics_url) if getattr(args, "metrics_url", None) else None
    if args.requests < args.concurrency or args.concurrency < 1 or args.max_tokens < 1 or not math.isfinite(args.interval) or args.interval <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise BenchmarkError("requests must be >= positive concurrency; max tokens and interval must be positive")
    if not args.gpu_host or args.gpu_index is None:
        raise ResidencyUnmeasured("GPU telemetry requires --gpu-host and --gpu-index")
    try:
        preflight = gpu_probe(url, args.gpu_host, args.gpu_index, args.timeout)
        if not preflight or not preflight.get("gpu_uuid"):
            raise ResidencyUnmeasured("GPU identity unavailable")
        if type(preflight.get("device_count")) is not int or preflight["device_count"] != 1:
            raise ResidencyUnmeasured("residency cannot be attributed on an unknown or multi-GPU host")
        if args.engine == "vllm":
            validate_residency((preflight or {}).get("residency"))
    except ResidencyUnmeasured:
        raise
    except Exception as exc:
        raise ResidencyUnmeasured("GPU telemetry or endpoint-associated vLLM process unavailable at preflight") from exc
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not key:
        raise BenchmarkError("API key environment variable is missing")
    stop = threading.Event()
    sampled = []
    failures = []
    def probe():
        while not stop.is_set():
            probe_start = time.monotonic()
            try:
                gpu = gpu_probe(url, args.gpu_host, args.gpu_index, args.timeout)
                res = ollama_residency(args.base_url, args.model, args.timeout) if args.engine == "ollama" else (gpu or {}).get("residency")
                sampled.append((probe_start, time.monotonic(), gpu, res, None))
            except Exception as exc:
                sampled.append((probe_start, time.monotonic(), None, None, type(exc).__name__))
            stop.wait(args.interval)
    sampler = threading.Thread(target=probe, daemon=True)
    metrics = []
    def metrics_probe():
        while not stop.is_set():
            metrics_start = time.monotonic()
            try:
                sample = metrics_snapshot(metrics_url, args.model, key, args.timeout)
                metrics.append((metrics_start, time.monotonic(), sample["running"], sample["waiting"], None,
                                {"series": sample["provenance"], "attribution": sample["attribution"]}))
            except Exception as exc:
                metrics.append((metrics_start, time.monotonic(), None, None, type(exc).__name__, None))
            stop.wait(args.interval)
    metrics_sampler = threading.Thread(target=metrics_probe, daemon=True) if metrics_url else None
    barrier = threading.Barrier(args.concurrency)
    active = 0
    peak_active = 0
    lock = threading.Lock()
    worker_spans = []
    def one(i):
        nonlocal active, peak_active
        entered = time.monotonic()
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            if i < args.concurrency:
                barrier.wait(timeout=args.timeout)
            return read_stream(args.base_url, args.model, args.prompt, args.max_tokens, key, args.timeout)
        finally:
            with lock:
                active -= 1
            worker_spans.append((entered, time.monotonic()))
    sampler.start()
    if metrics_sampler is not None:
        metrics_sampler.start()
    start = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(one, range(args.requests)))
        end = time.monotonic()
    finally:
        stop.set()
        sampler.join(timeout=min(args.timeout, 15) + 1)
        if metrics_sampler is not None:
            metrics_sampler.join(timeout=min(args.timeout, 15) + 1)
    if sampler.is_alive():
        raise ResidencyUnmeasured("telemetry collection did not complete")
    if metrics_sampler is not None and metrics_sampler.is_alive():
        raise MetricsUnmeasured("server metrics collection did not complete")
    # A full probe must occur during a request: pool startup and shutdown are
    # part of wall time but cannot establish that request's residency.
    sampled = [entry for entry in sampled if any(
        entry[0] >= request["_started"] and entry[1] <= request["_ended"]
        for request in results)]
    measured = []
    for _, _, gpu, row, error in sampled:
        if error or row is None:
            if measured or args.engine == "vllm":
                raise ResidencyUnmeasured("residency probe failed after a verified sample")
            failures.append(error or "no matched residency")
            continue
        validate_residency(row)
        measured.append(row)
    if not measured:
        raise ResidencyUnmeasured("no matched-model residency was captured during the benchmark")
    for result in results:
        if not any(entry[0] >= result["_started"] and entry[1] <= result["_ended"]
                   and entry[3] is not None and entry[4] is None for entry in sampled):
            raise ResidencyUnmeasured("no residency sample was captured during every request")
    if not all(result["response_model_verified"] for result in results):
        raise ResidencyUnmeasured(f"{args.engine} response did not identify the requested model")
    if args.engine == "vllm":
        before = preflight["residency"]
        identity = (sorted(before["listener_pids"]), sorted(p["pid"] for p in before["gpu_processes"]))
        for _, _, gpu, row, error in sampled:
            if row is not None and ((sorted(row["listener_pids"]), sorted(p["pid"] for p in row["gpu_processes"])) != identity or gpu.get("gpu_uuid") != preflight.get("gpu_uuid")):
                raise ResidencyUnmeasured("vLLM GPU or process identity changed during the benchmark")
    server_metrics = None
    if metrics_url:
        inside = [entry for entry in metrics if any(
            entry[0] >= request["_started"] and entry[1] <= request["_ended"] for request in results)]
        usable = [entry for entry in inside if entry[4] is None]
        if not usable:
            errors = sorted({entry[4] for entry in inside if entry[4]})
            if errors:
                raise MetricsUnmeasured("server metrics probe failed during the benchmark: " + ", ".join(errors))
            raise MetricsUnmeasured("no server metrics sample was captured during a request")
        running = [entry[2] for entry in usable]
        waiting = [entry[3] for entry in usable if entry[3] is not None]
        # A peak is only meaningful inside one attribution scope. Per metric, the
        # label state and series count must be identical in every sample: swapped
        # or changing scopes would put incomparable readings under one peak, and a
        # pair-level "mixed" label cannot detect a swap between the two metrics.
        scopes = {}
        for name, index in (("vllm:num_requests_running", 2), ("vllm:num_requests_waiting", 3)):
            present_samples = [entry for entry in usable if entry[index] is not None]
            if 0 < len(present_samples) < len(usable):
                raise MetricsUnmeasured(
                    f"server metric presence changed during the benchmark for {name}: "
                    f"present in {len(present_samples)} of {len(usable)} samples")
            signatures = {(entry[5]["series"][name]["model_name_labeled"],
                           tuple(entry[5]["series"][name]["models_seen"]),
                           entry[5]["series"][name]["series_used"])
                          for entry in usable if entry[index] is not None}
            if len(signatures) > 1:
                detail = ", ".join(
                    "%s models=%s series=%d" % ("model-scoped" if signature[0] else "process-wide",
                                                list(signature[1]), signature[2])
                    for signature in sorted(signatures))
                raise MetricsUnmeasured(f"server metric scope changed during the benchmark for {name}: {detail}")
            scopes[name] = next(iter(signatures))[0] if signatures else None
        present = [flag for flag in scopes.values() if flag is not None]
        attribution = ("model-scoped" if all(present)
                       else "process-wide" if not any(present) else "mixed")
        server_metrics = {
            "source": "vLLM Prometheus /metrics",
            "url": metrics_url,
            "scope": "process-wide vLLM gauges sampled inside this batch; other clients on the endpoint may be included",
            "proves_this_batch_ran_concurrently": False,
            "metric_names": list(PROMETHEUS_GAUGES),
            "series": usable[-1][5]["series"],
            "attribution": attribution,
            "may_include_other_clients": True,
            "sample_interval_seconds": args.interval,
            "sample_count": len(usable),
            "failed_sample_count": len(inside) - len(usable),
            "peak_requests_running_within_batch_window": max(running),
            "median_requests_running_within_batch_window": statistics.median(running),
            "peak_requests_waiting_within_batch_window": max(waiting) if waiting else None,
            "declared_client_concurrency": args.concurrency,
            "peak_requests_running_at_least_declared_client_concurrency": max(running) >= args.concurrency,
            "samples": [{"seconds_into_batch": round(entry[0] - start, 3),
                         "requests_running": entry[2], "requests_waiting": entry[3],
                         "attribution": entry[5]["attribution"]} for entry in usable],
        }
    residency = dict(measured[-1])
    residency["model"] = args.model
    residency["model_evidence"] = (
        "server-reported model alias matches request; GPU process allocation is "
        "listener-associated, not verified model-weight bytes"
        if args.engine == "vllm" else
        "Ollama /api/ps uniquely matched model and reported aggregate size_vram"
    )
    residency["sample_count"] = len(measured)
    residency["sampled_peak_vram_bytes"] = max(row["vram_bytes"] for row in measured)
    residency["failed_sample_count"] = len(failures)
    gpus = [entry[2] for entry in sampled if entry[2] is not None]
    if not gpus or any(g.get("gpu_uuid") != preflight.get("gpu_uuid") or type(g.get("device_count")) is not int or g["device_count"] != 1 for g in gpus):
        raise ResidencyUnmeasured("GPU identity unavailable or changed during benchmark")
    gpu = None
    if gpus:
        def peak(field):
            values = [g[field] for g in gpus if g.get(field) is not None]
            return max(values) if values else None
        gpu = {"gpu_index": gpus[-1].get("gpu_index"), "gpu_uuid": gpus[-1].get("gpu_uuid"), "gpu_name": gpus[-1].get("gpu_name"),
               "sampled_peak_device_vram_bytes": peak("device_used_bytes"), "sampled_peak_power_w": peak("power_w"),
               "sampled_peak_temperature_c": peak("temperature_c"), "sample_count": len(gpus), "failed_sample_count": len(failures)}
    if peak_active != args.concurrency:
        raise BenchmarkError("declared client concurrency was not offered")
    peak_inflight, full_time = request_overlap(results, args.concurrency)
    # Coverage is measured between the first worker entry and the last worker
    # exit; pool creation and result collection are outside that window.
    worker_window = (max(exit for _, exit in worker_spans) - min(entry for entry, _ in worker_spans)
                     if worker_spans else 0.0)
    coverage = concurrency_coverage(full_time, worker_window)
    batch_fraction = coverage_fraction(full_time, end - start)
    for result in results:
        del result["_started"], result["_ended"]
    result = summarize(results, {"residency": residency, "gpu": gpu}, args.concurrency, end-start, args.engine, args.model)
    result["peak_scheduled_client_workers"] = peak_active
    result["peak_client_inflight_requests"] = peak_inflight
    result["seconds_at_declared_client_inflight"] = full_time
    result["fraction_of_client_window_at_declared_client_inflight"] = coverage
    result["fraction_of_batch_wall_at_declared_client_inflight"] = batch_fraction
    result["client_worker_window_seconds"] = worker_window
    result["coverage_gate"] = {
        "gated_fraction": "fraction_of_client_window_at_declared_client_inflight",
        "window": "client_worker_window_seconds",
        "threshold": 0.90,
    }
    result["server_metrics"] = server_metrics
    result["endpoint"] = args.base_url
    result["recorded_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result["requested_requests"] = args.requests
    result["max_tokens"] = args.max_tokens
    result["temperature"] = 0
    result["prompt_sha256"] = hashlib.sha256(args.prompt.encode("utf-8")).hexdigest()
    result["telemetry_interval_seconds"] = args.interval
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--engine", choices=("vllm", "ollama"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--prompt", default="Explain in detail how a hash table handles collisions.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--allow-load", action="store_true")
    parser.add_argument("--gpu-host", help="local or SSH host/alias resolving to endpoint hostname")
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--api-key-env")
    parser.add_argument("--metrics-url", help="optional same-origin read-only Prometheus /metrics URL for vLLM gauges")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run_benchmark(args), indent=2, allow_nan=False))
    except ProductionLoadRefused as exc:
        print(f"ProductionLoadRefused: {exc}", file=sys.stderr)
        return 3
    except MetricsUnmeasured as exc:
        print(f"MetricsUnmeasured: {exc}", file=sys.stderr)
        return 5
    except ResidencyUnmeasured as exc:
        print(f"ResidencyUnmeasured: {exc}", file=sys.stderr)
        return 4
    except BenchmarkError as exc:
        print(f"BenchmarkError: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"BenchmarkError: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
