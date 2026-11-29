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
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise BenchmarkError("local telemetry cannot attest to a remote endpoint")
        if os.name != "nt":
            endpoint_ip = "127.0.0.1" if host == "localhost" else host
            ipaddress.ip_address(endpoint_ip)
            cmd = [sys.executable, "-c", REMOTE_GPU_PROBE, str(url.port or (443 if url.scheme == "https" else 80)), str(gpu_index), endpoint_ip]
        else:
            cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"]
    else:
        try:
            endpoint_ip = str(ipaddress.ip_address(host))
        except ValueError as exc:
            raise BenchmarkError("remote GPU attribution requires a numeric endpoint IP") from exc
        if gpu_host.lower() != host.lower():
            cfg = subprocess.run(["ssh", "-G", "--", gpu_host], capture_output=True, text=True, timeout=10, check=True)
            resolved = [line.split(None, 1)[1] for line in cfg.stdout.splitlines() if line.lower().startswith("hostname ")]
            if len(resolved) != 1 or resolved[0].lower() != host.lower():
                raise BenchmarkError("SSH host must resolve through ssh config to the endpoint hostname")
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
    usage = None
    finished = False
    seen_model = False
    done = False
    data = []
    with request(endpoint_url(base_url, "/v1/chat/completions"), payload, api_key, timeout) as response:
        def dispatch():
            nonlocal first, last, usage, finished, done, seen_model
            if not data: return
            raw = "\n".join(data)
            data.clear()
            if raw == "[DONE]":
                done = True
                return
            event = json.loads(raw)
            if not isinstance(event, dict) or event.get("error"):
                raise BenchmarkError("endpoint returned an error event")
            if event.get("model") is not None:
                if event["model"] != model:
                    raise BenchmarkError("response model differs from requested model")
                seen_model = True
            if isinstance(event.get("usage"), dict): usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if any(delta.get(field) for field in ("content", "reasoning", "reasoning_content", "tool_calls")):
                    now = time.monotonic()
                    if first is None: first = now
                    last = now
                if choice.get("finish_reason") is not None: finished = True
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
    if not done or not finished or first is None or last is None:
        raise BenchmarkError("stream did not produce a complete answer")
    if not isinstance(usage, dict):
        raise BenchmarkError("stream omitted token usage")
    p, o = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (p, o)):
        raise BenchmarkError("stream omitted valid prompt or completion token counts")
    return {"ttft_seconds": first-start, "prompt_tokens": p, "output_tokens": o, "decode_seconds": last-first, "request_seconds": end-start, "response_model_verified": seen_model, "_started": start, "_ended": end}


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
    if args.requests < args.concurrency or args.concurrency < 1 or args.max_tokens < 1 or not math.isfinite(args.interval) or args.interval <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise BenchmarkError("requests must be >= positive concurrency; max tokens and interval must be positive")
    if not args.gpu_host or args.gpu_index is None:
        raise ResidencyUnmeasured("GPU telemetry requires --gpu-host and --gpu-index")
    try:
        preflight = gpu_probe(url, args.gpu_host, args.gpu_index, args.timeout)
        if not preflight or not preflight.get("gpu_uuid"):
            raise ResidencyUnmeasured("GPU identity unavailable")
        if args.engine == "ollama" and preflight.get("device_count") != 1:
            raise ResidencyUnmeasured("Ollama aggregate residency cannot be attributed on a multi-GPU host")
        if args.engine == "vllm":
            validate_residency((preflight or {}).get("residency"))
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
    barrier = threading.Barrier(args.concurrency)
    active = 0
    peak_active = 0
    lock = threading.Lock()
    def one(i):
        nonlocal active, peak_active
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
    sampler.start()
    start = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(one, range(args.requests)))
        end = time.monotonic()
    finally:
        stop.set()
        sampler.join(timeout=min(args.timeout, 15) + 1)
    if sampler.is_alive():
        raise ResidencyUnmeasured("telemetry collection did not complete")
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
    if args.engine == "vllm":
        if not all(result["response_model_verified"] for result in results):
            raise ResidencyUnmeasured("vLLM response did not identify the requested model")
        before = preflight["residency"]
        identity = (sorted(before["listener_pids"]), sorted(p["pid"] for p in before["gpu_processes"]))
        for _, _, gpu, row, error in sampled:
            if row is not None and ((sorted(row["listener_pids"]), sorted(p["pid"] for p in row["gpu_processes"])) != identity or gpu.get("gpu_uuid") != preflight.get("gpu_uuid")):
                raise ResidencyUnmeasured("vLLM GPU or process identity changed during the benchmark")
    residency = dict(measured[-1])
    residency["model"] = args.model
    residency["sample_count"] = len(measured)
    residency["sampled_peak_vram_bytes"] = max(row["vram_bytes"] for row in measured)
    residency["failed_sample_count"] = len(failures)
    gpus = [entry[2] for entry in sampled if entry[2] is not None]
    if not gpus or any(g.get("gpu_uuid") != preflight.get("gpu_uuid") or (args.engine == "ollama" and g.get("device_count") != 1) for g in gpus):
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
    for result in results:
        del result["_started"], result["_ended"]
    result = summarize(results, {"residency": residency, "gpu": gpu}, args.concurrency, end-start, args.engine, args.model)
    result["peak_scheduled_client_workers"] = peak_active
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
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run_benchmark(args), indent=2, allow_nan=False))
    except ProductionLoadRefused as exc:
        print(f"ProductionLoadRefused: {exc}", file=sys.stderr)
        return 3
    except ResidencyUnmeasured as exc:
        print(f"ResidencyUnmeasured: {exc}", file=sys.stderr)
        return 4
    except Exception as exc:
        print(f"BenchmarkError: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
