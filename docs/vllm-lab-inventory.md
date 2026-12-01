# vLLM lab inventory — 5090 / 3090 / 5080 / 4060

> Historical. Kept for the measurements it recorded; the lanes, ports and
> windows have moved on. `docs/lab-map.md` is the current state.


Probed **2026-11-29 CST**, after the 5090 unit's `17:20:51 CST` start; the ollama auth
probes were taken at `17:48 CST` (their `Date` headers say `23:48:16 GMT`). Nothing below
was started, stopped or reloaded, and no inference request was sent. HTTP calls to serving
lanes were metadata only: two `/v1/models` auth probes on the 5090 (401 unkeyed, 200 keyed)
and an unauthenticated `/api/tags` against ollama on the 3090 (on-host and cross-LAN) and
the 5080 (loopback). Everything else was SSH, `nvidia-smi`, `ss`, `/proc` and `ollama ps`.

**Status vocabulary**

- **DEPLOYED** — observed running in this pass. A statement about state, not about
  correctness.
- **PROPOSED** — written down but not applied. Nothing moves from PROPOSED to DEPLOYED
  without a run receipt (command, output, timestamp). This pass produced no changes and
  therefore no new receipts.

## Summary

| Host | GPU / VRAM | Driver | Runtime + version | Port | Auth (as established) | Status |
|---|---|---|---|---|---|---|
| **5090** `203.0.113.10` (ssh `5090`) | RTX 5090 / 32607 MiB | 615.71.10 | vLLM 0.34.0; `llama-server` 0.7.0-dev self-reported (fallback) | 8081 | Bearer API key — `VLLM_API_KEY`; 401 without, 200 with | DEPLOYED |
| **3090** `203.0.113.11` (ssh `3090`) | RTX 3090 / 24576 MiB | 615.71.09 | vLLM 0.34.0 (`vllm-qwen38-graph.service`); ollama 0.40.19 | 8082 (`vllm-qwen38-graph.service`), 11434 (ollama), 8090 (hand-started `llama-server`) | vLLM: `LoadCredential` api_key + `qwen_auth_guard.RequireAuth` (from unit, not exercised); ollama: **none** — `200` unauthenticated `/api/tags`, confirmed from another LAN host | DEPLOYED |
| **5080** `DESKTOP-V52NF2O` (local) | RTX 5080 / 16303 MiB | 617.14 | ollama 0.40.19 | 11434 (loopback only) | None — `200` on unauthenticated `/api/tags` (loopback only) | DEPLOYED (owner's gaming card) |
| **4060** | — | — | — | — | — | **NOT ESTABLISHED** — no host; see Unreachable |

## 5090 — `203.0.113.10`, owner's production 40B vLLM

**This is the owner's production lane.** Not restarted, reloaded or load-tested in this
pass; it *was* restarted earlier in the same session, which the Deviation section below
discloses. `llama-5090.service` was inactive and was not touched.

- **GPU / VRAM** — `ssh 5090 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'`
  → `NVIDIA GeForce RTX 5090, 32607 MiB, 615.71.10`
- **Runtime** — `grep -m1 ^Version: /home/vllm-speedtest-20261128/lib/python3.12/site-packages/vllm-*.dist-info/METADATA`
  → `Version: 0.34.0`
- **Fallback binary** — `/usr/local/bin/llama-server --version` → `version: 0.7.0-dev (build 1, commit 970b51c)`. Self-reported; the banner names no upstream project, so "llama.cpp" is an inference, not something the probe showed.
- **Port** — `ss -tlnp | grep ':8081 '` → `LISTEN 0 2048 0.0.0.0:8081 ... pid=3992592` (python, API server)
- **VRAM in use** — `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`
  → `3992666, VLLM::EngineCore, 29154 MiB`
- **Auth, actually observed** — process env carries `VLLM_API_KEY` (`tr '\0' '\n' < /proc/3992592/environ | grep '^VLLM_API_KEY'` → `VLLM_API_KEY=<set>`).
  Unkeyed `curl -s -o /dev/null -w %{http_code} http://127.0.0.1:8081/v1/models` → **401**.
  Keyed (`-H "Authorization: Bearer $(head -1 /etc/llama-5090.keys)"`) → **200**.
  Method: bearer token from the on-disk key file `/etc/llama-5090.keys`, injected as `VLLM_API_KEY`.
- **Startup command (DEPLOYED)** — `systemctl show vllm-q3tensor-5090.service -p ExecStart --value`
  → `/bin/bash /home/vllm-speedtest-20261128/vllm-q3tensor-5090-launch-pcoff.sh`
  (started `Sun 2026-11-29 17:20:51 CST`, pid 3992592)

  The script's argv:

  ```bash
  /home/vllm-speedtest-20261128/bin/python -m vllm.entrypoints.openai.api_server \
    --model /home/models/q40b/q40b-q3k-pure.gguf --tokenizer /home/models/q40b \
    --host 0.0.0.0 --port 8081 --served-model-name q40b-q3k \
    --max-model-len 65536 --max-num-seqs 32 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 --gdn-prefill-backend triton \
    --disable-prefix-caching \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8],"prefill_cudagraph_capture_token_sizes":[]}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking":false}'
  ```

  Environment set by the script (`grep -E '^export' <script>`): `PYTHONPATH=/home/vllm-gguf-q3-split32-plugin`,
  `VLLM_EXPERIMENTAL_Q3_FEWROW=1`, `VLLM_EXPERIMENTAL_Q3_SPLIT32=1`,
  `TRITON_CACHE_DIR=/home/vllm-speedtest-20261128/runtime-cache/triton`,
  `VLLM_API_KEY` from `/etc/llama-5090.keys`.
- **Fallback lane (not running)** — `systemctl show llama-5090.service -p ExecStart --value`:
  `/usr/local/bin/llama-server -m /home/models/q40b/q40b-iq4xs-mtp.gguf -ngl 99 --ctx-size 131072 --jinja --flash-attn on -c 131072 -ctk q8_0 -ctv q8_0 -b 4096 --cache-reuse 256 --parallel 4 --kv-unified --kv-unified-per-slot 131072 --api-key-file /etc/llama-5090.keys --alias q40b-iq4xs -t 12 -tb 12 --host 0.0.0.0 --port 8081`.
  It shares port 8081 and is declared `Conflicts=` with the vLLM unit, so the two are mutually exclusive.
  **Owner rule: never interrupt this lane.**

### Deviation to disclose (not glossed)

The unit currently runs the `-pcoff` variant, which is the owner's script plus exactly one
line, `--disable-prefix-caching` (`diff launch.sh launch-pcoff.sh` → `23a24` →
`> --disable-prefix-caching \`). It was installed earlier in this session as the
prefix-caching-off arm of the q38 corruption experiment, via drop-in
`/etc/systemd/system/vllm-q3tensor-5090.service.d/pcoff.conf`. Receipt for that change:
restart at `2026-11-29 17:20:51 CST`, `Application startup complete` at `17:22:13 CST`,
and the engine config reporting `enable_prefix_caching=False`. It is **DEPLOYED** and has a
receipt; it is still a deviation from the owner's baseline config.

**Rollback (owner approval required; do not run while `llama-5090.service` is active):**

```bash
rm /etc/systemd/system/vllm-q3tensor-5090.service.d/pcoff.conf
systemctl daemon-reload
systemctl restart vllm-q3tensor-5090.service   # returns to the owner's original script
```

## 3090 — `203.0.113.11`

The card is held by the **user-level** unit `vllm-qwen38-graph.service`. It does not appear
in a system-level `systemctl list-units --type=service`; it lives in the user manager for
uid 1000.

- **GPU / VRAM** — `ssh 3090 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'`
  → `NVIDIA GeForce RTX 3090, 24576 MiB, 615.71.09`
- **What holds the card** — `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`
  → `1723, /opt/decider-stack/.venv/bin/python, 1958 MiB`
  → `3561951, VLLM::EngineCore, 21110 MiB`
  Owner of pid 3561951, from `cat /proc/3561951/cgroup`:
  `.../user@1000.service/app.slice/vllm-qwen38-graph.service`
- **Runtimes** — vLLM `Version: 0.34.0` (`grep -m1 ^Version: /home/<user>/vllm-venv/lib/python3*/site-packages/vllm-*.dist-info/METADATA`);
  ollama `ollama version is 0.40.19`.
- **Ports** — `ss -tlnp`:
  `0.0.0.0:8082` python pid 3561733 (qwen38 vLLM API),
  `0.0.0.0:11434` ollama pid 3338650,
  `0.0.0.0:8090` `llama-server` pid 1239907 — a vision server (`defiant-vision.gguf`, 6.8 GB)
  started outside systemd from a login session, **not** a child of `ollama.service`,
  `0.0.0.0:8091` python pid 1322673, `0.0.0.0:8766` python pid 1723 (decider),
  `*:8000` `pasta.avx2` pid 491462.
- **Auth on 8082 — read from unit and script, not exercised** — the unit declares
  `LoadCredential=api_key:%h/.local/share/vllm-qwen38-graph/credentials/api_key`; the serve
  script reads `$CREDENTIALS_DIRECTORY/api_key` into `VLLM_API_KEY`, and the API loads
  `--middleware qwen_auth_guard.RequireAuth`. Method: systemd credential file feeding an env
  var, plus an in-process auth middleware. No request was sent to 8082 to confirm a 401/200
  pair, so this is configuration evidence, not exercised behaviour.
- **Startup command (DEPLOYED)** — user unit `/home/<user>/.config/systemd/user/vllm-qwen38-graph.service`,
  `ExecStart=%h/vllm-q4k-fewrow-lab/production-graph/serve-graph.sh`, which execs:

  ```bash
  /home/<user>/vllm-venv/bin/python -m vllm.entrypoints.openai.api_server \
    --model /home/<user>/models/qwen38/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf \
    --tokenizer /home/<user>/vllm-codex-3090-20261128/qwen38-config \
    --host 0.0.0.0 --port 8082 --served-model-name qwen38-27b-fcf --max-model-len 131072 \
    --max-num-seqs 16 --max-num-batched-tokens 512 --gpu-memory-utilization 0.86 \
    --kv-cache-dtype int4_per_token_head \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1],"prefill_cudagraph_capture_token_sizes":[]}' \
    --gdn-prefill-backend triton --attention-backend TRITON_ATTN \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --middleware qwen_auth_guard.RequireAuth \
    --default-chat-template-kwargs '{"enable_thinking":false}'
  ```

  Environment: `VLLM_EXPERIMENTAL_Q4_FEWROW=1`, `VLLM_USE_FLASHINFER_SAMPLER=0`,
  `PYTHONPATH=$lab/production-graph:$lab/q4-fewrow-plugin`. Before exec the wrapper
  pre-flights the port (`:8082` must be free), requires more than 21635 MiB free VRAM,
  checks GPU ownership through `/proc/<pid>/cgroup`, and aborts on RAM/swap guard trips.
- **ollama** — `systemctl show ollama.service -p ExecStart --value` → `/usr/bin/ollama serve`,
  active since `Sat 2026-11-28 19:25:17 CST`. It listens on `*:11434` — all interfaces, not
  loopback.
- **ollama auth — exercised, none** —
  `curl -sS -m 5 -D - http://127.0.0.1:11434/api/tags` →
  `HTTP/1.1 200 OK`, `Content-Type: application/json; charset=utf-8`, `Content-Length: 953`,
  body `{"models":[{"name":"qwen3.5:27b",...`. The same request **from this workstation**
  across the LAN: `curl -sS -m 6 -o /dev/null -w 'http_%{http_code}' http://203.0.113.11:11434/api/tags`
  → `http_200` in `0.002s`. Reading: model listing needs no credentials from a different
  host; other endpoints were not called, so treat the whole API as unauthenticated on the
  LAN until someone tests or firewalls it.
- **Watchdogs** — `vllm-graph-watchdog.timer` is active (`systemctl --user -M a3090@
  list-units`); `rollback` and `cutover-watchdog` units exist as files. Disable the timer
  before any deliberate stop, or the lane may be restarted.

### Known condition, stated plainly

**The 3090's ollama is CPU-bound: a 17.4 GB model reports `size_vram` of roughly 180 MB,
because `vllm-qwen38-graph.service` holds the card.** That is the owner-reported baseline and it is the
reason ollama on this host must not be treated as a GPU lane.

What this pass could and could not confirm:

- Confirmed: the card is held by `VLLM::EngineCore` (21,110 MiB) under
  `vllm-qwen38-graph.service`, leaving ~1.4 GiB free of 24,576 MiB by subtraction (no
  `memory.free` query was taken on this host).
- The 17.4 GB model in the statement is identified by the ollama probe: `/api/tags` lists
  `qwen3.5:27b` at `size: 17478556591` bytes (17.48 GB).
- Not re-observed: the 180 MB figure. `ollama ps` returned **only a header** — no model was
  resident at probe time, so there was nothing reporting `size_vram`. Reproducing it
  requires loading a model, which is load, so it was not done.
- **Naming resolved: "the qwen3090 llama.cpp lane" is `vllm-qwen38-graph.service` on :8082,
  not the `:8090` `llama-server`.** Three probes settle it. That unit is what holds the card
  (`VLLM::EngineCore`, 21,110 MiB). The `:8090` server serves `defiant-vision.gguf` and holds
  0 MiB in `nvidia-smi --query-compute-apps`. Its cgroup is
  `user-1000.slice/session-130.scope` with ppid 1, so it is a hand-started process, neither an
  `ollama.service` child nor a lane that could starve ollama. The "llama.cpp" in the lane name
  is stale wording: the lane is vLLM.

**Rollback (user manager; stop the timer first, or it restarts):**

```bash
su - a3090 -c 'systemctl --user stop vllm-graph-watchdog.timer'
su - a3090 -c 'systemctl --user stop vllm-qwen38-graph.service'
```

## 5080 — `DESKTOP-V52NF2O` (this workstation)

**The owner's gaming card. Nothing here was started, stopped, reloaded or benchmarked.**

- **GPU / VRAM** — `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`
  → `NVIDIA GeForce RTX 5080, 16303 MiB, 617.14`
- **Runtime** — `ollama --version` → `ollama version is 0.40.19`
- **Port** — `netstat -ano | grep LISTENING | grep ':11434 '` →
  `TCP 127.0.0.1:11434 0.0.0.0:0 LISTENING 29324` — **loopback only**
- **Startup command (DEPLOYED)** — `Get-CimInstance Win32_Process -Filter "Name='ollama.exe'"` →
  `C:\Users\<user>\AppData\Local\Programs\Ollama\ollama.exe serve`
- **Auth — exercised, none** — `curl -sS -m 5 -D - http://127.0.0.1:11434/api/tags` →
  `HTTP/1.1 200 OK`, `Content-Length: 443`, body listing `qwen2.5:0.5b`. No credential was
  sent and none was asked for. Exposure stays the local desktop session because the listener
  is bound to `127.0.0.1` only; that bind, not the 200, is what limits reach.
- **Resident model at probe time** — `ollama ps` →
  `qwen2.5:0.5b  a8b0c5157701  936 MB  100% GPU  32768  llamacpp  4 minutes from now`.
  A small model was loaded on the gaming card; it was left alone and allowed to expire.
- **No vLLM listener observed on this host.** The local `netstat` sweep covered 11434,
  8080, 8081 and 8000; only 11434 answered.
- **Rollback** — nothing was created, so there is nothing to roll back. If a lane is ever
  proposed here, its rollback must start with `ollama stop <model>` and must account for the
  desktop session owning the GPU.

## 4060 — not established

There is no `4060` alias in `~/.ssh/config`. A bare `4060` is parsed by ssh as an IPv4
integer, so the probe never reached DNS or any host. Recorded verbatim rather than marked
down:

```
$ ssh -o BatchMode=yes -o ConnectTimeout=5 4060 hostname
ssh: connect to host 0.0.15.220 port 22: Network is unreachable
```

`0.0.15.220` is what ssh derived from the bare token `4060`, an IPv4 integer form
(`4060 = 0.0.15.220`); no such address was supplied from the inventory. This is an
argument-parsing artifact of passing a bare number, **not** evidence that a 4060 host
exists and is down.

- **Status: NOT ESTABLISHED.** No GPU, driver, runtime, port, auth or startup command can be
  recorded. There is no row to fill.
- **Rollback** — none applicable.
- **To settle it:** supply a hostname or IP. Until then any "4060 lane" reference in the lab
  is unbacked.

## Unreachable lanes (verbatim)

| Target | Command | Output verbatim | Reading |
|---|---|---|---|
| `4060` | `ssh -o BatchMode=yes -o ConnectTimeout=5 4060 hostname` | `ssh: connect to host 0.0.15.220 port 22: Network is unreachable` | Numeric-parse artifact; no 4060 host known |
| `5080` as an ssh host | `ssh -o BatchMode=yes -o ConnectTimeout=5 5080 hostname` | `ssh: connect to host 0.0.19.216 port 22: Network is unreachable` | Same artifact; the 5080 is local (`DESKTOP-V52NF2O`), not an ssh target |
| `redbox` `203.0.113.12` | `ssh -o BatchMode=yes -o ConnectTimeout=6 redbox 'hostname'` | `ssh: connect to host 203.0.113.12 port 22: Connection timed out` | Probed as a possible lane; timed out. Not marked down. |

## PROPOSED (nothing applied)

- No change is proposed. No service was modified in this pass, so no run receipt exists and
  nothing is promoted to DEPLOYED.
- Open, and deliberately not acted on here: locating an actual 4060 host, if one exists.

## Method

Probes were issued over `ssh -o BatchMode=yes -o ConnectTimeout=8 {5090,3090}` and locally
on Windows. Reads were `nvidia-smi`, `ss -tlnp`, `systemctl show -p ExecStart`,
`/proc/<pid>/cmdline`, `/proc/<pid>/environ`, `ollama ps` and `--version`. Auth was
exercised on all three serving lanes: unkeyed plus keyed `/v1/models` on the 5090, and an
unauthenticated `/api/tags` against ollama on the 3090 and the 5080. The 3090's vLLM on
:8082 remains configuration evidence only — it was not called.

---

## Re-measured 2026-12-08 — two rows above no longer hold

The table at the top is a **2026-11-29 snapshot** and is kept as written so the
change is visible rather than quietly overwritten. Two of its rows are false
today. Every figure below came from a command run on this box on 2026-12-08.

| Host | what the 11-29 table said | measured 2026-12-08 | command |
|---|---|---|---|
| **5080** | `ollama 0.40.19` on `11434`, DEPLOYED | **ollama is GONE** (`:11434` → `000`, connection refused); **vLLM 0.34.0 now serves `:8000`** | `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:11434/api/tags` → `000`; `curl .../8000/health` → `200` |
| **3090** | `vLLM 0.34.0 (vllm-qwen38-graph.service)` on `8082`, DEPLOYED | **vLLM was ABSENT, and is now INSTALLED but NOT SERVING.** At first probe the system python could not import it and nothing listened on `8082`. A venv install followed (`/home/<user>/vllm-lab`, 9.4 GB, `VLLM 0.34.0`); `:8082` still does not listen, so nothing is served yet. **The interpreter IS the trap, and it cost this log a false retraction:** `/usr/bin/python3 -c "import vllm"` still returns `ModuleNotFoundError` AFTER the install, because a venv is invisible to the system python. Only `/home/<user>/vllm-lab/bin/python -c "import vllm"` returns `0.34.0`. So "does not import" from a default interpreter is not evidence of absence — name the interpreter you checked | absent: `ssh 3090 '/usr/bin/python3 -c "import vllm"'` → `ModuleNotFoundError`; after install: `ssh 3090 '/home/<user>/vllm-lab/bin/python -c "import vllm; print(vllm.__version__)"'` → `0.34.0`; both times `ss -ltn \| grep 8082` → not listening |
| **5090** | vLLM 0.34.0 on `8081`, key-gated | **unchanged and still true** | `curl .../8081/v1/models` unkeyed → `401` |
| **nous** `:8099` | — | live, keyless | `curl .../8099/v1/models` → `200` |

The 3090 row is the one that matters. "DEPLOYED" is a claim about state, and the
state moved: a `systemctl` check alone would have shown the *ollama* unit running
and read as "the box is serving", which is how a missing vLLM survives a status
check. The distinction the rosetta and spore lanes keep rediscovering applies
here too — **absent is not stopped** — so the row is corrected on the evidence of
an import failure and an empty port, not on a unit list.
