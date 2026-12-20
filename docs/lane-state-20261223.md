# Lane state, measured 2026-12-12

Six dial targets probed from the Windows workstation, then the 5090 over ssh. Two
findings: the 5090 is **not** serving the lane the docs name, and the lane it *is*
serving is reachable from nothing.

## What each address answered

| box | address | TCP from Windows | what is actually there |
|---|---|---|---|
| 5090 | `192.168.1.232:18451` | **refused** | no process bound |
| 5090 | `192.168.1.232:18671` | **timeout** | llama-server, loopback-only |
| 5090 | `192.168.1.232:18452` | refused | firewalld lists it; nothing bound |
| 3090 | `192.168.1.124:11434` | **open** | answers `/v1/models` |
| 3090 | `192.168.1.124:18451` | timeout | not reachable from here |
| 3090 | `192.168.1.124:8090` | timeout | not reachable from here |
| 5080 | `127.0.0.1:8080` | refused | lane not up (correct while the owner games) |

A timeout from Windows is a route or firewall gap, not a dead daemon. Only a
refusal means nothing is listening, which is why `:18451` above is reported as
refused while the boxes are still probed over ssh rather than written off.

## The 5090 is up and busy, on a port nobody dials

`nvidia-smi` on the box: **94% util, 16,257 of 32,607 MiB**, steady across five
samples two seconds apart. One compute process:

    pid 955685  /opt/llama-new/llama-server
      -m /home/models/qwen4-heretic/Qwen4-35B-A3B-Heretic-IQ3_XXS.gguf
      --host 127.0.0.1 --port 18671 -ngl 99 --ctx-size 65536
      --parallel 2 --cont-batching --jinja --no-warmup --threads 12 -fa on

Decode, by the DELTA method (never tokens/wall):

| arm | wall | completion tokens |
|---|---|---|
| 2 tokens | 0.074 s | 2 |
| 34 tokens | 0.216 s | 34 |

32 tokens over 0.142 s = **224.82 tok/s**. The card is doing real work.

`systemctl is-active` reports **inactive** for `basalt-lane`, `llama-5090` and
`llama-server`, so this process is supervised by nothing: it will not come back
after a reboot and nothing restarts it if it dies. `firewall-cmd --list-ports`
returns `1984/tcp 8554/tcp 18451/tcp 18452/tcp` — 18671 is not among them, and
the process binds `127.0.0.1` anyway, so the port is doubly unreachable.

## The docs describe a lane that is not running

`docs/qwen4-labstack.md:100` states the 5090 lane is
`http://192.168.1.232:18451/v1` serving `qwen4-35b-a3b-1m-q4kxl` with a
1,048,576 context. Measured: nothing is bound to 18451 at all, and the served
model is `Qwen4-35B-A3B-Heretic-IQ3_XXS` on 18671 with a 65,536 context — a
different model, a different port, and 16× less context than documented.

This is recorded rather than repaired. Restarting the documented lane on 18451
is a decision about which model the card should serve, and the card is at 94%
busy with work something is using.

## Not claimed

- No throughput figure for the documented `:18451` lane: nothing answers there.
- No comparison against the 3090's decode rate: the port probe shows the 3090
  answering, but no generation was attempted this run, so its rate is unmoved
  from the last measurement and is not restated here.
- The 224.82 tok/s is one DELTA pair on a card already at 94% util. It is a
  lower bound measured under someone else's load, not a capability figure, and
  one pair is not a distribution.

## CORRECTION, 2026-12-13 00:30-00:50 CST

The section above was true when it was measured and is false now. The 5090 changed
hands between runs, and four of its claims must not be quoted.

| claim above | measured now |
|---|---|
| `:18451` **refused**, no process bound | **open**, serves `qwen4-35b-a3b-stock-cvec-4kxl` |
| served model is `Qwen4-35B-A3B-Heretic-IQ3_XXS` on `:18671`, 65,536 ctx | now `qwen4-35b-a3b-stock-cvec-4kxl` on **`:18451`**, `--max-context 1048576` |
| supervised by nothing, will not return after reboot | `strata-qwen4-1m.service` **active and enabled**, `strata-lane-watchdog.timer` active, `NRestarts=0` |
| `224.82 tok/s` | belongs to the process that held the card then; **not comparable** to what runs now |

`:18671` now times out and `:18453` times out, so `llama-server` is gone and the
basalt lane is not serving. `:8081` and `:18452` refuse. The 3090 still answers on
`:11434` (`qwen3.5:27b`, `nomic-embed-text:latest`); its `:18451` and `:8090` time
out from Windows, unchanged. The 5080 `:8080` refuses, correct while the owner
games.

Card at the time of writing: **100% util, 31,303 of 32,607 MiB**, one compute
process (`strata`, 31,162 MiB). That is someone else's load, and it is the reason
nothing below is a capability figure.

### The decode rate is NOT measured

Four interleaved arms at 256 and 1024 `max_tokens`:

| arm | samples (s) | mean | spread |
|---|---|---|---|
| 256 | 10.515, 2.588, 13.757, 16.190 | 10.763 | **13.602** |
| 1024 | 3.452, 3.138, 14.625, 34.619 | 13.959 | **31.482** |

DELTA = 3.196 s for 540 extra tokens = 169.0 tok/s, against a worst-arm drift of
**31.482 s**. The effect is inside the drift by an order of magnitude, so it is not
a measurement and is not published as one. Cause is visible in the pid: the lane
restarted mid-run (995927 -> 997866), which is also why the first two arms carry
cold-start cost.

The lane's own log states 424.3, 570.2, 577.0 and 224.7 tok/s for individual
responses. Those are the server's self-report, not a measurement made from here,
and the 224.7 on a 2-token answer is exactly the fixed-cost artefact this lane's
own rules say never to publish.

### A bogus model id still gets a 200

The new lane behaves like the old one: `definitely-not-a-model-xyz` returned
**HTTP 200** with `model: qwen4-35b-a3b-stock-cvec-4kxl`. Substitution did not go
away with the process.

Census over this repo's own scripts, offline: **28** files post to
`chat/completions` (**30** posts). **6** call `attribution.record`; **10** read a
`model` field; **12** do either; **16** do neither, so a number from those 16
cannot be attributed to a model at all.

## Still not claimed

- No decode rate for the strata lane from this workstation. See above.
- The 1M context is read off the process command line, not exercised. No needle
  test was run this session.
- Which model the 5090 should serve remains the owner's call, unchanged.

## CORRECTION, 2026-12-13 07:30-07:45 MST

Probed from Windows first, then on both cards over ssh. The table above is right
about WHAT answers and wrong about what that means. Three claims must not be
quoted.

| claim above | measured now |
|---|---|
| 3090 `:11434` **open** — answers `/v1/models` | lists models, **cannot generate**: `api/generate` returned `http=000` with an empty body. Two non-lane tenants hold 16,854 + 7,174 MiB of 24,576 |
| 3090 `:18451` timeout — "not reachable from here" | **serving**, `qwen4-35b-a3b-darkfrost-3090`, 131,072 ctx, bound `0.0.0.0`; blocked only by a firewalld omission |
| 5090 `:18451` **open** (per the correction above) | binds **`127.0.0.1` only**; firewalld lists `18451/tcp`. Reachable card-side, from nowhere else |

### "Answers `/v1/models`" is not "the lane works"

`curl http://127.0.0.1:11434/api/generate` on the 3090 returns **`http=000`** with
an empty body while `/api/tags` still lists `qwen3.5:27b` and
`nomic-embed-text:latest`. So the one lane Windows can dial is the one lane that
cannot produce a token. The previous measurement caught the same failure and named
it (`ggml_gallocr_reserve_n_impl: failed to allocate`); nothing has changed, and
the tenants now hold **24,028 of 24,576 MiB**.

This is the defect the whole doc is exposed to: a model list is a claim about
configuration, not about capacity. Every row above that says "answers
`/v1/models`" has been read as a usable lane, and for the 3090 that reading is
wrong by 100% of its ability to generate.

### The two unreachable lanes are one-line fixes, and they are NOT the same fix

Both cards run a lane the workstation cannot reach, for opposite reasons:

| box | binds | firewalld lists | mismatch |
|---|---|---|---|
| 5090 | `127.0.0.1:18451` | `18451/tcp` present | firewall opens a port nothing binds |
| 3090 | `0.0.0.0:18451` | `8082 8766 11434` — **18451 absent** | lane listens, firewall refuses |

Neither is a dead daemon, and a timeout cannot tell these two apart. The `:8090`
row above is a third case: nothing is bound to it at all, which is a refusal
dressed as a timeout.

**A card-local curl to its own LAN address is not evidence of reachability.** On
the 3090, `curl http://192.168.1.124:18451/v1/models` returns **200** from the card
itself while the same address from Windows returns nothing. Traffic to a host's
own address from that host routes internally and never crosses the INPUT chain, so
that 200 says the process is up, never that the firewall admits anyone. Recording
it as reachable would have closed this item on a false green.

### The one lane that is serving, measured by DELTA

The 3090's `:18451` answers card-side without an API key and decodes. Four
interleaved samples per arm, `temperature 0`:

| arm | walls (ms) | mean |
|---|---|---|
| 2 tokens | 137, 123, 97, 104 | 115.25 |
| 130 tokens | 1607, 1585, 1615, 1577 | 1596.00 |

128 extra tokens over **1,480.75 ms** = **86.45 tok/s**. Arm-level drift is
**40 ms**, which is 2.7% of the effect, so this one is a measurement and not a
band. Compare the 169.0 tok/s above, taken against a **31,482 ms** drift and
correctly withdrawn.

This is the number to beat, and it is the 3090, not the 5090: the card holding the
1M-context lane is at **0% util** with 28,234 MiB of its 32,607 reserved, while the
card nobody can reach is the one doing work.

### Still not claimed

- No decode rate for the 5090's `:18451`. It requires an API key card-side
  (`authentication_error` with none supplied) and the key is not in the unit's
  environment, so it was not guessed at.
- No figure for the 5090 at all this run: 0% util across the samples, so any rate
  would measure an idle lane.
- `:8090` remains unbound. Recorded as nothing listening, not as a route gap.

## Corrected 2026-12-13: `:18452` is not empty, and the rule above rests on an unnamed signal

Two things in this document are wrong. Both were found by probing the boxes
again, not by re-reading it.

### 1. `:18452` on the 5090 says "nothing bound". A tunnel is bound.

The table row reads:

    | 5090 | `192.168.1.232:18452` | refused | firewalld lists it; nothing bound |

Refused from Windows is correct. "Nothing bound" is false. Card-side:

    LISTEN 127.0.0.1:18452  users:(("ssh",pid=877134,fd=4))

and that process is

    /usr/bin/ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30         -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new         -L 127.0.0.1:18452:127.0.0.1:18451 root@192.168.1.124

under `lorca-tunnel-3090.service` — **enabled**, active 22h at probe time. So
`:18452` is a supervised SSH forwarding socket onto the **3090's** `:18451`, and
dialling it card-side reaches a model at 131,072 context:

    {"id": "qwen4-35b-a3b-darkfrost-3090", "status": {"value": "loaded"},
     "max_model_len": 131072, "owned_by": "strata"}

It is loopback-bound, exactly like `:18451` beside it, which is why Windows gets
a refusal and the card gets an answer. The row's verdict was right and its
**cause** was wrong: this is the same loopback-vs-firewall mismatch the table
above names twice for other ports, and it was recorded here as an empty port.

Decode rate over that tunnel, DELTA method, 4 interleaved pairs, 128 tokens
(=136-token arm minus 8-token arm):

| arm | walls (ms) | mean |
|---|---|---|
| 8 tokens | 713, 121, 123, 121 | 269.50 |
| 136 tokens | 2335, 1413, 1667, 1519 | 1733.50 |

**87.43 tok/s** — but the per-pair deltas are 1622/1292/1544/1398, a **330 ms
spread that is 22.5% of the 1,464 ms effect**. The first pair is cold (713 ms on
an 8-token arm against 121 ms for the three after it). Warm-only is 1411 ms →
**90.69 tok/s**, spread 252 ms (17.9%). So the rate is between 87 and 91 tok/s
and the honest statement carries that spread; this is a coarser measurement than
the 86.45 tok/s above, whose drift was 2.7%. It is reported as a rate with a
band, not as a figure.

### 2. "A timeout is a route gap, only a refusal means nothing listening" names no signal

That sentence is the rule the whole table's diagnoses rest on, and this document
never says how the two are told apart. `curl -w '%{http_code}'` cannot do it: it
prints **000 for both** a refusal and a timeout, which is why every unreachable
row above reads `000`. The discriminator is curl's **exit code**.

Measured from Windows on all seven targets:

| target | http_code | curl rc | verdict |
|---|---|---|---|
| 5090 `:18451` | 000 | **7** | refused — nothing on that address |
| 5090 `:18452` | 000 | **7** | refused — but bound on loopback (see above) |
| 5090 `:18453` | 000 | **28** | timeout — filtered, not absent |
| 3090 `:18451` | 000 | **28** | timeout — firewall omits the port |
| 3090 `:8090` | 000 | **28** | timeout |
| 3090 `:11434` | 200 | 0 | open, and cannot generate |
| 5080 `:8080` | 000 | **7** | refused — lane down |

rc 7 is "couldn't connect", rc 28 is "operation timed out". Without the exit code
the table cannot distinguish four of these rows from each other, and the rule
above is unreproducible by anyone re-running the probe the obvious way.

### 2b. The tool never runs curl, so it has no rc to read -- and it folded four classes into one

The table above is a SHELL probe. `comms-lane/lane_liveness.py` is the instrument the
verdicts come from, and it does not shell out: it calls `urllib`, which raises instead
of returning a code. Measured 2026-12-13 against four shapes, the exception type is the
signal and it is unambiguous:

    target                 exception                     what it means
    127.0.0.1:18453        URLError(ConnectionRefusedError)  nothing on that address
    127.0.0.1:8090         ConnectionResetError              connected, then hung up
    192.168.1.124:18451    URLError(TimeoutError)            filtered, not absent
    no-such-host.invalid   URLError(gaierror)                the name did not resolve

Until this run one `except` caught all of them and rendered `type(exc).__name__`, so
refused and timed out reached `classify` as the same string and both left it as
UNREACHABLE with the same prose. `dial_failure()` now names the class, it is carried at
the front of the reason, and the verdict distinguishes the four. Still true and
deliberately unchanged: a lane that ANSWERED and failed (`HTTP 500: ...`) is REFUSED,
never a dial class.

## CORRECTION, 2026-12-14: the served model moved, and `:18452` now wants a key

Both claims below are stated in the tables above and both are now false. Measured
from Windows, three samples each, same run.

| claim above | measured now (3/3 samples) |
|---|---|
| 3090 `:18451` serves `qwen4-35b-a3b-darkfrost-3090` at 131,072 ctx (lines 139, 225-228) | serves **`qwen4-35b-a3b-gsq-iq3xxs-3090-spec4`** at **262,144** ctx |
| `:18452` **refuses** / "nothing bound" (lines 13, 83) | answers **HTTP 401** `{"error":{"type":"authentication_error","message":"missing or wrong API key"}}` |

The first is the drift this lane already has a rule for: a lane that serves a
different model is not the capacity the request named. `gsq-iq3xxs-3090-spec4` is
a different quantization AND a different context (262,144 against 131,072), so
any figure or capacity claim attached to `darkfrost-3090` no longer describes
what answers on that port. The id must be read from `/v1/models` per run, never
carried forward from a doc.

The second is the same class as the `:18452` correction at line 204 -- that one
established the port is a supervised SSH forwarding socket, not empty. What it
did not say, because it was not true then, is that the socket now fronts a server
that enforces an API key: `http=000 rc=7` in an earlier run meant the forward was
down; `http=401` means the forward is UP and the request was refused for want of
a credential. Those are opposite diagnoses and a table that records only
"refused" cannot tell them apart.

### Throughput: NOT CLAIMED

The delta method was attempted and **returned a negative rate**, so no figure is
recorded here. Six samples, `max_tokens` 64 and 256, 3 each, temperature 0:
`mt=64` wall mean 28.284 s (individual samples 15.873 / 49.033 / 19.946), `mt=256`
wall mean 19.051 s (1.372 / 22.696 / 33.086). The 256-token arm completed FASTER
than the 64-token arm, giving -20.80 tok/s.

That is not a decode rate; it is the lane's queue dominating wall time. The same
endpoint returned `LANE OK` in 18 completion tokens earlier in the run. An effect
the same size as the drift is not a measurement, and here the drift is larger
than the effect, so the honest report is no number until the lane is idle.

## CORRECTION, 2026-12-16: the 3090 lane is down after a reboot, and its unit is disabled

Measured 2026-12-16 02:45-02:50 UTC from the workstation, then on both cards over ssh.

| claim above | measured now |
|---|---|
| 3090 `:18451` serves `qwen4-35b-a3b-gsq-iq3xxs-3090-spec4` at 262,144 ctx | **nothing bound**: card-local curl http=000 on 18451 and 18453 |
| the 3090 lane is a running lane | `strata-qwen4-3090.service` **inactive (dead) and disabled** (preset: disabled); uptime 2 h 11 m, so the reboot did not bring it back |
| the card is loaded | **0 % util, 26 of 24,576 MiB** - the card is idle |

What answers on the 3090: `0.0.0.0:8090` is llama-server on an ollama-held
`defiant-vision.gguf` (pid 2061) and `0.0.0.0:8091` is `stt-server.py` (pid
2060) - two non-lane tenants. `:11434` returns http=000. The 18451 lane is gone,
not slow.

Why this is a lane-shape defect and not a card failure: the unit's own
`Restart=always` only acts while the unit is active; `disabled` (preset:
disabled) means the reboot left it down and nothing on the box brings it up.
The remedy is one call on the 3090 - `systemctl enable --now
strata-qwen4-3090.service` - staged for the owner, not run this turn.

The 5090 side, same run: `:18451` answers 200 serving `qwen4-35b-a3b-stock-cvec-4kxl`,
state idle; `strata-qwen4-1m.service` active; `:18452`, `:18453`, `:8090`,
`:11434`, `:8081` all http=000; `basalt-lane` and `llama-5090` inactive.


## CORRECTION, 2026-12-16 06:30 UTC: the 3090 unit is enabled now, and it crash-loops

Measured 2026-12-16 06:26-06:36 UTC (the 3090's own clock reads 00:26-00:36 CST) over ssh.

The remedy above was taken: `systemctl enable --now strata-qwen4-3090.service` ran on the 3090.
The unit is `enabled` now - and it does not serve. `is-active` reads `activating (auto-restart)`,
NRestarts 249, ExecMainStatus 203 (EXEC), and the journal repeats every 15 s:

    strata-qwen4-3090.service: Failed at step EXEC spawning /home/a3090/packvenv/bin/python: Permission denied

First 203 at 2026-12-15T23:28:18-06:00 (the 3090's CST clock). The card reads 0 % util,
26 MiB - the lane never loaded.

Cause, read by value: SELinux is Enforcing and the denial is on the EXEC symlink, not on the file:

    avc: denied { read } for comm="(python)" name="python"
      scontext=system_u:system_r:init_t:s0
      tcontext=unconfined_u:object_r:user_home_t:s0 tclass=lnk_file permissive=0

`/home/a3090/packvenv/bin/python -> python3` is a link labeled `user_home_t` under `/home/a3090`,
and systemd's init_t may not read a user_home_t lnk_file. As a3090 the same path runs fine
(`packvenv/bin/python -V` prints Python 3.12.15), so this is a label defect on the unit's
ExecStart path - not a broken venv and not a card problem.

Remedy, recommended and NOT run here: relabel the venv's interpreter symlinks to bin_t
(`chcon -h -t bin_t /home/a3090/packvenv/bin/python /home/a3090/packvenv/bin/python3
/home/a3090/packvenv/bin/python3.12`), then `systemctl restart strata-qwen4-3090.service`.

Nothing is bound to 18451 or 18453 on the 3090 (card-side curl http=000). 5090 side of the same
probe: `:18452` health 200 serving `qwen4-35b-a3b-stock-cvec-4kxl`, `:18461` serves
`vex-35b-5080`, and `:18453`, `:8090`, `:11434` refuse from Windows.


## CORRECTION, 2026-12-17 07:38 MST: the 5080 serves Gemma 4 again, the 5090 lane is key-gated on loopback, and the 3090 cannot be reached

Measured from Windows first (curl with the exit code), then on the 5090 over ssh.

| claim above | measured now (2026-12-17 07:38 MST) |
|---|---|
| 5080 `:8080` refused, lane down (2026-12-13) | **http 200**; serves `Huihui Gemma 4 26B A4B Abliterated` on basalt, `n_ctx` 32,768, status loaded |
| 5090 `:18452` health 200 serving `qwen4-35b-a3b-stock-cvec-4kxl` (2026-12-16 06:30 UTC) | `:18452` answers **401 authentication_error**; the serving lane is `:18451` on the 5090 |
| 3090 lane enabled and crash-looping | unreachable: ssh connect timed out, Windows rc=28 on :11434, :18451 and :8090 |

The 5080 lane is live: one compute process, `basalt.exe` pid 32876, card at **96-97 % util / 14,504 of 16,303 MiB** - the lane is the tenant, not a bystander. Windows dials: `:8080` http 200, `:18452` http 401 (key-gated forward up), every other local port rc=7 refused. The full-unload guard returns the card when the owner needs it, so this row is a measurement, not a guarantee.

The 5090: `strata-qwen4-1m.service` active and enabled, MainPID 449971, **NRestarts=1**, ExecMainStatus=0, ActiveEnterTimestamp Wed 2026-12-16 22:28:58 CST; strata pid 449981 holds **26,542 MiB** and the card reads 0 % util / 26,667 MiB. The listener binds **127.0.0.1:18451 only**: card-side `/health` 200, `/v1/models` 401, `/metrics` 401; firewalld lists 18451/tcp but the bind is loopback so the LAN address refuses (rc=7 from Windows).

The 3090 is **unreachable, not dead**: ssh to 192.168.1.124 timed out and Windows got rc=28 on all three lane ports. A timeout is a route or power gap; nothing here says the card or the unit failed.

### Throughput: NOT CLAIMED

DELTA attempt on the 5080 `:8080` lane (Gemma 4, `enable_thinking` false, `max_tokens` 4 vs 64, four pairs interleaved): 4-token arm mean **4.791 s**, spread **4.955**; 64-token arm mean **5.947 s**, spread **7.433**; the two pair rates 8.62 and 11.75 tok/s, median **10.19**, spread 3.13. The arm spread (4.955 s) is four times the mean difference (1.156 s), and the card sat at 96-97 % under the lane's own tenant, so the effect is inside the drift and no rate is published: 10.19 tok/s is a contention artefact, not a capability figure.
