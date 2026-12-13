# Lane state, measured 2026-12-23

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
