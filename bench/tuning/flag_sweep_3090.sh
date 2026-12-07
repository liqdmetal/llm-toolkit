# usage: flag_sweep_3090.sh "<label>=<flag> <val> [...]" ...   -- run as root on the 3090
# Same idea as flag_sweep_5090.sh, for the 3090 lane: it has no systemd unit, so the restart
# is kill + start-3090.sh, with the revival cron held off by /home/a3090/.strata-hold.
# KEEP=<label> leaves that point's config live at the end; otherwise the pre-sweep one is restored.
Q=/home/a3090/qwen4-uncensored
C=$Q/strata-3090-darkfrost.json
T=/home/a3090/upstream-test
B=$C.bak-pre-flag-sweep-20261207
[ -f $B ] || cp $C $B
export AB_MODEL=qwen4-35b-a3b-darkfrost-3090
up() { for i in $(seq 1 150); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q darkfrost && return 0; sleep 3; done; return 1; }
bounce() {
  touch /home/a3090/.strata-hold
  chown a3090: $C
  pkill -f "[s]erve.server.*strata-3090" || true
  for i in $(seq 1 30); do pgrep -f "[s]erve.server.*strata-3090" >/dev/null || break; sleep 1; done
  su a3090 -c "setsid nohup $Q/start-3090.sh >>$Q/auto.log 2>&1 &"
  up; rc=$?
  rm -f /home/a3090/.strata-hold
  return $rc
}
setflags() {  # $1 = flags string
  python3 - "$B" "$C" $1 <<'PY'
import json, sys
src, dst, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
d = json.load(open(src)); a = d["args"]
for flag, val in zip(rest[0::2], rest[1::2]):
    if val == "REMOVE":
        if flag in a:
            i = a.index(flag); del a[i:i + 2]
    elif flag in a:
        a[a.index(flag) + 1] = val
    else:
        a += [flag, val]
json.dump(d, open(dst, "w"), indent=1)
PY
}
cd $T
keepflags=""
for pt in "$@"; do
  label=${pt%%=*}; flags=${pt#*=}
  [ "$label" = "$KEEP" ] && keepflags=$flags
  setflags "$flags"
  n=$(wc -l < $Q/auto.log)
  if ! bounce; then
    echo "POINT $label: LANE DID NOT COME UP"; tail -n +$((n+1)) $Q/auto.log | grep -iE "error|fatal|does not fit|unknown|out of memory" | tail -3 | cut -c1-200
    cp $B $C; bounce; continue
  fi
  sleep 5
  curl -s -m60 127.0.0.1:18451/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"qwen4-35b-a3b-darkfrost-3090","max_tokens":64,"messages":[{"role":"user","content":"Count from 1 to 30."}]}' >/dev/null
  echo -n "$label gen-a "; timeout 900 python3 mtp_ab.py fs-$label-gen-a 2
  echo -n "$label gen-b "; timeout 900 python3 mtp_ab.py fs-$label-gen-b 2
  echo -n "$label edit  "; AB_WORKLOAD=edit timeout 900 python3 mtp_ab.py fs-$label-edit 2
done
if [ -n "$keepflags" ]; then setflags "$keepflags"; echo "KEPT $KEEP"; else cp $B $C; echo RESTORED; fi
bounce && echo SWEEP-DONE
