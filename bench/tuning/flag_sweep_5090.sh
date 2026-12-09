# usage: flag_sweep_5090.sh "<label>=<flag> <val> [<flag> <val> ...]" ...   -- run as root on the 5090
# Each point starts from the pre-sweep config, sets (or appends) the given flags, restarts the
# lane, then runs mtp_ab.py: general workload twice, edit workload once.
# MEASURE="python3 ctx_decode.py" swaps the measurement (it gets the label as its argument).
# A flag with no value is written as "<flag> -"; "<flag> REMOVE" deletes a flag and its value.  The pre-sweep config is restored at the end.
C=/home/qwen4-uncensored/strata-1m-darkfrost.json
T=/home/upstream-test
B=$C.bak-pre-flag-sweep-20261207
[ -f $B ] || cp $C $B
up() { for i in $(seq 1 120); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q '"loaded"' && return 0; sleep 3; done; return 1; }
restore() { cp $B $C; systemctl restart strata-qwen4-1m; up; }
cd $T
for pt in "$@"; do
  label=${pt%%=*}; flags=${pt#*=}
  python3 - "$B" "$C" $flags <<'PY'
import json, sys
src, dst, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
d = json.load(open(src)); a = d["args"]
for flag, val in zip(rest[0::2], rest[1::2]):
    if val == "REMOVE":
        if flag in a:
            i = a.index(flag); del a[i:i + 2]
    elif flag in a:
        i = a.index(flag)
        if val != "-": a[i + 1] = val
    else:
        a += [flag] if val == "-" else [flag, val]
json.dump(d, open(dst, "w"), indent=1)
PY
  n=$(wc -l < /home/qwen4-uncensored/strata-1m-darkfrost.log)
  systemctl restart strata-qwen4-1m
  if ! up; then
    echo "POINT $label: LANE DID NOT COME UP"; tail -n +$((n+1)) /home/qwen4-uncensored/strata-1m-darkfrost.log | grep -iE "error|fatal|does not fit|unknown" | tail -3 | cut -c1-200
    restore; continue
  fi
  sleep 5
  # one throwaway request: a few first requests after a restart have stalled before
  curl -s -m60 127.0.0.1:18451/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"qwen4-35b-a3b-darkfrost-1m","max_tokens":64,"messages":[{"role":"user","content":"Count from 1 to 30."}]}' >/dev/null
  if [ -n "$MEASURE" ]; then
    echo -n "$label "; timeout 1500 $MEASURE $label
  else
    echo -n "$label gen-a "; timeout 900 python3 mtp_ab.py fs-$label-gen-a 2
    echo -n "$label gen-b "; timeout 900 python3 mtp_ab.py fs-$label-gen-b 2
    echo -n "$label edit  "; AB_WORKLOAD=edit timeout 900 python3 mtp_ab.py fs-$label-edit 2
  fi
done
restore
echo SWEEP-DONE
