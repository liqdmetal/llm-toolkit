# usage: spec_sweep_5090.sh "<spec>:<min_p> <spec>:<min_p> ..."   -- run as root on the 5090
# For each point: set --spec / --spec-min-p, restart the lane, run mtp_ab.py twice.
# Leaves the LAST point live; the caller sets the winner. If the lane fails to come up,
# the pre-sweep config is restored and the lane restarted.
C=/home/qwen4-uncensored/strata-1m-darkfrost.json
T=/home/upstream-test
B=$C.bak-pre-spec-sweep-20261207
[ -f $B ] || cp $C $B
up() { for i in $(seq 1 120); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q '"loaded"' && return 0; sleep 3; done; return 1; }
cd $T
for pt in $1; do
  spec=${pt%%:*}; minp=${pt##*:}
  python3 - "$C" "$spec" "$minp" <<'PY'
import json, sys
p, spec, minp = sys.argv[1:4]
d = json.load(open(p)); a = d["args"]
a[a.index("--spec") + 1] = spec
a[a.index("--spec-min-p") + 1] = minp
json.dump(d, open(p, "w"), indent=1)
PY
  systemctl restart strata-qwen4-1m
  if ! up; then
    echo "POINT $pt: LANE DID NOT COME UP - restoring"; cp $B $C; systemctl restart strata-qwen4-1m; up; exit 1
  fi
  sleep 5
  for rep in a b; do
    echo -n "spec=$spec min_p=$minp "; timeout 900 python3 mtp_ab.py sweep-s$spec-p$minp-$rep 2
  done
done
echo SWEEP-DONE
