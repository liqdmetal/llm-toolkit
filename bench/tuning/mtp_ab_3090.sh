# usage: mtp3090.sh <new|old>  -- run as root on the 3090
set -e
export AB_MODEL=qwen4-35b-a3b-darkfrost-3090
Q=/home/a3090/qwen4-uncensored
C=$Q/strata-3090-darkfrost.json
[ -f $C.bak-pre-mtp-e45bb95-20261207 ] || cp $C $C.bak-pre-mtp-e45bb95-20261207
touch /home/a3090/.strata-hold
python3 - "$C" "$1" <<'PY'
import json, sys
p, arm = sys.argv[1], sys.argv[2]
d = json.load(open(p)); a = d["args"]; i = a.index("--mtp") + 1
base = a[i].replace("-e45bb95", "")
a[i] = base + ("-e45bb95" if arm == "new" else "")
json.dump(d, open(p, "w"), indent=1); print(a[i])
PY
chown a3090: $C
pkill -f "[s]erve.server.*strata-3090" || true
for i in $(seq 1 30); do pgrep -f "[s]erve.server.*strata-3090" >/dev/null || break; sleep 1; done
n=$(wc -l < $Q/auto.log)
su a3090 -c "setsid nohup $Q/start-3090.sh >>$Q/auto.log 2>&1 &"
ok=0; for i in $(seq 1 150); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q darkfrost && { ok=1; break; }; sleep 3; done
rm -f /home/a3090/.strata-hold
[ $ok = 1 ] || { echo "LANE DID NOT COME UP"; tail -n +$((n+1)) $Q/auto.log | tail -15; exit 1; }
sleep 5
tail -n +$((n+1)) $Q/auto.log | grep -iE "mtp: draft|error|out of memory" | cut -c1-160 | head -4
cd /home/a3090/upstream-test && timeout 900 python3 mtp_ab.py $1-a 2 && timeout 900 python3 mtp_ab.py $1-b 2
