# usage: ab3090.sh <512|auto>  -- run as root on the 3090
set -e
ARM=$1
Q=/home/a3090/qwen4-uncensored
C=$Q/strata-3090-darkfrost.json
T=/home/a3090/upstream-test
PY=/home/a3090/packvenv/bin/python
up() { for i in $(seq 1 150); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q darkfrost && return 0; sleep 3; done; return 1; }
cur=$(python3 -c "import json;a=json.load(open('$C'))['args'];print(a[a.index('--prefill')+1])")
if [ "$cur" != "$ARM" ]; then
  [ -f $C.bak-pre-prefill-ab-20261207 ] || cp $C $C.bak-pre-prefill-ab-20261207
  touch /home/a3090/.strata-hold
  python3 - "$C" "$ARM" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
d = json.load(open(p)); a = d["args"]; a[a.index("--prefill") + 1] = v
json.dump(d, open(p, "w"), indent=1)
PY
  pkill -f "[s]erve.server.*strata-3090" || true
  for i in $(seq 1 30); do pgrep -f "[s]erve.server.*strata-3090" >/dev/null || break; sleep 1; done
  n=$(wc -l < $Q/auto.log)
  su a3090 -c "setsid nohup $Q/start-3090.sh >>$Q/auto.log 2>&1 &"
  if ! up; then echo "LANE DID NOT COME UP"; tail -n +$((n+1)) $Q/auto.log | tail -20; rm -f /home/a3090/.strata-hold; exit 1; fi
  sleep 5
  rm -f /home/a3090/.strata-hold
  tail -n +$((n+1)) $Q/auto.log | grep -iE "prefill|expert cache|slots|out of memory|error" | cut -c1-160 | head -8
fi
echo "== arm prefill=$ARM"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
cd $T && $PY qwen4_bench_suite_oldfiller.py --url http://127.0.0.1:18451/v1 --model qwen4-35b-a3b-darkfrost-3090 \
  --suite quick --remote --only decode --out prefill-$ARM.json 2>&1 | grep '"test"' | \
  python3 -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l); print('  %6d tok  ttft %6.2fs  prefill %6.0f tok/s  decode %s' % (r['prompt_tokens'], r['ttft_s'], r['prefill_tok_s'], r['decode_tok_s']))"
$PY -c "
import sys; sys.path.insert(0,'.'); import qwen4_bench_suite as B, json
r=B.t_needle('http://127.0.0.1:18451/v1','qwen4-35b-a3b-darkfrost-3090',115000)
print('  needle', json.dumps(r)[:400])"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
