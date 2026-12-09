# usage: prefill_ab.sh <arm-value>   e.g. 512 or auto
set -e
ARM=$1
C=/home/qwen4-uncensored/strata-1m-darkfrost.json
L=/home/qwen4-uncensored/strata-1m-darkfrost.log
T=/home/upstream-test
cur=$(python3 -c "import json;a=json.load(open('$C'))['args'];print(a[a.index('--prefill')+1])")
if [ "$cur" != "$ARM" ]; then
  [ -f $C.bak-pre-prefill-ab-20261207 ] || cp $C $C.bak-pre-prefill-ab-20261207
  python3 - "$C" "$ARM" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
d = json.load(open(p)); a = d["args"]; a[a.index("--prefill") + 1] = v
json.dump(d, open(p, "w"), indent=1)
PY
  n=$(wc -l < $L)
  systemctl restart strata-qwen4-1m
  for i in $(seq 1 120); do curl -s -m3 127.0.0.1:18451/v1/models | grep -q '"loaded"' && break; sleep 3; done
  sleep 5
  tail -n +$((n+1)) $L | grep -iE "prefill|expert cache|slots" | cut -c1-160 | head -8
fi
echo "== arm prefill=$ARM"
cd $T && python3 qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 --model qwen4-35b-a3b-darkfrost-1m \
  --suite quick --remote --only decode --out prefill-$ARM.json 2>&1 | grep '"test"' | \
  python3 -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l); print('  %6d tok  ttft %6.2fs  prefill %6.0f tok/s  decode %s' % (r['prompt_tokens'], r['ttft_s'], r['prefill_tok_s'], r['decode_tok_s']))"
