cd /home/upstream-test
pkill -f "[n]vidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" 2>/dev/null
pkill -f "while true; do nvidia-smi" 2>/dev/null
rm -f vram-auto.log
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> vram-auto.log; sleep 2; done ) &
M=$!
timeout 1500 python3 qwen4_bench_suite.py --url http://127.0.0.1:18451/v1 --model qwen4-35b-a3b-darkfrost-1m \
  --suite deep --remote --only needle --out prefill-auto-deep.json 2>&1 | grep '"test"' | cut -c1-230
kill $M
echo "VRAM peak MiB: $(sort -n vram-auto.log | tail -1)"
free -m | sed -n 2p
systemctl is-active strata-qwen4-1m
