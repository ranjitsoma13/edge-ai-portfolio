#!/bin/bash
# For each LLM: memory, raw speed (llama-bench) and the assistant benchmark (llm_bench.py).
#   bench/run_llm.sh "Qwen3.5-2B-Q4_K_M gemma-4-E2B-it-Q4_K_M"
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=${1:-"LiquidAI_LFM2.5-1.2B-Instruct-Q4_K_M Qwen3.5-2B-Q4_K_M gemma-4-E2B-it-Q4_K_M Qwen3.5-4B-Q4_K_M"}
REPEATS=${REPEATS:-2}
mkdir -p results/llm
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
for m in $MODELS; do
  echo "=== $m"
  # prompt processing of 512 tokens and generation of 128, all layers on the GPU
  ~/src/llama.cpp/build/bin/llama-bench -m ~/models/llm/$m.gguf -ngl 99 -fa on -p 512 -n 128 -r 3 \
    -o json > results/llm/$m.llama-bench.json 2> runs/llama-bench-$m.log
  sleep 5  # let llama-bench's memory be released
  before=$(avail_mb)
  ~/src/llama.cpp/build/bin/llama-server -m ~/models/llm/$m.gguf -ngl 99 -c 4096 -np 1 -fa on \
    -lm none -rea off --jinja --host 127.0.0.1 --port 8082 > runs/llama-server-$m.log 2>&1 &
  pid=$!
  for _ in $(seq 120); do curl -sf http://127.0.0.1:8082/health >/dev/null && break; sleep 1; done
  curl -sf http://127.0.0.1:8082/health >/dev/null || { echo "llama-server failed: $m"; tail -5 runs/llama-server-$m.log; continue; }
  sleep 2
  after=$(avail_mb)
  rss=$(( $(awk '/VmRSS/{print $2}' /proc/$pid/status) / 1024 ))
  echo "{\"model\": \"$m\", \"mem_available_drop_mb\": $((before - after)), \"server_rss_mb\": $rss}" > results/llm/$m.memory.json
  .venv/bin/python bench/llm_bench.py --name "$m" --repeats "$REPEATS" | tail -20
  kill $pid; wait $pid 2>/dev/null || true
done
echo LLM-DONE
