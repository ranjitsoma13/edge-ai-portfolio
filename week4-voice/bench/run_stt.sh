#!/bin/bash
# WER and latency for each Whisper model, on the original LibriSpeech files and/or the
# over-the-air recordings.   bench/run_stt.sh "direct air" "base.en small.en large-v3-turbo-q5_0"
set -euo pipefail
cd "$(dirname "$0")/.."
SETS=${1:-"direct air"}
MODELS=${2:-"base.en small.en large-v3-turbo-q5_0"}
for m in $MODELS; do
  ~/src/whisper.cpp/build/bin/whisper-server -m ~/models/whisper/ggml-$m.bin -l en -t 4 \
    --host 127.0.0.1 --port 8081 > runs/whisper-$m.log 2>&1 &
  pid=$!
  for _ in $(seq 60); do curl -sf http://127.0.0.1:8081/ >/dev/null && break; sleep 1; done
  for s in $SETS; do
    .venv/bin/python bench/stt_bench.py eval --name "$m" --set "$s" | tail -12
  done
  kill $pid; wait $pid 2>/dev/null || true
done
echo STT-DONE
