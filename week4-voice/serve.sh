#!/bin/bash
# Start/stop the two GPU model servers the assistant talks to.
#
#   ./serve.sh start [whisper_model] [llm_model]   e.g. ./serve.sh start small.en gemma-4-E2B-it-Q4_K_M
#   ./serve.sh stop
#   ./serve.sh status
#
# whisper-server: http://127.0.0.1:8081/inference   (whisper.cpp, CUDA)
# llama-server:   http://127.0.0.1:8082/v1/...      (llama.cpp, CUDA, OpenAI-compatible)
set -euo pipefail
SRC=${SRC:-$HOME/src}
MODELS=${MODELS:-$HOME/models}
RUN=${RUN:-$(dirname "$0")/runs}
mkdir -p "$RUN"

WHISPER=${2:-small.en}
LLM=${3:-gemma-4-E2B-it-Q4_K_M}  # chosen: see README (multi-turn test, memory)
CTX=${CTX:-4096}
CACHE_RAM=${CACHE_RAM:-0}   # MiB of host RAM for llama.cpp's prompt cache (its default is 8192)
CKPT=${CKPT:-2}             # context checkpoints per slot (its default is 32)

wait_up() {  # url, name
  for _ in $(seq 120); do
    curl -sf "$1" >/dev/null 2>&1 && { echo "$2 up"; return 0; }
    sleep 1
  done
  echo "$2 did not start; see $RUN/$2.log" >&2
  return 1
}

case "${1:-}" in
start)
  "$0" stop >/dev/null 2>&1 || true
  nohup "$SRC/whisper.cpp/build/bin/whisper-server" \
    -m "$MODELS/whisper/ggml-$WHISPER.bin" -l en -t 4 \
    --host 127.0.0.1 --port 8081 > "$RUN/whisper-server.log" 2>&1 &
  echo $! > "$RUN/whisper-server.pid"
  # -ngl 99: every layer on the GPU. -lm none (no mmap): load the weights once instead of
  # keeping a page-cache copy too (on Jetson the GPU shares the same 8 GB).
  # -np 1: one conversation at a time, so only one KV cache is allocated.
  # -rea off: no "thinking" before answering (seconds of silence in a voice reply).
  # --cache-ram / --ctx-checkpoints: llama.cpp keeps old prompt states in host RAM (up to
  # 8 GB and 32 checkpoints by default). With one conversation at a time the slot's own KV
  # cache already reuses the system prompt; the extras only grew the server until the
  # Jetson ran out of memory mid-session.
  nohup "$SRC/llama.cpp/build/bin/llama-server" \
    -m "$MODELS/llm/$LLM.gguf" -ngl 99 -c "$CTX" -np 1 -fa on -lm none -rea off --jinja \
    --cache-ram "$CACHE_RAM" --ctx-checkpoints "$CKPT" \
    --host 127.0.0.1 --port 8082 > "$RUN/llama-server.log" 2>&1 &
  echo $! > "$RUN/llama-server.pid"
  wait_up http://127.0.0.1:8082/health llama-server
  wait_up http://127.0.0.1:8081/ whisper-server
  echo "whisper=$WHISPER llm=$LLM ctx=$CTX cache_ram=$CACHE_RAM ckpt=$CKPT" | tee "$RUN/serving.txt"
  ;;
stop)
  for s in whisper-server llama-server; do
    [ -f "$RUN/$s.pid" ] && kill "$(cat "$RUN/$s.pid")" 2>/dev/null || true
    rm -f "$RUN/$s.pid"
  done
  echo stopped
  ;;
status)
  cat "$RUN/serving.txt" 2>/dev/null || true
  for s in whisper-server llama-server; do
    if [ -f "$RUN/$s.pid" ] && kill -0 "$(cat "$RUN/$s.pid")" 2>/dev/null; then
      echo "$s running, RSS $(( $(awk '/VmRSS/{print $2}' /proc/"$(cat "$RUN/$s.pid")"/status) / 1024 )) MB"
    else
      echo "$s not running"
    fi
  done
  ;;
*)
  sed -n '2,10p' "$0"; exit 1 ;;
esac
