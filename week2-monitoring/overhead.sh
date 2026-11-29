#!/usr/bin/env bash
# How much does monitoring slow the detector down? Three conditions, repeated:
#   baseline   stack stopped, detector not publishing
#   stack      stack running (broker, Telegraf, Prometheus, Grafana), not publishing
#   full       stack running and the detector publishing every second
# Each run processes the same in-memory test clip for DUR seconds (default 60).
# Conditions are interleaved within each repeat so slow drift (temperature,
# background jobs) affects all three alike. The stack is left running at the end.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
REPS=${REPS:-5}
DUR=${DUR:-60}
MODEL=${MODEL:-../week1-trt-detector/yolo11n_fp16.engine}
OUT=overhead_runs
COMPOSE="docker compose -f stack/docker-compose.yml"

[ -f clip.mp4 ] || $PY make_clip.py
[ -f stack/.env ] || ./setup.sh
rm -rf "$OUT" && mkdir -p "$OUT"
echo "Power mode: $(nvpmodel -q | head -1)" | tee "$OUT/info.txt"

run() {  # name rep [extra args]
  $PY detect.py --model "$MODEL" --source clip.mp4 --duration "$DUR" --summary "$OUT/$1_$2.json" "${@:3}" > "$OUT/$1_$2.log" 2>&1
  echo "  $1: $(grep -o '"fps": [0-9.]*' "$OUT/$1_$2.json")"
}

for r in $(seq 1 "$REPS"); do
  echo "Repeat $r/$REPS"
  $COMPOSE down > /dev/null 2>&1; sleep 10
  run baseline "$r" --no-mqtt
  $COMPOSE up -d > /dev/null 2>&1; sleep 30   # let Grafana and Prometheus finish starting
  run stack "$r" --no-mqtt
  # full: also sample the containers' own CPU and memory halfway through
  ( sleep $((DUR / 2)); docker stats --no-stream --format '{{json .}}' > "$OUT/docker_stats_$r.jsonl" ) &
  run full "$r"
  wait
  # Did the data arrive? Count detector_fps samples Prometheus stored in the run.
  curl -s "http://localhost:9090/api/v1/query" --data-urlencode "query=count_over_time(detector_fps[${DUR}s])" > "$OUT/prom_samples_$r.json"
done

$PY overhead_report.py "$OUT"
