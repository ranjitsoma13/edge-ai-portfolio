#!/usr/bin/env bash
# Full week 1b run on the Pi 5: latency + power at 640 and 320 px, then mAP on the 4,500-image split.
# About 1.5 hours in total: latency ~25 min, accuracy ~1 hour on the CPU. Each step saves as it goes.
set -euo pipefail
cd "$(dirname "$0")"
source ~/.venvs/edgeai/bin/activate
export TMPDIR="$HOME/edgeai/tmp"

python export.py  # yolo11n_{640,320}.onnx and yolo11n_{640,320}_ncnn_model

for s in 640 320; do
  python bench.py --imgsz "$s" --no-accuracy --out "results_$s" \
    --models pytorch=yolo11n.pt onnx=yolo11n_"$s".onnx ncnn=yolo11n_"$s"_ncnn_model
done
for s in 640 320; do
  python bench.py --imgsz "$s" --accuracy-only --data ../week1-trt-detector/coco_eval.yaml --out "results_$s" \
    --models ncnn=yolo11n_"$s"_ncnn_model onnx=yolo11n_"$s".onnx pytorch=yolo11n.pt
done
echo ALL_DONE
