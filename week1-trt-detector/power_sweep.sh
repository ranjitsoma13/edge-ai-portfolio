#!/usr/bin/env bash
# Benchmark the TensorRT engines in every Jetson power mode, then restore the original mode.
# Needs sudo for nvpmodel. Accuracy is skipped: it does not depend on the power mode.
#   ./power_sweep.sh            -> results_power_<MODE>.json/.md for each mode
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
ORIG=$(nvpmodel -q | awk -F': ' '/NV Power Mode/{print $2}')
ORIG_ID=$(nvpmodel -q | tail -1)
trap 'echo "Restoring power mode $ORIG"; sudo nvpmodel -m "$ORIG_ID" </dev/null >/dev/null' EXIT

sudo -v  # ask for the password once, up front
for id in $(grep -oP 'POWER_MODEL ID=\K\d+' /etc/nvpmodel.conf); do
    sudo nvpmodel -m "$id" </dev/null
    sleep 5  # let clocks settle
    mode=$(nvpmodel -q | awk -F': ' '/NV Power Mode/{print $2}')
    echo "=== $mode"
    $PY -W ignore bench.py --device 0 --no-accuracy \
        --models fp16=yolo11n_fp16.engine int8=yolo11n_int8_calib500.engine \
        --out "results_power_${mode}"
    sudo -v  # keep the sudo timestamp fresh
done
