#!/usr/bin/env python3
"""Benchmark YOLO on Jetson: PyTorch vs TensorRT FP16 vs TensorRT INT8.

For each model it measures, on live camera frames, repeated several times:
  - per-frame latency (pre-process, inference, post-process) and end-to-end FPS
  - board power, GPU load and junction temperature from `tegrastats`, running as a
    separate process so a busy Python process can't starve the sampler
and, on a validation dataset:
  - accuracy (mAP50-95, mAP50)

Results are written to <out>.json and <out>.md.
"""
import argparse
import json
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

RE_POWER = re.compile(r"VDD_IN (\d+)mW")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
RE_TJ = re.compile(r"tj@([\d.]+)C")


class TegraStats:
    """Runs `tegrastats` in its own process while the block executes, then parses its log.

    Week 1's first version sampled jtop from a thread inside the benchmark process. During
    the Python-heavy PyTorch run that thread was starved and reported power below idle.
    A separate process samples on its own schedule regardless of what Python is doing.
    """

    def __init__(self, interval_ms=100):
        self.interval_ms = interval_ms
        self.power_mw, self.gpu, self.tj = [], [], []

    def __enter__(self):
        self._log = Path(tempfile.mkstemp(suffix=".tegrastats")[1])
        self._p = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms),
                                    "--logfile", str(self._log)])
        time.sleep(0.3)  # let the first sample land before the timed work starts
        return self

    def __exit__(self, *exc):
        self._p.terminate()
        self._p.wait(timeout=5)
        for line in self._log.read_text().splitlines()[1:]:  # first sample predates the work
            if m := RE_POWER.search(line):
                self.power_mw.append(int(m.group(1)))
            if m := RE_GPU.search(line):
                self.gpu.append(int(m.group(1)))
            if m := RE_TJ.search(line):
                self.tj.append(float(m.group(1)))
        self._log.unlink()

    @property
    def avg_w(self):
        return statistics.mean(self.power_mw) / 1000 if self.power_mw else None


def power_mode():
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout
        return out.split("NV Power Mode:")[1].split()[0]
    except (OSError, IndexError):
        return None


def idle_power(seconds=5):
    with TegraStats() as ts:
        time.sleep(seconds)
    return round(ts.avg_w, 2)


def grab_frames(cam, n, width, height):
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read from camera {cam}")
        frames.append(f)
    cap.release()
    return frames


def mean_sd(xs, nd=2):
    return round(statistics.mean(xs), nd), round(statistics.stdev(xs), nd) if len(xs) > 1 else 0.0


def bench_model(path, frames, imgsz, device, repeats, idle_w, warmup=20):
    model = YOLO(path, task="detect")
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)

    runs, all_inf = [], []
    for _ in range(repeats):
        pre, inf, post = [], [], []
        with TegraStats() as ts:
            t0 = time.perf_counter()
            for f in frames:
                r = model.predict(f, imgsz=imgsz, device=device, verbose=False)[0]
                pre.append(r.speed["preprocess"])
                inf.append(r.speed["inference"])
                post.append(r.speed["postprocess"])
            wall = time.perf_counter() - t0
        fps = len(frames) / wall
        runs.append({"fps": fps, "inf": statistics.mean(inf), "pre": statistics.mean(pre),
                     "post": statistics.mean(post), "power_w": ts.avg_w, "samples": len(ts.power_mw),
                     "gpu": statistics.mean(ts.gpu) if ts.gpu else None,
                     "tj_max": max(ts.tj) if ts.tj else None})
        all_inf += inf

    all_inf.sort()
    fps_m, fps_sd = mean_sd([r["fps"] for r in runs], 1)
    inf_m, inf_sd = mean_sd([r["inf"] for r in runs])
    pw_m, pw_sd = mean_sd([r["power_w"] for r in runs])
    return {
        "repeats": repeats,
        "fps": fps_m, "fps_sd": fps_sd,
        "inference_ms_mean": inf_m, "inference_ms_sd": inf_sd,
        "inference_ms_p95": round(all_inf[int(0.95 * len(all_inf)) - 1], 2),
        "inference_ms_p99": round(all_inf[int(0.99 * len(all_inf)) - 1], 2),
        "preprocess_ms": round(statistics.mean(r["pre"] for r in runs), 2),
        "postprocess_ms": round(statistics.mean(r["post"] for r in runs), 2),
        "power_w": pw_m, "power_w_sd": pw_sd,
        "power_samples_per_run": min(r["samples"] for r in runs),
        # energy per frame: total board, and only the part above idle that the workload adds
        "energy_mj_per_frame": round(pw_m / fps_m * 1000, 1),
        "dynamic_energy_mj_per_frame": round((pw_m - idle_w) / fps_m * 1000, 1),
        "gpu_load_pct": round(statistics.mean(r["gpu"] for r in runs), 1) if runs[0]["gpu"] is not None else None,
        "tj_max_c": max(r["tj_max"] for r in runs) if runs[0]["tj_max"] is not None else None,
        "runs": [{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()} for r in runs],
    }


def accuracy(path, data, imgsz, device):
    m = YOLO(path, task="detect").val(data=data, imgsz=imgsz, batch=1, device=device,
                                      verbose=False, plots=False)
    return round(float(m.box.map), 4), round(float(m.box.map50), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="label=path pairs, e.g. pytorch=yolo11n.pt fp16=yolo11n_fp16.engine")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=5, help="timed passes over the frames per model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", default="0",
                    help="'0' = GPU, 'cpu' = CPU. Set explicitly: Ultralytics may not pick the Orin GPU by itself.")
    ap.add_argument("--data", default="coco_eval.yaml",
                    help="dataset YAML for accuracy; must not overlap the INT8 calibration images")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--out", default="results", help="output file stem (writes .json and .md)")
    args = ap.parse_args()

    mode = power_mode()
    print(f"Power mode {mode}. Measuring idle power...")
    idle_w = idle_power()
    print(f"Idle board power: {idle_w} W. Capturing {args.frames} frames from camera {args.cam}...")
    frames = grab_frames(args.cam, args.frames, args.width, args.height)
    h, w = frames[0].shape[:2]

    results = {"power_mode": mode, "idle_power_w": idle_w, "device": args.device, "imgsz": args.imgsz,
               "camera_resolution": f"{w}x{h}", "frames": len(frames), "repeats": args.repeats,
               "accuracy_data": None if args.no_accuracy else args.data, "models": {}}
    for item in args.models:
        label, path = item.split("=", 1)
        print(f"\n== {label}: {path}")
        r = bench_model(path, frames, args.imgsz, args.device, args.repeats, idle_w)
        if not args.no_accuracy:
            r["mAP50_95"], r["mAP50"] = accuracy(path, args.data, args.imgsz, args.device)
        results["models"][label] = r
        print(json.dumps({k: v for k, v in r.items() if k != "runs"}, indent=2))

    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))

    cols = ["fps", "fps_sd", "inference_ms_mean", "inference_ms_p95", "inference_ms_p99", "preprocess_ms",
            "postprocess_ms", "power_w", "energy_mj_per_frame", "dynamic_energy_mj_per_frame",
            "gpu_load_pct", "tj_max_c", "mAP50_95", "mAP50"]
    lines = [f"Power mode: {mode} | idle {idle_w} W | input {args.imgsz}px | camera {w}x{h} | "
             f"{len(frames)} frames x {args.repeats} runs | accuracy on {results['accuracy_data']}", "",
             "| model | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for label, r in results["models"].items():
        lines.append(f"| {label} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
