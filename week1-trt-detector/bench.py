#!/usr/bin/env python3
"""Benchmark YOLO on Jetson: PyTorch vs TensorRT FP16 vs TensorRT INT8.

For each model it measures, on live camera frames:
  - per-frame latency (pre-process, inference, post-process) and end-to-end FPS
  - average board power (from jtop) while running
and, on the COCO128 validation set:
  - accuracy (mAP50-95)

Results are written to results.json and results.md.
"""
import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

try:
    from jtop import jtop
except ImportError:  # power numbers are optional
    jtop = None


class PowerSampler:
    """Samples total board power (mW) and GPU load in the background via jtop."""

    def __init__(self):
        self.samples, self.gpu, self._run = [], [], False

    def __enter__(self):
        self._run = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        if jtop is None:
            return
        with jtop(interval=0.25) as j:
            while self._run and j.ok():
                s = j.stats
                if "Power TOT" in s:
                    self.samples.append(s["Power TOT"])
                if "GPU" in s:
                    self.gpu.append(s["GPU"])

    def __exit__(self, *exc):
        self._run = False
        self._t.join(timeout=3)

    @property
    def avg_w(self):
        return round(statistics.mean(self.samples) / 1000, 2) if self.samples else None

    @property
    def avg_gpu(self):
        return round(statistics.mean(self.gpu), 1) if self.gpu else None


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


def bench_model(path, frames, imgsz, device, warmup=20):
    model = YOLO(path, task="detect")
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    pre, inf, post = [], [], []
    with PowerSampler() as pw:
        t0 = time.perf_counter()
        for f in frames:
            r = model.predict(f, imgsz=imgsz, device=device, verbose=False)[0]
            pre.append(r.speed["preprocess"])
            inf.append(r.speed["inference"])
            post.append(r.speed["postprocess"])
        wall = time.perf_counter() - t0
    inf_sorted = sorted(inf)
    return {
        "fps": round(len(frames) / wall, 1),
        "inference_ms_mean": round(statistics.mean(inf), 2),
        "inference_ms_p95": round(inf_sorted[int(0.95 * len(inf)) - 1], 2),
        "preprocess_ms": round(statistics.mean(pre), 2),
        "postprocess_ms": round(statistics.mean(post), 2),
        "power_w": pw.avg_w,
        "gpu_load_pct": pw.avg_gpu,
    }


def accuracy(path, imgsz, device):
    m = YOLO(path, task="detect").val(data="coco128.yaml", imgsz=imgsz, batch=1, device=device,
                                      verbose=False, plots=False)
    return round(float(m.box.map), 4), round(float(m.box.map50), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="label=path pairs, e.g. pytorch=yolo11n.pt fp16=yolo11n_fp16.engine")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", default="0",
                    help="'0' = GPU, 'cpu' = CPU. Set explicitly: Ultralytics may not pick the Orin GPU by itself.")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--out", default="results", help="output file stem (writes .json and .md)")
    args = ap.parse_args()

    power_mode = None
    if jtop is not None:
        with jtop() as j:
            power_mode = str(j.nvpmodel)

    print(f"Capturing {args.frames} frames from camera {args.cam}...")
    frames = grab_frames(args.cam, args.frames, args.width, args.height)
    h, w = frames[0].shape[:2]

    results = {"power_mode": power_mode, "device": args.device, "imgsz": args.imgsz,
               "camera_resolution": f"{w}x{h}", "frames": len(frames), "models": {}}
    for item in args.models:
        label, path = item.split("=", 1)
        print(f"\n== {label}: {path}")
        r = bench_model(path, frames, args.imgsz, args.device)
        if not args.no_accuracy:
            r["mAP50_95"], r["mAP50"] = accuracy(path, args.imgsz, args.device)
        results["models"][label] = r
        print(json.dumps(r, indent=2))

    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))

    cols = ["fps", "inference_ms_mean", "inference_ms_p95", "preprocess_ms",
            "postprocess_ms", "power_w", "gpu_load_pct", "mAP50_95", "mAP50"]
    lines = [f"Power mode: {power_mode} | input {args.imgsz}px | camera {w}x{h} | {len(frames)} frames", "",
             "| model | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for label, r in results["models"].items():
        lines.append(f"| {label} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
