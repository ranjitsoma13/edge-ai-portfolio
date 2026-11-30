#!/usr/bin/env python3
"""Benchmark YOLO11n on the Raspberry Pi 5 CPU: PyTorch vs ONNX Runtime vs NCNN.

Same method as week 1's Jetson bench.py, so the numbers are comparable:
  - frames are captured once from the camera, then every model runs on the same frames
  - 20 warm-up frames, then N timed passes (default 5) per model: mean +- SD and p95/p99 latency
  - power is sampled by a separate process (here: `vcgencmd pmic_read_adc` in a shell loop),
    with an idle baseline measured first
  - accuracy (mAP50-95, mAP50) on the same 4,500 held-out COCO val2017 images as week 1

Power caveat: the Pi 5 PMIC only reports its own rails (SoC core, DDR, 3V3/1V8/1V1, Wi-Fi, HDMI).
It does NOT see anything fed straight from the 5 V input: USB devices (the webcam), the fan,
and the PMIC's own conversion losses. So "PMIC power" is lower than wall power. It is good for
comparing models on this board, not for an absolute board-vs-board comparison.

Results are written to <out>.json and <out>.md.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

RE_RAIL = re.compile(r"^\s*(\S+)_([AV]) (?:current|volt)\(\d+\)=([\d.]+)[AV]")
RE_TEMP = re.compile(r"temp=([\d.]+)'C")
RE_CLK = re.compile(r"frequency\(\d+\)=(\d+)")
RE_THR = re.compile(r"throttled=(0x[0-9a-fA-F]+)")

SAMPLER = (
    "while :; do echo '#T' $(date +%s.%N); vcgencmd pmic_read_adc; vcgencmd measure_temp; "
    "vcgencmd measure_clock arm; vcgencmd get_throttled; sleep {interval}; done"
)


class PmicStats:
    """Samples the Pi 5 PMIC, temperature, ARM clock and throttle flags in a separate process.

    Week 1 learned that a sampler thread inside a busy Python process gets starved, so this
    runs as its own shell process and is parsed afterwards.
    """

    def __init__(self, interval_s=0.1):
        self.interval_s = interval_s
        self.power_w, self.temp_c, self.arm_mhz, self.throttled = [], [], [], set()

    def __enter__(self):
        self._log = Path(tempfile.mkstemp(suffix=".pmic")[1])
        self._fh = self._log.open("w")
        self._p = subprocess.Popen(["bash", "-c", SAMPLER.format(interval=self.interval_s)],
                                   stdout=self._fh, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(0.4)
        return self

    def __exit__(self, *exc):
        os.killpg(self._p.pid, 15)
        self._p.wait(timeout=5)
        self._fh.close()
        blocks = self._log.read_text().split("#T")[2:]  # drop the sample that predates the work
        for b in blocks:
            amps, volts = {}, {}
            for line in b.splitlines():
                if m := RE_RAIL.match(line):
                    (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
                elif m := RE_TEMP.search(line):
                    self.temp_c.append(float(m.group(1)))
                elif m := RE_CLK.search(line):
                    self.arm_mhz.append(int(m.group(1)) / 1e6)
                elif m := RE_THR.search(line):
                    self.throttled.add(m.group(1))
            rails = amps.keys() & volts.keys()
            if len(rails) >= 10:  # skip a block cut off by the kill
                self.power_w.append(sum(amps[r] * volts[r] for r in rails))
        self._log.unlink()

    @property
    def avg_w(self):
        return statistics.mean(self.power_w) if self.power_w else None


def idle_power(seconds=10):
    with PmicStats() as ps:
        time.sleep(seconds)
    return round(ps.avg_w, 2), round(max(ps.temp_c), 1)


def grab_frames(cam, n, width, height):
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(30):  # let auto-exposure settle
        cap.read()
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


def bench_model(path, frames, imgsz, repeats, idle_w, warmup=20):
    model = YOLO(path, task="detect")
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device="cpu", verbose=False)

    runs, all_inf = [], []
    for _ in range(repeats):
        pre, inf, post, dets = [], [], [], 0
        with PmicStats() as ps:
            t0 = time.perf_counter()
            for f in frames:
                r = model.predict(f, imgsz=imgsz, device="cpu", verbose=False)[0]
                pre.append(r.speed["preprocess"])
                inf.append(r.speed["inference"])
                post.append(r.speed["postprocess"])
                dets += len(r.boxes)
            wall = time.perf_counter() - t0
        runs.append({"fps": len(frames) / wall, "inf": statistics.mean(inf), "pre": statistics.mean(pre),
                     "post": statistics.mean(post), "power_w": ps.avg_w, "samples": len(ps.power_w),
                     "temp_max": max(ps.temp_c), "arm_mhz_min": min(ps.arm_mhz),
                     "throttled": sorted(ps.throttled), "dets_per_frame": dets / len(frames)})
        all_inf += inf

    all_inf.sort()
    fps_m, fps_sd = mean_sd([r["fps"] for r in runs], 2)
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
        "pmic_power_w": pw_m, "pmic_power_w_sd": pw_sd,
        "power_samples_per_run": min(r["samples"] for r in runs),
        "energy_mj_per_frame": round(pw_m / fps_m * 1000, 1),
        "dynamic_energy_mj_per_frame": round((pw_m - idle_w) / fps_m * 1000, 1),
        "temp_max_c": max(r["temp_max"] for r in runs),
        "arm_mhz_min": round(min(r["arm_mhz_min"] for r in runs)),
        "throttled_flags": sorted({t for r in runs for t in r["throttled"]}),
        "runs": [{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()} for r in runs],
    }


def accuracy(path, data, imgsz):
    m = YOLO(path, task="detect").val(data=data, imgsz=imgsz, batch=1, device="cpu",
                                      verbose=False, plots=False)
    return round(float(m.box.map), 4), round(float(m.box.map50), 4)


def default_camera():
    by_id = sorted(Path("/dev/v4l/by-id").glob("usb-046d_081d*-video-index0"))
    return str(by_id[0]) if by_id else "/dev/video0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="label=path pairs, e.g. pytorch=yolo11n.pt ncnn=yolo11n_640_ncnn_model")
    ap.add_argument("--cam", default=default_camera(),
                    help="camera device; the Pi 5 has many built-in /dev/video* nodes, so use the by-id path")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (set explicitly; default varied)")
    ap.add_argument("--data", default="../week1-trt-detector/coco_eval.yaml",
                    help="the 4,500-image held-out split from week 1 (written by week1 make_splits.py)")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--accuracy-only", action="store_true", help="skip camera/latency, only measure mAP")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    results = {"board": Path("/proc/device-tree/model").read_text().strip("\x00"),
               "torch_threads": torch.get_num_threads(), "imgsz": args.imgsz,
               "accuracy_data": None if args.no_accuracy else args.data, "models": {}}
    if out.with_suffix(".json").exists():  # resume / merge (e.g. accuracy run after latency run)
        prev = json.loads(out.with_suffix(".json").read_text())
        results = {**prev, **{k: v for k, v in results.items() if k != "models"}, "models": prev["models"]}

    frames = None
    if not args.accuracy_only:
        print("Measuring idle PMIC power...")
        idle_w, idle_temp = idle_power()
        print(f"Idle PMIC power: {idle_w} W at {idle_temp} C. Capturing {args.frames} frames from {args.cam}...")
        frames = grab_frames(args.cam, args.frames, args.width, args.height)
        h, w = frames[0].shape[:2]
        results.update({"idle_pmic_power_w": idle_w, "idle_temp_c": idle_temp, "camera": args.cam,
                        "camera_resolution": f"{w}x{h}", "frames": len(frames), "repeats": args.repeats,
                        "frame_mean_brightness": round(float(sum(f.mean() for f in frames) / len(frames)), 1)})

    for item in args.models:
        label, path = item.split("=", 1)
        print(f"\n== {label}: {path}", flush=True)
        r = results["models"].get(label, {})
        if frames is not None:
            r.update(bench_model(path, frames, args.imgsz, args.repeats, results["idle_pmic_power_w"]))
        if not args.no_accuracy:
            r["mAP50_95"], r["mAP50"] = accuracy(path, args.data, args.imgsz)
        results["models"][label] = r
        out.with_suffix(".json").write_text(json.dumps(results, indent=2))  # save after every model
        print(json.dumps({k: v for k, v in r.items() if k != "runs"}, indent=2), flush=True)

    cols = ["fps", "fps_sd", "inference_ms_mean", "inference_ms_p95", "inference_ms_p99", "preprocess_ms",
            "postprocess_ms", "pmic_power_w", "energy_mj_per_frame", "dynamic_energy_mj_per_frame",
            "temp_max_c", "arm_mhz_min", "mAP50_95", "mAP50"]
    lines = [f"{results['board']} | CPU, torch threads {results['torch_threads']} | idle PMIC "
             f"{results.get('idle_pmic_power_w')} W | input {args.imgsz}px | camera {results.get('camera_resolution')} | "
             f"{results.get('frames')} frames x {results.get('repeats')} runs | accuracy on {results['accuracy_data']}", "",
             "| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, r in results["models"].items():
        lines.append(f"| {label} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
