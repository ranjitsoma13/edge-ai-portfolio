#!/usr/bin/env python3
"""Run the week 1 TensorRT detector and publish live metrics over MQTT.

Every --interval seconds it publishes:
  edge/<device>/detector    FPS, per-stage latency (mean and p95), objects per frame
  edge/<device>/detections  one message per class seen: running total of detections
  edge/<device>/system      board power, GPU/CPU load, RAM, temperatures (tegrastats)
  edge/<device>/status      {"online": 1/0}, retained, with an MQTT last will

Source is a camera index (live, capped by the camera's frame rate) or a video file,
which is loaded into memory and looped, so its speed is the detector's own speed.
With --duration it stops after that many seconds and writes a JSON summary
(used by overhead.sh).

Reliability (for running as a service, see edge-detector.service):
  - a camera that stops delivering frames is closed and reopened, without exiting;
  - while frames flow it sends systemd a watchdog ping every interval. If the loop
    hangs, or no frame arrives for WatchdogSec, systemd kills and restarts it.
"""
import argparse
import json
import signal
import socket
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from telemetry import Publisher, TegraStats, sd_notify


def p95(xs):
    return float(np.percentile(xs, 95)) if xs else 0.0


class Camera:
    """A V4L2 camera that reopens itself after repeated read failures (e.g. unplugged)."""

    def __init__(self, index, width, height, fourcc="MJPG", reopen_after=20):
        self.index, self.width, self.height, self.reopen_after = index, width, height, reopen_after
        self.fourcc = fourcc
        self.cap, self.fails, self.last_open = None, 0, 0.0
        self._open()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        self.last_open = time.monotonic()
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if self.fourcc:
            # Uncompressed YUYV at 1280x720 saturates USB 2.0: the C510 then gives 10 FPS.
            # MJPEG gives 15 here (the rest is the camera's exposure in indoor light).
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.cap.isOpened():
            print(f"Camera {self.index} not available; retrying", flush=True)

    def __call__(self):
        ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
        if ok:
            self.fails = 0
            return frame
        self.fails += 1
        # Reopen after a run of failures, at most every 2 s.
        if self.fails >= self.reopen_after and time.monotonic() - self.last_open > 2:
            print(f"Camera {self.index}: {self.fails} failed reads, reopening", flush=True)
            self._open()
        return None


def open_source(src, width, height, max_frames, fourcc):
    """Returns a function that yields the next frame (or None)."""
    if src.isdigit():
        return Camera(int(src), width, height, fourcc)
    cap = cv2.VideoCapture(src)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit(f"Could not read any frames from {src}")
    print(f"Loaded {len(frames)} frames from {src}", flush=True)
    state = {"i": 0}

    def nxt():
        f = frames[state["i"] % len(frames)]
        state["i"] += 1
        return f

    return nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../week1-trt-detector/yolo11n_fp16.engine")
    ap.add_argument("--source", default="0", help="camera index, or a video file path")
    ap.add_argument("--device", default="0", help="always pass explicitly (see week 1 notes)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fourcc", default="MJPG", help="camera pixel format; '' for the driver default (YUYV)")
    ap.add_argument("--max-frames", type=int, default=200, help="frames to load from a video file")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device-id", default=socket.gethostname())
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between metric messages")
    ap.add_argument("--no-mqtt", action="store_true", help="measure without publishing")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until Ctrl+C)")
    ap.add_argument("--summary", help="write a JSON summary here when stopping")
    args = ap.parse_args()

    model = YOLO(args.model, task="detect")
    names = model.names
    label = Path(args.model).stem
    next_frame = open_source(args.source, args.width, args.height, args.max_frames, args.fourcc)
    # Warm-up: the first TensorRT runs are slow. A blank frame works even if the camera
    # isn't delivering yet.
    blank = np.zeros((args.height, args.width, 3), np.uint8)
    for _ in range(20):
        model.predict(blank, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)

    stats = TegraStats(interval_ms=int(args.interval * 1000))
    pub = None if args.no_mqtt else Publisher(args.broker, args.port, args.device_id)

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    sd_notify("READY=1")

    start = win_start = time.perf_counter()
    stats.reset()
    total_frames, read_failures, windows = 0, 0, []
    win = {"cap": [], "pre": [], "inf": [], "post": [], "loop": [], "objs": 0}
    class_totals = Counter()  # running totals since start; Grafana shows rate()
    print(f"Running {label} on {args.source}; MQTT {'off' if pub is None else args.broker}", flush=True)

    def end_window(now):
        nonlocal win, win_start
        n = len(win["loop"])
        fps = n / (now - win_start)
        if n:
            windows.append(fps)
            sd_notify("WATCHDOG=1")  # only while frames are actually being processed
        if pub:
            msg = {"model": label, "fps": round(fps, 2), "frames_total": total_frames,
                   "read_failures_total": read_failures}
            if n:
                msg["objects_per_frame"] = round(win["objs"] / n, 2)
                msg |= {f"{k}_ms": round(sum(v) / n, 2) for k, v in win.items() if k != "objs"}
                msg |= {f"{k}_p95_ms": round(p95(v), 2) for k, v in win.items() if k != "objs"}
            pub.publish("detector", msg)
            # Running totals for every class seen so far, every interval. A per-window
            # count would linger: Telegraf keeps a value for 15 s after its last update.
            for c, total in class_totals.items():
                pub.publish("detections", {"class": c, "total": total})
            if stats.latest:
                pub.publish("system", dict(stats.latest))
        win = {k: ([] if k != "objs" else 0) for k in win}
        win_start = now

    while running:
        t0 = time.perf_counter()
        frame = next_frame()
        if frame is None:
            read_failures += 1
            time.sleep(0.05)
            now = time.perf_counter()
            if now - win_start >= args.interval:
                end_window(now)  # keeps reporting (FPS 0) while the camera is out
            continue
        t1 = time.perf_counter()
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        t2 = time.perf_counter()

        cls = r.boxes.cls.tolist()
        class_totals.update(names[int(c)] for c in cls)
        win["objs"] += len(cls)
        win["cap"].append((t1 - t0) * 1000)
        win["pre"].append(r.speed["preprocess"])
        win["inf"].append(r.speed["inference"])
        win["post"].append(r.speed["postprocess"])
        win["loop"].append((t2 - t0) * 1000)
        total_frames += 1

        now = time.perf_counter()
        if now - win_start >= args.interval:
            end_window(now)
        if args.duration and now - start >= args.duration:
            break

    elapsed = time.perf_counter() - start
    summary = {
        "model": label,
        "source": args.source,
        "mqtt": pub is not None,
        "seconds": round(elapsed, 1),
        "frames": total_frames,
        "fps": round(total_frames / elapsed, 2),
        "fps_window_min": round(min(windows), 2) if windows else None,
        "power_w": stats.mean("power_w"),
        "cpu_load_pct": stats.mean("cpu_load_pct"),
        "gpu_load_pct": stats.mean("gpu_load_pct"),
        "ram_used_mb": stats.mean("ram_used_mb"),
        "tj_temp_c": stats.mean("tj_temp_c"),
    }
    sd_notify("STOPPING=1")
    if pub:
        pub.close()
    stats.close()
    print(json.dumps(summary), flush=True)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
