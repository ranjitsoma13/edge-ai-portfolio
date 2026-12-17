#!/usr/bin/env python3
"""The week 2 detector, repackaged to run in a container and be updated over the air.

Differences from week 2:
  - no PyTorch or Ultralytics: TensorRT plus NumPy/OpenCV pre- and post-processing
    (edgedet/), so the image is small enough to ship;
  - the engine comes from a separately released model package (--model), and both
    versions are reported with every metric;
  - instead of a systemd watchdog it writes a health file every interval while
    frames are processed. The container's HEALTHCHECK and the update agent read it;
    the agent uses it to decide whether a new release is healthy.

MQTT topics are the same as week 2, so the week 2 stack and dashboard work unchanged.
Since release 11 it also publishes edge/<device>/scene: what is in view right now, for
the week 4 voice assistant (the week 2 "detections" topic only has running totals).
"""
import argparse
import json
import os
import signal
import socket
import time
from collections import Counter
from pathlib import Path

import numpy as np

from edgedet.camera import open_source
from edgedet.telemetry import Publisher, TegraStats, load_credentials
from edgedet.yolo import Detector

APP_VERSION = os.environ.get("APP_VERSION", "dev")
# Test builds only (see release/build.sh --fault): makes a release misbehave on purpose,
# to show that the update agent rejects it. Empty in normal builds.
FAULT = os.environ.get("EDGEDET_FAULT", "")


def p95(xs):
    return float(np.percentile(xs, 95)) if xs else 0.0


def write_health(path, data):
    """Atomic write: the agent never reads a half-written file."""
    if not path:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def model_version(engine_path):
    meta = Path(engine_path).with_suffix(".json")
    try:
        return json.loads(meta.read_text()).get("model_version", "unknown")
    except (OSError, ValueError):
        return "unknown"


def scene_summary(frames, last_boxes, names, width):
    """What is in view over one window, robust to single-frame flicker.

    A class is reported if it was detected in at least half the frames; its count is
    the median per-frame count. "where" is the horizontal position of the largest box
    of that class in the window's last frame.
    """
    if not frames:
        return {}
    objects = {}
    for c in set().union(*frames):
        counts = sorted(f.get(c, 0) for f in frames)
        if sum(1 for n in counts if n) * 2 < len(frames):
            continue
        entry = {"count": max(1, counts[len(counts) // 2])}
        mine = last_boxes[last_boxes[:, 5].astype(int) == c]
        if len(mine):
            b = mine[np.argmax((mine[:, 2] - mine[:, 0]) * (mine[:, 3] - mine[:, 1]))]
            x = (b[0] + b[2]) / 2 / width
            entry["where"] = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "centre"
            entry["confidence"] = round(float(b[4]), 2)
        objects[names[c]] = entry
    return objects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/current/model.engine")
    ap.add_argument("--source", default="0", help="camera index, or a video file path")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--max-frames", type=int, default=200, help="frames to load from a video file")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device-id", default=os.environ.get("DEVICE_ID", socket.gethostname()))
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--no-mqtt", action="store_true")
    ap.add_argument("--mqtt-credentials", default=os.environ.get("MQTT_CREDENTIALS", "/run/secrets/mqtt"),
                    help="JSON file with the MQTT username and password (used if it exists)")
    ap.add_argument("--health-file", default="/run/edgedet/health.json")
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()

    if FAULT == "crash":
        raise SystemExit("EDGEDET_FAULT=crash: failing at start-up (test build)")

    det = Detector(args.model, conf=args.conf)
    mver = model_version(args.model)
    # The "model" label: the model version from the engine's metadata; for a bare engine
    # file without metadata, its file name. (Under the OTA agent the engine is always
    # /models/current/model.engine, so the path itself says nothing.)
    label = mver if mver != "unknown" else Path(args.model).stem
    next_frame = open_source(args.source, args.width, args.height, args.max_frames, args.fourcc)
    blank = np.zeros((args.height, args.width, 3), np.uint8)
    for _ in range(20):  # warm-up
        det(blank)

    stats = TegraStats(interval_ms=int(args.interval * 1000))
    pub = None if args.no_mqtt else Publisher(args.broker, args.port, args.device_id,
                                                   load_credentials(args.mqtt_credentials))

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    start = win_start = time.perf_counter()
    started_at = time.time()
    total_frames, read_failures, last_frame_at = 0, 0, None
    win = {"cap": [], "pre": [], "inf": [], "post": [], "loop": [], "objs": 0}
    class_totals = Counter()
    scene_frames, last_boxes, frame_width = [], np.zeros((0, 6), np.float32), 1
    tags = {"model": label, "app_version": APP_VERSION, "model_version": mver}
    print(f"edgedet {APP_VERSION}, model {mver}, on {args.source}; "
          f"MQTT {'off' if pub is None else args.broker}", flush=True)

    def end_window(now):
        nonlocal win, win_start, scene_frames
        n = len(win["loop"])
        fps = n / (now - win_start)
        write_health(args.health_file, {
            "app_version": APP_VERSION, "model_version": mver, "started_at": started_at,
            "updated_at": time.time(), "last_frame_at": last_frame_at, "fps": round(fps, 2),
            "frames_total": total_frames, "read_failures_total": read_failures,
        })
        if pub:
            msg = dict(tags, fps=round(fps, 2), frames_total=total_frames,
                       read_failures_total=read_failures)
            if n:
                msg["objects_per_frame"] = round(win["objs"] / n, 2)
                msg |= {f"{k}_ms": round(sum(v) / n, 2) for k, v in win.items() if k != "objs"}
                msg |= {f"{k}_p95_ms": round(p95(v), 2) for k, v in win.items() if k != "objs"}
            pub.publish("detector", msg)
            for c, total in class_totals.items():
                pub.publish("detections", {"class": c, "total": total})
            if stats.latest:
                pub.publish("system", dict(stats.latest))
            pub.publish("scene", {"ts": round(time.time(), 2), "frames": len(scene_frames),
                                  "objects": scene_summary(scene_frames, last_boxes,
                                                           det.names, frame_width)})
        scene_frames = []
        win = {k: ([] if k != "objs" else 0) for k in win}
        win_start = now

    while running:
        t0 = time.perf_counter()
        if FAULT == "hang" and time.time() - started_at > 20:
            time.sleep(3600)  # stops processing frames after 20 s (test build)
        frame = next_frame()
        if frame is None:
            read_failures += 1
            time.sleep(0.05)
            now = time.perf_counter()
            if now - win_start >= args.interval:
                end_window(now)
            continue
        t1 = time.perf_counter()
        r, left, top = det.preprocess(frame)
        t2 = time.perf_counter()
        det.engine.infer()
        if FAULT == "slow":
            time.sleep(0.03)  # a regression that costs 30 ms per frame (test build)
        t3 = time.perf_counter()
        boxes = det.postprocess(r, left, top, frame.shape)
        t4 = time.perf_counter()

        cls = boxes[:, 5].astype(int).tolist()
        class_totals.update(det.names[c] for c in cls)
        scene_frames.append(Counter(cls))
        last_boxes, frame_width = boxes, frame.shape[1]
        win["objs"] += len(cls)
        win["cap"].append((t1 - t0) * 1000)
        win["pre"].append((t2 - t1) * 1000)
        win["inf"].append((t3 - t2) * 1000)
        win["post"].append((t4 - t3) * 1000)
        win["loop"].append((t4 - t0) * 1000)
        total_frames += 1
        last_frame_at = time.time()

        now = time.perf_counter()
        if now - win_start >= args.interval:
            end_window(now)
        if args.duration and now - start >= args.duration:
            break

    if pub:
        pub.close()
    stats.close()
    det.close()
    print(f"stopped after {total_frames} frames", flush=True)


if __name__ == "__main__":
    main()
