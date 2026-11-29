#!/usr/bin/env python3
"""Make a repeatable test clip from COCO evaluation images, so the monitoring
and overhead tests don't depend on a camera or on what's in front of it.

Uses the first N images of week 1's evaluation split (never the calibration
images), padded to 1280x720, the camera resolution week 1 benchmarked at.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--coco", default="../datasets/coco-val/coco")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--out", default="clip.mp4")
args = ap.parse_args()

root = Path(args.coco)
paths = [root / p.strip() for p in (root / "eval.txt").read_text().split() if p.strip()][: args.n]
W, H = 1280, 720
vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
for p in paths:
    img = cv2.imread(str(p))
    s = min(W / img.shape[1], H / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
    canvas = np.full((H, W, 3), 114, np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
    vw.write(canvas)
vw.release()
print(f"Wrote {len(paths)} frames to {args.out}")
