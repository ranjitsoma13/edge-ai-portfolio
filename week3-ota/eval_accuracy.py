#!/usr/bin/env python3
"""Check that the container's detector (no Ultralytics) is as accurate as week 1's.

Two steps, because the device image has TensorRT 11 but no Ultralytics, and the
week 1 venv has Ultralytics but TensorRT 10:

  predict (in the device image): run edgedet on the 4,500 held-out COCO images with
      validation settings (confidence 0.001, IoU 0.7, up to 300 boxes, one box per
      class per location as Ultralytics' validator does) and save the boxes;
  score (in the week 1 venv): score them with Ultralytics' own matching and AP code,
      the code behind week 1's numbers.

    docker run ... edgedet-app python eval_accuracy.py predict --model m.engine --out preds.npz
    ../.venv/bin/python eval_accuracy.py score --preds preds.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

DATA = Path("/home/soma/edge-ai-portfolio/datasets/coco-val/coco")


def predict(args):
    import cv2

    from edgedet.yolo import Detector

    det = Detector(args.model, conf=0.001, iou=0.7, max_det=300, multi_label=True)
    paths = [p.strip() for p in (DATA / "eval.txt").read_text().split() if p.strip()]
    if args.limit:
        paths = paths[: args.limit]
    out, t0 = {}, time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        out[Path(p).stem] = det(img)
        if i % 500 == 0:
            print(f"{i}/{len(paths)}", flush=True)
    np.savez_compressed(args.out, **out)
    print(f"{len(paths)} images in {time.time() - t0:.0f} s -> {args.out}")


def score(args):
    import torch
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import ap_per_class, box_iou

    v = DetectionValidator()
    v.iouv = torch.linspace(0.5, 0.95, 10)
    preds = np.load(args.preds)
    stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    for stem in preds.files:
        img_h, img_w = map(int, _shape(stem))
        lab = np.loadtxt(DATA / "labels" / "val2017" / f"{stem}.txt", ndmin=2) \
            if (DATA / "labels" / "val2017" / f"{stem}.txt").exists() else np.zeros((0, 5))
        tcls = lab[:, 0].astype(int)
        tbox = np.empty((len(lab), 4))
        tbox[:, 0] = (lab[:, 1] - lab[:, 3] / 2) * img_w
        tbox[:, 1] = (lab[:, 2] - lab[:, 4] / 2) * img_h
        tbox[:, 2] = (lab[:, 1] + lab[:, 3] / 2) * img_w
        tbox[:, 3] = (lab[:, 2] + lab[:, 4] / 2) * img_h
        d = preds[stem]
        d = d[np.argsort(-d[:, 4])] if len(d) else d
        stats["target_cls"].append(tcls)
        stats["conf"].append(d[:, 4])
        stats["pred_cls"].append(d[:, 5])
        if len(d) == 0 or len(lab) == 0:
            stats["tp"].append(np.zeros((len(d), 10), bool))
            continue
        iou = box_iou(torch.tensor(tbox, dtype=torch.float32), torch.tensor(d[:, :4], dtype=torch.float32))
        stats["tp"].append(v.match_predictions(torch.tensor(d[:, 5]), torch.tensor(tcls), iou))
    s = {k: np.concatenate(v_) for k, v_ in stats.items()}
    res = ap_per_class(s["tp"], s["conf"], s["pred_cls"], s["target_cls"])
    ap = res[5]
    result = {"images": len(preds.files), "mAP50": round(float(ap[:, 0].mean()), 4),
              "mAP50_95": round(float(ap.mean()), 4)}
    print(json.dumps(result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


_shapes = {}


def _shape(stem):
    if stem not in _shapes:
        import cv2
        h, w = cv2.imread(str(DATA / "images" / "val2017" / f"{stem}.jpg")).shape[:2]
        _shapes[stem] = (h, w)
    return _shapes[stem]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--preds", required=True)
    s.add_argument("--out")
    args = ap.parse_args()
    predict(args) if args.cmd == "predict" else score(args)


if __name__ == "__main__":
    main()
