#!/usr/bin/env python3
"""Split COCO val2017 into two non-overlapping sets: one for INT8 calibration, one for evaluation.

Week 1 first calibrated and evaluated INT8 on the same COCO128 images, which flatters INT8.
This script fixes that: calibration images are never used to measure accuracy.

Expects the dataset laid out as Ultralytics does:
    <root>/images/val2017/*.jpg   (from http://images.cocodataset.org/zips/val2017.zip)
    <root>/labels/val2017/*.txt   (from Ultralytics coco2017labels.zip)
Writes <root>/calib.txt, <root>/eval.txt and coco_calib.yaml / coco_eval.yaml next to this script.
"""
import argparse
import random
from pathlib import Path

import yaml
from ultralytics.utils import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../datasets/coco-val/coco")
    ap.add_argument("--calib", type=int, default=500, help="number of calibration images")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    images = sorted((root / "images" / "val2017").glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images found under {root}/images/val2017")
    random.Random(args.seed).shuffle(images)
    calib, evaluate = images[:args.calib], images[args.calib:]
    assert not set(calib) & set(evaluate)

    (root / "calib.txt").write_text("\n".join(map(str, calib)) + "\n")
    (root / "eval.txt").write_text("\n".join(map(str, evaluate)) + "\n")

    names = yaml.safe_load((ROOT / "cfg" / "datasets" / "coco.yaml").read_text())["names"]
    for name, split in [("coco_calib.yaml", "calib.txt"), ("coco_eval.yaml", "eval.txt")]:
        Path(name).write_text(yaml.safe_dump(
            {"path": str(root), "train": split, "val": split, "names": names}, sort_keys=False))
    print(f"{len(calib)} calibration images, {len(evaluate)} evaluation images, no overlap")


if __name__ == "__main__":
    main()
