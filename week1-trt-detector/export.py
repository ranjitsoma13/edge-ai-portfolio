#!/usr/bin/env python3
"""Export a YOLO PyTorch model to TensorRT engines (FP16 and INT8)."""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--only", choices=["fp16", "int8"], help="export just one precision")
    args = ap.parse_args()

    stem = Path(args.model).stem
    for prec in ([args.only] if args.only else ["fp16", "int8"]):
        print(f"\n== Exporting {stem} to TensorRT {prec.upper()}")
        kw = {"half": True} if prec == "fp16" else {"int8": True, "data": "coco128.yaml"}
        out = YOLO(args.model).export(format="engine", imgsz=args.imgsz, device=0,
                                      workspace=2, **kw)
        dst = Path(f"{stem}_{prec}.engine")
        shutil.move(out, dst)
        print(f"Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
