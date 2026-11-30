#!/usr/bin/env python3
"""Export YOLO11n to ONNX and NCNN at 640 and 320 px for the Pi 5 CPU benchmark.

Writes yolo11n_<size>.onnx and yolo11n_<size>_ncnn_model/ next to this script.
Each export is fixed to one input size, so each size needs its own file.
"""
import argparse
import os
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 320])
    ap.add_argument("--formats", nargs="+", default=["onnx", "ncnn"])
    args = ap.parse_args()

    for size in args.sizes:
        for fmt in args.formats:
            out = YOLO(args.model).export(format=fmt, imgsz=size, device="cpu")
            dest = f"yolo11n_{size}" + ("_ncnn_model" if fmt == "ncnn" else ".onnx")
            if os.path.isdir(dest):
                shutil.rmtree(dest)
            os.replace(out, dest)
            print("exported", dest)


if __name__ == "__main__":
    main()
