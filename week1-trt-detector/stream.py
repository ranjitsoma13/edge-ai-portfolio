#!/usr/bin/env python3
"""Live object detection from a USB camera, streamed to any browser as MJPEG.

Open http://<jetson>:8080 on another machine to watch.
Uses only the Python standard library for the web server.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
from ultralytics import YOLO

PAGE = b"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jetson Detector</title>
<style>body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;text-align:center}
img{max-width:100%;height:auto;margin-top:12px}</style></head>
<body><h3>Jetson Orin Nano &middot; live detection</h3><img src="/stream"></body></html>"""


class Detector:
    def __init__(self, model_path, cam, width, height, imgsz, conf):
        self.model = YOLO(model_path, task="detect")
        self.cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.imgsz, self.conf = imgsz, conf
        self.jpeg, self.lock = None, threading.Condition()
        self.label = model_path.rsplit("/", 1)[-1]

    def run(self):
        fps, last = 0.0, time.perf_counter()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
            out = r.plot()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            text = f"{self.label} | {fps:4.1f} FPS | infer {r.speed['inference']:.1f} ms"
            cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.lock:
                    self.jpeg = buf.tobytes()
                    self.lock.notify_all()


def make_handler(det):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with det.lock:
                            det.lock.wait(timeout=2)
                            jpg = det.jpeg
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n_fp16.engine")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    det = Detector(args.model, args.cam, args.width, args.height, args.imgsz, args.conf)
    threading.Thread(target=det.run, daemon=True).start()
    print(f"Streaming on http://0.0.0.0:{args.port}  (model: {args.model})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(det)).serve_forever()


if __name__ == "__main__":
    main()
