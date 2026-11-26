# Week 1 — Real-time object detection on Jetson Orin Nano with TensorRT

A live camera feed runs through a YOLO11n object detector on an NVIDIA Jetson Orin Nano. The model is converted from PyTorch to TensorRT in FP16 and INT8, and each version is measured for speed, latency, power and accuracy. Detections are streamed to any browser on the network.

**Goal:** take a model from "it runs" to "it's ready for a device". That means measuring the trade-off between speed, power and accuracy on real edge hardware, not just making a demo work.

## Results

> Measured on live 1280×720 frames from a Logitech C510, model input 640 px, 300 frames per run, after 20 warm-up frames. Accuracy is mAP50-95 on COCO128.
> Power mode: **25W** (default). Power is total board power, read from `jtop`.

<!-- RESULTS:START -->
| Model | FPS (end-to-end) | Inference mean (ms) | Inference p95 (ms) | Board power (W) | GPU load (%) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | _pending_ | | | | | | |
| TensorRT FP16 | _pending_ | | | | | | |
| TensorRT INT8 | _pending_ | | | | | | |
<!-- RESULTS:END -->

**Takeaways:** _to be written after the benchmark: speed-up vs. PyTorch, accuracy cost of INT8, energy per frame._

## Architecture

```mermaid
flowchart LR
    CAM[USB camera<br/>Logitech C510] -->|V4L2, 1280x720| CAP[OpenCV capture]
    CAP --> PRE[Pre-process<br/>resize / normalize]
    PRE --> TRT[TensorRT engine<br/>YOLO11n FP16 or INT8]
    TRT --> POST[Post-process<br/>NMS, boxes]
    POST --> ENC[Draw + JPEG encode]
    ENC -->|MJPEG over HTTP :8080| BROWSER[Browser on laptop]
    JTOP[jtop<br/>power / GPU load] -.-> BENCH[bench.py<br/>results.md]
    TRT -.-> BENCH
```

The device is headless (no desktop) and is managed only over SSH, the way a deployed edge camera would be.

## Hardware and software

| | |
|---|---|
| Board | NVIDIA Jetson Orin Nano Developer Kit (8 GB), 128 GB microSD |
| Camera | Logitech HD Webcam C510 (USB, UVC) |
| OS | JetPack 7.2 — Jetson Linux R39.2, Ubuntu 24.04, kernel 6.8 |
| GPU stack | CUDA 13, cuDNN 9.20, TensorRT 11.4 (from JetPack) |
| Python | 3.12 in a virtual environment |
| ML | PyTorch 2.14.1 (CUDA 13.0 build), Ultralytics 8.4, YOLO11n (COCO, 80 classes) |

Exact Python package versions are in [`requirements.txt`](requirements.txt).

## How to run

```bash
# One-time setup (from the repo root, on the Jetson)
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python -m pip install -r week1-trt-detector/requirements.txt
cd week1-trt-detector

# 1. Export YOLO11n to TensorRT (downloads yolo11n.pt and COCO128 on first run)
../.venv/bin/python export.py --model yolo11n.pt          # builds FP16 and INT8 engines

# 2. Benchmark all three versions -> results.md / results.json
../.venv/bin/python bench.py --models pytorch=yolo11n.pt fp16=yolo11n_fp16.engine int8=yolo11n_int8.engine

# 3. Live view: open http://<jetson-hostname>.local:8080 in a browser
../.venv/bin/python stream.py --model yolo11n_int8.engine
```

| File | What it does |
|---|---|
| [`export.py`](export.py) | Converts the PyTorch model to TensorRT FP16 and INT8 engines. INT8 is calibrated on COCO128 images. |
| [`bench.py`](bench.py) | Runs each model on the same captured frames. Records FPS, latency (mean and p95), board power and GPU load from `jtop`, and accuracy on COCO128. |
| [`stream.py`](stream.py) | Live detection server: camera → model → MJPEG stream on port 8080. Uses only the Python standard library for HTTP. |

## Engineering notes: problems hit and decisions made

**1. No NVIDIA PyTorch build for JetPack 7 yet. Validated the official build instead.**
NVIDIA's Jetson-specific PyTorch package index only covers JetPack 6. JetPack 7 moves Orin to the standard ARM server (SBSA) CUDA stack, so the official PyTorch `cu130` aarch64 builds install directly. They print *"no published PyTorch CUDA builds support this GPU"*, because they target `sm_80` and newer, not Orin's `sm_87`. Rather than trust or ignore the warning, I checked results numerically. GPU matrix multiply and convolution match the CPU to within 1e-4 (normal TF32 rounding), and `torchvision` GPU operations work. `sm_80` code runs on `sm_87` because of CUDA's binary compatibility within a major architecture.

**2. System Python packages vs. numpy 2.**
The venv uses `--system-site-packages` so it can import JetPack's TensorRT bindings, which aren't on PyPI for Jetson. The side effect is that Ubuntu's `scipy`, `matplotlib` and `pandas`, built for numpy 1.x, crashed when imported alongside numpy 2. INT8 calibration failed with `numpy.core.multiarray failed to import`. Fix: install numpy-2-compatible versions of those packages inside the venv, which take precedence over the system copies. Nothing system-wide was changed.

**3. TensorRT engine builds are slow on the device.**
Building the FP16 engine took about 18 minutes at 25W, and INT8 takes longer because it runs calibration. Engines are specific to the GPU and TensorRT version, so they can't be built once on a PC and copied over. At fleet scale I would build engines once per hardware/software combination in CI on a reference device and ship them as versioned artifacts, rather than build on every device.

**4. Headless by design.**
The desktop is disabled, which freed about 400 MB of RAM (937 → 545 MB used at idle). Output goes over HTTP instead of a local window. MJPEG was chosen for simplicity: it needs no extra dependencies and works in any browser. For production I'd use H.264 over RTSP or WebRTC with the Jetson's hardware encoder, to cut network bandwidth and CPU load.

## What I would do at production scale

- **Model choice:** validate on images from the actual deployment site, not COCO. Then decide FP16 vs. INT8 on *task-level* accuracy loss, not mAP alone.
- **Pipeline:** move decode and resize onto the GPU or hardware units (DeepStream or GStreamer with NVMM buffers) to remove the CPU pre-processing time.
- **Power budget:** benchmark across power modes (`nvpmodel`) and choose the lowest mode that meets the frame-rate requirement. This reduces heat and lets you use a smaller enclosure.
- **Reliability:** run as a `systemd` service with a watchdog, a camera-reconnect path and health metrics. That's week 2.
- **Deployment:** containerize the app and ship engines as artifacts with OTA updates and rollback. That's week 3.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
