# Week 1 — Real-time object detection on Jetson Orin Nano with TensorRT

A live camera feed runs through a YOLO11n object detector on an NVIDIA Jetson Orin Nano. The model is converted from PyTorch to TensorRT in FP16 and INT8, and each version is measured for speed, latency, power and accuracy. Detections are streamed to any browser on the network.

**Goal:** take a model from "it runs" to "it's ready for a device". That means measuring the trade-off between speed, power and accuracy on real edge hardware, not just making a demo work.

## Results

> Measured on live 1280×720 frames from a Logitech C510, model input 640 px, 300 frames per run, after 20 warm-up frames. Accuracy is mAP50-95 on COCO128.
> Power mode: **25W** (default). Power is total board power, read from `jtop`.

<!-- RESULTS:START -->
| Model | Device | FPS (end-to-end) | Inference mean (ms) | Inference p95 (ms) | Pre + post (ms) | Board power (W) | Energy / frame (mJ) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | CPU (6× Arm A78AE) | 2.6 | 380.4 | 385.8 | 5.7 | 3.8 | ~1,470 | 0.509 | 0.677 |
| PyTorch FP32 | GPU | 27.5 | 29.0 | 29.5 | 6.6 | 3.2 ⚠️ | ⚠️ | 0.509 | 0.677 |
| **TensorRT FP16** | GPU | **61.1** | **6.0** | **7.4** | 9.3 | 7.0 | **~114** | **0.505** | **0.675** |
| TensorRT INT8 | GPU | 61.1 | 5.3 | 10.8 | 10.0 | 7.7 | ~126 | 0.488 | 0.656 |
<!-- RESULTS:END -->

Raw data: [`results.json`](results.json), [`results_cpu.json`](results_cpu.json). ⚠️ The PyTorch-GPU power reading is not trustworthy; see engineering note 5.

**Takeaways**

- **TensorRT FP16 is the right choice for this model.** Inference is **4.8× faster** than PyTorch on the GPU (29.0 → 6.0 ms) and end-to-end throughput is **2.2× higher** (27.5 → 61 FPS). Accuracy drops by under 1% (mAP50-95 0.509 → 0.505).
- **INT8 doesn't pay off here.** The model runs 12% faster (6.0 → 5.3 ms), but end-to-end FPS doesn't change, worst-case latency is worse (p95 10.8 vs. 7.4 ms), energy per frame is ~10% *higher*, and accuracy is 3.4% lower than FP16. YOLO11n is too small for INT8's compute savings to matter.
- **After optimization, the bottleneck moves to the CPU.** With TensorRT, pre- and post-processing on the CPU (9–10 ms) take longer than the model itself (5–6 ms). The next gain comes from moving resize and NMS onto the GPU, not from more model optimization.
- **The GPU matters.** The same PyTorch model on the CPU runs at 2.6 FPS. TensorRT FP16 on the GPU is **23× faster** and uses roughly **13× less energy per frame**.

*Caveats:*
- COCO128 is a 128-image subset of the COCO training set, so absolute mAP is optimistic. It's used here only to compare precisions against each other. A real deployment needs validation on images from the target site.
- The INT8 engine was **calibrated on the same COCO128 images it was then evaluated on**. That overlap flatters INT8's accuracy, because the quantization ranges were tuned to exactly those images. INT8 still lost 3.4% mAP against FP16, so the decision not to use it stands, and a fair test would likely show a larger gap. Fix: calibrate on a separate set of images from the deployment environment and evaluate on a held-out set.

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

# 2. Benchmark on the GPU -> results.md / results.json, plus a CPU baseline
../.venv/bin/python bench.py --device 0 --models pytorch=yolo11n.pt fp16=yolo11n_fp16.engine int8=yolo11n_int8.engine
../.venv/bin/python bench.py --device cpu --no-accuracy --models pytorch-cpu=yolo11n.pt --out results_cpu

# 3. Live view: open http://<jetson-hostname>.local:8080 in a browser
../.venv/bin/python stream.py --model yolo11n_fp16.engine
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
Building each engine took 15–18 minutes at 25W (FP16 about 18 min, INT8 about 15 min including calibration). The INT8 engine is smaller on disk: 5.6 MB versus 8.5 MB. Engines are specific to the GPU and TensorRT version, so they can't be built once on a PC and copied over. At fleet scale I would build engines once per hardware/software combination in CI on a reference device and ship them as versioned artifacts, rather than build on every device.

**4. Headless by design.**
The desktop is disabled, which freed about 400 MB of RAM (937 → 545 MB used at idle). Output goes over HTTP instead of a local window. MJPEG was chosen for simplicity: it needs no extra dependencies and works in any browser. For production I'd use H.264 over RTSP or WebRTC with the Jetson's hardware encoder, to cut network bandwidth and CPU load.

**5. Sanity-checking the benchmark itself.**
The PyTorch-GPU row showed ~0% GPU load and lower board power than idle, which is physically implausible for a GPU workload. Two checks:
- *Is PyTorch really on the GPU?* Yes. The same model forced onto the CPU takes 380 ms per frame versus 29 ms. `bench.py` now takes an explicit `--device` and records it in the results, so the device is never left to framework defaults.
- *Why the odd power reading?* `jtop` is sampled from a thread inside the benchmark process. During the PyTorch run, Python-heavy eager execution likely starves that thread, so the few samples it gets come from idle moments. TensorRT runs mostly in native code, so its readings look consistent.

I report the PyTorch-GPU power as unreliable rather than publish a misleading energy number. The fix is to sample power from a separate process (`tegrastats`) synchronized to the run.

## What I would do at production scale

- **Model choice:** validate on images from the actual deployment site, not COCO. Then decide FP16 vs. INT8 on *task-level* accuracy loss, not mAP alone.
- **Pipeline:** move decode and resize onto the GPU or hardware units (DeepStream or GStreamer with NVMM buffers) to remove the CPU pre-processing time.
- **Power budget:** benchmark across power modes (`nvpmodel`) and choose the lowest mode that meets the frame-rate requirement. This reduces heat and lets you use a smaller enclosure.
- **Reliability:** run as a `systemd` service with a watchdog, a camera-reconnect path and health metrics. That's week 2.
- **Deployment:** containerize the app and ship engines as artifacts with OTA updates and rollback. That's week 3.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
