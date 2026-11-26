# Week 1 — Real-time object detection on Jetson Orin Nano with TensorRT

A live camera feed runs through a YOLO11n object detector on an NVIDIA Jetson Orin Nano. The model is converted from PyTorch to TensorRT in FP16 and INT8. Each version is measured for speed, latency, power and accuracy, in every power mode the board supports. Detections stream to any browser on the network.

**Goal:** take a model from "it runs" to "it's ready for a device". That means measuring the trade-off between speed, power and accuracy on real edge hardware, not just making a demo work.

## Results

> Live 1280×720 frames from a Logitech C510, model input 640 px. 300 frames per run, **5 runs per model** (mean ± standard deviation), after 20 warm-up frames.
> Power is total board input power (`VDD_IN`) from `tegrastats`, sampled every 100 ms in a separate process. Idle board power is 3.1 W.
> Accuracy is mAP50-95 on **4,500 COCO val2017 images**. INT8 was calibrated on a different 500.

### TensorRT vs. PyTorch (25W mode)

<!-- RESULTS:START -->
| Model | Device | FPS (end-to-end) | Inference mean / p99 (ms) | Pre + post (ms) | Board power (W) | Energy / frame (mJ) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | CPU (6× Arm A78AE) | 2.6 | 377 / 396 | 5.3 | 4.4 | 1,677 | 0.390 | 0.547 |
| PyTorch FP32 | GPU | 28.5 ± 0.2 | 28.6 / 32.0 | 5.7 | 6.5 | 229 | 0.390 | 0.547 |
| **TensorRT FP16** | GPU | **63.6 ± 0.3** | **5.6 / 14.0** | 9.0 | 7.3 | **114** | **0.389** | **0.546** |
| **TensorRT INT8** | GPU | **70.8 ± 0.2** | **4.0 / 10.4** | 9.0 | 6.3 | **88** | **0.375** | **0.532** |
<!-- RESULTS:END -->

### Power modes (TensorRT engines, no accuracy change between modes)

| Power mode | FP16 FPS | FP16 power (W) | FP16 mJ/frame | INT8 FPS | INT8 power (W) | INT8 mJ/frame |
|---|---|---|---|---|---|---|
| 15W | 55.4 ± 0.2 | 6.1 | 111 | **63.3 ± 0.4** | **5.4** | **85** |
| 25W (default) | 63.7 ± 0.5 | 7.2 | 114 | 71.1 ± 0.3 | 6.3 | 88 |
| MAXN SUPER | 65.4 ± 0.2 | 7.7 | 118 | 74.7 ± 3.5 | 6.7 | 90 |

Raw data, including every individual run: [`results.json`](results.json), [`results_cpu.json`](results_cpu.json), [`results_power_*.json`](.).

**Takeaways**

- **TensorRT FP16 is the safe default.** Inference is **5.1× faster** than PyTorch on the GPU (28.6 → 5.6 ms) and end-to-end throughput is **2.2× higher** (28.5 → 63.6 FPS). Energy per frame is cut in half (229 → 114 mJ), and accuracy is unchanged (0.390 → 0.389).
- **INT8 is a real trade-off, not a free win.** Compared with FP16 it runs 11% faster, uses 23% less energy per frame and has a better worst case (p99 10.4 vs. 14.0 ms). It costs 1.5 mAP points (0.389 → 0.375). Choose it when power or frame rate is the binding constraint and the task can absorb that accuracy loss.
- **The best product configuration is INT8 at 15W.** It matches FP16 at 25W on throughput (63 vs. 64 FPS) while drawing 25% less power (5.4 vs. 7.2 W). That means less heat, a smaller enclosure or longer battery life.
- **More power buys almost nothing.** MAXN SUPER adds only 3% FPS over 25W for FP16, because the pipeline is limited by the CPU, not the GPU. Pre- and post-processing on the CPU (~9 ms) already take longer than the model itself (4–6 ms). The next gain comes from moving resize and NMS onto the GPU, not from more clocks or more model optimization.
- **The GPU matters.** The same PyTorch model on the CPU runs at 2.6 FPS. TensorRT FP16 is **24× faster** and uses about **15× less energy per frame**.

*Caveat:* COCO is a general-purpose benchmark. A real deployment needs accuracy measured on labeled images from the target site and camera, and the FP16-vs-INT8 decision should be made on that task-level number.

## Architecture

```mermaid
flowchart LR
    CAM[USB camera<br/>Logitech C510] -->|V4L2, 1280x720| CAP[OpenCV capture]
    CAP --> PRE[Pre-process<br/>resize / normalize]
    PRE --> TRT[TensorRT engine<br/>YOLO11n FP16 or INT8]
    TRT --> POST[Post-process<br/>NMS, boxes]
    POST --> ENC[Draw + JPEG encode]
    ENC -->|MJPEG over HTTP :8080| BROWSER[Browser on laptop]
    TEGRA[tegrastats<br/>separate process] -.->|power, GPU load, temp| BENCH[bench.py<br/>results.md]
    TRT -.-> BENCH
```

The device is headless (no desktop) and is managed only over SSH, the way a deployed edge camera would be.

## Hardware and software

| | |
|---|---|
| Board | NVIDIA Jetson Orin Nano Developer Kit (8 GB), 128 GB microSD |
| Camera | Logitech HD Webcam C510 (USB, UVC) |
| OS | JetPack 7.2 — Jetson Linux R39.2, Ubuntu 24.04, kernel 6.8 |
| GPU stack | CUDA 13, cuDNN 9.20. Engines built with **TensorRT 10.16.1** (PyPI `tensorrt-cu13`); JetPack's TensorRT 11.4 is installed but not used (engineering note 7) |
| Python | 3.12 in a virtual environment |
| ML | PyTorch 2.14.1 (CUDA 13.0 build), Ultralytics 8.4, YOLO11n (COCO, 80 classes) |

Exact Python package versions are in [`requirements.txt`](requirements.txt). Step-by-step setup from a new board: [docs/week1-setup-guide.md](../docs/week1-setup-guide.md). Problems and fixes: [docs/troubleshooting.md](../docs/troubleshooting.md).

## How to run

```bash
# One-time setup (from the repo root, on the Jetson)
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python -m pip install -r week1-trt-detector/requirements.txt
cd week1-trt-detector

# 0. Get COCO val2017 and split it: 500 images for INT8 calibration, 4,500 for evaluation
mkdir -p ../datasets/coco-val && cd ../datasets/coco-val
wget http://images.cocodataset.org/zips/val2017.zip
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip
unzip -q coco2017labels.zip && unzip -q val2017.zip -d coco/images && cd -
../.venv/bin/python make_splits.py

# 1. Export YOLO11n to TensorRT (about 15 minutes per engine at 25W)
../.venv/bin/python export.py --model yolo11n.pt --only fp16
../.venv/bin/python export.py --model yolo11n.pt --only int8 --calib-data coco_calib.yaml --suffix _calib500

# 2. Benchmark on the GPU -> results.md / results.json, plus a CPU baseline
../.venv/bin/python bench.py --device 0 --models pytorch=yolo11n.pt fp16=yolo11n_fp16.engine int8=yolo11n_int8_calib500.engine
../.venv/bin/python bench.py --device cpu --no-accuracy --repeats 2 --models pytorch-cpu=yolo11n.pt --out results_cpu

# 3. Every power mode (needs sudo for nvpmodel; restores the original mode afterwards)
./power_sweep.sh

# 4. Live view: open http://<jetson-hostname>.local:8080 in a browser
../.venv/bin/python stream.py --model yolo11n_fp16.engine
```

| File | What it does |
|---|---|
| [`make_splits.py`](make_splits.py) | Splits COCO val2017 into non-overlapping calibration (500) and evaluation (4,500) sets. |
| [`export.py`](export.py) | Converts the PyTorch model to TensorRT FP16 and INT8 engines. INT8 is calibrated on the calibration set only. |
| [`bench.py`](bench.py) | Runs each model on the same captured frames, 5 times. Records FPS, latency (mean, p95, p99), board power, GPU load and temperature from `tegrastats`, and accuracy on the evaluation set. |
| [`power_sweep.sh`](power_sweep.sh) | Repeats the benchmark in each `nvpmodel` power mode. |
| [`stream.py`](stream.py) | Live detection server: camera → model → MJPEG stream on port 8080. Uses only the Python standard library for HTTP. |

## Engineering notes: problems hit and decisions made

**1. No NVIDIA PyTorch build for JetPack 7 yet. Validated the official build instead.**
NVIDIA's Jetson-specific PyTorch package index only covers JetPack 6. JetPack 7 moves Orin to the standard ARM server (SBSA) CUDA stack, so the official PyTorch `cu130` aarch64 builds install directly. They print *"no published PyTorch CUDA builds support this GPU"*, because they target `sm_80` and newer, not Orin's `sm_87`. Rather than trust or ignore the warning, I checked results numerically. GPU matrix multiply and convolution match the CPU to within 1e-4 (normal TF32 rounding), and `torchvision` GPU operations work. `sm_80` code runs on `sm_87` because of CUDA's binary compatibility within a major architecture. The accuracy results confirm it: PyTorch on the GPU scores 0.390 mAP50-95 on COCO val, in line with the 0.395 Ultralytics publishes for YOLO11n on the full val set.

**2. System Python packages vs. numpy 2.**
The venv uses `--system-site-packages` so it can see JetPack's system Python packages; it was set up that way to use JetPack's TensorRT (which turned out not to be the one loaded; see note 7). The side effect is that Ubuntu's `scipy`, `matplotlib` and `pandas`, built for numpy 1.x, crashed when imported alongside numpy 2. INT8 calibration failed with `numpy.core.multiarray failed to import`. Fix: install numpy-2-compatible versions of those packages inside the venv, which take precedence over the system copies. Nothing system-wide was changed.

**3. TensorRT engine builds are slow on the device.**
Building each engine took 15–18 minutes at 25W. The INT8 engine is smaller on disk: 5.6 MB versus 8.8 MB. Engines are specific to the GPU and TensorRT version, so they can't be built once on a PC and copied over. At fleet scale I would build engines once per hardware/software combination in CI on a reference device and ship them as versioned artifacts, rather than build on every device.

**4. Headless by design.**
The desktop is disabled, which freed about 400 MB of RAM (937 → 545 MB used at idle). Output goes over HTTP instead of a local window. MJPEG was chosen for simplicity: it needs no extra dependencies and works in any browser. For production I'd use H.264 over RTSP or WebRTC with the Jetson's hardware encoder, to cut network bandwidth and CPU load.

**5. The first benchmark was wrong, and fixing the measurement reversed a decision.**
The first version of this project concluded that INT8 didn't pay off. Three flaws in the measurement were behind that, and fixing them changed the answer:

- *Power was sampled from inside the benchmark process.* A `jtop` thread inside the Python process reported 3.2 W for the PyTorch GPU run, which is about idle and physically implausible for a GPU workload. `bench.py` now runs `tegrastats` as a separate process at 100 ms intervals and records idle power so the workload's share can be separated out. PyTorch on the GPU actually draws 6.5 W.
- *One run per model.* The first run showed FP16 and INT8 at an identical 61.1 FPS. With 5 runs per model, INT8 is consistently 11% faster (70.8 ± 0.2 vs. 63.6 ± 0.3 FPS). Separately launched benchmarks differ by 5–10%, so a single run cannot separate two engines this close. I tested whether the in-process `jtop` thread had been slowing the pipeline down; it hadn't (63.3 vs. 64.6 FPS with and without it). So the exact cause of the original tie is unconfirmed, and the takeaway is the method: repeat runs and report the spread.
- *Accuracy was measured on COCO128*, a 128-image slice of the COCO **training** set, and INT8 was calibrated on those same images. On 4,500 held-out COCO val images, absolute accuracy drops from 0.509 to 0.390 for every model: COCO128 was flattering all of them. Recalibrating INT8 on 500 separate images made little difference (0.375 vs. 0.379 for the original engine on the same held-out set). The calibration overlap was a methodology flaw worth fixing, but the bigger error was evaluating on training data.

The lesson I took from it: check the instrument before trusting the result, especially when the result is surprising.

**6. Power modes: the expected bottleneck shift is visible.**
`nvpmodel` caps CPU and GPU clocks per mode. Going from 25W to MAXN SUPER raises GPU clocks substantially but gives FP16 only 3% more FPS, because the CPU stages dominate. Going down to 15W costs FP16 13% of its throughput, but INT8 at 15W still matches FP16 at 25W. For a product with a fixed frame-rate target, the choice of precision and the choice of power mode should be made together.

**7. Two TensorRT versions on one device, and I almost published the wrong one.**
JetPack 7.2 ships TensorRT 11.4, and the first version of this README said the engines used it. While writing the setup guide I checked the version actually imported inside the venv: it was **10.16.1**, from PyPI's `tensorrt-cu13` package. Ultralytics most likely installed it automatically during the first engine build. Because it sits inside the venv, it takes precedence over JetPack's copy, and the export log confirms it: *"starting export with TensorRT 10.16.1.11"*. All published TensorRT results use 10.16.1. I pinned it in `requirements.txt` so anyone reproducing the results gets the same version instead of whatever gets auto-installed. Rebuilding with JetPack's 11.4 is a separate experiment. Lesson: record the versions the code actually loads at runtime, not the versions you believe are installed.

## What I would do at production scale

- **Model choice:** validate on labeled images from the actual deployment site, not COCO. Then decide FP16 vs. INT8 on *task-level* accuracy loss, not mAP alone.
- **Pipeline:** move decode and resize onto the GPU or hardware units (DeepStream or GStreamer with NVMM buffers), and NMS into the engine, to remove the CPU bottleneck that now caps throughput in every power mode.
- **Power budget:** pick precision and power mode together against the frame-rate requirement. Here INT8 at 15W meets a 60 FPS target with 25% less power than FP16 at 25W.
- **Soak testing:** run for hours, not seconds, and watch for thermal throttling. The short runs here peaked at 50 °C junction temperature.
- **Reliability:** run as a `systemd` service with a watchdog, a camera-reconnect path and health metrics. That's week 2.
- **Deployment:** containerize the app and ship engines as artifacts with OTA updates and rollback. That's week 3.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
