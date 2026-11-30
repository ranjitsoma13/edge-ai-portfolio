# Week 1b — The same detector on a Raspberry Pi 5 (CPU only)

Week 1 ran YOLO11n on a Jetson Orin Nano with TensorRT. This week asks the obvious follow-up question: **is a cheaper board good enough?** The same model, the same benchmark method and the same 4,500 held-out COCO images run on a Raspberry Pi 5, using only its CPU, with three inference backends (PyTorch, ONNX Runtime, NCNN) at two input sizes (640 and 320 px).

**Goal:** answer a hardware-selection question with measurements instead of datasheet numbers, and make the comparison fair: same model, same frames, same accuracy split.

## Results

> Live 1280×720 frames from the same Logitech C510, captured once, then 300 frames per run, **5 runs per model** (mean ± standard deviation) after 20 warm-up frames. CPU only, 4 threads, Active Cooler fitted, official 27W supply.
> Power is the sum of the Pi 5 PMIC rails from `vcgencmd pmic_read_adc`, sampled about every 150 ms in a separate process. **It leaves out USB devices (the webcam), the fan and the PMIC's own losses**, so it is lower than wall power. Idle PMIC power is 2.1–2.3 W.
> Accuracy is mAP50-95 on the **same 4,500 COCO val2017 images** as week 1 (identical split file, checked by checksum).

<!-- RESULTS:START -->
| Input | Backend | FPS (end-to-end) | Inference mean / p99 (ms) | Pre + post (ms) | PMIC power (W) | Energy / frame (mJ) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|---|---|
| 640 | PyTorch FP32 | 6.1 ± 0.0 | 160 / 170 | 3.5 | 5.9 | 974 | 0.391 | 0.547 |
| 640 | ONNX Runtime | 6.1 ± 0.0 | 154 / 168 | 9.7 | 6.9 | 1,136 | 0.389 | 0.546 |
| 640 | **NCNN** | **12.1 ± 0.3** | **77 / 111** | 5.4 | 6.0 | **493** | **0.389** | **0.546** |
| 320 | PyTorch FP32 | 17.9 ± 0.0 | 53 / 64 | 2.2 | 5.5 | 307 | 0.291 | 0.421 |
| 320 | ONNX Runtime | 24.9 ± 0.2 | 34 / 37 | 6.0 | 7.6 | 306 | 0.293 | 0.421 |
| 320 | **NCNN** | **48.6 ± 1.4** | **17.5 / 40** | 2.7 | 5.2 | **108** | **0.293** | **0.421** |
<!-- RESULTS:END -->

No run throttled: `get_throttled` stayed `0x0`, the ARM clock stayed at 2.4 GHz and the peak temperature was 75 °C.
Raw data, including every individual run: [`results_640.json`](results_640.json), [`results_320.json`](results_320.json).

### Pi 5 vs. Jetson Orin Nano (input 640 px, same model and accuracy split)

| Board | Best backend | FPS | Inference (ms) | mAP50-95 | Power measured as |
|---|---|---|---|---|---|
| Jetson Orin Nano, 25W | TensorRT INT8 (GPU) | 70.8 | 4.0 | 0.375 | total board input (`VDD_IN`) |
| Jetson Orin Nano, 25W | TensorRT FP16 (GPU) | 63.6 | 5.6 | 0.389 | total board input (`VDD_IN`) |
| Jetson Orin Nano, 25W | PyTorch (CPU, 6× A78AE) | 2.6 | 377 | 0.390 | total board input (`VDD_IN`) |
| **Raspberry Pi 5** | **NCNN (CPU, 4× A76)** | **12.1** | **77** | **0.389** | PMIC rails only |

Jetson numbers are from [week 1](../week1-trt-detector/README.md). Power is **not** compared across boards, because the two boards measure it differently (see engineering note 1).

**Takeaways**

- **The backend matters more than anything else on the Pi.** NCNN is **2× faster than PyTorch** at 640 px (12.1 vs. 6.1 FPS) and **2.7× faster** at 320 px (48.6 vs. 17.9 FPS), at the same accuracy. It also uses half or less of the energy per frame. ONNX Runtime gives no gain at 640 px and 39% at 320 px, and draws the most power.
- **Conversion is lossless.** All three backends score within 0.002 mAP of each other, and the Pi's PyTorch result (0.391) matches the Jetson's (0.390) on the same images. So the speed differences are pure engineering, with no accuracy trade-off.
- **Input size is the real trade-off.** Going from 640 to 320 px makes NCNN 4× faster (12 → 49 FPS) but costs **about 10 mAP points** (0.389 → 0.293), a quarter of the accuracy. Small and distant objects suffer most. That is a much bigger loss than week 1's INT8 (−1.5 points).
- **Is the Pi good enough?** It depends on the frame rate the product needs:
  - **Up to ~10 FPS at full accuracy** (a doorbell, a shelf or parking-space counter, anything slow-moving): **yes**. NCNN at 640 px does 12 FPS with the same accuracy as the Jetson.
  - **~25–50 FPS** (tracking moving people or vehicles): only by dropping to 320 px and losing a quarter of the accuracy. The Jetson does 64 FPS at full accuracy, **5.3× the Pi's best at 640 px**.
  - The next step for the Pi is an accelerator (the Hailo AI HAT+), not more CPU tuning.
- **The Pi's CPU beats the Jetson's CPU.** The same PyTorch model runs at 6.1 FPS on the Pi's four Cortex-A76 cores at 2.4 GHz, against 2.6 FPS on the Orin Nano's six Cortex-A78AE cores. The Jetson's advantage is entirely its GPU and TensorRT.

*Caveat:* COCO is a general-purpose benchmark. Whether 0.29 mAP at 320 px is acceptable depends on the real task: object sizes, camera distance and which errors matter. That has to be measured on labeled images from the target site.

## Architecture

```mermaid
flowchart LR
    CAM[USB camera<br/>Logitech C510] -->|V4L2, MJPG 1280x720| CAP[OpenCV capture]
    CAP --> PRE[Pre-process<br/>resize / normalize]
    PRE --> INF[YOLO11n on the CPU<br/>PyTorch, ONNX Runtime or NCNN]
    INF --> POST[Post-process<br/>NMS, boxes]
    PMIC[vcgencmd pmic_read_adc<br/>separate process] -.->|power, temp, clock, throttle flags| BENCH[bench.py<br/>results_*.md]
    INF -.-> BENCH
```

## Hardware and software

| | |
|---|---|
| Board | Raspberry Pi 5 Model B (4 GB), 64 GB microSD, official Active Cooler, official 27W USB-C supply |
| Camera | Logitech HD Webcam C510 (USB, UVC), the same unit as week 1 |
| OS | Raspberry Pi OS (Debian 13 trixie), 64-bit, kernel 6.18 |
| Python | 3.13 in a virtual environment |
| ML | PyTorch 2.15 (CPU build), ONNX Runtime 1.32, NCNN 1.0.20261020, Ultralytics 8.4, YOLO11n (COCO, 80 classes) |

Exact Python package versions are in [`requirements.txt`](requirements.txt).

## How to run

```bash
# One-time setup on the Pi
python3 -m venv ~/.venvs/edgeai
mkdir -p ~/edgeai/tmp
TMPDIR=~/edgeai/tmp ~/.venvs/edgeai/bin/pip install -r week1b-rpi/requirements.txt

# COCO val2017 and the week 1 split: copy datasets/coco-val/ from the Jetson, or follow
# step 0 of week 1's "How to run" and run week1-trt-detector/make_splits.py (same seed, same split)

# Export, benchmark at 640 and 320 px, then accuracy (about 1.5 hours in total)
cd week1b-rpi && ./run_all.sh
```

| File | What it does |
|---|---|
| [`export.py`](export.py) | Exports YOLO11n to ONNX and NCNN at 640 and 320 px. |
| [`bench.py`](bench.py) | Week 1's benchmark adapted to the Pi: same frames for every model, 5 runs, mean/p95/p99 latency, PMIC power, temperature, ARM clock and throttle flags from a separate sampler process, and accuracy on the week 1 split. The camera is a setting and defaults to its stable `/dev/v4l/by-id/` path. |
| [`run_all.sh`](run_all.sh) | Runs the whole comparison and writes `results_640.*` and `results_320.*`. |

## Engineering notes: problems hit and decisions made

**1. Power on the Pi is not the same measurement as on the Jetson.**
The Jetson's `tegrastats` reports `VDD_IN`, the total power entering the board. The Pi 5 has no equivalent. `vcgencmd pmic_read_adc` reports the voltage and current of each rail the PMIC makes (CPU core, DDR, 3.3/1.8/1.1 V, Wi-Fi, HDMI), and `bench.py` multiplies and sums them. Anything fed straight from the 5 V input is invisible to it: USB devices including the webcam, the fan, and the PMIC's own conversion losses. The numbers are good for comparing models on the Pi, but they understate wall power, so I don't put them next to the Jetson's. An inline USB-C power meter would give a like-for-like number.

**2. `pip install` filled up the disk on a card with 49 GB free.**
Installing PyTorch failed with "No space left on device". Raspberry Pi OS trixie mounts `/tmp` as a RAM disk, 2 GB on a 4 GB Pi, and pip unpacks wheels there. The default PyPI PyTorch wheel for aarch64 was 513 MB. Fix: point `TMPDIR` at the SD card and install from PyTorch's CPU-only index, which is much smaller and has no unused GPU code.

**3. The "official" power supply negotiated only 3 A.**
The Pi 5 needs a supply that offers a non-standard 5 V / 5 A USB-PD profile. Without it, the Pi falls back to 3 A and limits all USB ports to 600 mA in total. The first supply, which I believed was the official 27W unit, and a MacBook USB-C charger both gave `max_current=3000` (read from `/proc/device-tree/chosen/power/`). USB-PD laptop chargers stop at 3 A on 5 V; they deliver more power only at higher voltages, which the Pi doesn't use. A genuine Raspberry Pi 27W supply gave 5000 mA. The CPU benchmark would have run on 3 A, but an accelerator HAT or an SSD would not.

**4. No cooler, no valid benchmark.**
Without a cooler, the Pi 5 throttles at about 80–85 °C under sustained load. With the Active Cooler fitted, a 2-minute all-core stress test peaked at 59 °C, and the full benchmark peaked at 75 °C with the clock never leaving 2.4 GHz. `bench.py` records the throttle flags and minimum clock for every run, so a throttled run would be visible in the data rather than silently lowering the numbers.

**5. The camera isn't `/dev/video0`.**
The Pi 5 creates about 17 video devices for its own image and video hardware (`/dev/video19`–`35`). The webcam's number depends on when it was plugged in. `bench.py` takes the camera as a setting and defaults to the stable `/dev/v4l/by-id/usb-046d_081d_…` path.

**6. Set the thread count explicitly.**
`torch.get_num_threads()` returned 1 in one early test and 4 in another. A silent change like that would cut PyTorch's speed by up to 4× and make the comparison meaningless. `bench.py` sets 4 threads and records the value. Ultralytics gives ONNX Runtime and NCNN 4 threads on this board.

**7. ONNX Runtime: faster model, same FPS, more power.**
At 640 px, ONNX Runtime's inference is 4% faster than PyTorch's (154 vs. 160 ms). Its pre- and post-processing are slower (9.7 vs. 3.5 ms), so end-to-end FPS ends up identical. It also draws 1–2 W more than PyTorch (1.0 W at 640 px, 2.1 W at 320 px). A likely cause is ONNX Runtime's worker threads spin-waiting between operations instead of sleeping; I haven't confirmed it. On this board NCNN is better on every measure, so I didn't tune ONNX Runtime further.

## What I would do at production scale

- **Choose the board from the frame-rate requirement.** Up to about 10 FPS at full accuracy, a Pi 5 with NCNN is enough and much cheaper. Above that, it needs an accelerator or a Jetson.
- **Measure the accelerator before buying in volume.** The Hailo AI HAT+ is the natural next step for the Pi. It should be benchmarked with this same script and split, including power at the wall.
- **Measure power at the wall** with an inline meter for any board-to-board cost comparison, and include the camera.
- **Lock down the build.** Pin the package versions (done here), pin the OS image, and set the thread count and camera path in config instead of relying on defaults.
- **Soak test.** These runs are minutes long. A deployed Pi runs for months in an enclosure, so measure the steady-state temperature in the real enclosure.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
