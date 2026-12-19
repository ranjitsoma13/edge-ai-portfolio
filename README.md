# Edge AI Portfolio — NVIDIA Jetson Orin Nano

A six-week, hands-on series building one edge-AI product end to end on an NVIDIA Jetson Orin Nano: from an optimized vision model to monitoring, over-the-air updates, voice AI, robotics middleware and security hardening.

Each week is a self-contained folder with its code, measured results on real hardware, and notes on the engineering trade-offs.

| Week | Project | Focus | Status |
|---|---|---|---|
| 1 | [Real-time detection with TensorRT](week1-trt-detector/) | Model optimization: FP16/INT8, latency, power, accuracy | Done: 2.2× end-to-end, 5.1× inference vs. PyTorch; INT8 at 15W matches FP16 at 25W on 25% less power |
| 1b | [Same detector on a Raspberry Pi 5](week1b-rpi/) | Hardware selection: CPU backends (PyTorch, ONNX Runtime, NCNN) and input size | Done: NCNN 12 FPS at full accuracy (Jetson FP16 is 5.3× faster); 49 FPS at 320 px for about 10 mAP points less |
| 2 | [Live monitoring with MQTT, Prometheus and Grafana](week2-monitoring/) | Device telemetry, dashboards, alerts, watchdog and self-recovery | Done: no measurable FPS or power cost, about 550 MB RAM; a hung detector shows as offline in 17 s and recovers by itself in 47 s |
| 3 | [Containers and signed OTA updates](week3-ota/) | Docker on Jetson, signed releases, health-checked rollback | Done: app updates download 10 kB, model updates 6 MB; crash, hang and slow releases roll back by themselves (12–75 s), tampered and replayed releases are refused, a killed update recovers |
| 4 | [Offline voice assistant](week4-voice/) | On-device wake word → speech-to-text → LLM with tools → text-to-speech, next to the detector in 8 GB | Done: 1.6 s from end of question to first audio; tool choice 100% (Gemma 4 E2B); detector holds 15 FPS while the voice models load the GPU; a personal wake-word verifier lifts detection from 35% to 85% at 1 m |
| 5 | ROS 2 sensor fusion | Camera + IMU, real-time constraints | Planned |
| 6 | [Security hardening](week6-security/) | Threat model, CI-signed images, SBOMs, vulnerability scans, firewall, SSH and MQTT access control | Done: the device refuses any image CI didn't sign, even in a validly signed release; one port open to the LAN (key-only SSH); no critical vulnerabilities left, the app image has 0 high; detector FPS unchanged |

## Platform

- **Board:** NVIDIA Jetson Orin Nano Developer Kit (8 GB), headless, managed over SSH
- **Software:** JetPack 7.2 (Jetson Linux R39.2, Ubuntu 24.04, CUDA 13); TensorRT 10.16 (PyPI build, pinned) for weeks 1–2; TensorRT 11.4 in the week 3 container
- **Camera:** Logitech C510 USB webcam
- **Comparison board (week 1b):** Raspberry Pi 5 (4 GB), CPU only

The weeks build on each other. The week 1 detector becomes the application that is monitored (week 2), deployed (week 3) and hardened (week 6).

Since week 6, the application images are built and signed in GitHub Actions ([workflow](.github/workflows/images.yml)), and the device runs only images signed by that workflow.

## Reproduce it

- [Week 1 setup guide](docs/week1-setup-guide.md): from a new Jetson Orin Nano to the published benchmark results, step by step.
- [Week 2 how to run](week2-monitoring/README.md#how-to-run): the monitoring stack on top of week 1.
- [Week 3 how to run](week3-ota/README.md#how-to-run): container images, release signing and the update agent.
- [Week 4 how to run](week4-voice/README.md#how-to-run): the voice assistant and its benchmarks.
- [Week 6 how to run](week6-security/README.md#how-to-run): CI image signing and the device hardening scripts.
- [Troubleshooting](docs/troubleshooting.md): every problem hit while building this, with its fix.

If you reproduce the results, on this board or another, open an issue with your `results.md` and JetPack version.

Provided as-is, and tested only on the setup described in each week's README.

## License

[AGPL-3.0](LICENSE), matching [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which this project uses. Commercial use of YOLO models may need a license from Ultralytics. COCO images are not included; they're downloaded from the COCO project under its own terms.
