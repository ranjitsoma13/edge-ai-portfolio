Raspberry Pi 5 Model B Rev 1.0 | CPU, torch threads 4 | idle PMIC 2.26 W | input 320px | camera 1280x720 | 300 frames x 5 runs | accuracy on coco_eval.yaml

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | pmic_power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | temp_max_c | arm_mhz_min | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | 17.93 | 0.04 | 53.19 | 56.24 | 63.68 | 1.21 | 0.97 | 5.5 | 306.7 | 180.7 | 68.1 | 2400 | 0.2913 | 0.4208 |
| onnx | 24.94 | 0.24 | 33.57 | 36.13 | 36.81 | 3.62 | 2.41 | 7.62 | 305.5 | 214.9 | 74.7 | 2400 | 0.293 | 0.4213 |
| ncnn | 48.55 | 1.39 | 17.5 | 20.17 | 39.77 | 1.39 | 1.27 | 5.22 | 107.5 | 61.0 | 71.9 | 2400 | 0.2928 | 0.4211 |
