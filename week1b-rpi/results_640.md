Raspberry Pi 5 Model B Rev 1.0 | CPU, torch threads 4 | idle PMIC 2.11 W | input 640px | camera 1280x720 | 300 frames x 5 runs | accuracy on coco_eval.yaml

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | pmic_power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | temp_max_c | arm_mhz_min | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | 6.09 | 0.01 | 160.26 | 162.53 | 170.37 | 2.15 | 1.31 | 5.93 | 973.7 | 627.3 | 68.6 | 2400 | 0.3905 | 0.5471 |
| onnx | 6.09 | 0.03 | 154.07 | 155.29 | 167.55 | 6.14 | 3.52 | 6.92 | 1136.3 | 789.8 | 75.2 | 2400 | 0.3894 | 0.546 |
| ncnn | 12.09 | 0.26 | 76.87 | 87.82 | 110.67 | 3.6 | 1.79 | 5.96 | 493.0 | 318.4 | 71.4 | 2400 | 0.3893 | 0.5458 |
