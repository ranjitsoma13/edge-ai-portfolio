Power mode: 25W | idle 3.14 W | input 640px | camera 1280x720 | 300 frames x 5 runs | accuracy on coco_eval.yaml

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | gpu_load_pct | tj_max_c | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | 28.5 | 0.2 | 28.62 | 29.28 | 32.03 | 1.59 | 4.14 | 6.52 | 228.8 | 118.6 | 34.6 | 47.031 | 0.3904 | 0.547 |
| fp16 | 63.6 | 0.3 | 5.62 | 5.55 | 14.04 | 2.56 | 6.46 | 7.28 | 114.5 | 65.1 | 41.2 | 50.468 | 0.3894 | 0.5458 |
| int8-old | 74.1 | 1.8 | 4.08 | 4.11 | 9.6 | 2.2 | 6.21 | 6.35 | 85.7 | 43.3 | 35.5 | 48.656 | 0.3789 | 0.5364 |
| int8 | 70.8 | 0.2 | 4.03 | 3.91 | 10.42 | 2.6 | 6.41 | 6.25 | 88.3 | 43.9 | 34.6 | 47.156 | 0.3748 | 0.5316 |
