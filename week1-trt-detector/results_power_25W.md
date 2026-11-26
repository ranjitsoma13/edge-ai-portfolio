Power mode: 25W | idle 3.19 W | input 640px | camera 1280x720 | 300 frames x 5 runs | accuracy on None

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | gpu_load_pct | tj_max_c | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 63.7 | 0.5 | 5.65 | 5.69 | 14.09 | 2.56 | 6.41 | 7.24 | 113.7 | 63.6 | 40.7 | 46.25 |  |  |
| int8 | 71.1 | 0.3 | 4.02 | 4.11 | 9.69 | 2.62 | 6.36 | 6.25 | 87.9 | 43.0 | 34.7 | 46.531 |  |  |
