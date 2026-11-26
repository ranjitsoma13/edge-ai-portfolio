Power mode: MAXN_SUPER | idle 3.17 W | input 640px | camera 1280x720 | 300 frames x 5 runs | accuracy on None

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | gpu_load_pct | tj_max_c | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 65.4 | 0.2 | 5.3 | 5.33 | 14.06 | 2.53 | 6.41 | 7.7 | 117.7 | 69.3 | 40.0 | 47.187 |  |  |
| int8 | 74.7 | 3.5 | 3.8 | 3.71 | 9.54 | 2.42 | 6.18 | 6.7 | 89.7 | 47.3 | 33.6 | 47.281 |  |  |
