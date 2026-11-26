Power mode: 15W | idle 3.13 W | input 640px | camera 1280x720 | 300 frames x 5 runs | accuracy on None

| model | fps | fps_sd | inference_ms_mean | inference_ms_p95 | inference_ms_p99 | preprocess_ms | postprocess_ms | power_w | energy_mj_per_frame | dynamic_energy_mj_per_frame | gpu_load_pct | tj_max_c | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 55.4 | 0.2 | 7.59 | 7.54 | 14.11 | 2.85 | 6.52 | 6.13 | 110.6 | 54.2 | 48.1 | 44.687 |  |  |
| int8 | 63.3 | 0.4 | 5.35 | 5.43 | 10.44 | 2.87 | 6.48 | 5.4 | 85.3 | 35.9 | 40.9 | 44.937 |  |  |
