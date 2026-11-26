Power mode: 25W | input 640px | camera 1280x720 | 300 frames

| model | fps | inference_ms_mean | inference_ms_p95 | preprocess_ms | postprocess_ms | power_w | gpu_load_pct | mAP50_95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|
| pytorch | 27.5 | 29.0 | 29.47 | 1.86 | 4.71 | 3.23 | 0.0 | 0.5092 | 0.6771 |
| fp16 | 61.1 | 6.0 | 7.39 | 2.63 | 6.67 | 6.97 | 30.6 | 0.5049 | 0.6746 |
| int8 | 61.1 | 5.25 | 10.82 | 3.53 | 6.43 | 7.71 | 42.1 | 0.4875 | 0.6556 |
