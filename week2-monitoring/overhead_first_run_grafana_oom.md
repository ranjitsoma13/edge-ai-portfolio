# Monitoring overhead: FIRST RUN, INVALID (Grafana was killed for lack of memory 12 times; see README note 1)

Power mode: NV Power Mode: 25W

| Condition | FPS | vs. baseline | Slowest 1 s window | Board power (W) | CPU load (%) | RAM used (MB) |
|---|---|---|---|---|---|---|
| Baseline (no stack, no publishing) | 70.9 ± 0.8 | +0.0% | 60.9 ± 1.6 | 8.04 ± 0.04 | 12.2 ± 0.1 | 2341 ± 14 |
| Stack running, not publishing | 72.0 ± 0.7 | +1.4% | 61.6 ± 2.3 | 8.34 ± 0.08 | 15.2 ± 0.4 | 2643 ± 45 |
| Stack running + publishing | 72.3 ± 1.0 | +1.8% | 53.6 ± 26.8 | 8.28 ± 0.08 | 15.1 ± 0.5 | 2678 ± 19 |

Containers during the publishing runs (mean of snapshots):

| Container | Memory (MiB) | CPU (% of one core) |
|---|---|---|
| grafana | 202 | 14.7 |
| mosquitto | 1 | 0.3 |
| prometheus | 56 | 0.9 |
| telegraf | 81 | 1.4 |

Prometheus stored 30, 30, 30, 30, 29 `detector_fps` samples per run (a 2 s scrape interval over a 60 s run gives about 30).
