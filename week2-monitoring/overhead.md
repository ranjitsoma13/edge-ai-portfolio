# Monitoring overhead (5 repeats per condition)

Power mode: NV Power Mode: 25W

| Condition | FPS | vs. baseline | Slowest 1 s window | Board power (W) | CPU load (%) | RAM used (MB) |
|---|---|---|---|---|---|---|
| Baseline (no stack, no publishing) | 70.7 ± 0.6 | +0.0% | 60.7 ± 2.1 | 8.04 ± 0.06 | 12.1 ± 0.2 | 2375 ± 15 |
| Stack running, not publishing | 71.2 ± 0.9 | +0.7% | 61.3 ± 2.9 | 8.10 ± 0.07 | 13.0 ± 0.1 | 2829 ± 22 |
| Stack running + publishing | 70.8 ± 0.5 | +0.2% | 59.7 ± 1.6 | 8.10 ± 0.05 | 13.4 ± 0.2 | 2928 ± 24 |

Containers during the publishing runs (mean of snapshots):

| Container | Memory (MiB) | CPU (% of one core) |
|---|---|---|
| grafana | 414 | 7.8 |
| mosquitto | 2 | 0.3 |
| prometheus | 57 | 2.8 |
| telegraf | 72 | 1.4 |

Prometheus stored 30, 30, 30, 29, 30 `detector_fps` samples per run (a 2 s scrape interval over a 60 s run gives about 30).
