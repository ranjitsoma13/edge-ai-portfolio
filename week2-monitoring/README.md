# Week 2: Live monitoring of the edge detector with MQTT, Prometheus and Grafana

The week 1 TensorRT detector now reports how it's doing, every second, over MQTT: frame rate, where the time goes in each frame, what it detects, board power, temperatures and memory. A broker, Telegraf, Prometheus and Grafana turn that into a live dashboard with alert rules. The detector runs as a systemd service with a watchdog, so a hang or a crash fixes itself and a power cut doesn't need anyone to log in.

**Goal:** know what a deployed device is doing without logging in to it, and measure what that knowledge costs on a board where every watt and every megabyte is shared with the model.

![Grafana dashboard: live camera, FPS rising from 15 to 30 when more light reaches the camera](docs/dashboard.png)

## Results

> Jetson Orin Nano at 25W. The week 1 TensorRT FP16 engine on a test clip of 200 held-out COCO images at 1280×720, looped from memory so the camera doesn't limit the rate. 60 s per run, **5 repeats per condition**, conditions interleaved within each repeat. Power is `VDD_IN` from `tegrastats`. A browser had the dashboard open, refreshing every 5 s, throughout.

### What monitoring costs

| Condition | FPS | Slowest 1 s | Board power (W) | CPU load (%) | RAM used (MB) |
|---|---|---|---|---|---|
| No monitoring | 70.7 ± 0.6 | 60.7 | 8.04 | 12.1 | 2,375 |
| Stack running, detector not publishing | 71.2 ± 0.9 | 61.3 | 8.10 | 13.0 | 2,829 |
| **Stack running, detector publishing every second** | **70.8 ± 0.5** | **59.7** | **8.10** | **13.4** | **2,928** |

| Container | Memory (MiB) | CPU (% of one core) |
|---|---|---|
| Grafana | 414 | 7.8 |
| Telegraf | 72 | 1.4 |
| Prometheus | 57 | 2.8 |
| Mosquitto | 2 | 0.3 |

Prometheus stored 29–30 FPS samples per 60 s run, the expected number for a 2 s scrape interval: no data lost. Full report: [`overhead.md`](overhead.md).

**Takeaways**

- **No measurable cost in speed or power.** FPS stays within the run-to-run spread (±1), and power rises by 0.06 W, under 1%.
- **Memory is the real cost: about 550 MB**, 7% of the 8 GB that the CPU and GPU share. Grafana alone takes 414 MB. On a device this is the budget to watch, and the main reason to move the dashboard off the device in a fleet: the device side alone (the publisher) adds almost nothing.
- **The first measurement was wrong.** Grafana's memory limit was too low and the kernel killed it 12 times during the test (note 1). In that run the stack seemed to cost 0.3 W, and one second dropped to 6 FPS during a Grafana restart; neither happens with the limit fixed. The invalid first run is kept in [`overhead_first_run_grafana_oom.md`](overhead_first_run_grafana_oom.md).

### Failure tests

| Test | Result |
|---|---|
| **Detector hangs** (frozen with `SIGSTOP`, running under systemd) | Shown as offline after **17 s** (broker's last will); watchdog and `DeviceOffline` alert both fire at 29 s; killed and restarted; **back at full speed after 47 s**, with no one logging in |
| **Camera unplugged** for about 10 s | Detector keeps running and reports 0 FPS; reopens the camera itself and returns to 15 FPS a few seconds after it's plugged back in. No restart |
| **Detector stopped cleanly** | Status "offline" at once, metrics disappear from Prometheus after 15 s instead of freezing on their last value |

The first hang test failed in two ways (offline never shown, restart stalled for 90 s), described in note 2.

### Live camera

On the Logitech C510 the detector runs at **15–30 FPS**: the camera's limit, not the model's (note 4). The screenshot above shows it directly. Until 20:37 capture takes about 45 ms of each frame and the detector runs at 15 FPS; then FPS jumps to 30 and capture time drops to about 10 ms, with no change to the detector. In MJPEG mode the C510 delivers up to 30 frames a second, but in dim light its auto-exposure keeps the shutter open longer and the frame rate falls to 15, so more light on the camera doubles the rate. Board power rises by about 1 W at the higher rate, while energy per frame falls.

## Architecture

```mermaid
flowchart LR
    subgraph Jetson["Jetson Orin Nano"]
        direction LR
        SRC[Camera or<br/>test clip] --> DET[detect.py<br/>TensorRT FP16]
        TEGRA[tegrastats<br/>separate process] --> DET
        DET -->|MQTT, every 1 s<br/>edge/&lt;device&gt;/...| MQ[Mosquitto<br/>127.0.0.1:1883]
        SD[systemd<br/>watchdog, restart] -.->|kills + restarts<br/>if no ping for 30 s| DET
        subgraph Docker["Docker Compose"]
            MQ --> TG[Telegraf<br/>MQTT → Prometheus format]
            TG --> PR[Prometheus<br/>7-day history, alert rules]
            PR --> GF[Grafana<br/>dashboard]
        end
    end
    GF -->|:3000 via SSH tunnel| PC[Browser on the PC]
```

**What's sent.** Four MQTT topics per device:

| Topic | Contents | Rate |
|---|---|---|
| `edge/<device>/detector` | FPS; mean and p95 ms for capture, pre-processing, inference, post-processing and the whole frame; objects per frame; frame and read-failure totals | 1 s |
| `edge/<device>/detections` | Running total of detections, one message per class | 1 s |
| `edge/<device>/system` | Board power and the CPU+GPU and SoC rails, GPU and CPU load, RAM, CPU/GPU/junction temperature (from `tegrastats`) | 1 s |
| `edge/<device>/status` | `{"online": 1}` or `0`, retained. The broker publishes `0` itself if the device vanishes (MQTT last will) | on change |

**Alert rules** ([`alerts.yml`](stack/prometheus/alerts.yml)), shown on the dashboard: device offline, online but silent, FPS below 20, junction temperature above 85 °C, RAM above 90%.

## How to run

On the Jetson, after [week 1's setup](../docs/week1-setup-guide.md). Docker comes with JetPack 7; if `docker ps` can't reach the daemon, see [troubleshooting](../docs/troubleshooting.md#docker-ps-failed-to-connect-to-the-docker-api--dockersock-no-such-file).

```bash
cd ~/edge-ai-portfolio
.venv/bin/python -m pip install -r week2-monitoring/requirements.txt   # adds paho-mqtt
cd week2-monitoring

# 1. Start the stack (first run: about 2.5 GB of images, and creates a Grafana password)
./setup.sh

# 2. Run the detector: on the camera, or on the test clip (no camera needed)
../.venv/bin/python make_clip.py                        # 200 held-out COCO images at 1280x720
../.venv/bin/python detect.py --source clip.mp4         # or --source 0 for the camera

# 3. Open the dashboard. Since week 6 Grafana listens on the Jetson only: from your PC run
#    ssh -L 3000:localhost:3000 <jetson>   then open http://localhost:3000 (user admin, password in stack/.env)
#    Week 6 also needs MQTT logins first: ../week6-security/device/setup_mqtt_auth.sh

# 4. Optional: run it as a service that starts at boot and restarts itself (needs sudo)
./install_service.sh 0                                  # camera 0, or a video file path

# 5. Optional: measure the monitoring overhead (about 25 minutes)
./overhead.sh
```

| File | What it does |
|---|---|
| [`detect.py`](detect.py) | The week 1 detector plus telemetry: per-stage timing, MQTT publishing, camera reconnect, systemd readiness and watchdog pings. |
| [`telemetry.py`](telemetry.py) | `tegrastats` reader (separate process), MQTT publisher with last will, minimal `sd_notify`. |
| [`stack/`](stack/) | Docker Compose file and the configuration for Mosquitto, Telegraf, Prometheus (scrape and alert rules) and Grafana (data source and dashboard, provisioned from files). |
| [`setup.sh`](setup.sh) | Creates the Grafana password on first run and starts the stack. |
| [`edge-detector.service`](edge-detector.service), [`install_service.sh`](install_service.sh) | systemd unit with watchdog and restart policy, and its installer. |
| [`make_clip.py`](make_clip.py) | Builds the repeatable test clip from the held-out COCO split. |
| [`overhead.sh`](overhead.sh), [`overhead_report.py`](overhead_report.py) | The overhead measurement and its report (`overhead.md`, `overhead.json`). |

## Engineering notes: problems hit and decisions made

**1. The monitoring stack kept crashing on the device it was meant to monitor.**
The first overhead test looked fine: same FPS in every condition. Then `docker stats` showed Grafana at 97% of its memory limit and the container's restart count at 3. The kernel log had the rest: the out-of-memory killer had stopped Grafana **12 times in 25 minutes**, about once a minute whenever the stack was running. I had set the 256 MB limit by guessing. Grafana 13 settles at about 300 MB with one dashboard open. The one-second dip to 6 FPS in that run lined up with a Grafana restart, whose start-up briefly competes for the CPU. I raised the limit, threw away the first run's results and measured again with no OOM kills. With a browser watching, Grafana peaked at 414 MB, so the limit is now 768 MB; Telegraf's went from 128 to 256 MB (it had been at 70%). Lesson: a container showing "Up" says little. Check restart counts and OOM events, and size limits from measured usage plus headroom.

**2. Testing the failure path found two bugs the happy path hid.**
I ran the detector under systemd and froze it with `SIGSTOP` to simulate a hang. Two things went wrong:

- *The device never showed as offline.* The broker did send the last-will "offline" message on time, but Telegraf dropped it: *"'json_time_key' could not be found"*. The last will is fixed when the device connects, so it can't carry a timestamp, and Telegraf was configured to require one. Every message during normal running had one, which is why this didn't show up before. Fix: Telegraf stamps messages on arrival.
- *The watchdog fired after 30 s, but the restart stalled.* systemd sent `SIGABRT` and then waited up to its default 90 s for the process to exit. Fix: `TimeoutAbortSec=10`.

With both fixed, a hang is visible on the dashboard after 17 s and fully recovered after 47 s, with no one logging in (table above). Then I pulled the webcam out for about 10 s: the detector reported 0 FPS, reopened the camera itself and was back at 15 FPS a few seconds after it was plugged back in, without a restart.

**3. Metric design: three details that decide whether the dashboard tells the truth.**

- *Counts as running totals.* I first sent "detections of each class in the last second". Telegraf keeps a value for 15 s after its last update, so a class seen once stayed on the chart. The device now sends running totals and Grafana computes `rate()`, the standard Prometheus pattern.
- *`topk` picks a new top 8 at every point in time*, so over 15 minutes the "top 8 classes" chart showed dozens. The classes are now ranked once by total count.
- *Status must not expire.* Metrics expire after 15 s so a dead device's last value doesn't stay on screen. But "offline" is sent once and must stay. Status goes through a second Telegraf output with no expiry.

**4. The camera, not the model, sets the live frame rate, and a lightly loaded GPU is slower per frame.**
On the live camera the detector ran at 10 FPS. Uncompressed YUYV at 1280×720 fills USB 2.0, so the C510 drops to 10 frames a second. Requesting MJPEG raised it to 15, and to 30 when the room was brighter: the rest is the camera's exposure time. With only 15 frames a second to process, inference took 8–21 ms instead of the 4.7 ms on the test clip: the GPU spends most of its time idle and lowers its clock. Benchmarks at full load understate the latency of a lightly loaded device. Because of this, the low-FPS alert compares FPS with the device's own 10-minute median instead of a fixed number, so the same rule works for a 15 FPS camera and a 70 FPS video. Its one false alarm came when I switched from the test clip to the camera, while the median still remembered 70 FPS. One more camera detail: the C510's MJPEG stream makes the JPEG decoder print *"Corrupt JPEG data"* about 5 times a second, 420,000 lines a day in the system log. The frames decode fine, so the service filters that line out of the journal (`LogFilterPatterns=`) to keep real errors visible.

**5. Docker was missing, and NVIDIA's installer had removed it.**
JetPack 7 installs Docker on first boot with a one-time service. Its script first removes any existing Docker packages. On this board it ran twice across two reboots, and `/var/log/apt/history.log` shows the second run uninstalling the engine the first had installed. Only the `docker` command-line tool was left. Reinstalling `docker-ce` fixed it.

**6. Security choices for now, before week 6.**
The broker and Prometheus listen only on the Jetson itself (`127.0.0.1`), and only Grafana is reachable from the network, with a random admin password created on first run and kept out of git. MQTT has no TLS or passwords yet. That's acceptable only while broker and publisher share one device, and it's the first thing to change when the backend moves off the device.

**7. Design choices on the device side.**
`tegrastats` runs as a separate process (week 1 showed that sampling inside a busy Python process gives wrong power readings). Metrics use MQTT QoS 0: a lost sample is replaced a second later. Status uses QoS 1 and is retained, so a dashboard that starts later still knows each device's state. The publisher's network I/O runs in the MQTT client's own thread, so a slow broker can't stall the frame loop. The systemd watchdog is pinged only while frames are actually processed, so "process alive but stuck" counts as a failure.

## What I would do at production scale

- **Move the backend off the device.** Here everything runs on one Jetson to keep the project self-contained. In a fleet, each device runs only the publisher, and the broker, database and dashboards run centrally. The broker address is already a command-line option.
- **Store and forward.** With a remote broker, a network outage loses data: QoS 0 messages sent while disconnected are dropped. A small on-device queue (SQLite, or the MQTT client's persistent session with QoS 1) would hold metrics and replay them when the link returns. Not built here, because the broker is on the same device.
- **Security** (week 6): TLS and per-device credentials on the broker, Grafana behind single sign-on, no anonymous MQTT.
- **Alert delivery:** Alertmanager routing to e-mail or chat, with grouping so a site-wide network drop raises one alert, not one per device.
- **Fleet-level views:** per-site and per-model-version panels, and the `device` label everywhere. The dashboard already has a device selector.
- **Cardinality:** per-class detection metrics are fine for 80 COCO classes on one device. For thousands of devices I'd aggregate on the device or drop per-class labels from the central store.
- **Long-term storage:** Prometheus keeps 7 days here (capped at 1 GB). Fleet history would go to a long-term store such as Thanos, Mimir or VictoriaMetrics.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
