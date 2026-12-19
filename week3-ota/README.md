# Week 3: Containerised detector with signed, health-checked over-the-air updates

The detector from weeks 1 and 2 now ships as container images from a registry (GitHub Container Registry), and an update agent on the Jetson keeps it on the newest **healthy** release. Each release is described by a manifest signed with a key that never leaves the release machine. The agent verifies the signature, downloads the images by content hash, switches over, and watches the new version for a minute. If it crashes, hangs or runs slowly, the agent puts the previous version back and never retries that release. Power loss in the middle of an update is recovered at the next start.

**Goal:** be able to push a new model or app version to a device you can't reach physically, and be sure that a bad release, a tampered release or a badly timed power cut can't leave it broken.

![Grafana dashboard during the update tests: the FPS chart has one line per release (app 1.1.0, 1.3.0, 1.3.1, 1.3.2), and energy per frame is 99 mJ](docs/dashboard-ota.png)

*The FPS chart shows releases 2, 8, 9 and 10 in turn, one colour each; the failed test releases ran too briefly to show at this scale. Further down, an "Updates" row shows the release in use, update state, failed releases and watchdog restarts.*

## Results

> Jetson Orin Nano at 25W, JetPack 7.2 (TensorRT 11.4 on the host), Docker 29 with the NVIDIA container toolkit (CDI). The detector runs on the week 2 test clip (200 held-out COCO images at 1280×720, looped from memory) so results don't depend on the camera. The release machine (signing) is a separate PC; the Jetson also builds the images because TensorRT engines must be built on the same GPU type.

### Update tests

Every test below was run against the real agent, real registry and real containers, in this order, on one afternoon. Times are from the agent's log: from stopping the old container to the final verdict.

| Release | What it was | Agent's verdict | Time | Detector down for |
|---|---|---|---|---|
| 1 | First install (1.0.0 + engine `yolo11n-fp16-1`) | Installed after a 60 s health check, 88 FPS | 73 s | n/a (first start) |
| 2 | App update, same model | Installed: 90.6 FPS against 87.6 before | 73 s | **4 s** |
| 4 | **Hangs** 20 s after starting | Rolled back to 2: *"no frames for 30 s (hung)"* | 75 s | 4 s + hang |
| 5 | **Slow** (+30 ms per frame) | Rolled back to 2: *"FPS 18.9 below 80% of the previous release's 90.3"* | 73 s | 4 s |
| 6 | **Crashes** on start | Rolled back to 2: *"crashed 2 times while starting"* | **12 s** | 12 s |
| 7 | Good build, manifest **changed after signing** | Rejected: *"signature does not verify"*. Nothing downloaded, detector untouched | 0 | 0 |
| (2) | **Replay:** the channel pointed back at the genuine, signed release 2 | Ignored: *"not newer than the running release"* | 0 | 0 |
| 8 | Good update, **agent killed with `SIGKILL` during the health check** (stands in for a power cut) | On restart: *"interrupted_update"*, back to release 2, then retried 8 (attempt 2 of 2) and installed it | 72 s retry | 4 s per switch |
| 9 | Good update | Installed: 93.8 FPS against 91.7 | 69 s | 4 s |
| 10 | Fix for the dashboard labels (note 2) | Installed: 91.2 FPS against 92.2 | 91 s | 4 s |
| – | Detector **frozen** (`SIGSTOP`) while running release 2 | Watchdog restarted it 31 s after its last frame; back at 93 FPS | 31 s | ~35 s |

Release 3 is missing from the table on purpose: it exposed a bug in the release script and never reached the device (note 1).

### What an update downloads

Images are split so that what changes often is small (note 3):

| Image | Contents | Download (compressed) | Changes when |
|---|---|---|---|
| `edgedet-base` | Ubuntu 24.04, TensorRT 11.4 runtime, Python venv (NumPy, OpenCV, paho-mqtt) | **687 MB** | TensorRT or a library changes (rarely) |
| `edgedet-app` | The detector code, on top of the base | **10 kB** | Every app release |
| `edgedet-model` | TensorRT engine (90 MB) + metadata | **5.8 MB** | Every model release |
| `edgedet-release:<channel>` | Signed manifest | **1 kB** | Every release |

So after the first install, an **app update downloads about 10 kB and a model update about 6 MB**. The base image went from 3.6 GB to 1.3 GB (unpacked) by removing TensorRT's builder libraries, which a device that only runs engines never loads (note 4).

### The detector in a container

| | Week 2 (host, TensorRT 10, Ultralytics pre/post-processing) | Week 3 (container, TensorRT 11, own pre/post-processing) |
|---|---|---|
| FPS on the test clip | 70.8 | **88–94** |
| Energy per frame | 114 mJ (week 1) | **98.5 mJ** |
| Inference (mean / p95) | 4.7 ms | 5.17 / 5.80 ms |
| Pre-processing | – | 1.43 ms |
| Accuracy, mAP50-95 / mAP50 (4,500 held-out COCO images) | 0.3894 / 0.5458 | **0.3897 / 0.5458** |

The container image uses TensorRT 11.4 and its own small pre- and post-processing code (no PyTorch or Ultralytics in the image), checked against week 1 on the same 4,500 images: same accuracy (note 6). The container runs as a non-root user, with a read-only filesystem, no Linux capabilities and a memory limit; it used about 980 MB of its 1.5 GB limit.

The agent itself uses 30 MB of RAM and about 3% of one CPU core, most of it from calling the `docker` command every 2 s (note 7).

## How it works

```mermaid
flowchart LR
    subgraph PC["Release machine (PC)"]
        KEY[(Ed25519<br/>private key)] --> SIGN[release.sh<br/>signs manifest]
    end
    subgraph Builder["Build machine (an Orin)"]
        BUILD[build.sh<br/>base, app, engine]
    end
    subgraph GHCR["GitHub Container Registry"]
        IMG[(app, model, base<br/>images)]
        CH[(release channel<br/>stable)]
    end
    subgraph Jetson["Device"]
        AG[edge-ota agent<br/>systemd] -->|docker run| DET[detector<br/>container]
        DET -->|health.json<br/>every second| AG
        AG -->|MQTT edge/dev/ota| MON[week 2<br/>monitoring]
    end
    SIGN -->|over SSH| BUILD
    BUILD --> IMG
    SIGN -->|manifest + signature| CH
    CH -->|poll| AG
    IMG -->|pull by digest| AG
```

**A release** is one signed JSON manifest:

```json
{
  "schema": 1, "sequence": 9, "version": "1.3.1+yolo11n-fp16-1",
  "created": "...", "expires": "...", "device_types": ["jetson-orin-nano"],
  "app":   {"image": "ghcr.io/.../edgedet-app@sha256:...",   "version": "1.3.1"},
  "model": {"image": "ghcr.io/.../edgedet-model@sha256:...", "version": "yolo11n-fp16-1",
            "engine_sha256": "eda2bc...", "tensorrt": "11.4.1.31"}
}
```

**What the agent checks before it changes anything:** the Ed25519 signature over the exact bytes; the schema; that the release is for this device type; that it hasn't expired; that its sequence number is higher than the running release (no downgrades or replays) and isn't one that already failed here; that both images are pinned by digest, not by a tag; and, after copying the engine out of the model image, its SHA-256. Since [week 6](../week6-security/), also that the app image is signed by this repository's CI workflow and carries a signed SBOM (cosign keyless; the rule lives in the device config, not in the release).

**The update itself:**

1. Save state `updating, target = N` to disk (written atomically: temporary file, `fsync`, rename, `fsync` of the directory).
2. Stop the old container (kept, not deleted). Start the new one.
3. **Health gate:** the new container must report frames *as the new version* within 180 s, then for 60 s it must keep producing frames, not restart more than once, and keep at least 80% of the old release's median FPS.
4. Pass: the new release becomes current, the old one becomes the fallback, anything older is deleted. Fail: delete the new container, restart the old one, mark the release bad.

**After a crash or power loss**, the agent finds `updating` on disk, removes the half-started release, restarts the last good one, and retries the update once more (2 attempts in total; after that the release is marked bad).

**While idle**, a watchdog restarts the detector if its health file shows no new frame for 30 s. Docker's own `HEALTHCHECK` marks such a container *unhealthy* but doesn't restart it, so the agent does.

## How to run

On the Jetson, after [week 2](../week2-monitoring/README.md#how-to-run) (for the test clip and, optionally, the dashboard). The release machine needs Python with `cryptography` and SSH access to the build machine.

```bash
# On the release machine, once: create the signing key (stays in ~/.config/edge-ota, mode 600)
python3 release/sign.py keygen --pub-out release/release_pub.pem

# On the build machine (the Jetson here), once: log in to the registry
docker login ghcr.io -u <github-user>          # a classic token with write:packages

# On the release machine: cut a release (builds over SSH, signs here, publishes)
release/release.sh 1 1.0.0 yolo11n-fp16-1 --onnx build/yolo11n.onnx   # new engine (about 5 min)
release/release.sh 2 1.1.0 yolo11n-fp16-1                             # app update, same engine

# On the device: install the agent (sudo; the user must be in the docker group and logged in to the registry)
cd agent && ./install_agent.sh config.clip.json    # or config.camera.json
journalctl -u edge-ota -f                           # watch it pick up the release

# Test releases
release/release.sh 3 1.2.0-crash yolo11n-fp16-1 --fault crash     # also: hang, slow
release/release.sh 4 1.3.0 yolo11n-fp16-1 --tamper                # signature must fail
```

The FP16 ONNX file comes from week 1's model: `yolo export model=yolo11n.pt format=onnx half=True device=0`.

| File | What it does |
|---|---|
| [`detect.py`](detect.py), [`edgedet/`](edgedet/) | The detector: TensorRT engine runner (ctypes CUDA, no PyCUDA), YOLO pre/post-processing, camera, telemetry. Writes `/run/edgedet/health.json` every second. |
| [`build_engine.py`](build_engine.py) | Builds a version-compatible FP16 TensorRT 11 engine and its metadata (checksums, TensorRT version, build board). |
| [`docker/`](docker/) | `Dockerfile.base` (TensorRT runtime, pinned packages, non-root user), `Dockerfile.app` (code, health check), `Dockerfile.data` (model and manifest images). |
| [`release/build.sh`](release/build.sh) | On the build machine: builds and pushes images, prints their digests. Never signs. |
| [`release/sign.py`](release/sign.py), [`release/release.sh`](release/release.sh) | On the release machine: key generation, manifest signing, the whole release flow. |
| [`release/history/`](release/history/) | The manifests of every release cut during testing. |
| [`agent/ota_agent.py`](agent/ota_agent.py) | The update agent: verify, download, switch, health gate, rollback, recovery, watchdog, MQTT reporting. |
| [`agent/install_agent.sh`](agent/install_agent.sh), [`agent/edge-ota.service`](agent/edge-ota.service) | Installer and systemd unit. |
| [`eval_accuracy.py`](eval_accuracy.py) | Accuracy check: predictions in the container, scoring with Ultralytics' COCO metrics outside it. |

## Engineering notes: problems hit and decisions made

**1. A race between the release script and the agent silently published the old release.**
The crash and slow test releases (3 and 5) never reached the device: the agent didn't even start downloading. The registry showed why: `stable` still pointed to release 4. On this setup the Jetson is both the build machine and a device, and so both use one Docker. `build.sh` tagged the new manifest image `stable` locally, pushed `seq-N`, then pushed `stable`. If the agent's 30 s poll fell between the two pushes, its `docker pull stable` reset the local `stable` tag to the old release, and the second push re-published the old release. No error anywhere. Fix: the release script never pushes the channel tag. It pushes only the unique `seq-N` tag, moves `stable` on the registry (`docker buildx imagetools create`), and then reads `stable` back to check it points at the new digest. The lesson goes beyond this setup: **move a mutable pointer only after the immutable thing exists, and check the pointer afterwards.**

**2. The interrupted-update test found that the speed check could be skipped.**
After the agent was killed and restarted, it retried release 8 with *"baseline n/a"*: the baseline FPS lived only in memory, so the 80% speed check was silently off for the retry. A slow release that happened to be interrupted once would have passed. Each release's measured median FPS is now saved in the state file and used when there's no live history. The same tests showed that the agent only reported to the dashboard once per poll (30 s), while Telegraf drops a metric 15 s after its last update, so the Updates panels would have flickered; it now reports every 5 s.

The dashboard screenshot then showed that week 3 had broken two week 2 panels. The detector's metrics now carry `app_version` and `model_version` labels, so every release is a separate series: the FPS panel showed three numbers, one per release. Worse, Telegraf keeps exporting the old release's series for 15 s after a switch, so for those 15 s there are two FPS series per device, the `power / on(device) fps` division matches two series, the query fails, and Energy per frame showed *No data* for the whole time range. Single-value panels now aggregate by device first (`max by (device)`), and the FPS chart keeps one line per release on purpose, so an update shows as a change of colour. Lesson: adding a label is a schema change for every query that joins on that metric.

**3. Image layout: what changes often must be small.**
A single image with code, model and TensorRT would mean downloading about 700 MB (compressed) for every update. Splitting it so the base changes rarely, the app is a 10 kB layer on top, and the model ships as its own image (`FROM scratch`, just the engine file) means a typical update is kilobytes to a few megabytes. The model image is mounted read-only into the app container. The engine's SHA-256 is in the signed manifest and checked after download, so a model can't be swapped even if the registry is compromised. Images are always referenced by digest; tags exist only for humans.

**4. TensorRT is big, and most of it is the builder.**
The TensorRT 11 runtime package took 3.29 GB, mostly `libnvinfer_builder_resource_*` (2.2 GB): the parts that *build* engines. A device only *runs* prebuilt engines, so the base image deletes them: 1.03 GB instead of 3.29 GB, with the engine loading and running the same.

**5. The TensorRT 11 "lean runtime" crashes on this model; the full runtime is used.**
TensorRT can build *version-compatible* engines that run with a much smaller "lean" runtime shipped next to them, which would make the base image much smaller and decouple engine and runtime versions. On TensorRT 11.4 with this model, both the lean and the dispatch runtime segfault while creating the execution context, inside Myelin (`libnvinfer_lean.so.11`, `load_persistent`). The engines are still built version-compatible (no speed cost measured) with the lean runtime excluded, and run on the full runtime. Two more TensorRT 11 changes: the FP16 build flag is gone (the FP16 precision now comes from an FP16 ONNX file and a strongly typed network), and engines are bound to the TensorRT version that built them, which is why the manifest records it and the base image pins it.

**6. Replacing Ultralytics in the image changed accuracy until two details matched.**
Shipping PyTorch and Ultralytics only for pre- and post-processing would add gigabytes, so the image has its own (under 100 lines). Two problems showed up when checked against week 1 on the same 4,500 images:
- *Pre-processing took 7.5 ms per frame* in NumPy (float conversion of a 640×640 image). A 256-entry lookup table in FP16 with `cv2.LUT` does the same in about 1 ms.
- *mAP was 0.3 points lower.* OpenCV's batched NMS has a `top_k` argument that I used to cap detections at 300. It turns out to be applied *before* suppression, so boxes were dropped that NMS would have kept. Capping after NMS gives 0.3897 against week 1's 0.3894.

**7. Agent design choices.**
- *Runs on the host, not in a container*, as a systemd service, so it can recover the detector even if Docker restarts it. It drives Docker through the CLI to stay dependency-free (Python standard library plus `cryptography` from the system and optional `paho-mqtt`); the cost is about 3% of one core from forking `docker inspect` every 2 s. In production I'd use the Docker API socket or `docker events`.
- *Health from a file, not the network.* The detector writes `health.json` atomically every second (version, FPS, last frame time). The agent reads it directly; Docker's `HEALTHCHECK` reads the same file.
- *Keeps two releases* (current and previous) on disk, so a rollback needs no download.
- *Gate thresholds* (180 s to first frame, 60 s observation, 80% FPS, 1 restart) are in the config file. The 80% FPS threshold catches the 30 ms regression with a wide margin and doesn't trip on run-to-run noise (±3 FPS).
- *Monotonic sequence numbers* reject downgrades and replays of genuine old releases; *expiry dates* stop an attacker from holding back updates by serving an old, still validly signed manifest forever (up to the 30-day validity).

**8. Security model, and what it doesn't cover yet.**
The private signing key is on the release machine only; devices carry the public key. A compromised registry or network can therefore withhold releases but can't install one. The device logs in to the registry with a token that can *write* packages, which is acceptable only because here it's also the build machine; a real device would get a read-only token or none (public images, since the signature protects integrity). Not covered: the OS and the agent itself are not updated by this mechanism (that's an A/B root filesystem with a bootloader fallback, e.g. Mender, RAUC or NVIDIA's own OTA tools); key rotation and revocation; and supply-chain signing of the images themselves (week 6).

**9. After the tests: a rollback restarted the old release with the wrong settings.**
Moving the detector from the test clip to the camera (release 12, for week 4) was rolled back for running at 15 FPS against a baseline of 109. Both numbers were right: the baseline was release 10's median on the *clip*, and the camera delivers 15 FPS. Worse, the rollback restarted release 10's kept container, which was still set to read the clip, not the camera. Two fixes, both keyed on a fingerprint of the run configuration (`run_key`, a hash of the `run` section of the agent's config): a stored baseline FPS is used only if it was measured under the same `run_key`, and every container is labelled with the `run_key` it was created with, so a kept container from a different configuration is recreated instead of restarted. Release 13 (which also publishes the detections on `edge/<device>/scene` for the week 4 voice assistant) then installed in 70 s at 15.0 FPS against 15.0. Lesson: a fallback is only safe if it's the same thing you tested, including its configuration.

## What I would do at production scale

- **Staged rollout.** Channels already exist (`stable`); add a canary channel or a percentage-based rollout with automatic halt if more than N devices roll back. The plan is to try this with the Raspberry Pi 5 from week 1b as a second device type.
- **A real update framework.** TUF or Uptane handle key rotation, threshold signatures, revocation and freeze attacks properly; this agent implements the core ideas (signed metadata, monotonic versions, expiry) in about 500 lines to show them.
- **OS updates** with A/B partitions and automatic fallback, separate from application containers.
- **Fleet reporting.** Each device already reports release, update state and failures over MQTT; centrally that becomes "which devices run which release" and rollback-rate alerts per release.
- **CI.** Done in [week 6](../week6-security/) for the app image: built on GitHub's arm64 runners and keyless-signed there; devices refuse anything else. Still to do: TensorRT engines need an Orin runner, so model images are still built on the Jetson, and the release key should move to hardware (HSM, YubiKey).

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
