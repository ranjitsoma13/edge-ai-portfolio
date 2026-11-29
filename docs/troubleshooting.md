# Troubleshooting

Every problem hit while building this project on a Jetson Orin Nano with JetPack 7, with the symptom, the cause and the fix. Sections follow the order of the [setup guide](week1-setup-guide.md).

## Installing JetPack 7

### The install fails partway through

**Cause:** the firmware update prompt was missed. The installer asks once, early, and waits only 30 seconds.
**Fix:** boot from the USB stick again and press **Y** when it asks to update the firmware.

### I can't find the microSD slot

**Cause:** on the Developer Kit the slot is on the **underside of the module** (the small board with the heatsink), not on the large carrier board.
**Fix:** look along the module's edge under the heatsink, on the side away from the USB ports. Some third-party carrier boards and production modules have no slot at all; use an NVMe SSD in the M.2 slot under the carrier board instead and pick it as the install target.

### Is a 32 GB card enough?

Probably for the OS, but not for this project. NVIDIA recommends 64 GB or more. JetPack with CUDA, cuDNN and TensorRT takes about 20 GB, and this project adds about 10 GB (PyTorch, COCO images, engines).

### There's no SD card image for JetPack 7.2

That's expected: since 7.2, the Orin Nano installs from a USB installer ISO. See [Part 1 of the setup guide](week1-setup-guide.md#part-1-install-jetpack-7).

## Network and SSH

### `ssh` to the Jetson times out, but the Jetson is on the network

**Cause:** a VPN on your PC sends local-network traffic into the VPN tunnel. With NordVPN this happens when "LAN Discovery" is off.
**Fix:** allow local-network access in the VPN. For NordVPN:

```bash
nordvpn set lan-discovery on
```

Other VPNs call it "allow LAN traffic" or "local network sharing". This also lets other devices on your home network see your PC.

### The Jetson shows extra addresses: 192.168.55.1 and 172.17.0.1

- `192.168.55.1` is the **USB network link**. It works only with a USB-C cable between the Jetson and your PC, which is a useful backup when the network is down.
- `172.17.0.1` is **Docker's internal network**, reachable only from the Jetson itself.

Use the Wi-Fi or Ethernet address, or `<hostname>.local`.

### An SSH session hangs or disconnects when starting a background job

**Cause 1:** a background process keeps the SSH session's terminal open.
**Fix:** detach it fully:

```bash
setsid nohup <command> > /tmp/job.log 2>&1 < /dev/null &
```

**Cause 2:** `pkill -f stream.py` run over SSH also matches the SSH command line that contains it, and kills your own session.
**Fix:** use the bracket trick so the pattern doesn't match itself:

```bash
pkill -f "[s]tream.py"
```

The trick only works if the plain name doesn't appear anywhere else in the same command. `pkill -f "[d]etect.py"; python detect.py ...` sent over SSH as one command still kills its own session, because the second part contains `detect.py`. Run them as separate commands.

## CUDA and Python environment

### `nvcc: command not found`

**Cause:** CUDA is installed under `/usr/local/cuda` but isn't on the path.
**Fix:** add it to `~/.bashrc` as in [Part 2 of the setup guide](week1-setup-guide.md#part-2-base-software-on-the-jetson).

### `python3 -m venv` fails: "ensurepip is not available"

**Cause:** Ubuntu 24.04 doesn't include `python3-venv` by default.
**Fix:** create the venv without its own pip and use the system pip (from `python3-pip`):

```bash
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python -m pip install -r week1-trt-detector/requirements.txt
```

Installing `python3-venv` with `apt` also works.

### `import tensorrt` fails inside the venv

**Cause:** the venv has no TensorRT it can see: `requirements.txt` (which pins the PyPI build `tensorrt-cu13`) wasn't installed, and the venv was created without `--system-site-packages`, so JetPack's copy is hidden too.
**Fix:** `.venv/bin/python -m pip install -r week1-trt-detector/requirements.txt`.

### Two TensorRT versions: 10.16 and 11.4

**Symptom:** `dpkg -l tensorrt` shows 11.4, but inside the venv `python -c "import tensorrt; print(tensorrt.__version__)"` prints 10.16.1.11, and the export log says *"starting export with TensorRT 10.16.1.11"*.
**Cause:** PyPI's `tensorrt-cu13` package is installed inside the venv (Ultralytics installs it on the first engine export if it doesn't find one it accepts). Packages inside the venv take precedence over JetPack's system TensorRT.
**What to do:** nothing, if you want to reproduce the published numbers: they were built with 10.16.1, which `requirements.txt` pins. Engines only load on the TensorRT version that built them, so don't mix versions. To use JetPack's 11.4 instead, `pip uninstall tensorrt-cu13 tensorrt-cu13-bindings tensorrt-cu13-libs` in the venv, then rebuild the engines. Expect different numbers.

### PyTorch says this GPU is not supported

```
No published PyTorch CUDA builds for release 2.14.1+cu130 support this GPU.
```

**Cause:** NVIDIA's Jetson-specific PyTorch builds don't cover JetPack 7 yet. The official PyTorch `cu130` builds install fine, but they're compiled for `sm_80` and newer, while Orin is `sm_87`, so they warn.
**It works anyway:** CUDA runs `sm_80` code on `sm_87` (same major architecture). This project checked it numerically: GPU matrix multiply and convolution match the CPU within 1e-4, and accuracy on COCO val matches Ultralytics' published figure. To check on your board:

```bash
.venv/bin/python -c "import torch; x=torch.randn(512,512); print('max diff', float((x.cuda()@x.cuda()).cpu().sub(x@x).abs().max()))"
```

A result around `1e-4` or smaller is normal (TF32 rounding).

### INT8 export fails: `numpy.core.multiarray failed to import`

**Cause:** with `--system-site-packages`, the venv can import Ubuntu's `scipy`, `matplotlib` and `pandas`, which are built for numpy 1.x, while the venv has numpy 2.
**Fix:** install numpy-2 builds of those packages inside the venv (`requirements.txt` pins them). If pip refuses because it can't uninstall the Debian copies, add `--ignore-installed`:

```bash
.venv/bin/python -m pip install --ignore-installed "matplotlib>=3.9" "pandas>=2.2" pillow
```

Nothing system-wide changes; the venv's copies take precedence.

## Model export and benchmark

### Ultralytics runs on the CPU, or results look much too slow

**Fix:** always pass the device explicitly: `--device 0` for the GPU in `bench.py`, `device=0` in your own code. The scripts in this repo do. A PyTorch run on the CPU takes about 380 ms per frame; on the GPU about 29 ms.

### TensorRT engine build takes 15+ minutes

That's normal on the Orin Nano at 25W. Engines are specific to the GPU and TensorRT version, so a TensorRT upgrade (for example via `apt upgrade`) means rebuilding them. A loading error after an upgrade usually means a stale engine: delete the `.engine` file and run `export.py` again.

### Warning: ">300 images recommended for INT8 calibration"

**Cause:** calibrating on a small set such as COCO128 (128 images).
**Fix:** use the 500-image calibration split from `make_splits.py` (`--calib-data coco_calib.yaml`). It also keeps calibration images out of the accuracy test.

### `bench.py` fails: "Could not read from camera 0"

**Cause:** another process has the camera, usually `stream.py`.
**Fix:**

```bash
pkill -f "[s]tream.py"
```

### A power reading is below idle, or looks impossible

**Cause:** sampling power from a thread inside the benchmark process. A busy Python process starves the thread, and the few samples it gets come from idle moments. The first version of this project reported 3.2 W for PyTorch on the GPU this way; the real figure is 6.5 W.
**Fix:** `bench.py` now runs `tegrastats` as a separate process. If you write your own benchmark, do the same.

### My FPS differs from the published numbers

Check these, in order:

1. **Power mode:** `nvpmodel -q`. Published results are at 25W unless stated.
2. **Other load:** close `stream.py`, the desktop (run headless) and anything else using the GPU or CPU.
3. **Run-to-run spread:** separately launched runs vary by 5–10% on this board. `bench.py` runs each model 5 times and reports the spread; compare means, not single runs.
4. **Temperature:** a hot or enclosed board can throttle. `tegrastats` shows the junction temperature (`tj@`).

### `power_sweep.sh` asks for a password

Changing the power mode with `nvpmodel` needs `sudo`. The script asks once at the start and restores your original mode at the end, even if it fails partway.

## Week 2: monitoring stack

### `docker ps`: "failed to connect to the docker API … docker.sock: no such file"

**Symptom:** the `docker` command exists, but the Docker engine doesn't. `dpkg -l docker-ce` shows `rc` (removed) instead of `ii`, and `systemctl status docker` says the unit can't be found.
**Cause:** JetPack 7 installs Docker on first boot with a one-time service, `nv-install-docker`. Its script starts by removing any existing Docker packages. If the Jetson reboots before the service cleans itself up, it runs again; on this board the second run removed the engine it had just installed, and then stopped. `/var/log/apt/history.log` shows both runs.
**Fix:**

```bash
sudo apt-get install -y docker-ce && sudo systemctl enable --now docker
```

Check that `systemctl is-enabled nv-install-docker` says `disabled`, so it can't run a third time.

### `apt` suggests `sudo apt autoremove`, listing `initramfs-tools` and `linux-base`

**Don't run it.** On this JetPack install, apt marks packages the system needs to boot as unused. Leave autoremove alone.

### `docker compose up` stalls while downloading images

**Symptom:** after many minutes only some images have arrived and nothing is moving, although the Jetson's internet connection works.
**Fix:** stop it (`Ctrl+C`, or `pkill -f "[d]ocker compose up"`), pull the images one at a time, then start again:

```bash
cd week2-monitoring/stack
for i in $(docker compose config --images); do docker pull "$i"; done
docker compose up -d
```

The images total about 2.5 GB (Grafana 1.4 GB, Telegraf 760 MB).

### Grafana shows the device as "Offline"

That's correct whenever `detect.py` isn't running: when it stops it sends "offline", and if it dies without stopping cleanly the broker sends it on its behalf about 15 seconds later (the MQTT "last will"). Start the detector, or check the service: `systemctl status edge-detector`.

### Grafana login: what's the password?

`setup.sh` generated a random one on first run. On the Jetson: `cat week2-monitoring/stack/.env`. The user is `admin`.

### A panel is empty, but Prometheus has the data

Check the time range (top right) and the **Device** selector. Panels showing per-second rates need 30 seconds of data before they draw anything.
