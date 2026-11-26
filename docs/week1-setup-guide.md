# Week 1 setup guide: from a new Jetson Orin Nano to the benchmark results

This guide takes a Jetson Orin Nano Developer Kit from the box to reproducing the [week 1 results](../week1-trt-detector/README.md): a TensorRT YOLO11n detector, benchmarked for speed, power and accuracy, with a live stream to your browser.

**Time:** about half a day, most of it waiting (OS install, package installs, two 15-minute engine builds, a 20-minute benchmark).

**Tested on exactly this setup.** Other versions may work, but the commands and numbers here are only verified on:

| | |
|---|---|
| Board | Jetson Orin Nano Developer Kit 8 GB (also sold as Orin Nano Super) |
| Storage | 128 GB microSD card (64 GB or more recommended) |
| OS | JetPack 7.2.1 (Jetson Linux R39.2.1, Ubuntu 24.04); 7.2.2 via `apt` also works |
| Camera | Logitech C510 USB webcam (any UVC webcam should work) |
| PC | Linux, used for SSH and for writing the installer stick |

If something fails, check [troubleshooting.md](troubleshooting.md) first: every problem hit while building this project is listed there with its fix.

## What you need

- Jetson Orin Nano Developer Kit with its power supply
- microSD card, 64 GB or more, UHS-1, from a good brand (or an NVMe SSD)
- USB stick, 16 GB or more. **It will be erased.**
- For the first boot only: DisplayPort monitor, USB keyboard and mouse
- A USB webcam
- Network: Wi-Fi or Ethernet on the same network as your PC

## Part 1: Install JetPack 7

Since JetPack 7.2 there is **no SD card image** for the Orin Nano. You write an installer ISO to a USB stick, boot the Jetson from it, and it installs onto the microSD card.

### 1.1 Check the firmware version

Power on the Jetson with a monitor attached and press **Esc** at the NVIDIA logo. The setup menu shows the firmware version.

- **36.x or newer:** continue to 1.2.
- **Older than 36.0:** the firmware has to be updated in stages first (boot a JetPack 5.1.3 SD image, then a JetPack 6.2.1 SD image). Follow NVIDIA's Orin Nano getting-started guide for that, then come back.

### 1.2 Write the installer to a USB stick

1. Download the JetPack 7.2.1 installer ISO for Jetson (`jetsoninstaller-r39.2.1-…-arm64.iso`, about 5 GB) from NVIDIA's JetPack download page.
2. Write it to the USB stick as a raw image, with Balena Etcher or `dd`. **Copying the file onto the stick does not work.**

   With `dd` on Linux, first find the stick's device name and **make sure it is the stick, not your system disk**:

   ```bash
   lsblk -o NAME,SIZE,MODEL,TRAN
   ```

   Then, replacing `/dev/sdX` with the stick (this erases it):

   ```bash
   sudo umount /dev/sdX* ; sudo dd if=jetsoninstaller-r39.2.1-arm64.iso of=/dev/sdX bs=4M status=progress conv=fsync
   ```

   Optional check that the write matches the file:

   ```bash
   sudo cmp -n "$(stat -c %s jetsoninstaller-r39.2.1-arm64.iso)" jetsoninstaller-r39.2.1-arm64.iso /dev/sdX && echo VERIFY OK
   ```

### 1.3 Install onto the microSD card

1. Put the microSD card in its slot. On the Developer Kit it's **on the underside of the module** (the small board with the heatsink), not on the large carrier board. Contacts face up, toward the heatsink.
2. Plug in the USB stick, monitor, keyboard and mouse, then the power. The Jetson turns on by itself.
3. Press **Esc** at the NVIDIA logo, open **Boot Manager** and pick the USB stick.
4. **Press Y when it asks to update the firmware. You have 30 seconds.** This is the most commonly missed step; if you miss it, the install fails later. The update may reboot once; that's normal.
5. Choose **Install Jetson ISO r39.2.1**, select the microSD card as the target, and confirm.
6. Reboot when asked and remove the USB stick.
7. First boot: accept the license, choose language, keyboard and time zone, connect to the network and create your user.

## Part 2: Base software on the Jetson

Open a terminal on the Jetson (Ctrl+Alt+T). From Part 3 on you can do everything over SSH instead.

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y nvidia-jetpack python3-pip
```

`nvidia-jetpack` installs CUDA, cuDNN and TensorRT (about 5–6 GB, 15–30 minutes). Then install `jtop`, a monitor for CPU, GPU, temperature and power, and start its service:

```bash
sudo pip3 install -U jetson-stats --break-system-packages
sudo jtop --install-service
```

Put CUDA on your path:

```bash
printf '\n# CUDA\nexport PATH=/usr/local/cuda/bin:$PATH\nexport LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH\n' >> ~/.bashrc
source ~/.bashrc
```

Check it:

```bash
cat /etc/nv_tegra_release; nvcc --version | tail -2; dpkg -l | grep -E '^ii +tensorrt '
```

You should see R39, CUDA 13.x and TensorRT 11.x (JetPack's system TensorRT; the project's venv uses a pinned PyPI build, see Part 4).

## Part 3: SSH from your PC, then go headless

On the Jetson, get its address:

```bash
hostname -I
```

On your PC, create a key if you don't have one, and copy it to the Jetson (replace `user` and the address):

```bash
ssh-keygen -t ed25519
```

```bash
ssh-copy-id user@192.168.1.50
```

Add a short name to `~/.ssh/config` on your PC. `<hostname>.local` works on most home networks and survives the address changing:

```
Host jetson
    HostName <jetson-hostname>.local
    User <user>
```

Now `ssh jetson` logs in without a password.

**Optional, recommended: run headless.** Turning off the desktop frees about 400 MB of the 8 GB shared memory, which the GPU also uses:

```bash
sudo systemctl set-default multi-user.target && sudo reboot
```

To get the desktop back later: `sudo systemctl set-default graphical.target && sudo reboot`.

## Part 4: Get the code and the Python environment

On the Jetson:

```bash
git clone https://github.com/ranjitsoma13/edge-ai-portfolio.git
cd edge-ai-portfolio
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python -m pip install -r week1-trt-detector/requirements.txt
```

Why the unusual venv flags:

- `--system-site-packages`: lets the venv use JetPack's system Python packages. It's the configuration everything here was tested with.
- `--without-pip`: Ubuntu 24.04 doesn't ship `python3-venv` by default; the venv uses the system `pip` from `python3-pip` instead.

PyTorch comes from PyTorch's own CUDA 13.0 index (set in `requirements.txt`). It prints a warning that it doesn't support this GPU. That's expected and harmless; see [troubleshooting.md](troubleshooting.md#pytorch-says-this-gpu-is-not-supported).

Quick check that the GPU stack works:

```bash
.venv/bin/python -c "import torch, tensorrt; print(torch.cuda.is_available(), tensorrt.__version__)"
```

Expect `True 10.16.1.11`. That's the PyPI TensorRT pinned in `requirements.txt`, which the published results use. It takes precedence over JetPack's TensorRT 11.4 inside the venv; see [troubleshooting.md](troubleshooting.md#two-tensorrt-versions-1016-and-114).

## Part 5: Camera check

Plug in the webcam and check it shows up:

```bash
ls /dev/video*
```

Grab one frame to confirm:

```bash
.venv/bin/python -c "import cv2; c=cv2.VideoCapture(0, cv2.CAP_V4L2); ok,f=c.read(); print(ok, f.shape if ok else None)"
```

Expect `True (480, 640, 3)` or similar.

## Part 6: Reproduce the results

All commands run from `week1-trt-detector/`:

```bash
cd week1-trt-detector
```

### 6.1 Datasets (about 850 MB)

COCO val2017 images and labels, split into 500 images for INT8 calibration and 4,500 for evaluation, so accuracy is never measured on calibration images:

```bash
mkdir -p ../datasets/coco-val && cd ../datasets/coco-val
wget http://images.cocodataset.org/zips/val2017.zip
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip
unzip -q coco2017labels.zip && unzip -q val2017.zip -d coco/images
cd - && ../.venv/bin/python make_splits.py
```

### 6.2 Build the TensorRT engines (about 15 minutes each)

Engines are built for this exact GPU and TensorRT version, so they must be built on the device.

```bash
../.venv/bin/python export.py --model yolo11n.pt --only fp16
../.venv/bin/python export.py --model yolo11n.pt --only int8 --calib-data coco_calib.yaml --suffix _calib500
```

The first run downloads `yolo11n.pt` (5 MB).

### 6.3 Benchmark (about 20 minutes)

Close anything else that uses the camera or GPU first (for example `stream.py`).

```bash
../.venv/bin/python bench.py --device 0 --models pytorch=yolo11n.pt fp16=yolo11n_fp16.engine int8=yolo11n_int8_calib500.engine
../.venv/bin/python bench.py --device cpu --no-accuracy --repeats 2 --models pytorch-cpu=yolo11n.pt --out results_cpu
```

Results go to `results.md` and `results.json`. Compare them with the [published table](../week1-trt-detector/README.md#results). Expect FPS within about 10%: separate runs vary by 5–10%, and your camera, card and room temperature differ.

### 6.4 Power modes (about 5 minutes, needs sudo)

```bash
./power_sweep.sh
```

It benchmarks both engines in 15W, 25W and MAXN SUPER, then restores your original mode. It asks for your sudo password once.

### 6.5 Live view

```bash
../.venv/bin/python stream.py --model yolo11n_fp16.engine
```

Open `http://<jetson-hostname>.local:8080` in a browser on your PC. Stop it with Ctrl+C.

**The stream has no password and no encryption.** Anyone on your network can watch it. Run it only on a network you trust.

## Sharing your results

If you reproduce the numbers, on this board or a different one, open an issue with your `results.md` and your JetPack version. Results from other setups are welcome. This project is provided as-is, tested only on the setup above.
