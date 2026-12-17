"""Device-side telemetry: system stats from tegrastats and an MQTT publisher (from week 2).

tegrastats runs as a separate process (week 1 showed that sampling from a thread
inside a busy Python process gives wrong power readings). A reader thread only
parses the lines it prints, so a busy detector can't delay the sampling itself.
"""
import json
import shutil
import re
import subprocess
import threading
import time

import paho.mqtt.client as mqtt

_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_CPU = re.compile(r"CPU \[([^\]]*)\]")
_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_TEMP = re.compile(r"\b(cpu|gpu|tj|soc\d)@(-?[\d.]+)C")
_RAIL = re.compile(r"\b(VDD_IN|VDD_CPU_GPU_CV|VDD_SOC) (\d+)mW")


def parse_tegrastats(line):
    """Parse one tegrastats line into a flat dict of numbers, or None."""
    rails = dict(_RAIL.findall(line))
    if "VDD_IN" not in rails:
        return None
    s = {
        "power_w": int(rails["VDD_IN"]) / 1000,
        "cpu_gpu_cv_w": int(rails.get("VDD_CPU_GPU_CV", 0)) / 1000,
        "soc_w": int(rails.get("VDD_SOC", 0)) / 1000,
    }
    if m := _RAM.search(line):
        s["ram_used_mb"], s["ram_total_mb"] = int(m[1]), int(m[2])
    if m := _CPU.search(line):
        loads = [int(c.split("%")[0]) for c in m[1].split(",") if "%" in c]
        if loads:
            s["cpu_load_pct"] = sum(loads) / len(loads)
    if m := _GPU.search(line):
        s["gpu_load_pct"] = int(m[1])
    for name, val in _TEMP.findall(line):
        if name in ("cpu", "gpu", "tj"):
            s[f"{name}_temp_c"] = float(val)
    return s


class TegraStats:
    """Keeps the latest tegrastats sample, plus every sample since the last reset()."""

    def __init__(self, interval_ms=1000):
        self.latest, self.samples, self._lock = None, [], threading.Lock()
        self.proc = None
        if not shutil.which("tegrastats"):  # container started without it mounted
            print("tegrastats not found: no power, load or temperature metrics", flush=True)
            return
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            s = parse_tegrastats(line)
            if s:
                with self._lock:
                    self.latest = s
                    self.samples.append(s)

    def reset(self):
        with self._lock:
            self.samples = []

    def mean(self, key):
        with self._lock:
            vals = [s[key] for s in self.samples if key in s]
        return sum(vals) / len(vals) if vals else None

    def close(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=5)


def load_credentials(path):
    """MQTT login from a JSON file {"username": ..., "password": ...}, or None if the
    file doesn't exist (brokers without logins, e.g. weeks 2-3). On the device the file
    is mounted read-only into the container, so the password is never in the image,
    the command line or the environment."""
    try:
        with open(path) as f:
            c = json.load(f)
        return {"username": c["username"], "password": c["password"]}
    except FileNotFoundError:
        return None


class Publisher:
    """MQTT publisher with an online/offline status message.

    Topics: edge/<device>/{detector,detections,system,status}.
    status is retained, and the broker sends {"online": 0} itself (the "last will")
    if the device disappears without disconnecting cleanly.
    """

    def __init__(self, host, port, device, credentials=None):
        self.device = device
        self.status_topic = f"edge/{device}/status"
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{device}-detector")
        self.client.will_set(self.status_topic, json.dumps({"online": 0}), qos=1, retain=True)
        if credentials:  # week 6: the broker requires a login (see load_credentials)
            self.client.username_pw_set(credentials["username"], credentials["password"])
        self.client.on_connect = self._on_connect
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.connect_async(host, port, keepalive=10)
        self.client.loop_start()  # network I/O runs in paho's own thread

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if not reason_code.is_failure:
            client.publish(self.status_topic, json.dumps({"online": 1, "ts": time.time()}), qos=1, retain=True)

    def publish(self, kind, payload):
        payload.setdefault("ts", time.time())
        # QoS 0: a lost metrics sample is replaced by the next one a second later.
        self.client.publish(f"edge/{self.device}/{kind}", json.dumps(payload), qos=0)

    def close(self):
        info = self.client.publish(self.status_topic, json.dumps({"online": 0, "ts": time.time()}), qos=1, retain=True)
        try:
            info.wait_for_publish(timeout=2)
        except (RuntimeError, ValueError):
            pass  # not connected: the broker's last will reports offline instead
        self.client.disconnect()
        self.client.loop_stop()
