"""Tools the language model can call: live data from the week 2/3 detector over MQTT.

The assistant subscribes to edge/<device>/{scene,detector,system,ota,status} and keeps
the latest message of each. A tool call returns a short JSON summary; the model turns
it into a sentence. Stale data is reported as such rather than presented as current.
"""
import json
import os
import threading
import time
from datetime import datetime

import paho.mqtt.client as mqtt

STALE_S = 10

TOOLS = [
    {"type": "function", "function": {
        "name": "get_scene",
        "description": "What the camera sees right now: the objects in view, how many of "
                       "each, and whether each is on the left, centre or right (80 everyday COCO "
                       "object types only; no appearance details). Use for any question about "
                       "what is visible, who or what is there, or counting.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_device_status",
        "description": "Health of this device: temperature, power draw, CPU/GPU load, "
                       "memory, detector frames per second, the installed software release and "
                       "whether an over-the-air update is in progress. Use for questions "
                       "about the device, its temperature, performance, power, version or "
                       "updates.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_time",
        "description": "The current local date and time.",
        "parameters": {"type": "object", "properties": {}}}},
]


class EdgeState:
    def __init__(self, device="soma", host="127.0.0.1", port=1883,
                 credentials=os.path.expanduser("~/.config/edge-voice/mqtt.json")):
        self.device = device
        self.latest = {}
        self.lock = threading.Lock()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"voice-{device}")
        if credentials and os.path.exists(credentials):   # week 6: broker logins
            with open(credentials) as f:
                c = json.load(f)
            self.client.username_pw_set(c["username"], c["password"])
        self.client.on_connect = lambda c, u, f, rc, p: c.subscribe(f"edge/{device}/#")
        self.client.on_message = self._on_message
        self.client.connect_async(host, port)
        self.client.loop_start()

    def _on_message(self, c, u, msg):
        kind = msg.topic.rsplit("/", 1)[-1]
        if kind in ("detections", "voice"):
            return
        try:
            payload = json.loads(msg.payload)
        except ValueError:
            return
        with self.lock:
            self.latest[kind] = (time.time(), payload)

    def get(self, kind):
        """(payload, age in seconds) or (None, None)."""
        with self.lock:
            if kind not in self.latest:
                return None, None
            t, p = self.latest[kind]
            return p, time.time() - t

    def publish(self, kind, payload):
        self.client.publish(f"edge/{self.device}/{kind}", json.dumps(payload), qos=0)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()

    # --- tools ---------------------------------------------------------------

    def get_scene(self):
        scene, age = self.get("scene")
        if scene is None or age > STALE_S:
            return {"error": "the camera detector is not running, so I can't see anything"
                             if scene is None else f"the last camera update was {age:.0f} s ago"}
        objs = scene.get("objects", {})
        if not objs:
            return {"objects": "nothing recognised in view"}
        return {"objects": [{"what": k, **v} for k, v in
                            sorted(objs.items(), key=lambda kv: -kv[1].get("count", 1))]}

    def get_device_status(self):
        out = {}
        sysm, age = self.get("system")
        if sysm and age <= STALE_S:
            out["temperature_c"] = sysm.get("tj_temp_c")
            out["power_w"] = sysm.get("power_w")
            out["cpu_load_pct"] = sysm.get("cpu_load_pct")
            out["gpu_load_pct"] = sysm.get("gpu_load_pct")
            out["ram_used_mb"] = sysm.get("ram_used_mb")
        det, age = self.get("detector")
        if det and age <= STALE_S:
            out["detector_fps"] = det.get("fps")
            out["detector_version"] = det.get("app_version")
            out["model_version"] = det.get("model_version")
        else:
            out["detector"] = "not running"
        ota, age = self.get("ota")
        if ota and age <= STALE_S:
            out["installed_release"] = ota.get("release_sequence")
            out["update_in_progress"] = bool(ota.get("updating"))
            out["failed_releases"] = ota.get("bad_releases")
        if "temperature_c" not in out:
            out["system_metrics"] = "unavailable (telemetry is published by the detector)"
        return out

    @staticmethod
    def get_time(now=None):
        now = now or datetime.now()
        # "say_time" is ready to speak: given only "14:35", Gemma said "about two thirty",
        # applying the prompt's rounding rule to the clock.
        return {"local_time": now.strftime("%H:%M"),
                "say_time": now.strftime("%I:%M %p").lstrip("0").lower(),
                "date": now.strftime("%A %d %B %Y")}

    def call(self, name, arguments="{}"):
        fn = {"get_scene": self.get_scene, "get_device_status": self.get_device_status,
              "get_time": self.get_time}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        return fn()
