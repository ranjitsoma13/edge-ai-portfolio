#!/usr/bin/env python3
"""Over-the-air update agent for the edge detector (runs on the device, under systemd).

Every poll it:
  1. pulls the release channel (a tiny data image holding manifest.json + manifest.sig);
  2. verifies the manifest's Ed25519 signature with the public key installed on the
     device, and checks it is meant for this device type, not expired, and newer
     than what runs now (no downgrades) and not a release that already failed here;
  3. checks the app image's Sigstore signature: it must have been signed by the CI
     workflow named in this device's config (week 6), with an SBOM attached; then
     pulls the app and model images by digest, copies the engine out of the model
     image and checks its SHA-256 against the signed manifest;
  4. records "updating" on disk, stops the running container and starts the new one;
  5. health gate: the new container must report frames from the new version within
     start_timeout_s, then stay up for observe_s with no restarts, fresh heartbeats
     and at least min_fps_ratio of the FPS the old version had;
  6. passes -> the new release becomes current, the old one is kept for rollback;
     fails  -> the new container is removed, the old one started again, and the
     release is marked bad on this device.

Between updates it acts as the watchdog: Docker restarts a container that exits, but
not one that hangs, so the agent restarts a container whose heartbeat is stale.

A power cut or agent crash during step 4-5 leaves "updating" on disk; on the next
start the agent rolls back to the last known-good release first, then retries the
update (at most max_attempts times, since a power cut isn't the release's fault).

Only the Python standard library, `cryptography` (Ed25519) and, optionally,
paho-mqtt for reporting. Docker is driven through its CLI, which already holds the
registry credentials.
"""
import argparse
import base64
import hashlib
import json
import logging
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.serialization import load_pem_public_key

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

log = logging.getLogger("ota")

DEFAULTS = {
    "device_id": socket.gethostname(),
    "device_type": "jetson-orin-nano",
    "channel": "ghcr.io/OWNER/edgedet-release:stable",
    "public_key": "/etc/edge-ota/release_pub.pem",
    "state_dir": "/var/lib/edge-ota",
    "health_dir": "/run/edge-detector",
    "poll_interval_s": 60,
    "tick_s": 2,
    "run": {"source": "0", "devices": ["/dev/video0"], "mounts": [], "args": [],
            "memory": "1500m", "gpu": "nvidia.com/gpu=all", "groups": ["44"]},
    "health": {"start_timeout_s": 180, "observe_s": 60, "min_fps_ratio": 0.8,
               "max_restarts": 1, "stale_s": 30, "max_attempts": 2},
    "mqtt": {"host": "localhost", "port": 1883},
    # Week 6: app images must carry a Sigstore keyless signature from this identity
    # (the CI workflow), plus a signed CycloneDX SBOM. The policy lives on the device,
    # not in the manifest, so a release can't lower the bar for itself. null = off.
    "image_signature": None,
}

SIGSTORE_ISSUER = "https://token.actions.githubusercontent.com"
NETWORK_ERRORS = ("dial tcp", "no such host", "i/o timeout", "connection refused",
                  "TLS handshake timeout", "context deadline exceeded", "503 Service Unavailable")


# ---------------------------------------------------------------- helpers

def merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def docker(*args, check=True, timeout=600):
    """Run a docker CLI command; return stdout (stripped)."""
    p = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])}...: {p.stderr.strip()[:500]}")
    return p.stdout.strip()


def write_json_atomic(path, data):
    """Write, fsync, rename, fsync the directory: survives a power cut at any point."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_out(image, files, dest):
    """Copy files out of a data image (which is never run)."""
    cid = docker("create", image)
    try:
        for name in files:
            docker("cp", f"{cid}:/{name}", str(Path(dest) / name))
    finally:
        docker("rm", cid, check=False)


class Rejected(Exception):
    """A release that must not be installed (bad signature, wrong device, too old...)."""


# ---------------------------------------------------------------- agent

class Agent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dir = Path(cfg["state_dir"])
        self.state_path = self.state_dir / "state.json"
        self.health_path = Path(cfg["health_dir"]) / "health.json"
        self.pubkey = load_pem_public_key(Path(cfg["public_key"]).read_bytes())
        self.state = self._load_state()
        self.last_channel_id = None
        self.fps_history = []          # (time, fps) of the running release, for the gate
        # FPS depends on what the detector is fed (a video file runs as fast as the GPU
        # allows, a camera at its frame rate), so a saved FPS is only a valid baseline
        # for the same run configuration.
        self.run_key = hashlib.sha256(json.dumps(cfg["run"], sort_keys=True).encode()).hexdigest()[:12]
        self.restarts_by_agent = 0
        self.running = True
        self.mq = None
        if mqtt and cfg.get("mqtt"):
            self.mq = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{cfg['device_id']}-ota")
            cred = cfg["mqtt"].get("credentials_file")
            if cred and Path(cred).exists():   # week 6: broker logins
                c = json.loads(Path(cred).read_text())
                self.mq.username_pw_set(c["username"], c["password"])
            self.mq.reconnect_delay_set(1, 30)
            self.mq.connect_async(cfg["mqtt"]["host"], cfg["mqtt"]["port"], keepalive=30)
            self.mq.loop_start()

    # ---------- state

    def _load_state(self):
        try:
            return json.loads(self.state_path.read_text())
        except FileNotFoundError:
            return {"phase": "idle", "current": None, "previous": None, "target": None,
                    "attempts": {}, "bad": {}, "history": []}

    def save(self):
        write_json_atomic(self.state_path, self.state)

    def event(self, kind, **fields):
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": kind, **fields}
        self.state["history"] = (self.state["history"] + [entry])[-50:]
        log.info("%s %s", kind, json.dumps(fields))
        self.report(event=kind)

    def report(self, event=None):
        """Publish update status for the dashboard (topic edge/<device>/ota)."""
        if not self.mq:
            return
        cur = self.state.get("current") or {}
        msg = {
            "release_sequence": cur.get("sequence", 0),
            "app_version": cur.get("app_version", "none"),
            "model_version": cur.get("model_version", "none"),
            "updating": int(self.state["phase"] == "updating"),
            "bad_releases": len(self.state["bad"]),
            "watchdog_restarts_total": self.restarts_by_agent,
            "ts": time.time(),
        }
        if event:
            msg["event"] = event
        self.mq.publish(f"edge/{self.cfg['device_id']}/ota", json.dumps(msg), qos=1)

    # ---------- containers

    def container_name(self, rel):
        return f"edgedet-{rel['sequence']}"

    def inspect(self, name):
        out = docker("inspect", name, check=False)
        return json.loads(out)[0] if out and out.startswith("[") and out != "[]" else None

    def start_release(self, rel):
        """Start the container for a release (create it if it doesn't exist)."""
        name = self.container_name(rel)
        info = self.inspect(name)
        if info:
            labels = info["Config"].get("Labels") or {}
            if labels.get("edge-ota.run_key") == self.run_key:
                if not info["State"]["Running"]:
                    docker("start", name)
                return name
            # Created under a different run configuration (e.g. a video file before the
            # camera was set up). Restarting it would run, and measure, the wrong thing:
            # release 12 was rolled back against 109 FPS from a rollback target that had
            # quietly gone back to the video file. Recreate it with the current config.
            self.event("recreating", container=name,
                       old_run_key=labels.get("edge-ota.run_key"), run_key=self.run_key)
            docker("rm", "-f", name, check=False)
            self.fps_history.clear()
        run = self.cfg["run"]
        model_dir = self.state_dir / "models" / rel["engine_sha256"]
        args = ["run", "-d", "--name", name,
                "--restart", "unless-stopped",
                "--network", "host",               # broker listens on the host's 127.0.0.1
                "--device", run["gpu"],
                "--read-only", "--tmpfs", "/tmp",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--memory", run["memory"],
                "--log-opt", "max-size=10m", "--log-opt", "max-file=3",
                "--label", f"edge-ota.sequence={rel['sequence']}",
                "--label", f"edge-ota.run_key={self.run_key}",
                "-e", f"DEVICE_ID={self.cfg['device_id']}",
                "-v", f"{self.cfg['health_dir']}:/run/edgedet",
                "-v", f"{model_dir}:/models/current:ro",
                "-v", "/usr/bin/tegrastats:/usr/bin/tegrastats:ro"]
        for g in run["groups"]:
            args += ["--group-add", str(g)]
        for d in run["devices"]:
            args += ["--device", d]
        for m in run["mounts"]:
            args += ["-v", m]
        args += [rel["app_image"], "--source", str(run["source"]), *run["args"]]
        docker(*args)
        return name

    def stop_release(self, rel, remove=False):
        name = self.container_name(rel)
        if self.inspect(name):
            docker("stop", "-t", "15", name, check=False)
            if remove:
                docker("rm", "-f", name, check=False)

    def read_health(self):
        try:
            return json.loads(self.health_path.read_text())
        except (OSError, ValueError):
            return None

    # ---------- startup reconciliation

    def reconcile(self):
        """Bring the device to a consistent state after a (re)start of the agent."""
        if self.state["phase"] == "updating":
            target, cur = self.state["target"], self.state["current"]
            self.event("interrupted_update", target=target["sequence"] if target else None)
            if target:
                self.stop_release(target, remove=True)
            if cur:
                self.start_release(cur)
            self.state.update(phase="idle", target=None)
            self.save()
        cur = self.state["current"]
        if cur:
            self.start_release(cur)
            # A stopped container of any other release must not hold the camera.
            for name in docker("ps", "-a", "--filter", "label=edge-ota.sequence",
                               "--format", "{{.Names}}").split():
                if name != self.container_name(cur):
                    docker("stop", "-t", "15", name, check=False)
        self.report()

    # ---------- release channel

    def fetch_manifest(self):
        """Return (manifest, channel image id) if the channel changed since it was last
        handled, else None. Raises Rejected for a manifest that fails verification."""
        ch = self.cfg["channel"]
        docker("pull", "-q", ch, timeout=300)
        image_id = docker("image", "inspect", ch, "--format", "{{.Id}}")
        if image_id == self.last_channel_id:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            copy_out(ch, ["manifest.json", "manifest.sig"], tmp)
            raw = (Path(tmp) / "manifest.json").read_bytes()
            sig = base64.b64decode((Path(tmp) / "manifest.sig").read_text().strip())
        try:
            self.pubkey.verify(sig, raw)
        except InvalidSignature:
            self.last_channel_id = image_id          # don't re-report the same bad manifest
            raise Rejected("signature does not verify: manifest not from the release key")
        return json.loads(raw), image_id

    def check(self, m):
        if m.get("schema") != 1:
            raise Rejected(f"unknown manifest schema {m.get('schema')}")
        if self.cfg["device_type"] not in m["device_types"]:
            raise Rejected(f"release is for {m['device_types']}, not {self.cfg['device_type']}")
        if datetime.fromisoformat(m["expires"]) < datetime.now(timezone.utc):
            raise Rejected(f"manifest expired at {m['expires']}")
        cur = self.state["current"]
        # Called once per channel change, so each of these is logged once.
        if cur and m["sequence"] <= cur["sequence"]:
            # A validly signed OLD manifest (replay / downgrade) is not an error, but log it.
            self.event("ignored", sequence=m["sequence"],
                       reason=f"not newer than the running release {cur['sequence']}")
            return False
        if str(m["sequence"]) in self.state["bad"]:
            self.event("ignored", sequence=m["sequence"], reason="already failed on this device")
            return False
        return True

    # ---------- update

    def baseline_fps(self):
        now = time.time()
        recent = [f for t, f in self.fps_history if now - t <= self.cfg["health"]["observe_s"]]
        if len(recent) >= 5:
            return statistics.median(recent)
        # Just after an agent restart there is no live history: fall back to the speed
        # the running release showed in its own gate (saved in the state file), so a slow
        # release retried after an interrupted update is still compared against something.
        # Only if it was measured with the same run configuration: release 11 was
        # wrongly rolled back when a baseline from a video file (91 FPS) was applied to
        # the camera (15 FPS).
        cur = self.state["current"]
        if cur and cur.get("median_fps") and cur.get("run_key") == self.run_key:
            return cur["median_fps"]
        return None

    def verify_image(self, ref):
        """Check the app image's keyless signature and SBOM attestation (before pulling
        gigabytes). Raises Rejected if either is missing or from another identity."""
        pol = self.cfg.get("image_signature")
        if not pol:
            return None
        t0 = time.time()
        common = ["--certificate-identity-regexp", pol["identity_regexp"],
                  "--certificate-oidc-issuer", pol.get("issuer", SIGSTORE_ISSUER)]
        for what, cmd in (("signature", ["verify"]),
                          ("SBOM attestation", ["verify-attestation", "--type", "cyclonedx"])):
            r = subprocess.run([pol["cosign"], *cmd, *common, ref], capture_output=True,
                               text=True, timeout=300)
            if r.returncode != 0:
                last = (r.stderr.strip().splitlines() or ["no output"])[-1]
                if any(k in r.stderr for k in NETWORK_ERRORS):
                    # Registry or Sigstore unreachable: not the release's fault, so
                    # don't reject it; the next poll tries again.
                    raise RuntimeError(f"could not check image {what}: {last[:200]}")
                raise Rejected(f"image {what} not verified: {last[:200]}")
        return round(time.time() - t0, 1)

    def prepare(self, m):
        """Download everything before touching the running release."""
        rel = {"sequence": m["sequence"], "version": m["version"],
               "app_image": m["app"]["image"], "app_version": m["app"]["version"],
               "model_image": m["model"]["image"], "model_version": m["model"]["version"],
               "engine_sha256": m["model"]["engine_sha256"]}
        for ref in (rel["app_image"], rel["model_image"]):
            if "@sha256:" not in ref:
                raise Rejected(f"{ref} is not pinned by digest")
        secs = self.verify_image(rel["app_image"])
        if secs is not None:
            self.event("image_verified", sequence=m["sequence"], seconds=secs)
        docker("pull", "-q", rel["app_image"], timeout=1800)
        docker("pull", "-q", rel["model_image"], timeout=900)
        model_dir = self.state_dir / "models" / rel["engine_sha256"]
        if not (model_dir / "model.engine").exists():
            tmp = Path(tempfile.mkdtemp(dir=self.state_dir))
            try:
                copy_out(rel["model_image"], ["model.engine", "model.json"], tmp)
                got = sha256_file(tmp / "model.engine")
                if got != rel["engine_sha256"]:
                    raise Rejected(f"engine checksum {got[:12]} does not match the signed manifest")
                os.replace(tmp, model_dir)          # appears complete, or not at all
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        return rel

    def gate(self, rel, baseline):
        """Return None if the new release is healthy, else the reason it failed."""
        h = self.cfg["health"]
        name = self.container_name(rel)
        t0 = time.time()
        # 1) it must start and process frames as the new version
        while True:
            info = self.inspect(name)
            if info is None:
                return "container disappeared"
            if info["RestartCount"] > h["max_restarts"]:
                return f"crashed {info['RestartCount']} times while starting"
            hl = self.read_health()
            if (hl and hl.get("app_version") == rel["app_version"]
                    and hl.get("started_at", 0) >= t0 - 5 and hl.get("last_frame_at")):
                break
            if time.time() - t0 > h["start_timeout_s"]:
                return f"no frames within {h['start_timeout_s']} s"
            time.sleep(self.cfg["tick_s"])
        log.info("new release processing frames after %.0f s; observing for %d s",
                 time.time() - t0, h["observe_s"])
        # 2) it must stay healthy, at a comparable speed
        fps, t1 = [], time.time()
        while time.time() - t1 < h["observe_s"]:
            time.sleep(self.cfg["tick_s"])
            info = self.inspect(name)
            if info is None or not info["State"]["Running"] or info["RestartCount"] > h["max_restarts"]:
                return "container stopped or restarted during observation"
            hl = self.read_health() or {}
            if not hl.get("last_frame_at") or time.time() - hl["last_frame_at"] > h["stale_s"]:
                return f"no frames for {h['stale_s']} s (hung)"
            fps.append(hl.get("fps", 0))
        med = statistics.median(fps) if fps else 0
        self.last_gate_fps = round(med, 1)
        log.info("gate: median FPS %.1f, baseline %s", med, f"{baseline:.1f}" if baseline else "n/a")
        if baseline and med < h["min_fps_ratio"] * baseline:
            return f"FPS {med:.1f} below {h['min_fps_ratio']:.0%} of the previous release's {baseline:.1f}"
        return None

    def update(self, m):
        seq = str(m["sequence"])
        attempts = self.state["attempts"].get(seq, 0)
        if attempts >= self.cfg["health"]["max_attempts"]:
            self.state["bad"][seq] = "interrupted too many times"
            self.event("rejected", sequence=m["sequence"], reason="interrupted too many times")
            self.save()
            return
        cur = self.state["current"]
        baseline = self.baseline_fps()
        if baseline is None and cur and self.state["phase"] != "updating":
            # The running release works but there is nothing valid to compare a new one
            # against yet: measure it first (a few watchdog ticks), retry at next poll.
            self.event("deferred", sequence=m["sequence"],
                       reason="measuring the running release's FPS for a baseline first")
            return "deferred"
        self.event("downloading", sequence=m["sequence"], version=m["version"])
        rel = self.prepare(m)

        self.state.update(phase="updating", target=rel)
        self.state["attempts"][seq] = attempts + 1
        self.event("switching", sequence=rel["sequence"], from_sequence=cur["sequence"] if cur else None,
                   baseline_fps=baseline)
        self.save()                                   # durable before anything changes
        t_switch = time.time()
        if cur:
            self.stop_release(cur)
        try:
            self.start_release(rel)
            reason = self.gate(rel, baseline)
        except Exception as e:  # noqa: BLE001 - any failure here means roll back
            reason = f"start failed: {e}"

        if reason is None:
            rel["median_fps"] = self.last_gate_fps
            rel["run_key"] = self.run_key
            self.state.update(phase="idle", target=None, previous=cur, current=rel)
            self.event("updated", sequence=rel["sequence"], version=rel["version"],
                       seconds=round(time.time() - t_switch))
            self.save()
            self.fps_history = []
            self.cleanup()
        else:
            self.stop_release(rel, remove=True)
            if cur:
                self.start_release(cur)
            self.state["bad"][seq] = reason
            self.state.update(phase="idle", target=None)
            self.event("rolled_back", sequence=rel["sequence"], reason=reason,
                       to_sequence=cur["sequence"] if cur else None,
                       seconds=round(time.time() - t_switch))
            self.save()

    def cleanup(self):
        """Keep the current and previous releases (containers, images, models); drop the rest."""
        keep = [r for r in (self.state["current"], self.state["previous"]) if r]
        keep_names = {self.container_name(r) for r in keep}
        for name in docker("ps", "-a", "--filter", "label=edge-ota.sequence",
                           "--format", "{{.Names}}").split():
            if name not in keep_names:
                docker("rm", "-f", name, check=False)
        keep_models = {r["engine_sha256"] for r in keep}
        for d in (self.state_dir / "models").glob("*"):
            if d.name not in keep_models:
                shutil.rmtree(d, ignore_errors=True)
        docker("image", "prune", "-f", check=False)   # dangling layers only

    # ---------- watchdog

    def watchdog(self):
        cur = self.state["current"]
        if not cur:
            return
        name = self.container_name(cur)
        info = self.inspect(name)
        if info is None:
            log.warning("container %s missing; recreating", name)
            self.start_release(cur)
            return
        hl = self.read_health() or {}
        if hl.get("fps") is not None and hl.get("app_version") == cur["app_version"]:
            self.fps_history = [(t, f) for t, f in self.fps_history if time.time() - t < 600]
            self.fps_history.append((time.time(), hl["fps"]))
        started = datetime.fromisoformat(info["State"]["StartedAt"].split(".")[0].rstrip("Z") + "+00:00").timestamp()
        stale = self.cfg["health"]["stale_s"]
        last = hl.get("last_frame_at") or 0
        if info["State"]["Running"] and time.time() - started > self.cfg["health"]["start_timeout_s"] \
                and time.time() - last > stale:
            self.restarts_by_agent += 1
            self.event("watchdog_restart", sequence=cur["sequence"],
                       seconds_since_frame=round(time.time() - last) if last else None)
            self.save()
            docker("restart", "-t", "10", name, check=False)

    # ---------- main loop

    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "running", False))
        self.reconcile()
        next_poll = next_report = 0
        while self.running:
            try:
                self.watchdog()
                if time.time() >= next_report:
                    # Telegraf drops a metric 15 s after its last message, so report
                    # more often than that (not just once per poll).
                    next_report = time.time() + 5
                    self.report()
                if time.time() >= next_poll:
                    next_poll = time.time() + self.cfg["poll_interval_s"]
                    fetched = self.fetch_manifest()
                    if fetched:
                        manifest, image_id = fetched
                        try:
                            if self.check(manifest) and self.update(manifest) == "deferred":
                                image_id = self.last_channel_id  # retry it at the next poll
                        except Rejected:
                            self.last_channel_id = image_id
                            raise
                        # Handled (installed, rolled back, or nothing new). A download
                        # error raises before this line, so the next poll retries.
                        self.last_channel_id = image_id
            except Rejected as e:
                self.event("rejected", reason=str(e))
                self.save()
            except Exception:  # noqa: BLE001 - keep running; the next poll retries
                log.exception("poll failed")
            time.sleep(self.cfg["tick_s"])
        log.info("stopping (containers keep running)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/etc/edge-ota/config.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    cfg = merge(DEFAULTS, json.loads(Path(args.config).read_text()))
    Path(cfg["state_dir"], "models").mkdir(parents=True, exist_ok=True)
    Agent(cfg).run()


if __name__ == "__main__":
    main()
