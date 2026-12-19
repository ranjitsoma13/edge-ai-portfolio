# Threat model: the edge device and its release pipeline

What weeks 1–4 built, seen from an attacker's side. Method: list what's worth protecting, where trust changes hands, and how each entry point could be abused, using STRIDE (Spoofing, Tampering, Repudiation, Information disclosure, Denial of service, Elevation of privilege). Each threat is then marked as already covered, fixed this week, or deliberately left out.

## What is worth protecting

| Asset | Why it matters |
|---|---|
| **Release signing key** (release PC, `~/.config/edge-ota`) | Whoever holds it can install any software on every device. |
| **The device's software** (detector, OTA agent, voice assistant) | Runs with access to the camera and microphone, on the local network. |
| **Camera and microphone** | Live video and audio of the room the device is in. |
| **Telemetry and detections** (MQTT) | The voice assistant speaks them as facts; the dashboard and alerts rely on them. |
| **Registry credentials** on the device (`~/.docker/config.json`) | Today a token that can *publish* packages, not only pull them. |
| **Voice logs** (`runs/turns.jsonl`) | Transcripts of what was said near the device. |
| **Availability** | A detector or assistant that stops quietly is a failure in itself. |

## Trust boundaries and entry points (measured on the device)

```
 Internet ── GHCR (images, signed manifests) ──┐
                                               │ pull (HTTPS)
 Release PC (signing key) ── SSH ── Build machine (the Jetson here)
                                               │
 Home Wi-Fi LAN ───────────────────────────────┤
   :22   SSH                (all interfaces)   │
   :3000 Grafana, HTTP      (all interfaces)   │   Jetson
   :5353 mDNS / Avahi       (all interfaces)   │
   :67   DHCP, USB-gadget link only            │
 Localhost only:                               │
   :1883 MQTT broker, anonymous                │
   :9090 Prometheus                            │
 Physical: microSD card, UART and USB serial consoles, 40-pin header
```

## Threats

Severity is my judgement for this home setup: **H** = full compromise or a silent wrong answer is plausible, **M** = needs a foothold first or has limited impact, **L** = unlikely or minor.

| # | STRIDE | Threat | Sev. | Today | Week 6 action |
|---|---|---|---|---|---|
| 1 | T, E | **A malicious image in the registry** (stolen registry token, or compromised build machine) runs on the device. | H | Partly covered: images are pinned by digest inside a signed manifest, and the engine's hash is checked. But whatever the build machine pushed is trusted, and nothing records what's inside an image. | Sign images with cosign at build time; the agent verifies the signature before running them; SBOM per image. |
| 2 | T, E | **Stolen device registry token** publishes images under the project's name. | H | Not covered: the token on the device has `write:packages`. | Device gets a read-only token (or none, if the images are made public); publishing stays on the build machine. |
| 3 | S, E | **SSH password guessing** from the LAN. | M | Password login is enabled (OpenSSH default); one key is set up. | Key-only SSH, no root login. |
| 4 | I, S | **Grafana over plain HTTP**: the admin password and dashboards cross the Wi-Fi unencrypted, and the login page is open to anyone on the LAN. | M | Login required, sign-up off. | Bind to localhost and reach it through an SSH tunnel, or put TLS in front; firewall the port. |
| 5 | S, T | **Spoofed MQTT messages**: any process on the device (or any container) can publish fake detections or status, and the voice assistant will say them out loud; the dashboard will show them. | M | Broker is localhost-only (not reachable from the LAN), but anonymous with no access rules. | Per-client usernames and an ACL: only the detector may publish its topics, only the agent the OTA topic. |
| 6 | T | **Known-vulnerable packages** in the images (Ubuntu base, Python libraries) or on the host. | M | Unknown: nothing scans them. | SBOM and vulnerability scan; report counts by severity; reduce them. |
| 7 | I | **Unneeded network services** widen the attack surface: printer daemon (`lpd`), Bluetooth, ModemManager, Avahi advertising the hostname. | L | Running by default. | Disable what the device doesn't use; firewall everything except SSH (and Grafana only if kept on the LAN). |
| 8 | T, I, E | **Physical access**: pull the microSD card and read or modify it; log in on the UART/USB serial console; no secure boot, so modified software boots. | M | Not covered. | Documented only. Production would fuse secure boot, encrypt the data partition and disable the serial consoles. Fusing is irreversible and can brick the board, so I won't do it on my only Jetson. |
| 9 | I | **Privacy**: the microphone is always on for the wake word, and transcripts are logged to disk. | M | Audio never leaves the device and isn't stored; transcripts are (`runs/`, excluded from git). | Log retention limit and an option to not log transcripts. |
| 10 | S | **Replayed or downgraded release**. | H | Covered in week 3: sequence numbers and expiry dates in signed manifests. | None. |
| 11 | T | **Release key theft** from the release PC. | H | Key file is mode 600 on one PC, never on the device. | Documented: production would use a hardware key (YubiKey, HSM) or keyless signing with short-lived certificates, and support key rotation. |
| 12 | D | **Bad release takes the detector down.** | M | Covered in week 3: health gate and automatic rollback. | None. |
| 13 | D | **Memory exhaustion** stalls the whole device (seen in week 4). | M | zram swap added in week 4. | Per-service memory limits are a production item (week 4 README). |
| 14 | R | **No record of who changed what** on the device. | L | `auditd` runs; the OTA agent logs every decision to the journal; signed manifests identify the release. | None beyond keeping logs. |

## Order of work this week

1. Measure the starting point: open ports from another machine, vulnerability counts per image, SSH and MQTT settings (threats 3–7).
2. Image signing and verification in the OTA agent (threat 1), and a read-only device token (threat 2).
3. Device hardening: SSH, firewall, Grafana exposure, MQTT access rules, unneeded services (threats 3–5, 7).
4. Measure again, and record what each change costs (update time, CPU, latency).

## Out of scope, on purpose

- Secure boot, disk encryption and serial-console lockdown (threat 8): documented, not done, because fusing is irreversible.
- Attacks on GitHub or GHCR themselves.
- Side channels and fault injection.
