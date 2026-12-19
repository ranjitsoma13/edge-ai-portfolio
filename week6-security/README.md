# Week 6: Security hardening of the edge device and its release pipeline

Weeks 1–4 built a camera detector, a monitoring stack, signed over-the-air updates and a voice assistant on one Jetson. This week looks at all of it from an attacker's side: a [threat model](threat-model.md) first, then fixes for the threats that mattered most, each measured before and after on the real device.

The two biggest changes: **images are now built and signed in CI, and the device refuses any image CI didn't sign**, even inside a correctly signed release. And **the device shows almost nothing to the network**: one port, key-only, behind a firewall.

## Results

### Signed images, end to end

Images are built on GitHub's arm64 runners, scanned, given an SBOM attestation and signed with Sigstore keyless signing: no signing key exists anywhere, the signature is bound to this repository's workflow through GitHub's OIDC identity. The OTA agent checks the signature and the SBOM attestation before it pulls an image.

| Release | What it was | Agent's verdict | Time |
|---|---|---|---|
| 14 | CI-built app 1.5.0, signed, with SBOM | **Installed**: health gate passed, 15.0 FPS before and after | check 6.4 s, whole update 82 s |
| 15 | App built on the Jetson the old way, not signed | **Refused** before download: "no signatures found" | ~3 s |
| 16 | App signed with another key, published by a release tool with its CI check removed (a compromised builder) | **Refused**: no entry in the public transparency log | ~3 s |

- Releases 15 and 16 carried **valid release-key signatures** (week 3). The image check is a second, independent gate: someone who steals the release key, or the registry token, still can't get an image onto the device that this repository's CI didn't build.
- The unmodified `release.sh --app-ref` also refuses to publish an image CI didn't sign, so a mistake is caught before it reaches devices.
- Checking the same CI image against a different identity fails and names the identity that actually signed it, so the identity rule is enforced, not only the presence of a signature.
- The check costs about 6 s per update, all before any download. The detector keeps running during it.
- CI run time: about 3 min (base rebuild 2 min 15 s, app 9 s, vulnerability gate 15 s, SBOM, attestation and signature 10 s). A fixable HIGH or CRITICAL vulnerability fails the build.

### What the network sees

Scanned from another machine on the LAN, all 65,535 TCP ports (`nmap -sT -p-`):

| | Before | After |
|---|---|---|
| Open ports | 22 (SSH), 3000 (Grafana, plain HTTP) | **22 only** |
| Other ports | closed (answer at once) | **filtered** (no answer) |
| SSH login | key or password | **key only**, no root, 3 tries, at most 10 new connections a minute per address |
| Grafana | login page on the LAN, password sent unencrypted | **SSH tunnel only** |
| Full port scan | 29 s | **3 h 0 min** |

Raw scans: [`results/nmap-before.txt`](results/nmap-before.txt), [`results/nmap-after.txt`](results/nmap-after.txt).

### Who may say what on MQTT

The broker was anonymous: any process on the device could publish fake detections, and the voice assistant would read them out as facts. Now each client has its own login and topics ([`acl`](../week2-monitoring/stack/mosquitto/acl)), tested by what a subscriber actually receives ([`test_mqtt_acl.py`](device/test_mqtt_acl.py)):

| Client | Publishes to | Broker | Delivered |
|---|---|---|---|
| detector | `edge/soma/scene` (its own) | Success | yes |
| detector | `edge/soma/ota` (the agent's) | Not authorized | no |
| detector | `edge/soma/voice` (the assistant's) | Not authorized | no |
| detector | `edge/other/detections` (another device) | Not authorized | no |
| voice assistant | `edge/soma/detections` | Not authorized | no |
| no login | anything | connection refused | no |

Passwords are generated on the device and written straight into files only their client can read; the broker holds salted hashes. Nobody, including me, saw them. The detector gets its file mounted read-only into its container, not through an environment variable or the image.

### Vulnerabilities

trivy scan of every image that runs on the device (critical / high; fixable highs in brackets):

| Image | Before | After | What changed |
|---|---|---|---|
| edgedet-app (ours) | 0 / 4 (4) | **0 / 0** | base image pinned to a current Ubuntu digest plus `apt-get upgrade` at build time; CI gate |
| telegraf | **2 / 121** (27) | **0 / 15** (15) | 1.40.3 Debian → 1.41.0 Alpine |
| prometheus | 0 / 20 (20) | 0 / 16 (16) | v3.15.1 → v3.17.0 |
| mosquitto | 0 / 10 (10) | 0 / 6 (6) | same 2.0.23 (the newest), rebuilt with Alpine's package updates; Alpine has no fix yet for the rest |
| grafana | 0 / 29 (29) | 0 / 32 (32) | **kept**: 13.0.15 scans 32 high and 13.4.0 scans 143; the rise is the database growing in two days, not the image |
| **Host OS** | 586 pending updates (449 security) | **0** | Ubuntu packages and NVIDIA's L4T 39.2.1 → 39.2.2 (kernel and bootloader) |

The app's medium count went from 178 to 67, with 11 fixable. Everything still listed is reachable only from the device itself, behind logins. Per-image counts and SBOMs (CycloneDX, gzipped) are in [`results/scan-before/`](results/scan-before/) and [`results/scan-after/`](results/scan-after/); the full vulnerability reports regenerate with `scan.sh`. The app's SBOM is also attached to its image as a signed attestation.

### Cost

- **Detector: none measured.** 15.0 FPS before, 15.04 FPS after every step, including the new kernel and NVIDIA driver.
- **Updates: about 6 s more**, for the signature and SBOM checks.
- **Operations:** the dashboard needs `ssh -L 3000:localhost:3000 jetson`; a lost SSH key now means a keyboard and monitor (or the USB recovery link, which the firewall leaves open).

### Each threat, and where it stands

| # | Threat (from the [threat model](threat-model.md)) | Outcome |
|---|---|---|
| 1 | Malicious image in the registry | **Fixed:** CI keyless signatures, verified by the agent before pulling; SBOM attestation required |
| 2 | Stolen device registry token publishes images | **Reduced:** a published image can't run without CI's signature. The token itself still has `write:packages`, because the Jetson is still the build machine for model images and test builds |
| 3 | SSH password guessing | **Fixed:** key only, no root, rate-limited |
| 4 | Grafana over plain HTTP on the LAN | **Fixed:** localhost only, SSH tunnel |
| 5 | Spoofed MQTT messages | **Fixed:** per-client logins and topic rules |
| 6 | Known-vulnerable packages | **Reduced:** no criticals left anywhere; host fully patched; weekly CI scan of the base image |
| 7 | Unneeded network services | **Fixed:** firewall (default drop), printer daemon, Bluetooth, ModemManager and kerneloops off |
| 8 | Physical access | **Documented only:** secure boot fusing is irreversible |
| 9 | Privacy of voice transcripts | **Not done**: retention limits are listed under production scale |
| 10–14 | Replay, release key theft, bad release, memory, audit | Covered in weeks 3–4, or documented |

## How it works

```
 GitHub Actions (arm64 runner)                         Release PC
   build base + app ──► trivy gate ──► SBOM attest      release.sh --app-ref <digest>
        │                              cosign sign        checks CI signature,
        │  (keyless: GitHub OIDC → Sigstore certificate)  signs the manifest (week 3 key)
        ▼                                                     │
      GHCR ◄──────────────────────────────────────────────────┘
        │
        ▼  Jetson: OTA agent
   manifest signature ok? ─► image signed by images.yml@main? ─► SBOM attestation? ─► pull, health gate
   (release key, week 3)     (cosign verify, identity + issuer)    (cosign verify-attestation)
```

- **The signing policy lives in the device's config** (`image_signature` in [`config.camera.json`](../week3-ota/agent/config.camera.json)), not in the release manifest, so a release can't lower its own bar.
- **Network errors are not rejections:** if Sigstore or the registry can't be reached, the agent retries at the next poll instead of marking the release as bad.
- The firewall is its own iptables chain jumped to from `INPUT`, so Docker's rules are left alone. It drops everything except established connections, loopback, Docker's bridges, ICMP, SSH (rate-limited), mDNS (so `soma.local` still resolves) and the USB recovery link.

## How to run

The CI workflow is [`.github/workflows/images.yml`](../.github/workflows/images.yml): run it from the Actions tab with an app version; it rebuilds the base image weekly on its own. Then release a CI image (week 3's release flow, on the release PC):

```bash
week3-ota/release/release.sh 17 1.5.1 yolo11n-fp16-1 --app-ref ghcr.io/<owner>/edgedet-app@sha256:<digest>
```

On the Jetson, in order (each asks for sudo):

```bash
week6-security/device/setup_mqtt_auth.sh            # MQTT logins; re-run to rotate passwords
week3-ota/agent/install_agent.sh $PWD/week3-ota/agent/config.camera.json   # agent with signature checks
week6-security/device/disable_services.sh
week6-security/device/apply_ssh.sh                   # refuses if no SSH key is installed
week6-security/device/apply_firewall.sh              # then, from a NEW ssh session within 2 min:
week6-security/device/apply_firewall.sh --confirm
```

Measure: `week6-security/scan.sh <out-dir>` (SBOMs and vulnerability scans), `nmap -sT -p- <jetson>` from another machine, `week6-security/device/test_mqtt_acl.py` on the Jetson.

| File | What it does |
|---|---|
| [`threat-model.md`](threat-model.md) | Assets, trust boundaries, 14 threats (STRIDE) |
| [`.github/workflows/images.yml`](../.github/workflows/images.yml) | CI: build, vulnerability gate, SBOM attestation, keyless signing |
| [`device/setup_mqtt_auth.sh`](device/setup_mqtt_auth.sh) | Random per-client MQTT passwords, hashed for the broker; `--acl-only` to install an edited ACL |
| [`device/apply_firewall.sh`](device/apply_firewall.sh), [`edge-firewall.rules`](device/edge-firewall.rules) | Host firewall with a 2-minute automatic revert until confirmed |
| [`device/apply_ssh.sh`](device/apply_ssh.sh), [`10-edge-hardening.conf`](device/10-edge-hardening.conf) | Key-only SSH, after checking a key exists and the config is valid |
| [`device/disable_services.sh`](device/disable_services.sh) | Turns off services a headless camera doesn't use |
| [`device/test_mqtt_acl.py`](device/test_mqtt_acl.py) | Checks the topic rules by what is actually delivered |
| [`scan.sh`](scan.sh), [`summarize_scan.py`](summarize_scan.py) | SBOM and vulnerability scan of the device's images |
| [`results/`](results/) | Baseline, port scans, SBOMs and vulnerability reports before and after |

## Engineering notes: problems hit and decisions made

1. **CI failed twice with a log I couldn't read.** The workflow could push the base image but not the app image: a GHCR package created earlier with a personal token only accepts pushes from a repository given Write access in the package's own settings. GitHub's logs need a signed-in user, so every step now turns its error into an annotation with the failing line, which the public API shows. The second run named the exact command.
2. **A newer image is not a safer image.** Grafana 13.4.0 had 143 high vulnerabilities against 29 for the version I was running. Every candidate was scanned before switching. The biggest win wasn't a version at all: Telegraf's Alpine build of the same release had 0 critical and 15 high against Debian's 2 and 121.
3. **The same image scored worse two days later.** Grafana 13.0.14 went from 29 to 32 high with nothing changed: the vulnerability database grew. Comparisons are only fair on the same day, so the final before/after numbers come from one database.
4. **The Tegra kernel can't load connection-tracking nftables rules.** It ships without `nft_ct` and `nft_limit`, so `ct state` rules fail. The iptables matches (`xt_conntrack`, `xt_hashlimit`) are there, the ones Docker itself uses, so the firewall is written for `iptables-restore`; on this system that still produces nf_tables rules. The first attempt failed at the syntax check, before anything loaded.
5. **A firewall on a remote device needs a dead-man switch.** Rules load with a systemd timer that removes them after 2 minutes. Only a second, new SSH login can confirm them, which proves SSH still gets through. It also loads at boot only after that confirmation.
6. **MQTT drops unauthorized messages quietly.** Mosquitto accepts a forbidden publish and discards it; the client sees success unless it uses MQTT 5 and reads the acknowledgement's reason code. A test that only checks "publish returned 0" passes even when the rules are wrong, so the test subscribes as another client and checks what arrives.
7. **Rotating passwords would have locked out the clients.** The detector and agent read their password once, at startup; re-running the setup script made new ones, and the next reconnect would fail. The script now restarts them.
8. **The broker wants its files owned by its own user.** Mosquitto warned that future versions will refuse a world-readable ACL. The file in git stays editable; the setup script installs a copy owned by the broker's user, mode 600. The broker image is built from a folder that also holds the password hashes, so a `.dockerignore` keeps everything but the Dockerfile out of the build.
9. **The test for a wrong signer stopped one step early.** Release 16's signature wasn't in the public Sigstore log, so the device refused it for that, before reaching the identity check. I didn't put a test signature into a permanent public log; the identity rule was tested separately against the real CI image.
10. **`systemctl disable --now` didn't stop the printer daemon.** `lpd` is an old SysV init script: disabled at boot, still running until stopped by hand. Checked by listing what was actually running afterwards.
11. **No automatic rollback for the host OS.** The L4T update changed the kernel and bootloader. The Orin's bootloader has two slots with fallback, but this setup has no A/B root filesystem, so a bad kernel would have needed a keyboard and the boot menu. It came back fine, but that's luck plus NVIDIA's testing, not design.
12. **Small things.** The agent logs "downloading" before the signature check, though nothing is downloaded until it passes (to rename). The first build of a test release failed after 17 min on a BuildKit session timeout during export; a retry with the cache worked.

## What I would do at production scale

- **Secure boot and disk encryption** (threat 8): fuse the public key hash so only signed bootloaders and kernels run, encrypt the data partition with a key in the secure element, and disable the serial consoles. Tested on a sacrificial board first.
- **A/B root filesystem** with automatic fallback (NVIDIA's rootfs A/B, Mender or RAUC), so host updates roll back like container updates already do.
- **Devices that only pull:** public images or a per-device read-only credential; build machines separate from devices.
- **Per-device identity:** a certificate per device, MQTT over TLS with client certificates once telemetry leaves the device, and topic rules by certificate instead of a hand-written ACL.
- **Fleet vulnerability management:** an inventory of every SBOM on every device, rescanned daily against new CVEs, alerting on new criticals and rebuilding automatically; version upgrades scanned before they ship (note 2).
- **Release key in hardware** (YubiKey or HSM) and a rotation procedure; the device would accept a key change only when signed by the old key.
- **Privacy:** a retention limit for voice transcripts and an option to keep none.
- **Central logs** for SSH logins, firewall drops and update decisions across the fleet.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
