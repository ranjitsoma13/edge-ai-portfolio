#!/usr/bin/env bash
# Install or update the OTA agent on a device. Needs sudo; asks for it once.
#   ./install_agent.sh config.json      (see config.camera.json / config.clip.json)
# The user running this must be in the docker group and logged in to the registry
# (docker login ghcr.io): the agent uses that user's Docker credentials.
set -euo pipefail
cd "$(dirname "$0")"
cfg=${1:?usage: $0 <config.json>}
user=$(id -un)
id -nG "$user" | grep -qw docker || { echo "$user is not in the docker group" >&2; exit 1; }

sudo install -d -m 755 /opt/edge-ota /etc/edge-ota
sudo install -m 755 ota_agent.py /opt/edge-ota/ota_agent.py
if [[ ! -x /opt/edge-ota/venv/bin/python ]]; then
  # System site packages provide "cryptography" (Ed25519); paho-mqtt is optional reporting.
  sudo python3 -m venv --without-pip --system-site-packages /opt/edge-ota/venv
fi
sudo /opt/edge-ota/venv/bin/python -m pip install -q paho-mqtt==2.2.0
sudo install -m 644 ../release/release_pub.pem /etc/edge-ota/release_pub.pem
sudo install -m 644 "$cfg" /etc/edge-ota/config.json

# Week 6: image signature checks need cosign (a checksum-verified copy from
# github.com/sigstore/cosign releases; set COSIGN=/path/to/cosign if it isn't in ~/.local/bin).
if grep -q '"image_signature": {' "$cfg"; then
  cosign_bin=${COSIGN:-$HOME/.local/bin/cosign}
  [[ -x $cosign_bin ]] || { echo "config requires image signatures but $cosign_bin is missing" >&2; exit 1; }
  sudo install -d -m 755 /opt/edge-ota/bin
  sudo install -m 755 "$cosign_bin" /opt/edge-ota/bin/cosign
  /opt/edge-ota/bin/cosign version 2>/dev/null | grep -m1 GitVersion
fi

# The detector writes its health file here; it must exist (owned by the container's
# UID 1000) before Docker restarts the container at boot, so systemd-tmpfiles creates it.
echo "d /run/edge-detector 0755 1000 1000 -" | sudo tee /etc/tmpfiles.d/edge-detector.conf >/dev/null
sudo systemd-tmpfiles --create /etc/tmpfiles.d/edge-detector.conf

sed "s/@USER@/$user/" edge-ota.service | sudo tee /etc/systemd/system/edge-ota.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable edge-ota
sudo systemctl restart edge-ota
echo "Installed. Logs: journalctl -u edge-ota -f   State: /var/lib/edge-ota/state.json"
