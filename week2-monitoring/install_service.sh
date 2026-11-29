#!/usr/bin/env bash
# Install the detector as a systemd service that starts at boot and restarts on failure.
# Usage: ./install_service.sh [source]   source: camera index (default 0) or a video file
set -euo pipefail
cd "$(dirname "$0")"
SOURCE=${1:-0}
DIR=$(cd .. && pwd)
[[ "$SOURCE" =~ ^[0-9]+$ ]] || SOURCE=$(realpath "$SOURCE")

sed -e "s|@USER@|$USER|" -e "s|@DIR@|$DIR|g" -e "s|@SOURCE@|$SOURCE|" edge-detector.service \
  | sudo tee /etc/systemd/system/edge-detector.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now edge-detector
echo "Installed. Status: systemctl status edge-detector   Logs: journalctl -u edge-detector -f"
