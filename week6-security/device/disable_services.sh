#!/usr/bin/env bash
# Stop services this headless camera device doesn't use (week 6). Each can be brought
# back with: sudo systemctl enable --now <name>
set -euo pipefail
for s in lpd.service cups.service cups-browsed.service bluetooth.service ModemManager.service kerneloops.service; do
  if systemctl list-unit-files "$s" --no-legend | grep -q .; then
    sudo systemctl disable --now "$s" && echo "disabled $s"
  fi
done
