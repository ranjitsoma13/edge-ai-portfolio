#!/usr/bin/env bash
# Key-only SSH. Checks that a key is installed and that the config is valid before
# reloading; the current session stays open, so a mistake can be undone.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ -s ~/.ssh/authorized_keys ]] || { echo "no ~/.ssh/authorized_keys: refusing to disable passwords" >&2; exit 1; }
sudo install -m 644 "$here/10-edge-hardening.conf" /etc/ssh/sshd_config.d/10-edge-hardening.conf
sudo sshd -t
sudo systemctl reload ssh
sudo sshd -T | grep -E '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin|maxauthtries) '
echo "Test from your PC in a new terminal before closing this one: ssh jetson true"
