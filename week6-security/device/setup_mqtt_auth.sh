#!/usr/bin/env bash
# Give every MQTT client its own random password and switch the broker to logins only.
# Run on the Jetson, in a terminal (asks for sudo once). Passwords are generated here,
# written straight to files only their client can read, and never printed.
#
#   client          credentials file                                  read by
#   soma-detector   /etc/edge-ota/mqtt-detector.json (0600, uid 1000)  detector container (mounted at /run/secrets/mqtt)
#   soma-ota        /etc/edge-ota/mqtt-ota.json      (0600, $USER)     OTA agent
#   soma-voice      ~/.config/edge-voice/mqtt.json   (0600)            voice assistant
#   telegraf        week2-monitoring/stack/telegraf/mqtt.env (0600)    Telegraf container
# The broker gets only salted hashes (mosquitto/passwd). Re-running rotates all passwords
# (and restarts the clients); --acl-only just installs an edited ACL.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
stack=$repo/week2-monitoring/stack
umask 077
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

if [[ ${1:-} == --acl-only ]]; then   # ACL edited: install it and reload the broker, keep passwords
  sudo install -m 600 -o 1883 -g 1883 "$stack/mosquitto/acl" "$stack/mosquitto/acl.active"
  (cd "$stack" && docker compose up -d --force-recreate mosquitto)
  exit 0
fi

gen() { python3 -c 'import secrets; print(secrets.token_urlsafe(24))'; }
cred() { printf '{"username": "%s", "password": "%s"}\n' "$1" "$2"; }

declare -A pw
for u in soma-detector soma-ota soma-voice telegraf; do pw[$u]=$(gen); done

# Broker side: plaintext lines, hashed in place by mosquitto_passwd inside the broker image.
for u in "${!pw[@]}"; do printf '%s:%s\n' "$u" "${pw[$u]}"; done > "$tmp/passwd"
docker run --rm -u "$(id -u)" -v "$tmp:/m" eclipse-mosquitto:2.0.23 mosquitto_passwd -U /m/passwd
grep -q ':\$7\$' "$tmp/passwd" || { echo "hashing failed" >&2; exit 1; }
sudo install -m 600 -o 1883 -g 0 "$tmp/passwd" "$stack/mosquitto/passwd"   # the broker runs as uid 1883
# The broker wants its ACL owned by its own user and not world-readable too; the
# file in git (mosquitto/acl) is the source, the broker reads an installed copy.
sudo install -m 600 -o 1883 -g 1883 "$stack/mosquitto/acl" "$stack/mosquitto/acl.active"

# Client side.
cred soma-detector "${pw[soma-detector]}" > "$tmp/det.json"
cred soma-ota "${pw[soma-ota]}" > "$tmp/ota.json"
sudo install -d -m 755 /etc/edge-ota
sudo install -m 600 -o 1000 -g 1000 "$tmp/det.json" /etc/edge-ota/mqtt-detector.json
sudo install -m 600 -o "$(id -u)" -g "$(id -g)" "$tmp/ota.json" /etc/edge-ota/mqtt-ota.json
mkdir -p ~/.config/edge-voice
cred soma-voice "${pw[soma-voice]}" > ~/.config/edge-voice/mqtt.json
printf 'MQTT_USERNAME=telegraf\nMQTT_PASSWORD=%s\n' "${pw[telegraf]}" > "$stack/telegraf/mqtt.env"
unset pw

# Restart the broker and Telegraf with logins required; Grafana moves to 127.0.0.1.
(cd "$stack" && docker compose up -d --force-recreate mosquitto telegraf grafana)
# Clients read their password at startup: restart them so a rotation doesn't lock them out.
if systemctl is-active -q edge-ota; then
  sudo systemctl restart edge-ota
  docker ps -q --filter name=edgedet- | xargs -r docker restart >/dev/null
fi
echo "MQTT logins are on. Next: reinstall the OTA agent with the updated config (it mounts"
echo "the detector's credentials and uses its own):  week3-ota/agent/install_agent.sh $repo/week3-ota/agent/config.camera.json"
