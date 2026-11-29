#!/usr/bin/env bash
# Start the monitoring stack. On the first run it creates stack/.env with a random
# Grafana admin password (readable only by you, never committed).
set -euo pipefail
cd "$(dirname "$0")/stack"

if [ ! -f .env ]; then
  umask 077
  echo "GRAFANA_ADMIN_PASSWORD=$(openssl rand -base64 18 | tr -d '/+=')" > .env
  echo "Created stack/.env with a Grafana admin password. Show it with: cat $(pwd)/.env"
fi

docker compose up -d
echo
echo "Grafana:    http://$(hostname).local:3000   (user: admin)"
echo "Prometheus: http://localhost:9090           (on the Jetson only; from your PC: ssh -L 9090:localhost:9090 jetson)"
