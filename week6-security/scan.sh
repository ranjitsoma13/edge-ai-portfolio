#!/bin/bash
# SBOM + vulnerability scan of the images that run on the device. Output: week6-security/results/scan-<label>/
set -u
OUT=${1:-$HOME/edge-ai-portfolio/week6-security/results/scan-before}
mkdir -p "$OUT"
T=$HOME/.local/bin/trivy
declare -A IMG=(
  [edgedet-app]=${APP:-ghcr.io/ranjitsoma13/edgedet-app:1.4.0}   # APP=<image> to scan another build
  [grafana]=grafana/grafana:13.0.14
  [prometheus]=prom/prometheus:v3.17.0
  [telegraf]=telegraf:1.41.0-alpine
  [mosquitto]=edge/mosquitto:2.0.23-patched
)
$T image --download-db-only -q
for k in "${!IMG[@]}"; do
  i=${IMG[$k]}
  $T image -q --format cyclonedx -o "$OUT/$k.cdx.json" "$i"
  $T image -q --scanners vuln --format json -o "$OUT/$k.vuln.json" "$i"
  echo "$k done"
done
echo SCAN_DONE
