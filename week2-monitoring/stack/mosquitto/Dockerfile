# The upstream broker image, with its Alpine packages brought up to date (week 6).
# eclipse-mosquitto:2.0.23 is the newest release, but its busybox and OpenSSL packages
# had 10 fixable HIGH vulnerabilities; the broker itself had none. Rebuild to pick up
# new Alpine fixes: docker compose build --pull mosquitto
FROM eclipse-mosquitto:2.0.23@sha256:6a332cc7a8dbe011cbc076180cbb76b37c6f0f55809682ea08e7980ef0112ad9
RUN apk upgrade --no-cache
