# Device baseline, before week 6 (2026-12-17, measured on the Jetson after a reboot)

Listening sockets (`ss -tuln`):

| Port | Service | Bound to |
|---|---|---|
| 22/tcp | OpenSSH | all interfaces |
| 3000/tcp | Grafana (HTTP) | all interfaces |
| 5353/udp | Avahi mDNS | all interfaces |
| 67/udp | dhcpd for the USB device-mode link (l4tbr0, down unless a USB cable is connected) | all interfaces |
| 1883/tcp | Mosquitto, anonymous | 127.0.0.1 |
| 9090/tcp | Prometheus | 127.0.0.1 |
| 53 | systemd-resolved | 127.0.0.53/54 |

- SSH: no `PasswordAuthentication` or `PermitRootLogin` set, so OpenSSH defaults apply (password login allowed). One authorized key.
- Firewall: none (nftables installed, no ruleset; ufw not installed).
- Running services not needed by the device: lpd, bluetooth, ModemManager, kerneloops, avahi-daemon (only needed for `soma.local` name lookup).
- Serial consoles with login: serial-getty on ttyTCU0 (UART) and ttyGS0 (USB gadget).
- Detector container: host network, non-root user `edgedet`, read-only root filesystem, all capabilities dropped.
- Registry credentials: `~/.docker/config.json` (mode 600) holds a token with `write:packages`.
