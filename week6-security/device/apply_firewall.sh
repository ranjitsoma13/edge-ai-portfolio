#!/usr/bin/env bash
# Host firewall with a dead-man switch (week 6). Rules: edge-firewall.rules.
#   apply_firewall.sh            load the rules; they are removed automatically after 120 s
#   apply_firewall.sh --confirm  (run from a NEW ssh session, which proves SSH still works)
#                                keep them, and load them at boot (edge-firewall.service)
#   apply_firewall.sh --remove   take the rules out
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rules=${RULES:-$here/edge-firewall.rules}

render() {  # $1 = 4 or 6: fill in the family-specific lines
  if [[ $1 == 4 ]]; then sed -e 's/@ICMP@/icmp/' -e 's|@DHCP@|-A EDGE-INPUT -p udp --sport 67 --dport 68 -j ACCEPT|' "$rules"
  else sed -e 's/@ICMP@/ipv6-icmp/' -e 's|@DHCP@|-A EDGE-INPUT -p udp -s fe80::/10 --sport 547 --dport 546 -j ACCEPT|' "$rules"; fi
}
load() {
  for v in 4 6; do
    ipt=iptables; [[ $v == 6 ]] && ipt=ip6tables
    render $v | $ipt-restore --noflush
    $ipt -C INPUT -j EDGE-INPUT 2>/dev/null || $ipt -I INPUT 1 -j EDGE-INPUT
  done
}
remove() {
  for ipt in iptables ip6tables; do
    while $ipt -D INPUT -j EDGE-INPUT 2>/dev/null; do :; done
    $ipt -F EDGE-INPUT 2>/dev/null || true
    $ipt -X EDGE-INPUT 2>/dev/null || true
  done
}

case ${1:-} in
  --load) load ;;      # used by edge-firewall.service (runs as root)
  --remove-now) remove ;;
  --remove)
    sudo "$0" --remove-now; sudo systemctl disable edge-firewall.service 2>/dev/null || true
    echo "firewall removed" ;;
  --confirm)
    sudo systemctl stop edge-fw-revert.timer 2>/dev/null || true
    sudo install -d /opt/edge-fw
    sudo install -m 755 "$0" /opt/edge-fw/apply_firewall.sh
    sudo install -m 644 "$rules" /opt/edge-fw/edge-firewall.rules
    printf '[Unit]\nDescription=Edge device host firewall (week 6)\nAfter=docker.service\nWants=network-pre.target\n[Service]\nType=oneshot\nRemainAfterExit=yes\nExecStart=/opt/edge-fw/apply_firewall.sh --load\nExecStop=/opt/edge-fw/apply_firewall.sh --remove-now\n[Install]\nWantedBy=multi-user.target\n' \
      | sudo tee /etc/systemd/system/edge-firewall.service >/dev/null
    sudo systemctl daemon-reload && sudo systemctl enable edge-firewall.service
    echo "Confirmed: firewall stays, and loads at boot (edge-firewall.service)." ;;
  "")
    for v in 4 6; do ipt=iptables; [[ $v == 6 ]] && ipt=ip6tables; render $v | sudo $ipt-restore --test --noflush; done
    sudo "$0" --load
    sudo systemctl stop edge-fw-revert.timer 2>/dev/null || true
    sudo systemctl reset-failed edge-fw-revert.service edge-fw-revert.timer 2>/dev/null || true
    sudo systemd-run --unit=edge-fw-revert --on-active=120 "$here/apply_firewall.sh" --remove-now >/dev/null
    echo "Firewall loaded. Within 2 minutes, from a NEW ssh session, run: $0 --confirm"
    echo "Otherwise it is removed automatically." ;;
  *) echo "usage: $0 [--confirm|--remove]" >&2; exit 2 ;;
esac
