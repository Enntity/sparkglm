#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Prints this host's active addressed RDMA ports: device, interface, CIDR, and
# optional PCI bus:dev.fn slot (so two PCIe domains of one ConnectX-7 cable are
# recognized as dual rails of a single physical link).
for dev in /sys/class/infiniband/*; do
  [[ -f $dev/ports/1/state ]] || continue
  grep -qs ACTIVE "$dev/ports/1/state" || continue
  slot=""
  if [[ -e $dev/device ]]; then
    pci=$(basename "$(readlink -f "$dev/device")")
    [[ $pci == *:* ]] && slot=${pci#*:}
  fi
  for net in "$dev"/device/net/*; do
    [[ -e $net ]] || continue
    while read -r cidr; do
      if [[ -n $cidr ]]; then
        if [[ -n $slot ]]; then
          printf '%s %s %s %s\n' "${dev##*/}" "${net##*/}" "$cidr" "$slot"
        else
          printf '%s %s %s\n' "${dev##*/}" "${net##*/}" "$cidr"
        fi
      fi
    done < <(ip -4 -o addr show dev "${net##*/}" | awk '{print $4}')
  done
done
exit 0
