#!/usr/bin/env bash
# Copyright (c) ROCmFPX-Engine contributors. MIT License.
# Configure Dual-USB4 / Thunderbolt 4 links for 2-node distributed ROCmFPX-Engine TP=2:
#   Mode 1 (default, Linux 7.2+ mainline): sets up thunderbolt_stream (/dev/tbstream0..3)
#   Mode 2 (--net, Linux 6.x fallback):    configures thunderbolt0/thunderbolt1 IPv4 P2P links
set -euo pipefail

MODE="tbstream"
STREAMS_PER_LINK=2
RING_BUF_KB=2048
DEV_GROUP="render"
INSTALL_SERVICE=0
NODE_ROLE=""

usage() {
    cat <<'EOF'
Usage: sudo ./scripts/usb4-setup.sh [options]

Options:
  --tbstream             Configure Linux 7.2+ thunderbolt_stream /dev/tbstream* (default)
  --streams <1|2>        Stream channels per USB4 cable (default: 2 -> 4 channels on 2 cables)
  --group <name>         Group granted rw access to /dev/tbstream* (default: render)
  --install-service      Install a systemd unit to re-apply configfs stream setup on boot
  --net <node0|node1>    Fallback for Linux 6.x kernels: assign static IPs to thunderbolt0/1
                         (node0: 10.250.0.1 & 10.250.1.1, node1: 10.250.0.2 & 10.250.1.2)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tbstream)        MODE="tbstream"; shift ;;
        --streams)         STREAMS_PER_LINK="${2:?}"; shift 2 ;;
        --group)           DEV_GROUP="${2:?}"; shift 2 ;;
        --install-service) INSTALL_SERVICE=1; shift ;;
        --net)             MODE="net"; NODE_ROLE="${2:?}"; shift 2 ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root (sudo $0 ...)." >&2
    exit 1
fi

setup_tbstream() {
    echo "[usb4-setup] Configuring mainline Linux thunderbolt_stream (${STREAMS_PER_LINK} channels/cable)..."

    if ! modprobe thunderbolt_stream 2>/dev/null; then
        echo "[usb4-setup] ERROR: 'thunderbolt_stream' kernel module not found." >&2
        echo "  This driver requires Linux 7.2+ with CONFIG_USB4_STREAM=m and CONFIG_USB4_CONFIGFS=y." >&2
        echo "  On Linux 6.x kernels, run: sudo $0 --net node0   (and --net node1 on peer)" >&2
        exit 1
    fi

    if ! mountpoint -q /sys/kernel/config; then
        mount -t configfs none /sys/kernel/config
    fi

    local cfg_root="/sys/kernel/config/thunderbolt/stream"
    if [[ ! -d "${cfg_root}" ]]; then
        echo "[usb4-setup] ERROR: ${cfg_root} not found (is CONFIG_USB4_CONFIGFS enabled?)." >&2
        exit 1
    fi

    # Discover connected USB4/Thunderbolt peer domains from sysfs (entries with xdomain / unique_id).
    local peers=()
    for d in /sys/bus/thunderbolt/devices/*; do
        [[ -d "${d}" ]] || continue
        local base
        base="$(basename "${d}")"
        if [[ "${base}" == *-* && -f "${d}/unique_id" && -f "${d}/device_name" ]]; then
            # Host-to-host XDomain peer link
            if [[ -f "${d}/authorized" || -d "${d}/xdomain" || "${base}" =~ ^[0-9]+-[0-9]+$ ]]; then
                if [[ -f "${d}/xdomain" || -e "${d}/uevent" ]] && grep -q "DEVTYPE=thunderbolt_xdomain" "${d}/uevent" 2>/dev/null; then
                    peers+=("${base}")
                fi
            fi
        fi
    done

    if [[ ${#peers[@]} -eq 0 ]]; then
        echo "[usb4-setup] WARNING: No connected USB4 host-to-host XDomain links detected yet."
        echo "  Plug 1 or 2 USB4/TB4 cables directly between both machines and re-run this script."
        exit 1
    fi

    echo "[usb4-setup] Detected ${#peers[@]} USB4 peer link(s): ${peers[*]}"
    for peer in "${peers[@]}"; do
        local pdir="${cfg_root}/${peer}"
        mkdir -p "${pdir}"
        for ((s = 0; s < STREAMS_PER_LINK; ++s)); do
            local sdir="${pdir}/data${s}"
            mkdir -p "${sdir}"
            if [[ -w "${sdir}/ring_size" ]]; then
                echo "${RING_BUF_KB}" > "${sdir}/ring_size" 2>/dev/null || true
            fi
            if [[ -w "${sdir}/enable" ]]; then
                echo 1 > "${sdir}/enable" 2>/dev/null || true
            fi
        done
    done

    # Set permissions so non-root users in DEV_GROUP (e.g. render/video) can open /dev/tbstream*.
    sleep 0.3
    local found_devs=()
    for dev in /dev/tbstream*; do
        [[ -e "${dev}" ]] || continue
        found_devs+=("${dev}")
        if getent group "${DEV_GROUP}" >/dev/null 2>&1; then
            chgrp "${DEV_GROUP}" "${dev}"
            chmod 0660 "${dev}"
        else
            chmod 0666 "${dev}"
        fi
    done

    if [[ ${#found_devs[@]} -eq 0 ]]; then
        echo "[usb4-setup] WARNING: Stream endpoints created in configfs, but no /dev/tbstream* nodes appeared yet."
        echo "  Ensure the peer machine also ran usb4-setup.sh."
    else
        echo "[usb4-setup] Ready! Active USB4 stream devices (${#found_devs[@]}):"
        ls -l "${found_devs[@]}"
    fi

    if [[ "${INSTALL_SERVICE}" -eq 1 ]]; then
        local self_path
        self_path="$(readlink -f "$0")"
        cat >/etc/systemd/system/rocmfpx-usb4.service <<EOF
[Unit]
Description=ROCmFPX-Engine Dual-USB4 thunderbolt_stream setup
After=multi-user.target

[Service]
Type=oneshot
ExecStart=${self_path} --tbstream --streams ${STREAMS_PER_LINK} --group ${DEV_GROUP}
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
        systemctl daemon-reload
        systemctl enable rocmfpx-usb4.service
        echo "[usb4-setup] Installed & enabled rocmfpx-usb4.service"
    fi
}

setup_usb4_net() {
    if [[ "${NODE_ROLE}" != "node0" && "${NODE_ROLE}" != "node1" ]]; then
        echo "ERROR: --net expects 'node0' or 'node1'" >&2
        exit 1
    fi
    modprobe thunderbolt_net 2>/dev/null || true
    local suffix="1"
    [[ "${NODE_ROLE}" == "node1" ]] && suffix="2"

    local ifaces=()
    for nic in /sys/class/net/thunderbolt*; do
        [[ -d "${nic}" ]] || continue
        ifaces+=("$(basename "${nic}")")
    done
    if [[ ${#ifaces[@]} -eq 0 ]]; then
        echo "[usb4-setup] ERROR: No thunderbolt* network interfaces found. Connect USB4 cables first." >&2
        exit 1
    fi

    echo "[usb4-setup] Configuring ${#ifaces[@]} USB4 IP-over-Thunderbolt interface(s) for ${NODE_ROLE}:"
    local idx=0
    for nic in "${ifaces[@]}"; do
        local ip_addr="10.250.${idx}.${suffix}/30"
        ip link set dev "${nic}" up
        ip link set dev "${nic}" mtu 65520 2>/dev/null || ip link set dev "${nic}" mtu 9000 2>/dev/null || true
        ip addr flush dev "${nic}"
        ip addr add "${ip_addr}" dev "${nic}"
        echo "  ${nic} -> ${ip_addr}"
        idx=$((idx + 1))
    done

    # Raise socket buffer limits for multi-Gbps USB4 TCP striping.
    sysctl -qw net.core.rmem_max=67108864 net.core.wmem_max=67108864 \
               net.ipv4.tcp_rmem="4096 1048576 67108864" \
               net.ipv4.tcp_wmem="4096 1048576 67108864" 2>/dev/null || true

    echo ""
    echo "[usb4-setup] Example ROCmFPX-Engine launch (Linux 6.x Dual-USB4 TCP mode):"
    if [[ ${#ifaces[@]} -ge 2 ]]; then
        echo "  Node 0: ./build/rocmfpx-engine -m model.safetensors --dist-rank 0 --dist-master 10.250.0.1:29500 --usb4 10.250.0.1:29600,10.250.1.1:29600 --server"
        echo "  Node 1: ./build/rocmfpx-engine -m model.safetensors --worker --dist-master 10.250.0.1:29500 --usb4 10.250.0.1:29600,10.250.1.1:29600"
    else
        echo "  Node 0: ./build/rocmfpx-engine -m model.safetensors --dist-rank 0 --dist-master 10.250.0.1:29500 --usb4 tcp:4 --server"
        echo "  Node 1: ./build/rocmfpx-engine -m model.safetensors --worker --dist-master 10.250.0.1:29500 --usb4 tcp:4"
    fi
}

if [[ "${MODE}" == "tbstream" ]]; then
    setup_tbstream
else
    setup_usb4_net
fi
