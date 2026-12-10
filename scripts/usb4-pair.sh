#!/usr/bin/env bash
# Copyright (c) ROCmFPX-Engine contributors. MIT License.
# 2-Node Dual-USB4 Pair Launcher: starts headless Rank 1 worker over SSH and Rank 0 coordinator locally.
set -euo pipefail

PEER_SSH=""
MASTER_ADDR=""
USB4_SPEC="auto"
MODEL_PATH=""
PEER_MODEL_PATH=""
LOCAL_ENGINE=""
PEER_ENGINE=""
LOCAL_DEV="0"
PEER_DEV="0"
SYNC_FLAG=""
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./scripts/usb4-pair.sh --peer <user@host> --master <rank0_ip:port> -m <model_path> [options] [-- <extra rocmfpx-engine flags>]

Options:
  --peer <user@host>       SSH target for Node 1 (Worker)
  --master <ip:port>       Reachable IP:port of Node 0 (e.g. 192.168.1.10:29500 or 10.250.0.1:29500)
  -m <path>                Model file (.safetensors or .gguf) on Node 0
  --peer-model <path>      Model file path on Node 1 (defaults to same path as -m)
  --usb4 <spec>            USB4 transport: auto | /dev/tbstream0,... | tcp:4 | ip0:p0,ip1:p1 (default: auto)
  --sync                   Stream missing model file over USB4 from Node 0 -> Node 1 on startup (--usb4-sync)
  --local-dev <idx>        GPU index on Node 0 (default: 0)
  --peer-dev <idx>         GPU index on Node 1 (default: 0)
  --engine <path>          Path to rocmfpx-engine binary on Node 0 (default: ./build/rocmfpx-engine)
  --peer-engine <path>     Path to rocmfpx-engine binary on Node 1 (defaults to same path as --engine)
  -- <args...>             Extra flags forwarded to Node 0 (e.g. --server --host 0.0.0.0 --port 8095 --spec dflash2 -md ...)

Example:
  ./scripts/usb4-pair.sh --peer user@node1 --master 192.168.1.10:29500 \
      -m /models/Qwen4-35B-A3B-Q4_T_ROCMFPX.safetensors --usb4 auto --sync \
      -- --server --host 0.0.0.0 --port 8095
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ENGINE="${SCRIPT_DIR}/../build/rocmfpx-engine"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --peer)        PEER_SSH="${2:?}"; shift 2 ;;
        --master)      MASTER_ADDR="${2:?}"; shift 2 ;;
        -m)            MODEL_PATH="${2:?}"; shift 2 ;;
        --peer-model)  PEER_MODEL_PATH="${2:?}"; shift 2 ;;
        --usb4)        USB4_SPEC="${2:?}"; shift 2 ;;
        --sync)        SYNC_FLAG="--usb4-sync"; shift ;;
        --local-dev)   LOCAL_DEV="${2:?}"; shift 2 ;;
        --peer-dev)    PEER_DEV="${2:?}"; shift 2 ;;
        --engine)      LOCAL_ENGINE="${2:?}"; shift 2 ;;
        --peer-engine) PEER_ENGINE="${2:?}"; shift 2 ;;
        --)            shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)     usage; exit 0 ;;
        *)             EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${PEER_SSH}" || -z "${MASTER_ADDR}" || -z "${MODEL_PATH}" ]]; then
    usage
    exit 1
fi

[[ -z "${PEER_MODEL_PATH}" ]] && PEER_MODEL_PATH="${MODEL_PATH}"
[[ -z "${PEER_ENGINE}" ]]     && PEER_ENGINE="${LOCAL_ENGINE}"

# Forward --usb4-f32 and --usb4-ring-mb to worker too if present in EXTRA_ARGS.
PEER_EXTRA=()
for ((i = 0; i < ${#EXTRA_ARGS[@]}; ++i)); do
    arg="${EXTRA_ARGS[$i]}"
    if [[ "${arg}" == "--usb4-f32" ]]; then
        PEER_EXTRA+=("--usb4-f32")
    elif [[ "${arg}" == "--usb4-ring-mb" && $((i + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
        PEER_EXTRA+=("--usb4-ring-mb" "${EXTRA_ARGS[$((i + 1))]}")
    elif [[ "${arg}" == "--batch" && $((i + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
        PEER_EXTRA+=("--batch" "${EXTRA_ARGS[$((i + 1))]}")
    fi
done

echo "[usb4-pair] Starting Node 1 worker on ${PEER_SSH} (GPU ${PEER_DEV}, transport=${USB4_SPEC})..."
ssh -o BatchMode=yes "${PEER_SSH}" \
    "exec '${PEER_ENGINE}' -m '${PEER_MODEL_PATH}' --devices '${PEER_DEV}' --worker --dist-master '${MASTER_ADDR}' --usb4 '${USB4_SPEC}' ${SYNC_FLAG} ${PEER_EXTRA[*]:-}" \
    2>&1 | sed -u 's/^/[node1] /' &
SSH_PID=$!

cleanup() {
    if kill -0 "${SSH_PID}" 2>/dev/null; then
        kill "${SSH_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

sleep 0.5
echo "[usb4-pair] Starting Node 0 coordinator locally (GPU ${LOCAL_DEV}, master=${MASTER_ADDR})..."
"${LOCAL_ENGINE}" -m "${MODEL_PATH}" --devices "${LOCAL_DEV}" \
    --dist-rank 0 --dist-world 2 --dist-master "${MASTER_ADDR}" --usb4 "${USB4_SPEC}" \
    ${SYNC_FLAG} "${EXTRA_ARGS[@]}"
RC=$?

wait "${SSH_PID}" 2>/dev/null || true
exit "${RC}"
