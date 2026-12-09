#!/usr/bin/env bash
# Launch Qwen3.8-Flash-Next (512x56B) in ROCmFPX-Engine (native pre-swizzled .safetensors + DFlash2 / MTP).
# Usage:
#   ./start-qwen38.sh                  # Default: Hybrid (Real DFlash2 B=8 + N-gram) + Web Dashboard
#   ./start-qwen38.sh --dflash2        # Pure Real DFlash2 block-diffusion drafter (B=8)
#   ./start-qwen38.sh --mtp            # Use blk.48 MTP neural drafter (Q4_0_ROCMI4 .safetensors)
#   ./start-qwen38.sh --none           # Plain autoregressive decode
#   ./start-qwen38.sh --lan            # Bind 0.0.0.0 so LAN machines can open the Web Dashboard
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ROCMFPX_BIN:-}" ]]; then
    BIN="${ROCMFPX_BIN}"
elif [[ -x "${SCRIPT_DIR}/build/rocmfpx-engine" ]]; then
    BIN="${SCRIPT_DIR}/build/rocmfpx-engine"
else
    BIN="/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
fi

BASE_DIR="${ROCMFPX_QWEN38_DIR:-/mnt/storage/qwen3.8-flash-next}"
MODEL_DIR="${ROCMFPX_MODEL_DIR:-${BASE_DIR}/safetensors}"
MODEL="${ROCMFPX_MODEL:-${MODEL_DIR}/Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors}"
DFLASH2_DIR="${ROCMFPX_DFLASH2_DIR:-${BASE_DIR}/DFlash2}"
MTP_MODEL="${ROCMFPX_MTP_MODEL:-${MODEL_DIR}/mtp-Qwen3.8-Flash-Next-Q4_0_ROCMI4.safetensors}"

DEVICES="${ROCMFPX_DEVICES:-1,0}"
HOST="${ROCMFPX_HOST:-127.0.0.1}"
PORT="${ROCMFPX_PORT:-8095}"
CTX="${ROCMFPX_CTX:-32768}"
KV_TYPE="${ROCMFPX_KV_TYPE:-q8_0}"
BATCH="${ROCMFPX_BATCH:-1024}"
SPEC="hybrid"
DRAFT_ARGS=(-md "${DFLASH2_DIR}")
SPEC_EXTRA=(--block-size 8)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dflash2)
            SPEC="dflash2"
            DRAFT_ARGS=(-md "${DFLASH2_DIR}")
            SPEC_EXTRA=(--block-size 8)
            shift ;;
        --hybrid)
            SPEC="hybrid"
            DRAFT_ARGS=(-md "${DFLASH2_DIR}")
            SPEC_EXTRA=(--block-size 8)
            shift ;;
        --mtp)
            SPEC="mtp-greedy"
            DRAFT_ARGS=(-md "${MTP_MODEL}")
            SPEC_EXTRA=(--draft-len 4)
            shift ;;
        --none)
            SPEC="none"
            DRAFT_ARGS=()
            SPEC_EXTRA=()
            shift ;;
        --lan)
            HOST="0.0.0.0"; shift ;;
        --host)
            HOST="$2"; shift 2 ;;
        --port)
            PORT="$2"; shift 2 ;;
        --devices)
            DEVICES="$2"; shift 2 ;;
        --ctx)
            CTX="$2"; shift 2 ;;
        --kv-type)
            KV_TYPE="$2"; shift 2 ;;
        --batch)
            BATCH="$2"; shift 2 ;;
        --block-size)
            SPEC_EXTRA=(--block-size "$2"); shift 2 ;;
        --draft-len)
            SPEC_EXTRA=(--draft-len "$2"); shift 2 ;;
        *)
            echo "Usage: $0 [--dflash2|--hybrid|--mtp|--none] [--lan] [--devices 1,0] [--ctx 32768] [--port 8095]" >&2
            exit 1 ;;
    esac
done

exec "${BIN}" \
    -m "${MODEL}" \
    "${DRAFT_ARGS[@]}" \
    --devices "${DEVICES}" \
    --ctx "${CTX}" \
    --kv-type "${KV_TYPE}" \
    --batch "${BATCH}" \
    --spec "${SPEC}" \
    "${SPEC_EXTRA[@]}" \
    --server \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-dir "${MODEL_DIR}" \
    --alias qwen3.8-flash-next-rocmfpx
