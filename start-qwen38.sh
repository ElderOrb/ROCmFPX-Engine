#!/usr/bin/env bash
# Launch Qwen3.8-Flash-Next (512x56B) in ROCmFPX-Engine (native pre-swizzled .safetensors + DFlash2 / MTP).
# Usage:
#   ./start-qwen38.sh                  # Default: HYBRID-I4-E8 + Hybrid (DFlash2 B=8 + N-gram) + Web Dashboard
#   ./start-qwen38.sh --q2             # Use ultra-compact pure 2.25-bit Q2_0_ROCME8.safetensors
#   ./start-qwen38.sh --dflash2        # Pure Real DFlash2 block-diffusion drafter (B=8)
#   ./start-qwen38.sh --mtp            # Use blk.48 MTP neural drafter (Q4_0_ROCMI4 .safetensors)
#   ./start-qwen38.sh --none           # Plain autoregressive decode
#   ./start-qwen38.sh --tp-split 62,38 # Override automatic VRAM-balanced asymmetric TP MoE split
#   ./start-qwen38.sh --no-webui       # Disable alpha Web Dashboard (headless OpenAI /v1 API only)
#   ./start-qwen38.sh --lan            # Bind 0.0.0.0 (LAN + Tailscale only by default)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ROCMFPX_BIN:-}" ]]; then
    BIN="${ROCMFPX_BIN}"
elif [[ -x "${SCRIPT_DIR}/build/rocmfpx-engine" ]]; then
    BIN="${SCRIPT_DIR}/build/rocmfpx-engine"
elif [[ -x "/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine" ]]; then
    BIN="/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
else
    BIN="/run/media/${USER:-$(id -un)}/Storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
fi

if [[ -n "${ROCMFPX_QWEN38_DIR:-}" ]]; then
    BASE_DIR="${ROCMFPX_QWEN38_DIR}"
elif [[ -d "/mnt/storage/qwen3.8-flash-next" ]]; then
    BASE_DIR="/mnt/storage/qwen3.8-flash-next"
else
    BASE_DIR="/run/media/${USER:-$(id -un)}/Storage/qwen3.8-flash-next"
fi

MODEL_DIR="${ROCMFPX_MODEL_DIR:-${BASE_DIR}/safetensors}"
MODEL="${ROCMFPX_MODEL:-${MODEL_DIR}/Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors}"
DFLASH2_DIR="${ROCMFPX_DFLASH2_DIR:-${BASE_DIR}/DFlash2}"
MTP_MODEL="${ROCMFPX_MTP_MODEL:-${MODEL_DIR}/mtp-Qwen3.8-Flash-Next-Q4_0_ROCMI4.safetensors}"

DEVICES="${ROCMFPX_DEVICES:-1,0}"
TP_SPLIT="${ROCMFPX_TP_SPLIT:-auto}"
HOST="${ROCMFPX_HOST:-127.0.0.1}"
PORT="${ROCMFPX_PORT:-8095}"
CTX="${ROCMFPX_CTX:-65536}"
KV_TYPE="${ROCMFPX_KV_TYPE:-q8_0}"
BATCH="${ROCMFPX_BATCH:-1024}"
SSD_CACHE_MB="${ROCMFPX_SSD_CACHE_MB:-6144}"
SPEC="hybrid"
DRAFT_ARGS=(-md "${DFLASH2_DIR}")
SPEC_EXTRA=(--block-size 8)
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hybrid-i4-e8)
            MODEL="${MODEL_DIR}/Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors"; shift ;;
        --q2)
            MODEL="${MODEL_DIR}/Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors"; shift ;;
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
        --no-webui|--no-dashboard)
            EXTRA_SERVER_ARGS+=(--no-webui); shift ;;
        --host)
            HOST="$2"; shift 2 ;;
        --port)
            PORT="$2"; shift 2 ;;
        --devices)
            DEVICES="$2"; shift 2 ;;
        --tp-split)
            TP_SPLIT="$2"; shift 2 ;;
        --ctx)
            CTX="$2"; shift 2 ;;
        --kv-type)
            KV_TYPE="$2"; shift 2 ;;
        --batch)
            BATCH="$2"; shift 2 ;;
        --ssd-cache-mb)
            SSD_CACHE_MB="$2"; shift 2 ;;
        --block-size)
            SPEC_EXTRA=(--block-size "$2"); shift 2 ;;
        --draft-len)
            SPEC_EXTRA=(--draft-len "$2"); shift 2 ;;
        *)
            echo "Usage: $0 [--hybrid-i4-e8|--q2] [--dflash2|--hybrid|--mtp|--none] [--lan] [--no-webui] [--devices 1,0] [--tp-split auto] [--ctx 65536] [--ssd-cache-mb 6144] [--port 8095]" >&2
            exit 1 ;;
    esac
done

exec "${BIN}" \
    -m "${MODEL}" \
    "${DRAFT_ARGS[@]}" \
    --devices "${DEVICES}" \
    --tp-split "${TP_SPLIT}" \
    --ctx "${CTX}" \
    --kv-type "${KV_TYPE}" \
    --batch "${BATCH}" \
    --ssd-cache-mb "${SSD_CACHE_MB}" \
    --spec "${SPEC}" \
    "${SPEC_EXTRA[@]}" \
    --server \
    "${EXTRA_SERVER_ARGS[@]}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-dir "${MODEL_DIR}" \
    --alias qwen3.8-flash-next-rocmfpx
