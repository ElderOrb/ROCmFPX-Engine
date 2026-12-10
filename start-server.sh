#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ROCMFPX_BIN:-}" ]]; then
    BIN="${ROCMFPX_BIN}"
elif [[ -x "${SCRIPT_DIR}/build/rocmfpx-engine" ]]; then
    BIN="${SCRIPT_DIR}/build/rocmfpx-engine"
else
    BIN="/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
fi
MODEL_DIR="${ROCMFPX_MODEL_DIR:-/mnt/storage/qwen4-35b-a3b/quants}"

# Defaults: Dual R9700 TP (0,1) + full 1,048,576 (1M) native context + Q8_0 KV + MTP K=5!
MODEL="${MODEL_DIR}/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf"
DRAFT_ARGS=()
DEVICES="0,1"
PORT="8095"
CTX="native"
KV_TYPE="q8_0"
BATCH="4096"
SPEC="mtp-greedy"
SPEC_EXTRA=(--draft-len 5)
HOST="127.0.0.1"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --q4t)
            MODEL="${MODEL_DIR}/Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.gguf"
            DRAFT_ARGS=(-md "${MODEL_DIR}/mtp-Qwen4-35B-A3B-Q4_0_ROCMI4.gguf")
            shift
            ;;
        --q3t)
            MODEL="${MODEL_DIR}/Qwen4-35B-A3B-Q3_T_ROCMFPX-ldlq-had256.gguf"
            DRAFT_ARGS=(-md "${MODEL_DIR}/mtp-Qwen4-35B-A3B-Q4_0_ROCMI4.gguf")
            shift
            ;;
        --single)
            DEVICES="0"
            shift
            ;;
        --dual)
            DEVICES="0,1"
            shift
            ;;
        --dflash2)
            SPEC="dflash2"
            SPEC_EXTRA=(--block-size 15)
            shift
            ;;
        --f16-kv)
            KV_TYPE="f16"
            shift
            ;;
        --kv-type)
            KV_TYPE="$2"; shift 2 ;;
        --devices)
            DEVICES="$2"; shift 2 ;;
        --port)
            PORT="$2"; shift 2 ;;
        --ctx)
            CTX="$2"; shift 2 ;;
        --batch)
            BATCH="$2"; shift 2 ;;
        --draft-len)
            SPEC_EXTRA=(--draft-len "$2"); shift 2 ;;
        --lan)
            HOST="0.0.0.0"; shift ;;
        --no-webui|--no-dashboard)
            EXTRA_SERVER_ARGS+=(--no-webui); shift ;;
        *)
            echo "Usage: $0 [--q4t|--q3t] [--dual|--single] [--dflash2] [--lan] [--no-webui] [--ctx native|262144|...] [--kv-type q8_0|f16] [--port 8095]" >&2
            exit 1
            ;;
    esac
done

exec "${BIN}" \
    -m "${MODEL}" \
    "${DRAFT_ARGS[@]}" \
    --devices "${DEVICES}" \
    --ctx "${CTX}" \
    --kv-type "${KV_TYPE}" \
    --spec "${SPEC}" \
    "${SPEC_EXTRA[@]}" \
    --batch "${BATCH}" \
    --server \
    "${EXTRA_SERVER_ARGS[@]}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --alias qwen4-35b-a3b-rocmfpx
