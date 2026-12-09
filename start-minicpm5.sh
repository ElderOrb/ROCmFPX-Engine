#!/usr/bin/env bash
# Launch MiniCPM5-15B-A2.5B in our dedicated ROCmFPX native engine on 2x R9700 TP (512K native ctx).
# Usage:
#   ./start-minicpm5.sh            # Near-lossless Q4_T_ROCMFPX (PPL 11.22 vs BF16 10.94, 7.62 GiB)
#   ./start-minicpm5.sh --fast     # Maximum-speed Q4_0_ROCMI4 (202 tok/s decode, 8030 tok/s prefill, 7.52 GiB)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ROCMFPX_BIN:-}" ]]; then
    BIN="${ROCMFPX_BIN}"
elif [[ -x "${SCRIPT_DIR}/build/rocmfpx-engine" ]]; then
    BIN="${SCRIPT_DIR}/build/rocmfpx-engine"
else
    BIN="/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
fi
MODEL_DIR="${ROCMFPX_MODEL_DIR:-/mnt/storage/minicpm5-15b-a2.5b/quants}"
MODEL="${ROCMFPX_MODEL:-${MODEL_DIR}/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf}"
ALIAS="minicpm5-15b-a2.5b-rocmfpx"
PORT="${ROCMFPX_PORT:-8095}"
CTX="${ROCMFPX_CTX:-524288}"
DEVICES="${ROCMFPX_DEVICES:-0,1}"

if [[ "${1:-}" == "--fast" ]]; then
    MODEL="${MODEL_DIR}/MiniCPM5-15B-A2.5B-Q4_0_ROCMI4.gguf"
    ALIAS="minicpm5-15b-a2.5b-rocmi4"
    shift
fi

exec "$BIN" \
    -m "$MODEL" \
    --devices "$DEVICES" \
    --ctx "$CTX" \
    --batch 2048 \
    --spec none \
    --server \
    --host 127.0.0.1 \
    --port "$PORT" \
    --alias "$ALIAS" \
    "$@"
