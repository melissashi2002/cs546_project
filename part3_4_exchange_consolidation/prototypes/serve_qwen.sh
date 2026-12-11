#!/usr/bin/env bash
# Run from a GPU terminal. Ctrl+C releases the GPU. No automatic downloads.
set -euo pipefail
revision=b968826d9c46dd6066d109eabc6255188de91218
hub="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
weights="${QWEN_MODEL_PATH:-${hub}/models--Qwen--Qwen3-8B/snapshots/${revision}}"
if [[ ! -r "${weights}/config.json" ]]; then
    printf '%s\n' "Set QWEN_MODEL_PATH to a local Qwen3-8B snapshot directory." >&2
    exit 1
fi
if [[ -n "${VLLM_BIN:-}" ]]; then
    server="${VLLM_BIN}"
elif command -v vllm >/dev/null 2>&1; then
    server="$(command -v vllm)"
else
    server="${HOME}/.venv/bin/vllm"
fi
if [[ ! -x "${server}" ]]; then
    printf '%s\n' "Set VLLM_BIN to the vllm executable in a GPU-enabled environment." >&2
    exit 1
fi
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec "${server}" serve "${weights}" --served-model-name Qwen/Qwen3-8B \
  --host 127.0.0.1 --port "${QWEN_PORT:-8000}" --dtype bfloat16 \
  --max-model-len 32768 --max-num-seqs "${QWEN_MAX_SEQS:-4}" \
  --gpu-memory-utilization "${QWEN_GPU_MEMORY_UTILIZATION:-0.58}" --enforce-eager
