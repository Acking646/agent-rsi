#!/usr/bin/env bash
set -euo pipefail

if (($# < 2)); then
  echo "Usage: $0 GPU_INDEX COMMAND [ARG ...]" >&2
  exit 2
fi

gpu_index="$1"
shift
if [[ ! "$gpu_index" =~ ^[0-9]+$ ]]; then
  echo "GPU_INDEX must be a non-negative integer." >&2
  exit 2
fi

min_free_mib="${MIN_FREE_MIB:-60000}"
max_utilization="${MAX_UTILIZATION:-10}"
poll_seconds="${POLL_SECONDS:-60}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for GPU $gpu_index: free>=${min_free_mib}MiB and util<=${max_utilization}%"
while true; do
  row="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"
  free_mib="${row%%,*}"
  utilization="${row##*,}"
  free_mib="${free_mib//[[:space:]]/}"
  utilization="${utilization//[[:space:]]/}"
  if ((free_mib >= min_free_mib && utilization <= max_utilization)); then
    break
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] GPU $gpu_index busy: free=${free_mib}MiB util=${utilization}%"
  sleep "$poll_seconds"
done

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] GPU $gpu_index available; starting: $*"
exec env \
  CUDA_VISIBLE_DEVICES="$gpu_index" \
  TRANSFORMERS_OFFLINE=1 \
  HF_HUB_OFFLINE=1 \
  ALFWORLD_DATA="${ALFWORLD_DATA:-$project_root/alfworld-data}" \
  "$@"
