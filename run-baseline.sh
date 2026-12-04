#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! ${1:-} =~ ^(nc|c)$ || ! ${2:-} =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    printf 'Usage: %s {nc|c} <new-capture-name>\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=/home/tione/notebook/home/zhoushouxin
phase=$1
runtime=${FIELDSENSE_E113_PYTHON:-/home/tione/notebook/share/checkpoint/pet/maoruicong/operations/p0109/runtime-a02/bin/python}
output="$root/runs/$phase-$2"

# Restore stock DDP and CUDA settings if launched from an optimization shell.
for name in "${!E113_@}" "${!NCCL_@}" "${!TORCH_NCCL_@}"; do
    unset "$name"
done
unset CUDA_DEVICE_MAX_CONNECTIONS FIELDSENSE_E113_KERNEL_MODE
export FIELDSENSE_NSYS=${FIELDSENSE_NSYS:-"$workspace/.local/nvidia/nsight-systems/2026.1.3.425/target-linux-x64/nsys"}
export PYTHONUNBUFFERED=1
export PYTORCH_KERNEL_CACHE_PATH=${PYTORCH_KERNEL_CACHE_PATH:-/tmp/fieldsense-e113-scaling-cache-$(id -u)}

if [[ -e $output || -L $output ]]; then
    printf 'Capture already exists: %s\n' "$output" >&2
    exit 1
fi

args=(--phase "$phase" --gpus 8 --precision fp32 --warmup 6 --steps 8 --backend nsys
      --depth 16 --edge-width 256 --expected-parameters 129664253 --output "$output")
if [[ $phase == nc ]]; then
    runner=capture
    reference=${FIELDSENSE_E113_NC_REFERENCE:-"$workspace/fieldsense-precision-20261125/profiles/fp32/nc/attempt.OaQczLUf/capture"}
    for rank in {0..7}; do
        if [[ ! -r "$reference/steps-rank-$rank.jsonl" ]]; then
            printf 'Missing NC reference input: %s/steps-rank-%s.jsonl\n' "$reference" "$rank" >&2
            exit 1
        fi
    done
    args+=(--baseline-inputs "$reference")
else
    runner=capture-recovery
    parent=${FIELDSENSE_E113_C_PARENT:-"$workspace/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"}
    digest=$(sha256sum < "$parent")
    if [[ ${digest%% *} != 0b98085c71c2c08e47a725ba690aa3ac5f6a1132a679581fc8f7aa40d8e0d615 ]]; then
        printf 'C requires the original NC step-15 EMA checkpoint: %s\n' "$parent" >&2
        exit 1
    fi
    args+=(--c-parent "$parent" --microbatch-size 32)
fi

mkdir -p -- "$PYTORCH_KERNEL_CACHE_PATH"
exec "$runtime" -B "$root/runner/$runner/profile_fieldsense.py" "${args[@]}"
