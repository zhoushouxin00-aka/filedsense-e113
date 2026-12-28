#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! ${1:-} =~ ^(nc|c)$ || ! ${2:-} =~ ^[a-z0-9][a-z0-9-]*$ ||
      ( $# -eq 3 && ${3:-} != --predecessor ) ]]; then
    printf 'Usage: %s {nc|c} <new-capture-name> [--predecessor]\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${FIELDSENSE_WORKSPACE:-"$(dirname -- "$root")"}
phase=$1
name=$2
read -r kernel_mode < "$root/configs/kernels-$phase.mode"
if [[ ${3:-} == --predecessor ]]; then
    kernel_mode=${kernel_mode%+*}
fi
export FIELDSENSE_E113_KERNEL_MODE=$kernel_mode
export FIELDSENSE_E113_PEAK_WINDOW=26:45
export FIELDSENSE_TRACE_RANK=0
default_exp_root="$workspace/mlip/experiments/fieldsense"
if [[ -d "$default_exp_root/fieldsense-balance-20261202/long-balance/runs" ]]; then
    default_ref_root="$default_exp_root/fieldsense-balance-20261202/long-balance/runs"
else
    default_ref_root="$workspace/fieldsense-balance-20261202/long-balance/runs"
fi
export FIELDSENSE_E113_REFERENCE_ROOT=${FIELDSENSE_E113_REFERENCE_ROOT:-"$default_ref_root"}

variant=recommended
trial=trial-016-nc8-expanded-slot
if [[ $phase == c ]]; then
    variant=recommended-gc
    trial=trial-017-c8-whole-w1-history
    if [[ -f "$default_exp_root/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt" ]]; then
        default_c_parent="$default_exp_root/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"
    else
        default_c_parent="$workspace/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"
    fi
    export FIELDSENSE_E113_C_PARENT=${FIELDSENSE_E113_C_PARENT:-"$default_c_parent"}
fi

for rank in {0..7}; do
    reference="$FIELDSENSE_E113_REFERENCE_ROOT/$trial/8-$phase/steps-rank-$rank.jsonl"
    if [[ ! -r $reference ]]; then
        printf 'Missing reference input: %s\n' "$reference" >&2
        exit 1
    fi
done

python_bin=${FIELDSENSE_E113_PYTHON:-python3}
"$python_bin" -B "$root/build-kernels.py" "$phase" --check
exec bash "$root/other-optimization/run8.sh" "$phase" "$variant" "$name" 6 79 cupti
