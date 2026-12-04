#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! ${1:-} =~ ^(nc|c)$ || ! ${2:-} =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    printf 'Usage: %s {nc|c} <new-capture-name>\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${FIELDSENSE_WORKSPACE:-"$(dirname -- "$root")"}
phase=$1

export FIELDSENSE_E113_REFERENCE_ROOT=${FIELDSENSE_E113_REFERENCE_ROOT:-"$workspace/fieldsense-balance-20261202/long-balance/runs"}
export FIELDSENSE_TRACE_RANK=0
unset FIELDSENSE_E113_KERNEL_MODE FIELDSENSE_E113_PEAK_WINDOW

if [[ $phase == nc ]]; then
    trial=trial-016-nc8-expanded-slot
else
    trial=trial-017-c8-whole-w1-history
    export FIELDSENSE_E113_C_PARENT=${FIELDSENSE_E113_C_PARENT:-"$workspace/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"}
    extension="$root/other-optimization/build-reverse-norm-v211/e113_reverse_norm_exact.so"
    if [[ ! -r $extension ]]; then
        printf 'C requires %s. See the build command in docs/reproduce.md.\n' "$extension" >&2
        exit 1
    fi
fi

for rank in {0..7}; do
    reference="$FIELDSENSE_E113_REFERENCE_ROOT/$trial/8-$phase/steps-rank-$rank.jsonl"
    if [[ ! -r $reference ]]; then
        printf 'Missing reference input: %s\n' "$reference" >&2
        exit 1
    fi
done

exec bash "$root/other-optimization/run8.sh" "$phase" recommended "$2" 6 79 nsys
