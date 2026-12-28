#!/usr/bin/env bash
set -euo pipefail

IFS=, read -ra cpu_ranges <<< "$E113_CPUSETS"
[[ $WORLD_SIZE == 8 && $RANK == "$LOCAL_RANK" && ${#cpu_ranges[@]} == 8 ]]
if [[ -n ${NSYS_RANK0_OUT:-} && $LOCAL_RANK == 0 ]]; then
    NSYS_BIN=${FIELDSENSE_NSYS:-nsys}
    exec taskset --cpu-list "${cpu_ranges[LOCAL_RANK]}" \
        "$NSYS_BIN" profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
        --capture-range-end=stop --sample=none --cpuctxsw=none --force-overwrite=true \
        -o "$NSYS_RANK0_OUT" "$@"
fi
exec taskset --cpu-list "${cpu_ranges[LOCAL_RANK]}" "$@"
