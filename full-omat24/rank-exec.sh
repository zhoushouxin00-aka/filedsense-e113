#!/usr/bin/env bash
set -euo pipefail

IFS=, read -ra cpu_ranges <<< "$E113_CPUSETS"
[[ $WORLD_SIZE == 8 && $RANK == "$LOCAL_RANK" && ${#cpu_ranges[@]} == 8 ]]
exec taskset --cpu-list "${cpu_ranges[LOCAL_RANK]}" "$@"
