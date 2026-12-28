#!/usr/bin/env bash
# Source with: world size, phase, row. All factor variables are explicit.
matrix_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
matrix_world=$1
matrix_phase=$2
matrix_row=$3
case "$matrix_world:$matrix_phase" in 8:nc|8:c|16:nc|16:c) ;; *) return 2 ;; esac
case "$matrix_row" in base|balance|comm|other|other-balance|other-comm|other-both) ;; *) return 2 ;; esac

for name in ${!E113_@} ${!NCCL_@} ${!TORCH_NCCL_@}; do
    unset "$name"
done
export E113_LOG_DDP=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,TUNING
if [[ $matrix_world == 16 ]]; then
    export NCCL_SOCKET_IFNAME='=eth0'
fi
case "$matrix_row" in
    other*)
        export E113_BATCHED_DIAGNOSTICS=1 E113_BATCHED_METRIC_READBACK=1
        export E113_SHARED_GRADIENT_NORM=1 E113_CACHED_EMA_COUNTER=1
        export E113_CPUSETS=0-31,32-63,64-95,96-127,128-159,160-191,192-223,224-255
        ;;
esac
case "$matrix_row" in
    balance|other-balance|other-both)
        export E113_FIXED_BALANCE=orb-exact
        if [[ $matrix_world == 16 ]]; then
            export E113_FIXED_BALANCE_PLAN="$matrix_root/balance/plan-$matrix_phase.json"
        elif [[ $matrix_phase == nc ]]; then
            export E113_FIXED_BALANCE_PLAN="$matrix_root/../better/exact-nc-nc128.json"
        else
            export E113_FIXED_BALANCE_PLAN="$matrix_root/../better/exact-c-c32.json"
        fi
        test -f "$E113_FIXED_BALANCE_PLAN"
        ;;
esac
case "$matrix_row" in
    comm|other-comm|other-both)
        if [[ $matrix_phase == nc ]]; then
            export TORCH_NCCL_HIGH_PRIORITY=1
        else
            export E113_CLEAN_C_OVERLAP=1
        fi
        ;;
esac
