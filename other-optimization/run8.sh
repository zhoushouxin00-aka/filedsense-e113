#!/usr/bin/env bash
# Replay the exact winning assignment with one named local runtime change.
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$root")
matrix="$project/matrix20261202"
long="$project/long-balance"
phase=${1:?phase: nc or c}
variant=${2:?local optimization name}
tag=${3:?fresh capture name}
warmup=${4:-6}
steps=${5:-40}
backend=${6:-nsys}
audit_state_steps=${7:-}
deterministic_audit=${8:-0}
[[ "$tag" =~ ^[a-z0-9][a-z0-9-]*$ ]]
requested_variant=$variant
case "$phase" in
    nc)
        trial=trial-016-nc8-expanded-slot
        if [[ "$variant" == recommended ]]; then
            variant=typed-norm-parallel-buckets
        fi
        ;;
    c)
        trial=trial-017-c8-whole-w1-history
        if [[ "$variant" == recommended ]]; then
            variant=layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm
        elif [[ "$variant" == recommended-gc ]]; then
            variant=layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm-gc-freeze-gc-trace
        fi
        ;;
    *) exit 2 ;;
esac
reference_root=${FIELDSENSE_E113_REFERENCE_ROOT:-"$long/runs"}
base="$reference_root/$trial/8-$phase"
out="$root/captures/$phase-$tag"
test ! -e "$out"
test "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -eq 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
source "$matrix/factors.sh" 8 "$phase" other-both
if [[ "$variant" == *-local-nccl-logs ]]; then
    export FIELDSENSE_LOCAL_NCCL_LOGS=1
fi

export E113_FIXED_BALANCE_PLAN="$long/strategies/$trial/plan-8-$phase.json"
export LONG_BALANCE_LOADER="$long/plans"
export E113_OTHER_EXPERIMENT="$variant"
export FIELDSENSE_NSYS=${FIELDSENSE_NSYS:-nsys}
export PYTORCH_KERNEL_CACHE_PATH=${PYTORCH_KERNEL_CACHE_PATH:-/tmp/fieldsense-e113-scaling-cache-$(id -u)}
if [[ -n ${FIELDSENSE_E113_KERNEL_MODE:-} ]]; then
    export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"${TMPDIR:-/tmp}/e113-triton-$(id -u)"}
fi
export PYTHONUNBUFFERED=1
if [[ -n "$audit_state_steps" ]]; then
    export E113_OTHER_AUDIT_STATE_STEPS="$audit_state_steps"
    export E113_OTHER_AUDIT_DIR="$out/audit"
fi
if [[ "$deterministic_audit" == 1 ]]; then
    test -n "$audit_state_steps"
    export E113_OTHER_AUDIT_DETERMINISTIC=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
fi

args=(--phase "$phase" --gpus 8 --precision fp32 --warmup "$warmup" --steps "$steps"
      --backend "$backend" --depth 16 --edge-width 256 --expected-parameters 129664253
      --baseline-inputs "$base" --output "$out")
if [[ "$phase" == c ]]; then
    default_parent="$(dirname -- "$project")/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"
    if [[ ! -f "$default_parent" ]]; then
        default_parent="$(dirname -- "$project")/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt"
    fi
    parent=${FIELDSENSE_E113_C_PARENT:-"$default_parent"}
    args+=(--c-parent "$parent" --microbatch-size 32)
    if [[ "$requested_variant" == recommended || "$requested_variant" == recommended-gc ]]; then
        args+=(--c-parent-sha256 0b98085c71c2c08e47a725ba690aa3ac5f6a1132a679581fc8f7aa40d8e0d615)
    fi
fi
python=${FIELDSENSE_E113_PYTHON:-python3}
"$python" -B "$matrix/harness/profile_fieldsense.py" "${args[@]}"
"$python" -B - "$out/profile-model.json" "$variant" <<'PY'
from pathlib import Path
import json
import sys

proof = Path(sys.argv[1])
record = json.loads(proof.read_text())
if record["same_rank_local_sample_ids_as_baseline"] is not True:
    raise RuntimeError(f"Ordered rank samples differ in {proof}")
record["local_optimization"] = sys.argv[2]
temporary = proof.with_suffix(".tmp")
temporary.write_text(json.dumps(record, indent=2) + "\n")
temporary.replace(proof)
PY
