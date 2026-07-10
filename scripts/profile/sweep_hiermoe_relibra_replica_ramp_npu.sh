#!/usr/bin/env bash
# Run a sequential HierMoE ReLibra replica cap/ramp sweep on each NPU rank.
#
# Launch this script in each participating rank container with the same
# environment and NODE_RANK=0..NNODES-1. It reuses the light-profile launcher
# and only changes the redundant-copy cap/ramp controls between runs.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

NNODES=${NNODES:-2}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((NNODES * NPROC_PER_NODE * MICRO_BATCH_SIZE))}
EP_SIZE=${EP_SIZE:-$((NNODES * NPROC_PER_NODE))}
MAX_STEPS=${MAX_STEPS:-6}
MOE_IMPL=${MOE_IMPL:-fused_npu}
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}
PROFILE_KIND=${PROFILE_KIND:-pretrain}
SWEEP_ID=${SWEEP_ID:-$(date +%Y%m%d_%H%M%S)}
RUN_PREFIX=${RUN_PREFIX:-qwen3vl_hiermoe_relibra_replica_ep${EP_SIZE}_mb${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}}
MASTER_PORT_BASE=${MASTER_PORT_BASE:-29750}
DRY_RUN=${DRY_RUN:-0}

REPLICA_RAMP_RUNS=${HIERMOE_REPLICA_RAMP_RUNS:-"baseline-current:1:0 cap2-ramp:2:10 cap4-ramp:4:10 cap4-open:4:0"}

export PROFILE_KIND
export MAX_STEPS MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE EP_SIZE NNODES NPROC_PER_NODE MOE_IMPL ATTN_IMPL
export HIERMOE_ENABLE=${HIERMOE_ENABLE:-true}
export HIERMOE_TOKEN_DEDUP=${HIERMOE_TOKEN_DEDUP:-true}
export HIERMOE_EXPERT_SWAP=${HIERMOE_EXPERT_SWAP:-true}
export HIERMOE_EXPERT_SWAP_INTERVAL=${HIERMOE_EXPERT_SWAP_INTERVAL:-1}
export HIERMOE_EXPERT_SWAP_MAX_PAIRS_PER_LAYER=${HIERMOE_EXPERT_SWAP_MAX_PAIRS_PER_LAYER:-1}
export HIERMOE_EXPERT_SWAP_MODE=${HIERMOE_EXPERT_SWAP_MODE:-layer}
export HIERMOE_REDUNDANT_SLOT_INCREMENT_PER_DEVICE=${HIERMOE_REDUNDANT_SLOT_INCREMENT_PER_DEVICE:-1}
export HIERMOE_MAX_SLOT_OP_SEARCH_ROUNDS=${HIERMOE_MAX_SLOT_OP_SEARCH_ROUNDS:-1}
export HIERMOE_RELIBRA_COMPUTE_COST_PER_TOKEN=${HIERMOE_RELIBRA_COMPUTE_COST_PER_TOKEN:-0}
export HIERMOE_REDUNDANT_COPY_GROUP_RAMP_START_STEP=${HIERMOE_REDUNDANT_COPY_GROUP_RAMP_START_STEP:-0}
export VEOMNI_HIERMOE_RECORD_REPLICA_ASSIGNMENT_METRICS=${VEOMNI_HIERMOE_RECORD_REPLICA_ASSIGNMENT_METRICS:-1}
export VEOMNI_HIERMOE_SLOT_OP_DUPFREE_SELECTOR=${VEOMNI_HIERMOE_SLOT_OP_DUPFREE_SELECTOR:-1}
export VEOMNI_FULL_PROFILE_ENABLE=${VEOMNI_FULL_PROFILE_ENABLE:-1}
export VEOMNI_FULL_PROFILE_START_STEP=${VEOMNI_FULL_PROFILE_START_STEP:-3}
export VEOMNI_FULL_PROFILE_EVERY_N=${VEOMNI_FULL_PROFILE_EVERY_N:-1}
export VEOMNI_FULL_PROFILE_RANKS=${VEOMNI_FULL_PROFILE_RANKS:-0}
export VEOMNI_TORCH_PROFILE_ENABLE=${VEOMNI_TORCH_PROFILE_ENABLE:-0}
export VEOMNI_MOE_TIMING_SYNC_EVENTS=${VEOMNI_MOE_TIMING_SYNC_EVENTS:-0}
export MOE_MONITOR_INTERVAL=${MOE_MONITOR_INTERVAL:-1}

index=0
for spec in ${REPLICA_RAMP_RUNS}; do
    IFS=':' read -r label cap ramp_interval extra <<< "${spec}"
    if [[ -z "${label}" || -z "${cap}" || -z "${ramp_interval}" || -n "${extra}" ]]; then
        echo "Invalid HIERMOE_REPLICA_RAMP_RUNS item: ${spec}. Expected label:cap:ramp_interval." >&2
        exit 2
    fi

    export HIERMOE_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER="${cap}"
    export HIERMOE_REDUNDANT_COPY_GROUP_RAMP_INTERVAL_STEPS="${ramp_interval}"
    export MASTER_PORT=$((MASTER_PORT_BASE + index))
    export RUN_NAME="${RUN_PREFIX}_${label}_cap${cap}_ramp${ramp_interval}_${MAX_STEPS}step_${SWEEP_ID}"

    mkdir -p "pretrain_runs/${RUN_NAME}"
    echo "=== HierMoE ReLibra replica ramp sweep: label=${label} cap=${cap} ramp=${ramp_interval} ==="
    echo "RUN_NAME=${RUN_NAME} MASTER_PORT=${MASTER_PORT}"

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "DRY_RUN=1, skipping training launch for ${RUN_NAME}"
    else
        bash scripts/profile/run_qwen3_vl_30b_full_ep32_4node_light_profile_100step_npu.sh \
            2>&1 | tee "pretrain_runs/${RUN_NAME}/rank${NODE_RANK}.log"
    fi

    index=$((index + 1))
done
