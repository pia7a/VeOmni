# HierMoE Qwen3-VL MoE Benchmark

This benchmark compares the original VeOmni MoE EP communication path against
HierMoE token deduplication and Expert Swap on `Qwen3-VL-30B-A3B-Instruct`.

The NPU profile launcher already overrides the MoE backend with `MOE_IMPL`
and defaults to `fused_npu`. Keep the backend identical between the two runs.

## Baseline

```bash
cd /workspace/task3/VeOmni-0.1.11
MOE_IMPL=fused_npu \
EP_SIZE=<N> \
NODE_RANK=<rank> \
bash scripts/profile/run_qwen3_vl_30b_full_ep32_4node_light_profile_100step_npu.sh \
  --train.accelerator.ep_size <N> \
  --train.hiermoe.enable false
```

## HierMoE Token Dedup

```bash
cd /workspace/task3/VeOmni-0.1.11
MOE_IMPL=fused_npu \
EP_SIZE=<N> \
NODE_RANK=<rank> \
bash scripts/profile/run_qwen3_vl_30b_full_ep32_4node_light_profile_100step_npu.sh \
  --train.accelerator.ep_size <N> \
  --train.hiermoe.enable true \
  --train.hiermoe.token_dedup true \
  --train.hiermoe.expert_swap false
```

## Full HierMoE

```bash
cd /workspace/task3/VeOmni-0.1.11
MOE_IMPL=fused_npu \
EP_SIZE=<N> \
NODE_RANK=<rank> \
bash scripts/profile/run_qwen3_vl_30b_full_ep32_4node_light_profile_100step_npu.sh \
  --train.hiermoe.enable true \
  --train.hiermoe.token_dedup true \
  --train.hiermoe.expert_swap true
```

Expert Swap is implemented for `ep_fsdp_size=1`, where EP partitions complete
experts and each EP rank owns whole local expert slots. This matches the
4-node Qwen3-VL profile setting `DP_SHARD_SIZE=32` and `EP_SIZE=32`.
If `ep_fsdp_size > 1`, Expert Swap fails fast rather than moving partial
FSDP shards as if they were complete experts.

## Six-step smoke comparison

Use the same environment as the successful 100-step run, but set:

```bash
MAX_STEPS=6
MICRO_BATCH_SIZE=4
GLOBAL_BATCH_SIZE=128
MAX_SEQ_LEN=4096
DP_REPLICATE_SIZE=1
DP_SHARD_SIZE=32
EP_SIZE=32
MOE_IMPL=fused_npu
ATTN_IMPL=flash_attention_2
VEOMNI_FULL_PROFILE_ENABLE=1
VEOMNI_FULL_PROFILE_START_STEP=3
VEOMNI_FULL_PROFILE_EVERY_N=10
VEOMNI_FULL_PROFILE_RANKS=0
VEOMNI_TORCH_PROFILE_ENABLE=0
VEOMNI_MOE_TIMING_SYNC_EVENTS=0
```

Baseline appends:

```bash
--train.hiermoe.enable false
```

HierMoE appends:

```bash
--train.hiermoe.enable true \
--train.hiermoe.token_dedup true \
--train.hiermoe.expert_swap true
```



## Current 4-node NPU smoke results

The following runs used the same hyperparameters as the successful 100-step
profile run, with `MAX_STEPS=6`, `MICRO_BATCH_SIZE=4`, `GLOBAL_BATCH_SIZE=128`,
`EP_SIZE=32`, and `MOE_IMPL=fused_npu`. Approximate token throughput is computed
as `GLOBAL_BATCH_SIZE * MAX_SEQ_LEN / step_time` with `MAX_SEQ_LEN=4096`.

| run | HierMoE options | 6-step avg step time | approx tokens/s | note |
| --- | --- | ---: | ---: | --- |
| `qwen3vl_hiermoe_baseline_6step_20260625_1150` | `enable=false` | 35.60 s | 14.7k | original fused_npu path |
| `qwen3vl_hiermoe_nosort_6step_20260625_1235` | `enable=true`, auto 2D | 58.52 s | 9.0k | no ArgSort fallback, but local payload overhead dominates |
| `qwen3vl_hiermoe_1d_6step_20260625_1300` | `enable=true`, `hierarchy_group_sizes 32` | 51.37 s | 10.2k | rank-level dedup improves over 2D but remains slower than baseline |

The current functional implementation is correct, but the NPU path still needs a
fused payload construction / metadata compaction path to realize the paper's
expected speedup. The main measured gap is not raw `all_to_all_single` latency;
it is the local NPU tensor work around dedup payload construction and combine
metadata. Future optimization should reuse `torch_npu.npu_moe_distribute_*` or a
custom NPU/Triton kernel for duplicate-free grouping.

## Metrics

Collect at least these fields from the training logs or wandb:

- `tokens_per_second(M)`
- step time from the existing environment meter
- `hiermoe/a2a_dispatch_ms`
- `hiermoe/a2a_combine_ms`
- `hiermoe/local_expert_compute_ms`
- `hiermoe/dedup_ratio_dispatch`
- `hiermoe/dedup_ratio_combine`
- `hiermoe/selected_dim`
- `hiermoe/expert_swap_pair`
- `hiermoe/perf_model_source`
