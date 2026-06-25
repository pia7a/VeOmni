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

These runs use the same hyperparameters as the successful 100-step profile run,
except `MAX_STEPS=6`. Approximate throughput uses
`GLOBAL_BATCH_SIZE * MAX_SEQ_LEN / train_step_total` with
`GLOBAL_BATCH_SIZE=128` and `MAX_SEQ_LEN=4096`.

| run | HierMoE options | rank0 profiled step | train step | approx tokens/s | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen3vl_hiermoe_baseline_6step_20260625_1150` | `enable=false` | 3 | 31.76 s | 16.5k | 1.00x |
| `qwen3vl_hiermoe_currentlog_6step_20260626_033702` | `enable=true`, `token_dedup=true`, `expert_swap=true` | 3 | 19.66 s | 26.7k | 1.62x |

The current HierMoE run completed successfully on 4 nodes with status 0 on all
node wrappers. Rank0 logged `selected_dim=2`, `perf_model_source=default`, and
an average dedup ratio of `0.541` for steps 3-6.

Rank0 MoE timing, summed over steps 3-6:

| metric | baseline | HierMoE | ratio |
| --- | ---: | ---: | ---: |
| forward all-to-all cuda time | 63.57 s | 18.50 s | 3.44x lower |
| backward all-to-all cuda time | 33.57 s | 10.32 s | 3.25x lower |
| forward MoE comm region cuda time | 44.96 s | 30.45 s | 1.48x lower |
| forward expert compute cuda time | 1.72 s | 1.68 s | 1.02x lower |
| backward expert compute cuda time | 2.06 s | 2.04 s | 1.01x lower |

The remaining gap between raw all-to-all improvement and end-to-end step speedup
is mostly outside expert compute, in the forward MoE communication region and
surrounding distributed training work. Continue using the same profile breakdown
when evaluating further topology/performance-model or payload-construction
changes.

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
