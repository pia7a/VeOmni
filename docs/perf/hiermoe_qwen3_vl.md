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

Expert Swap candidate search is sharded across EP ranks by default when a
layer has more than 64 experts. Set `VEOMNI_HIERMOE_SWAP_CANDIDATE_SHARDS=1`
to force the unsharded selector, or set a positive value such as `16`/`32`
to pin the number of candidate shards. Candidate pool size can be swept with
`VEOMNI_HIERMOE_SWAP_MAX_CANDIDATES`, `VEOMNI_HIERMOE_SWAP_HOT_CANDIDATES`,
and `VEOMNI_HIERMOE_SWAP_COLD_CANDIDATES`.

Selector experiments:

- `VEOMNI_HIERMOE_SWAP_FAST_2D=1` enables the exact 2D selector estimator.
  It reduces rank-local selector compute on the Qwen3-VL EP32 profile, but is
  still an opt-in tuning knob until it shows consistent end-to-end wins across
  ranks.
- `VEOMNI_HIERMOE_SWAP_LOCAL_CANDIDATES=1` builds the hot/cold candidate pool
  from rank-local counts instead of all-reduced EP counts. It removes one small
  selector synchronization but can choose less stable swap pairs, so the default
  remains global candidate counts.
- `train.hiermoe.expert_swap_max_pairs_per_layer` controls how many disjoint
  expert pairs a layer may migrate at one swap boundary. The default is `1`,
  which preserves the original single-pair behavior. Larger values reuse the
  same grouped P2P exchange path and batch selected parameter and optimizer
  state slots by peer.
- `train.hiermoe.expert_swap_interval` controls the step interval between
  Expert Swap boundaries. The default is `1`, preserving the paper-style
  every-step behavior. The NPU launcher also exposes this as
  `HIERMOE_EXPERT_SWAP_INTERVAL`.

Pair-count sweep:

```bash
export HIERMOE_SWAP_PAIR_COUNTS="1 2 4 16 32"
export MAX_STEPS=6
export MICRO_BATCH_SIZE=4
export GLOBAL_BATCH_SIZE=128
export EP_SIZE=32
export MOE_IMPL=fused_npu
export HIERMOE_EXPERT_SWAP_INTERVAL=1
bash scripts/profile/sweep_hiermoe_expert_swap_pairs_4node_npu.sh
```

After generating the standard profile tables for every run, plot overhead and
communication load balance with:

```bash
python profile/scripts/plot_hiermoe_expert_swap_pair_sweep.py \
  --baseline-run <baseline_run_name> \
  --runs <pairs1_run> <pairs2_run> <pairs4_run> <pairs16_run> <pairs32_run>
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

With the conservative default performance model, HierMoE caps automatic
dimension selection at 2D even when `topology=auto` infers a deeper hierarchy
such as `(8, 16, 64)`. Use `train.hiermoe.perf_model_path` after fitting
alpha/beta if a 3D hierarchy should be selected for 64-card runs.

## Metrics

Collect at least these fields from the training logs or wandb:

- `tokens_per_second(M)`
- step time from the existing environment meter
- Event-based comparison fields from `moe_logical_section_summary.csv` and
  `moe_logical_section_by_step_summary.csv`: `backend_path`,
  `logical_section`, `cuda_ms_sum`, `cuda_ms_avg_per_call`, `calls`,
  `tokens`, `token_expert_assignments`.
- Debug wall-clock fields in training logs: `hiermoe/dispatch_wall_ms`,
  `hiermoe/combine_wall_ms`, `hiermoe/local_expert_compute_wall_ms`.
- `hiermoe/dedup_ratio_dispatch`
- `hiermoe/dedup_ratio_combine`
- `hiermoe/selected_dim`
- `hiermoe/expert_swap_pair`
- `hiermoe/perf_model_source`
