# HierMoE Extra Run Summary (2026-06-30)

This note summarizes the additional Qwen3-VL 30B-A3B EP64 runs and the current
EP16/EP32 status. Timing columns use seconds per profiled step unless stated
otherwise.

## Presentation Table

The `end-to-end` column uses the recorded step time supplied during the run
review. The `all-to-all`, expert compute, and expert swap columns are parsed
from event-based JSONL profile data on rank0, matching the existing EP32/EP64
summary-table convention.

| Setting | Method | End-to-end | All-to-all | A2A share | Expert compute | Expert swap | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| EP32 mb4 gbs128 | baseline | 31.52s (1.00x) | 24.52s (1.00x) | 77.8% | 0.96s | - | profile |
| EP32 mb4 gbs128 | dedup-only | 18.71s (1.69x) | 8.24s (2.98x) | 44.0% | 0.96s | - | profile |
| EP32 mb4 gbs128 | HierMoE | 17.68s (1.78x) | 6.81s (3.60x) | 38.5% | 0.44s | 0.37s | profile |
| EP64 mb4 gbs256 | baseline | 43.80s (1.00x) | 36.31s (1.00x) | 82.9% | 0.87s | - | profile |
| EP64 mb4 gbs256 | dedup-only | 33.91s (1.29x) | 23.04s (1.58x) | 67.9% | 0.87s | - | profile |
| EP64 mb4 gbs256 | HierMoE | 30.12s (1.45x) | 18.84s (1.93x) | 62.5% | 0.87s | 0.53s | profile |
| EP64 mb5 gbs320 | baseline | 94.16s (1.00x) | 47.96s (1.00x) | 83.6% | 1.08s | - | recorded + profile |
| EP64 mb5 gbs320 | HierMoE | 68.28s (1.38x) | 31.79s (1.51x) | 70.3% | 1.08s | 0.33s | recorded + profile |
| EP64 pair8 mb4 gbs512 | baseline | 92.25s (1.00x) | 74.41s (1.00x) | 83.2% | 1.75s | - | recorded + profile |
| EP64 pair8 mb4 gbs512 | HierMoE | 65.81s (1.40x) | 39.47s (1.88x) | 64.1% | 1.76s | 0.31s | recorded + profile |
| EP64 pair4 mb2 8k | baseline | 93.90s (1.00x) | 74.70s (1.00x) | 83.1% | 1.75s | - | recorded + profile |
| EP64 pair4 mb2 8k | HierMoE | 65.10s (1.44x) | 41.22s (1.81x) | 65.0% | 1.75s | 0.31s | recorded + profile |

For the three extra EP64 rows, `all-to-all` and `A2A share` come from the
profile JSONL average. The `mb5` run has a larger mismatch between recorded
step time and JSONL `train_step_total`; use a footnote if it is included in a
paper-style table.

## Profile Cross-check

| Setting | Method | Run name | Profile steps | Profile avg step | Recorded step |
|---|---|---|---:|---:|---:|
| EP64 mb5 gbs320 | baseline | `qwen3vl_short_ep64_mb5_gbs320_6step_test` | 3-6 | 57.38s | 94.16s |
| EP64 mb5 gbs320 | HierMoE | `qwen3vl_short_ep64_mb5_gbs256_6step_test` | 3-6 | 45.23s | 68.28s |
| EP64 pair8 mb4 gbs512 | baseline | `qwen3vl_ep64_mb4_gbs512_6step_raw` | 3-8 | 89.39s | 92.25s |
| EP64 pair8 mb4 gbs512 | HierMoE | `qwen3vl_ep64_mb4_gbs512_6step_opt` | 3-8 | 61.55s | 65.81s |
| EP64 pair4 mb2 8k | baseline | `qwen3vl_8k_ep64_mb2_gbs256_6step_raw` | 3-6 | 89.89s | 93.90s |
| EP64 pair4 mb2 8k | HierMoE | `qwen3vl_8k_ep64_mb2_gbs256_6step_opt` | 3-6 | 63.44s | 65.10s |

## EP16 / EP32 Status

EP16 and EP32 are supported by the VeOmni EP+FSDP2 design when the FSDP mesh is
set consistently. On 64 cards, EP16 means `ep_fsdp_size=4`, and EP32 means
`ep_fsdp_size=2`.

Current data:

| EP | Scope | Method | Run name | Status | Notes |
|---:|---|---|---|---|---|
| 16 | 8 nodes / 64 NPUs | baseline | `qwen3vl_baseline_ep16_mb4_gbs256_6step_all8_20260701_111752` | invalid | The run initialized the EP FSDP mesh but stopped at 0/6 with no loss/full_timing records before it was terminated. |
| 16 | 8 nodes / 64 NPUs | HierMoE | not run | pending | Should be run after baseline EP16 produces valid timing. Expert Swap is auto-disabled for `ep_fsdp_size>1`; token dedup can still be tested. |
| 32 | 8 nodes / 64 NPUs | baseline | not run | pending | No all8 EP32 run was found in `profile/runs/pretrain` or `pretrain_runs`. |
| 32 | 8 nodes / 64 NPUs | HierMoE | not run | pending | No all8 EP32 run was found. Expert Swap is auto-disabled for `ep_fsdp_size=2`; token dedup can still be tested. |

The retained 4-node EP32 reference remains valid and reaches 1.78x E2E
speedup with 3.60x all-to-all speedup.

## Files

- CSV: `docs/perf/hiermoe_20260630_extra_runs_summary.csv`
- Main source runs: `profile/runs/pretrain/<run_name>/full_timing` and
  `profile/runs/pretrain/<run_name>/moe_timing`
