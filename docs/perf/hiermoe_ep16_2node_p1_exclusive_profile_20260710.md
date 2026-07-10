# EP16 Two-Node Current Expert Swap p1

Run: `qwen3vl_ep16_hiermoe_current_layer_pairs1_mb4_gbs64_4step_cleanlog_20260710_1200`

- Configuration: 2 nodes, 16 NPUs, EP16, mbs4, gbs64, max sequence length 4096.
- HierMoE: token dedup enabled, layer-mode expert swap enabled, one pair per layer, redundant slots disabled.
- Sampling: steps 3-4 on all 16 ranks, for 32 rank-step samples.
- E2E: 20.021951 s per rank-step.
- Exclusive payload all-to-all: 5.926375 s per rank-step.
- Expert compute: 0.890300 s per rank-step.
- Expert swap: 0.771686 s per rank-step.

The expert-swap total is the sum of four non-overlapping top-level ranges:

| Section | Seconds per rank-step |
|---|---:|
| select | 0.476616 |
| plan | 0.184674 |
| exchange | 0.109325 |
| apply | 0.001072 |

The clean result excludes `VEOMNI_HIERMOE_INTERNAL_TIMING`. A diagnostic run
with that fine-grained instrumentation enabled was discarded because the extra
NPU events measurably perturbed end-to-end timing. The training loss sequence
was 1.48, 1.17, 0.98, and 0.92.
