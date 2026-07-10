# HierMoE EP Scaling Notes, 2026-07-01

This note records the current EP scaling evidence for Qwen3-VL-30B-A3B on the NPU profile cluster.

Source CSV: `docs/perf/hiermoe_ep_scaling_20260701.csv`.

## Summary

| EP | Scope | Method | Valid | Step time / speedup | All-to-all / speedup | Notes |
|---:|---|---|---|---:|---:|---|
| 16 | 8 nodes / 64 NPUs | Baseline | no | n/a | n/a | `qwen3vl_baseline_ep16_mb4_gbs256_6step_all8_20260701_111752` reached first forward, then made no step/timing progress for >30 min. It was terminated. |
| 16 | 8 nodes / 64 NPUs | HierMoE | no | n/a | n/a | Skipped after EP16 baseline hang. |
| 32 | 8 nodes / 64 NPUs | Baseline | no | n/a | n/a | No all8 EP32 run was found in the current profile/pretrain logs. |
| 32 | 8 nodes / 64 NPUs | HierMoE | no | n/a | n/a | No all8 EP32 run was found in the current profile/pretrain logs. |
| 32 | 4 nodes / 32 NPUs | Baseline | yes | 31.522 s / 1.000x | 24.517 s / 1.000x | Reference run with `ep_fsdp_size=1`. |
| 32 | 4 nodes / 32 NPUs | HierMoE | yes | 17.682 s / 1.783x | 6.809 s / 3.601x | Reference run with token dedup + P2P expert swap, pair=4. |
| 64 | 8 nodes / 64 NPUs | Baseline | yes | 43.803 s / 1.000x | 36.305 s / 1.000x | Current 8-node baseline with `ep_fsdp_size=1`. |
| 64 | 8 nodes / 64 NPUs | HierMoE | yes | 30.122 s / 1.454x | 18.840 s / 1.927x | Current 8-node HierMoE with token dedup + P2P expert swap, pair=4. |

## Current EP16/EP32 Evidence

On 64 total ranks, EP16 gives `ep_fsdp_size=4`, and EP32 gives `ep_fsdp_size=2`.
This is a valid EP+FSDP2 topology in VeOmni when the FSDP mesh is set
consistently.

The observed EP16 8-node baseline initialized successfully, loaded weights, created the EP mesh, and entered the first forward. It then produced no loss, no full timing files, and no MoE timing files for more than 30 minutes. The run was terminated and an 8-node `CHECK_ONLY` idle check passed afterward.

This EP16 attempt is an invalid timing sample, not proof that EP16/EP32 are
unsupported. It should be rerun with the normal EP+FSDP2 configuration and a
short timeout/debug profile. HierMoE Expert Swap is still guarded to
`ep_fsdp_size=1`; for EP16/EP32 all8, HierMoE should first be tested as token
dedup-only unless expert parameter/state migration for sharded experts is added.

## Interpretation

The closest valid case to the 1.7x-1.8x target remains the 4-node EP32 setting,
where `ep_fsdp_size=1` and HierMoE reaches 1.783x E2E speedup with 3.601x
all-to-all speedup.

On the current 8-node setup, the valid EP64 case reaches 1.454x E2E and
1.927x all-to-all speedup. EP16/EP32 all8 still need valid reruns before they
can be included as performance points.
