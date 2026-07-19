# HierMoE exact single-swap EP32 validation

## Scope

This report validates the exact one-pair HierMoE selector added on top of
`23b77f1ef45a56e6efcedea36bcdd1eac4d71047`. It does not change the existing
multi-pair selector, redundant experts, expert migration, dispatch, or
checkpoint behavior.

The exact selector builds additive token-level statistics for all 48 layers,
sums one fixed tensor over the EP group, and scores all expert pairs without
another route scan or candidate collective.

## Environment

- Date: 2026-07-19
- Branch: `hiermoe-exact-swap-23b`
- Base commit: `23b77f1ef45a56e6efcedea36bcdd1eac4d71047`
- EP: 32 ranks, four nodes, eight NPUs per node
- Nodes: `192.168.0.55`, `192.168.0.190`, `192.168.0.109`,
  `192.168.0.9`
- Container image:
  `sha256:4923f32e1e9b664fcf96a1b63f9bc046b1f70613d11a17b9f84f13b939f7bfa8`
- Benchmark source archive:
  `eb6ac4c87bc15f719f7396e0957229037f0abb7560f021b048c8b7edfb54896c`
- Benchmark `expert_swap.py`:
  `c58614bb0c0a9e1a57dd6f10dfaf9ec42665e1d8a406c41c416534f8b67dacf8`
- Post-review `expert_swap.py`:
  `9d5e6c9bb3479d6bba21d576aa91ef1fb626ba5c0cfbb0e984ef853da7242a6e`

All four containers reported the same image ID and benchmark-source SHA256
before the run. The post-review changes add only allocation guards and their
tests; the E128 benchmark path is unchanged. The rendezvous address was
`192.168.0.55`.

## Correctness and compatibility

The exact additive statistics were compared with a full physical-route
recomputation for every expert pair. Coverage includes:

- top-k 1, 2, and 8;
- repeated top-k entries and empty routes;
- non-identity placement and swaps within the same group;
- the third-expert counterexample that the old aggregate approximation cannot
  reconstruct;
- EP16/EP32-compatible dynamic expert and hierarchy dimensions;
- 2D and 3D hierarchy cost models;
- 48 layers packed into one statistics collective;
- preservation of the original multi-pair selector when
  `max_pairs_per_layer > 1`;
- expert migration P2P tests that inject a selected pair through the existing
  compatibility hook.
- a no-op result for a one-expert layer;
- explicit rejection above 256 experts per layer or above a 64 MiB packed
  statistics payload, preventing unbounded exact-search allocation.

The focused exact-selector and compatibility suite passed 13 tests. The full
HierMoE file passed 71 tests with one explicit deselection. `make quality`
passed with Ruff 0.15.20. The deselected pre-existing Gloo test,
`test_rank_dedup_3d_dispatch_combine_forward_backward`, fails in the same
container on both the unmodified `23b77f1` source and this branch, with
`ctx.mode != "hierarchical3d"` while expert swap is disabled. It is recorded
as a baseline/environment failure rather than a selector regression.

## EP32 selector benchmark

The benchmark used the same deterministic route tensor for the old
`23b77f1` approximate P1 selector and the exact P1 selector:

- 48 layers;
- 128 logical experts;
- top-k 8;
- 16,384 local tokens per EP rank;
- hidden size 2,048 and two bytes per element;
- hierarchy `(8, 16, 32)`;
- 8 warmup iterations and 20 measured iterations;
- total selector latency measured as the maximum elapsed time over all 32
  ranks.

The route is a deterministic weighted synthetic replay because no real EP32
gate-route snapshot was present on the cluster. Therefore, these numbers
measure selector overhead and action consistency, not end-to-end training
speedup.

| Selector | Collectives | Payload | 48-layer median | 48-layer P90 | 48-layer max | Per-layer median | Per-layer P90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 23b approximate P1 | 2 | 984,192 B | 497.881 ms | 537.904 ms | 560.319 ms | 10.373 ms | 11.206 ms |
| Exact P1 | 1 | 10,452,096 B | 532.912 ms | 553.676 ms | 559.070 ms | 11.102 ms | 11.535 ms |

The exact selector is 7.0% slower at the median and 2.9% slower at P90 in
this replay, while removing one selector collective and providing exact
post-swap duplicate-free communication costs.

The rank-0 instrumented exact pass was:

| Section | 48 layers | Per layer |
|---|---:|---:|
| Additive statistics | 215.268 ms | 4.485 ms |
| One statistics all-reduce | 1.152 ms | 0.024 ms |
| All-pair scoring | 258.350 ms | 5.382 ms |
| Finalize and consistency | 1.080 ms | 0.023 ms |

The exact run selected `(0, 15)` for the first reported layers; the old
approximation selected `(0, 127)`. All 32 ranks agreed on the selected action.
Peak allocated NPU memory was 71,722,496 bytes for exact P1 and 40,072,192
bytes for approximate P1.

## Six-step real-route smoke test

Both selectors were also run through the same Qwen3-VL-MoE EP32 training
configuration with the same checkpoint, data, seed, and six steps. Full
timing was recorded for steps 2 through 6 on all 32 ranks. These five samples
are a compatibility smoke test, not a steady-state throughput claim.

| Selector | Selector median/P90 | Full swap path median/P90 | Step total median/P90 |
|---|---:|---:|---:|
| 23b approximate P1 | 381.757 / 392.854 ms | 386.639 / 398.456 ms | 20.091 / 21.276 s |
| Exact P1 | 372.478 / 406.331 ms | 657.016 / 697.859 ms | 20.442 / 21.889 s |

The exact selector itself had a 2.4% lower median and a 3.4% higher P90 on
the observed gate routes. The complete exact run was 1.75% slower at the
step median. The difference appears after selection:
`hiermoe_expert_swap_plan` was 270-306 ms for exact P1 and 1-4 ms for the
approximate selector, with correspondingly higher apply/exchange time. This
is consistent with a larger accepted plan set, but the run did not record
action counts, so it is not treated as a proven causal attribution.

## Reproduction

The benchmark was launched from the rank-0 host with:

```bash
LAYERS=48 WARMUP=8 ITERATIONS=20 LOCAL_TOKENS=16384 \
  /home/tzq/npu_profile_outputs/hiermoe_exact_swap_23b_20260719/run_ep32_benchmark_verified.sh
```

Raw rank logs, launch output, source archives, and SHA256 manifests are under:

```text
/home/tzq/npu_profile_outputs/hiermoe_exact_swap_23b_20260719/
```

The real-route smoke tests used:

```bash
E2E_VARIANT=approx \
  /home/tzq/npu_profile_outputs/hiermoe_exact_swap_23b_20260719/run_p1_ep32_e2e.sh
E2E_VARIANT=exact \
  /home/tzq/npu_profile_outputs/hiermoe_exact_swap_23b_20260719/run_p1_ep32_e2e.sh
```

## Result

The implementation meets this stage's acceptance goal: it is exact for one
swap, preserves the P4/runtime path, uses no custom kernel, and has measured
EP32 overhead. It does not yet meet a 10 ms/layer planner target; the next
optimization targets are the additive-statistics construction and vectorized
all-pair scoring, not the single all-reduce.
