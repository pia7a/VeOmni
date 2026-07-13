#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Replay an EP route snapshot through the current-route placement planner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from veomni.distributed.moe.hiermoe.oracle import load_route_snapshot
from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel
from veomni.distributed.moe.hiermoe.planner import CurrentRoutePlanner, PlacementPlan, speedup
from veomni.utils.device import get_device_type, get_torch_device, synchronize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-sha256", default="")
    parser.add_argument("--perf-model-path", default=None)
    parser.add_argument("--baseline-communication-ms", type=float, required=True)
    parser.add_argument("--baseline-forward-compute-ms", type=float, required=True)
    parser.add_argument("--swap-budgets", type=int, nargs="+", default=(0, 1, 2, 4))
    parser.add_argument("--replica-budgets", type=int, nargs="+", default=(0, 1, 2, 4, 8, 16))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--candidate-chunk-size", type=int, default=32)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Optional explicit configurations such as P0R0 P1R0 P0R1 P1R1.",
    )
    parser.add_argument("--planning-limit-ms", type=float, default=100.0)
    parser.add_argument("--assert-planning-limit", action="store_true")
    parser.add_argument("--profile-dir", type=Path, default=None)
    return parser.parse_args()


def init_device() -> tuple[str, torch.device]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if device_type == "cpu":
        return device_type, torch.device("cpu")
    get_torch_device().set_device(local_rank)
    return device_type, torch.device(f"{device_type}:{local_rank}")


def sync_device(device_type: str) -> None:
    if device_type != "cpu":
        synchronize()


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def identity_layout(
    num_experts: int, ep_size: int, extra_slots_per_rank: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    experts_per_rank = num_experts // ep_size
    slots_per_rank = experts_per_rank + extra_slots_per_rank
    layout = torch.full((ep_size * slots_per_rank,), -1, dtype=torch.long)
    owners = torch.empty((num_experts,), dtype=torch.long)
    for logical in range(num_experts):
        rank, local = divmod(logical, experts_per_rank)
        slot = rank * slots_per_rank + local
        layout[slot] = logical
        owners[logical] = slot
    return layout, owners, slots_per_rank


def plan_payload(plan: PlacementPlan) -> dict[str, Any]:
    baseline = plan.baseline_cost
    final = plan.final_cost
    return {
        "actions": [action.format() for action in plan.actions],
        "swap_count": plan.swap_rounds,
        "replica_count": plan.replica_rounds,
        "baseline_communication_ms": baseline.communication,
        "communication_ms": final.communication,
        "communication_speedup": speedup(baseline.communication, final.communication),
        "baseline_compute_ms": baseline.compute,
        "compute_ms": final.compute,
        "compute_speedup": speedup(baseline.compute, final.compute),
        "baseline_total_ms": baseline.total,
        "total_ms": final.total,
        "total_speedup": speedup(baseline.total, final.total),
        "communication_bottleneck_rank": final.peak_communication_rank,
        "compute_bottleneck_rank": final.peak_compute_rank,
        "selected_dim": final.selected_dim,
        "final_layout": list(plan.final_layout),
        "reported_planning_ms": plan.planning_ms,
        "reported_route_stats_ms": plan.route_stats_ms,
        "reported_swap_ms": plan.swap_ms,
        "reported_replica_ms": plan.replica_ms,
    }


def write_plot(output: Path, rows: dict[str, dict[str, Any]], swap_budgets: list[int], replica_budgets: list[int]):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), constrained_layout=True)
    for ax, prefix, budgets, xlabel in (
        (axes[0], "P", swap_budgets, "Expert swap pair budget P"),
        (axes[1], "R", replica_budgets, "Expert replica budget R"),
    ):
        keys = [f"P{budget}R0" if prefix == "P" else f"P0R{budget}" for budget in budgets]
        for metric, label, color, marker in (
            ("communication_speedup", "Communication", "#2C7FB8", "o"),
            ("compute_speedup", "Expert compute", "#D1495B", "s"),
            ("total_speedup", "Total MoE", "#2A9D68", "^"),
        ):
            ax.plot(
                budgets,
                [rows[key][metric] for key in keys],
                color=color,
                marker=marker,
                linewidth=2.0,
                label=label,
            )
        ax.axhline(1.0, color="#666666", linewidth=1.0, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Predicted speedup")
        ax.grid(alpha=0.22)
    axes[0].legend(frameon=False)
    fig.suptitle("EP16 current-route swap-then-replica replay")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device_type, device = init_device()
    backend = {"npu": "hccl", "cuda": "nccl"}.get(device_type, "gloo")
    if "RANK" in os.environ and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    digest = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    if args.expected_sha256 and digest != args.expected_sha256:
        raise RuntimeError(f"Snapshot SHA256 mismatch: expected {args.expected_sha256}, got {digest}.")
    snapshot = load_route_snapshot(args.snapshot)
    if world_size != snapshot.ep_size:
        raise RuntimeError(f"Planner replay needs {snapshot.ep_size} ranks, got {world_size}.")

    explicit_configs = None
    if args.configs:
        explicit_configs = set()
        for raw in args.configs:
            if not raw.startswith("P") or "R" not in raw:
                raise ValueError(f"Invalid planner configuration {raw!r}; expected P<number>R<number>.")
            swap_text, replica_text = raw[1:].split("R", 1)
            explicit_configs.add((int(swap_text), int(replica_text)))

    selected = snapshot.routes_by_rank[rank].to(device=device, dtype=torch.long, non_blocking=True)
    max_replicas = (
        max(replica_rounds for _swap_pairs, replica_rounds in explicit_configs)
        if explicit_configs
        else max(args.replica_budgets)
    )
    extra_slots = max(1, math.ceil(max_replicas / snapshot.ep_size)) if max_replicas else 0
    layout, owners, slots_per_rank = identity_layout(snapshot.num_experts, snapshot.ep_size, extra_slots)
    layout = layout.to(device)
    owners = owners.to(device)
    model = HierMoEPerfModel.from_path(args.perf_model_path)

    def reducer(tensor: torch.Tensor) -> torch.Tensor:
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    unit_planner = CurrentRoutePlanner(
        hierarchy=snapshot.hierarchy,
        perf_model=model,
        hidden_size=snapshot.hidden_size,
        bytes_per_element=snapshot.bytes_per_element,
        slots_per_rank=slots_per_rank,
        communication_scale=1.0,
        forward_compute_per_assignment=1.0,
        reducer=reducer,
        candidate_chunk_size=args.candidate_chunk_size,
    )
    unit_cost = unit_planner.score_layout(
        selected,
        layout,
        source_ranks=rank,
        owner_slots=owners,
        max_copies=max(1, 1 + max_replicas),
    )
    peak_assignments = unit_cost.compute / 3.0
    planner = CurrentRoutePlanner(
        hierarchy=snapshot.hierarchy,
        perf_model=model,
        hidden_size=snapshot.hidden_size,
        bytes_per_element=snapshot.bytes_per_element,
        slots_per_rank=slots_per_rank,
        communication_scale=args.baseline_communication_ms / unit_cost.communication_model_units,
        forward_compute_per_assignment=args.baseline_forward_compute_ms / peak_assignments,
        reducer=reducer,
        candidate_chunk_size=args.candidate_chunk_size,
    )

    if explicit_configs is not None:
        configs = explicit_configs
    else:
        configs = {(p, 0) for p in args.swap_budgets}
        configs.update((0, r) for r in args.replica_budgets)
        configs.update({(1, 0), (4, 0), (0, 1), (1, 1), (4, 1)})
    rows: dict[str, dict[str, Any]] = {}
    for max_swaps, max_replica_rounds in sorted(configs):
        for _ in range(args.warmup):
            planner.plan(
                selected,
                layout,
                owners,
                source_ranks=rank,
                max_swaps=max_swaps,
                max_replicas=max_replica_rounds,
                step=snapshot.step,
                layer_seed=24,
            )
        if dist.is_initialized():
            dist.barrier()
        timings: list[float] = []
        plan = None
        for repeat_idx in range(args.repeats):
            profiler = None
            if args.profile_dir is not None and rank == 0 and repeat_idx == 0:
                args.profile_dir.mkdir(parents=True, exist_ok=True)
                profiler = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1],
                    record_shapes=True,
                )
                profiler.__enter__()
            sync_device(device_type)
            started = time.perf_counter()
            plan = planner.plan(
                selected,
                layout,
                owners,
                source_ranks=rank,
                max_swaps=max_swaps,
                max_replicas=max_replica_rounds,
                step=snapshot.step,
                layer_seed=24,
            )
            sync_device(device_type)
            if profiler is not None:
                profiler.__exit__(None, None, None)
                profiler.export_chrome_trace(str(args.profile_dir / f"P{max_swaps}R{max_replica_rounds}.json"))
            elapsed = torch.tensor([(time.perf_counter() - started) * 1000.0], dtype=torch.float32, device=device)
            if dist.is_initialized():
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if rank == 0:
                timings.append(float(elapsed.item()))
        assert plan is not None
        if rank == 0:
            key = f"P{max_swaps}R{max_replica_rounds}"
            row = plan_payload(plan)
            row.update(
                {f"reported_replica_{name}_ms": value for name, value in planner.last_replica_timing_ms.items()}
            )
            row.update(
                {
                    "max_swaps": max_swaps,
                    "max_replicas": max_replica_rounds,
                    "planning_median_ms": statistics.median(timings),
                    "planning_p90_ms": percentile(timings, 0.90),
                    "planning_max_ms": max(timings),
                    "planning_samples_ms": timings,
                    "planning_48_layers_median_ms": 48.0 * statistics.median(timings),
                    "planning_48_layers_p90_ms": 48.0 * percentile(timings, 0.90),
                    "planning_48_layers_max_ms": 48.0 * max(timings),
                }
            )
            rows[key] = row

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "snapshot": {
                "path": str(args.snapshot),
                "sha256": digest,
                "layer_key": snapshot.layer_key,
                "step": snapshot.step,
                "ep_size": snapshot.ep_size,
                "num_experts": snapshot.num_experts,
                "top_k": int(selected.shape[1]),
                "tokens_per_rank": [int(routes.shape[0]) for routes in snapshot.routes_by_rank],
            },
            "calibration": {
                "baseline_communication_ms": args.baseline_communication_ms,
                "baseline_forward_compute_ms": args.baseline_forward_compute_ms,
                "communication_scale": planner.communication_scale,
                "forward_compute_per_assignment": planner.forward_compute_per_assignment,
            },
            "results": rows,
        }
        (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["config", *[key for key in next(iter(rows.values())) if key != "final_layout"]]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for key, row in rows.items():
                writer.writerow({"config": key, **{name: row[name] for name in fieldnames[1:]}})
        if not args.configs:
            write_plot(args.output_dir / "speedup_curves.png", rows, args.swap_budgets, args.replica_budgets)
        print(json.dumps(payload, indent=2))
        if args.assert_planning_limit:
            for key in ("P1R1", "P4R1"):
                if key not in rows:
                    continue
                if rows[key]["planning_max_ms"] >= args.planning_limit_ms:
                    raise RuntimeError(
                        f"{key} planning max {rows[key]['planning_max_ms']:.3f} ms exceeds "
                        f"{args.planning_limit_ms:.3f} ms."
                    )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
