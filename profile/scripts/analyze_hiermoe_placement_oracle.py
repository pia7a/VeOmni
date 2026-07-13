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

"""Plot idealized communication-volume heuristic estimates for placement policies."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

from veomni.distributed.moe.hiermoe.oracle import (
    CurvePoint,
    ReplicaCurve,
    RouteSnapshot,
    SwapCurve,
    best_found_replica_curve,
    best_found_swap_curve,
    finite_plot_speedup,
    load_route_snapshot,
    route_count_greedy_replica_curve,
    route_count_greedy_swap_curve,
    sample_replica_budgets,
)
from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Route snapshot produced by the HierMoE capture hook.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--perf-model-path",
        type=Path,
        default=None,
        help="Optional calibrated link model; counterfactuals retain the dimension selected in the snapshot.",
    )
    parser.add_argument("--max-swap-pairs", type=int, default=8)
    parser.add_argument("--practical-replica-slots", type=_nonnegative_int, default=16)
    parser.add_argument(
        "--extended-replica-budgets",
        action="store_true",
        help="Also evaluate geometrically spaced replica budgets between the practical range and full replication.",
    )
    parser.add_argument(
        "--best-found-swap-candidate-limit",
        type=int,
        default=32,
        help="Number of weighted swap candidates re-evaluated with the idealized heuristic model.",
    )
    parser.add_argument(
        "--oracle-swap-candidate-limit",
        dest="best_found_swap_candidate_limit",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--joint-replica-budgets",
        type=int,
        nargs="+",
        default=(0, 1, 2, 4, 8, 16),
    )
    parser.add_argument(
        "--baseline-a2a-seconds",
        type=float,
        default=None,
        help="Optional measured A2A time used to scale model-cost ratios to seconds.",
    )
    parser.add_argument("--skip-joint", action="store_true")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def _estimated_seconds(point: CurvePoint, baseline_seconds: float | None) -> float | None:
    if baseline_seconds is None:
        return None
    return baseline_seconds * point.remaining_fraction


def _relative_speedup(baseline: float, current: float) -> float:
    if baseline <= 0.0:
        return 1.0 if current <= 0.0 else 0.0
    return float("inf") if current <= 0.0 else baseline / current


def _remaining_fraction(baseline: float, current: float) -> float:
    if baseline <= 0.0:
        return 1.0 if current <= 0.0 else float("inf")
    return current / baseline


def write_curve_csv(
    path: Path,
    curves: Sequence[tuple[str, Sequence[CurvePoint]]],
    baseline_seconds: float | None,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "policy",
                "budget",
                "model_cost",
                "a2a_speedup",
                "a2a_remaining_fraction",
                "estimated_a2a_seconds",
                "actions",
            ]
        )
        for policy, points in curves:
            for point in points:
                writer.writerow(
                    [
                        policy,
                        point.budget,
                        f"{point.cost:.9g}",
                        "inf" if math.isinf(point.speedup) else f"{point.speedup:.9g}",
                        f"{point.remaining_fraction:.9g}",
                        "" if baseline_seconds is None else f"{_estimated_seconds(point, baseline_seconds):.9g}",
                        ";".join(point.actions),
                    ]
                )


def _finite_speedup_cap(curves: Sequence[Sequence[CurvePoint]]) -> float:
    finite = [
        point.speedup for points in curves for point in points if math.isfinite(point.speedup) and point.speedup > 0.0
    ]
    return max(1.25, max(finite, default=1.0) * 1.15)


def _point_with_budget(point: CurvePoint, budget: int, baseline: float) -> CurvePoint:
    return CurvePoint(
        budget=budget,
        cost=point.cost,
        speedup=_relative_speedup(baseline, point.cost),
        remaining_fraction=_remaining_fraction(baseline, point.cost),
        actions=point.actions,
    )


def include_route_count_swap_baseline(route_count: SwapCurve, best_found: SwapCurve) -> SwapCurve:
    """Ensure the best-found curve never discards a known route-count solution."""

    baseline = best_found.points[0].cost
    points: list[CurvePoint] = []
    mappings = []
    best_route_count_idx = 0
    for budget, candidate in enumerate(best_found.points):
        if route_count.points[budget].cost < route_count.points[best_route_count_idx].cost:
            best_route_count_idx = budget
        route_count_point = route_count.points[best_route_count_idx]
        if route_count_point.cost < candidate.cost:
            points.append(_point_with_budget(route_count_point, budget, baseline))
            mappings.append(route_count.mappings[best_route_count_idx])
        else:
            points.append(candidate)
            mappings.append(best_found.mappings[budget])
    return SwapCurve(points=tuple(points), mappings=tuple(mappings))


def include_route_count_replica_baseline(route_count: ReplicaCurve, best_found: ReplicaCurve) -> ReplicaCurve:
    """Keep the best known layout that uses no more than the stated budget."""

    baseline = best_found.points[0].cost
    route_count_by_budget = {
        point.budget: (point, copies) for point, copies in zip(route_count.points, route_count.copies, strict=True)
    }
    points: list[CurvePoint] = []
    copies_by_budget = []
    best_point: CurvePoint | None = None
    best_copies = None
    for candidate, copies in zip(best_found.points, best_found.copies, strict=True):
        route_count_point, route_count_copies = route_count_by_budget[candidate.budget]
        if route_count_point.cost < candidate.cost:
            selected_point = route_count_point
            selected_copies = route_count_copies
        else:
            selected_point = candidate
            selected_copies = copies
        if best_point is not None and best_point.cost < selected_point.cost:
            selected_point = best_point
            selected_copies = best_copies
        best_point = selected_point
        best_copies = selected_copies
        points.append(_point_with_budget(selected_point, candidate.budget, baseline))
        copies_by_budget.append(selected_copies)
    return ReplicaCurve(points=tuple(points), copies=tuple(copies_by_budget))


def append_full_replication_endpoint(
    snapshot: RouteSnapshot,
    curve: ReplicaCurve,
) -> ReplicaCurve:
    """Append the ideal full-replication endpoint, which requires bypassing runtime collectives."""

    full_budget = snapshot.full_replica_slots_per_rank
    if curve.points[-1].budget == full_budget:
        return curve
    full_copies = torch.ones((snapshot.num_experts, snapshot.ep_size), dtype=torch.bool)
    endpoint = CurvePoint(
        budget=full_budget,
        cost=0.0,
        speedup=_relative_speedup(curve.points[0].cost, 0.0),
        remaining_fraction=_remaining_fraction(curve.points[0].cost, 0.0),
        actions=("replicate every expert on every rank",),
    )
    return ReplicaCurve(points=(*curve.points, endpoint), copies=(*curve.copies, full_copies))


def plot_speedup_curves(
    path: Path,
    title: str,
    xlabel: str,
    route_count: Sequence[CurvePoint],
    best_found: Sequence[CurvePoint],
    dpi: int,
    replica_axis: bool = False,
) -> None:
    cap = _finite_speedup_cap((route_count, best_found))
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    infinity_labels: set[tuple[int, float]] = set()
    policies = (
        ("Route-count greedy heuristic", route_count, "#D1495B", "o"),
        ("Best found (<= budget, route-count included)", best_found, "#2C7FB8", "s"),
    )
    for label, points, color, marker in policies:
        xs = [point.budget for point in points]
        ys = [finite_plot_speedup(point.speedup, cap) for point in points]
        ax.plot(xs, ys, color=color, marker=marker, linewidth=2.1, markersize=4.5, label=label)
        for x, point, y in zip(xs, points, ys, strict=True):
            infinity_key = (x, y)
            if math.isinf(point.speedup) and infinity_key not in infinity_labels:
                infinity_labels.add(infinity_key)
                ax.annotate(
                    r"$\infty$",
                    (x, y),
                    xytext=(-4, 5),
                    textcoords="offset points",
                    ha="right",
                    color="#333333",
                    fontsize=11,
                    fontweight="bold",
                )

    ax.axhline(1.0, color="#555555", linewidth=1.0, linestyle="--")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Idealized exclusive A2A speedup estimate")
    ax.grid(axis="both", alpha=0.22)
    ax.legend(frameon=False, loc="best")
    if replica_axis:
        ax.set_xscale("symlog", linthresh=2, linscale=1, base=2)
        ax.set_xlim(0, max((point.budget for point in (*route_count, *best_found)), default=1))
        finite_values = [point.speedup for point in (*route_count, *best_found) if math.isfinite(point.speedup)]
        if max(finite_values, default=1.0) >= 4.0:
            ax.set_yscale("log", base=2)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(
        bottom=0.95 if not replica_axis else 0.9,
        top=cap * 1.08 if infinity_labels else None,
    )
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _joint_grid(
    snapshot: RouteSnapshot,
    swap_curve: SwapCurve,
    replica_budgets: Sequence[int],
    model: HierMoEPerfModel,
    best_found: bool,
) -> np.ndarray:
    baseline = swap_curve.points[0].cost
    grid = np.zeros((len(replica_budgets), len(swap_curve.points)), dtype=np.float64)
    max_replica = max(replica_budgets)
    for swap_idx, mapping in enumerate(swap_curve.mappings):
        curve: ReplicaCurve
        if best_found:
            route_count_curve = route_count_greedy_replica_curve(
                snapshot,
                max_replica,
                model,
                mapping,
                budgets=replica_budgets,
            )
            curve = best_found_replica_curve(
                snapshot,
                max_replica,
                model,
                mapping,
                budgets=replica_budgets,
            )
            curve = include_route_count_replica_baseline(route_count_curve, curve)
        else:
            curve = route_count_greedy_replica_curve(
                snapshot,
                max_replica,
                model,
                mapping,
                budgets=replica_budgets,
            )
        for row, point in enumerate(curve.points):
            grid[row, swap_idx] = _relative_speedup(baseline, point.cost)
    return grid


def write_joint_csv(
    path: Path,
    route_count: np.ndarray,
    best_found: np.ndarray,
    replica_budgets: Sequence[int],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "swap_pairs", "replica_slots_per_rank", "a2a_speedup"])
        for policy, grid in (("route_count_greedy", route_count), ("best_found_heuristic", best_found)):
            for row, replica_budget in enumerate(replica_budgets):
                for swap_budget in range(grid.shape[1]):
                    value = grid[row, swap_budget]
                    writer.writerow(
                        [
                            policy,
                            swap_budget,
                            replica_budget,
                            "inf" if math.isinf(value) else f"{value:.9g}",
                        ]
                    )


def plot_joint_heatmaps(
    path: Path,
    route_count: np.ndarray,
    best_found: np.ndarray,
    replica_budgets: Sequence[int],
    dpi: int,
) -> None:
    finite = np.concatenate((route_count[np.isfinite(route_count)], best_found[np.isfinite(best_found)]))
    cap = max(1.25, float(finite.max(initial=1.0)) * 1.08)
    plot_route_count = np.where(np.isfinite(route_count), route_count, cap)
    plot_best_found = np.where(np.isfinite(best_found), best_found, cap)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True, sharey=True)
    image = None
    for ax, title, grid, raw in zip(
        axes,
        ("Route-count greedy heuristic", "Best-found (route-count included)"),
        (plot_route_count, plot_best_found),
        (route_count, best_found),
        strict=True,
    ):
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=1.0, vmax=cap)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Expert swap pairs")
        ax.set_xticks(range(grid.shape[1]))
        ax.set_yticks(range(len(replica_budgets)), labels=[str(value) for value in replica_budgets])
        for row in range(grid.shape[0]):
            for col in range(grid.shape[1]):
                label = r"$\infty$" if math.isinf(raw[row, col]) else f"{raw[row, col]:.2f}x"
                color = "white" if grid[row, col] > (1.0 + cap) / 2.0 else "black"
                ax.text(col, row, label, ha="center", va="center", fontsize=7.5, color=color)
    axes[0].set_ylabel("Replica slots per rank")
    assert image is not None
    fig.colorbar(image, ax=axes, label="Idealized A2A speedup estimate", shrink=0.86)
    fig.suptitle("Joint swap + replica traffic estimate", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _best_point(points: Sequence[CurvePoint]) -> dict[str, float | int | str]:
    point = min(points, key=lambda item: item.cost)
    return {
        "budget": point.budget,
        "model_cost": point.cost,
        "speedup": "inf" if math.isinf(point.speedup) else point.speedup,
        "remaining_fraction": point.remaining_fraction,
    }


def main() -> None:
    args = parse_args()
    snapshot: RouteSnapshot = load_route_snapshot(args.snapshot)
    model = HierMoEPerfModel.from_path(str(args.perf_model_path) if args.perf_model_path else None)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    route_count_swap = route_count_greedy_swap_curve(snapshot, args.max_swap_pairs, model)
    best_found_swap = best_found_swap_curve(
        snapshot,
        args.max_swap_pairs,
        model,
        candidate_limit=args.best_found_swap_candidate_limit,
    )
    best_found_swap = include_route_count_swap_baseline(route_count_swap, best_found_swap)
    full_replica_budget = snapshot.full_replica_slots_per_rank
    if args.extended_replica_budgets:
        replica_budgets = sample_replica_budgets(
            full_replica_budget,
            practical_max=args.practical_replica_slots,
        )
    else:
        replica_budgets = tuple(range(min(full_replica_budget, args.practical_replica_slots) + 1))
        if full_replica_budget not in replica_budgets:
            replica_budgets = (*replica_budgets, full_replica_budget)
    searched_replica_budgets = tuple(
        budget for budget in replica_budgets if budget < snapshot.full_replica_slots_per_rank
    )
    max_searched_replica_budget = max(searched_replica_budgets, default=0)
    route_count_replica = route_count_greedy_replica_curve(
        snapshot,
        max_searched_replica_budget,
        model,
        budgets=searched_replica_budgets,
    )
    best_found_replica = best_found_replica_curve(
        snapshot,
        max_searched_replica_budget,
        model,
        budgets=searched_replica_budgets,
    )
    best_found_replica = include_route_count_replica_baseline(route_count_replica, best_found_replica)
    if snapshot.full_replica_slots_per_rank in replica_budgets:
        route_count_replica = append_full_replication_endpoint(snapshot, route_count_replica)
        best_found_replica = append_full_replication_endpoint(snapshot, best_found_replica)

    write_curve_csv(
        output_dir / "expert_swap_a2a_speedup.csv",
        (("route_count_greedy", route_count_swap.points), ("best_found_heuristic", best_found_swap.points)),
        args.baseline_a2a_seconds,
    )
    write_curve_csv(
        output_dir / "expert_replica_a2a_speedup.csv",
        (("route_count_greedy", route_count_replica.points), ("best_found_heuristic", best_found_replica.points)),
        args.baseline_a2a_seconds,
    )
    title_suffix = f"step {snapshot.step}, {snapshot.layer_key}, call {snapshot.call_index}"
    plot_speedup_curves(
        output_dir / "expert_swap_a2a_speedup.png",
        f"Expert swap traffic estimate\n{title_suffix}",
        "Configured disjoint pair budget per layer",
        route_count_swap.points,
        best_found_swap.points,
        args.dpi,
    )
    plot_speedup_curves(
        output_dir / "expert_replica_a2a_speedup.png",
        f"Expert replica traffic estimate\n{title_suffix}",
        "Replica slot budget per rank",
        route_count_replica.points,
        best_found_replica.points,
        args.dpi,
        replica_axis=True,
    )

    summary: dict[str, object] = {
        "snapshot": {
            "path": str(args.snapshot.expanduser().resolve()),
            "step": snapshot.step,
            "layer_key": snapshot.layer_key,
            "call_index": snapshot.call_index,
            "ep_size": snapshot.ep_size,
            "num_experts": snapshot.num_experts,
            "tokens_per_rank": [int(routes.shape[0]) for routes in snapshot.routes_by_rank],
            "top_k": int(snapshot.routes_by_rank[0].shape[1]),
            "hierarchy_group_sizes": list(snapshot.hierarchy.group_sizes),
            "selected_dim": snapshot.communication_dimension,
        },
        "scope": (
            "topology-only dispatch + combine traffic heuristic; zero transfer, planning, memory, compute, "
            "gradient-sync, and local-only collective cost; independent nearest-copy assignment is not a "
            "mathematical lower bound or a prediction of the current runtime"
        ),
        "perf_model_source": model.source,
        "dimension_policy": (
            f"fixed to runtime-selected dimension {snapshot.communication_dimension} for all counterfactual layouts"
        ),
        "best_found_definition": (
            "weighted candidate shortlist re-evaluated with the same idealized heuristic model; "
            "known route-count-greedy heuristic solutions are included"
        ),
        "best_found_swap_candidate_limit": args.best_found_swap_candidate_limit,
        "route_count_swap_best": _best_point(route_count_swap.points),
        "best_found_swap_best": _best_point(best_found_swap.points),
        "route_count_replica_best": _best_point(route_count_replica.points),
        "best_found_replica_best": _best_point(best_found_replica.points),
    }

    if not args.skip_joint:
        joint_budgets = tuple(
            sorted(
                {min(snapshot.full_replica_slots_per_rank, max(0, int(value))) for value in args.joint_replica_budgets}
            )
        )
        if 0 not in joint_budgets:
            joint_budgets = (0, *joint_budgets)
        route_count_joint = _joint_grid(snapshot, route_count_swap, joint_budgets, model, best_found=False)
        best_found_joint = _joint_grid(snapshot, best_found_swap, joint_budgets, model, best_found=True)
        write_joint_csv(
            output_dir / "joint_swap_replica_a2a_speedup.csv", route_count_joint, best_found_joint, joint_budgets
        )
        plot_joint_heatmaps(
            output_dir / "joint_swap_replica_a2a_speedup.png",
            route_count_joint,
            best_found_joint,
            joint_budgets,
            args.dpi,
        )
        summary["joint_replica_budgets"] = list(joint_budgets)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
