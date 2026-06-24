#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Plot MoE token distribution over training steps by expert group.

Input:
    A VeOmni MoE monitor JSONL file, normally named
    ``moe_monitor_rank0.jsonl``.  Each row is one training step and contains
    either ``rank_to_rank_token_expert_counts`` or ``expert_counts``.

Output:
    1. A CSV with columns ``step, layer, expert_group,
       token_expert_assignments, token_distribution``.
    2. A stacked-area plot whose x-axis is the training step and whose y-axis
       is the normalized token-expert assignment distribution for each expert
       group.  Groups can come from actual EP rank-to-rank routing or from
       contiguous expert-count splits.

Example:
    python profile/scripts/plot_expert_group_token_distribution.py \\
        --run-dir profile/runs/qwen3vl_a3b_veomni_ep8_60step \\
        --layers 4 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DEFAULT_LAYERS = (4, 8)


@dataclass(frozen=True)
class LayerGroupPoint:
    """One layer/group observation at one training step.

    Attributes:
        step: Training step recorded in the monitor row.
        layer: Zero-based layer index as stored in the monitor payload.
        expert_group: Destination EP rank for rank-to-rank routing, or a
            contiguous expert group from ``expert_counts``.
        token_expert_assignments: Top-k expanded token-expert assignments.
        token_distribution: Fraction of the layer's assignments routed to this
            expert group at ``step``.
    """

    step: int
    layer: int
    expert_group: int
    token_expert_assignments: int
    token_distribution: float


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for monitor loading and plot output."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "Profile run directory containing moe_monitor/moe_monitor_rank0.jsonl. "
            "Used when --monitor-jsonl is not provided."
        ),
    )
    parser.add_argument(
        "--monitor-jsonl",
        type=Path,
        default=None,
        help="Explicit path to moe_monitor_rank0.jsonl.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_LAYERS),
        help="Layer indices to plot. By default these are zero-based monitor indices.",
    )
    parser.add_argument(
        "--one-based-layers",
        action="store_true",
        help="Interpret --layers as one-based labels and convert them to zero-based indices.",
    )
    parser.add_argument(
        "--expert-groups",
        type=int,
        default=None,
        help=(
            "Number of contiguous expert groups when using expert_counts. "
            "Inferred from rank-to-rank data or defaults to 8 when omitted."
        ),
    )
    parser.add_argument(
        "--group-source",
        choices=("auto", "rank_to_rank", "expert_counts"),
        default="auto",
        help=(
            "Source used to build groups. auto prefers actual rank-to-rank EP "
            "routing and falls back to expert_counts; rank_to_rank requires "
            "rank-to-rank payloads; expert_counts forces contiguous expert splits."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for plot images. Defaults to profile/figures/<run-name>.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory for CSV outputs. Defaults to profile/processed/<run-name>.",
    )
    parser.add_argument(
        "--figure-name",
        default=None,
        help="Output PNG filename. Defaults to a source/layer-specific filename.",
    )
    parser.add_argument(
        "--plot-average-top-groups",
        action="store_true",
        help=(
            "Also plot average token share over the whole run for each selected "
            "layer, keeping the largest groups and merging the rest into Others."
        ),
    )
    parser.add_argument(
        "--top-groups",
        type=int,
        default=10,
        help="Number of largest groups to show in average top-group plots.",
    )
    parser.add_argument(
        "--plot-step-top-groups",
        action="store_true",
        help=(
            "Also plot token share at selected training steps, keeping the "
            "largest groups and merging the rest into Others."
        ),
    )
    parser.add_argument(
        "--target-steps",
        type=int,
        nargs="+",
        default=None,
        help="Training steps to plot when --plot-step-top-groups is set, for example --target-steps 200.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output PNG resolution.")
    return parser.parse_args()


def resolve_monitor_path(run_dir: Path | None, monitor_jsonl: Path | None) -> Path:
    """Return the monitor JSONL path from either an explicit file or a run dir.

    Args:
        run_dir: Profile run directory that contains ``moe_monitor/``.
        monitor_jsonl: Direct path to the monitor JSONL file.

    Returns:
        Resolved path to ``moe_monitor_rank0.jsonl``.

    Raises:
        FileNotFoundError: If the resolved monitor file does not exist.
        ValueError: If neither input is provided.
    """

    if monitor_jsonl is not None:
        path = monitor_jsonl
    elif run_dir is not None:
        path = run_dir / "moe_monitor" / "moe_monitor_rank0.jsonl"
    else:
        raise ValueError("Provide either --run-dir or --monitor-jsonl.")

    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Monitor JSONL not found: {path}")
    return path


def infer_run_name(run_dir: Path | None, monitor_jsonl: Path) -> str:
    """Infer a stable run name for default output directories."""

    if run_dir is not None:
        return run_dir.expanduser().resolve().name
    if monitor_jsonl.parent.name == "moe_monitor":
        return monitor_jsonl.parent.parent.name
    return monitor_jsonl.stem


def infer_output_relative_dir(run_dir: Path | None, monitor_jsonl: Path, profile_root: Path) -> Path:
    """Infer output subdirectories from ``profile/runs``.

    Examples:
        ``profile/runs/rl/<run>`` -> ``rl/<run>``
        ``profile/runs/pretrain/<run>`` -> ``pretrain/<run>``
        old ``profile/runs/<run>`` -> ``<run>``
    """

    if run_dir is not None:
        resolved_run_dir = run_dir.expanduser().resolve()
    elif monitor_jsonl.parent.name == "moe_monitor":
        resolved_run_dir = monitor_jsonl.parent.parent.resolve()
    else:
        return Path(monitor_jsonl.stem)

    runs_root = profile_root / "runs"
    try:
        relative = resolved_run_dir.relative_to(runs_root.resolve())
    except ValueError:
        return Path(resolved_run_dir.name)
    return relative


def profile_root_from_script() -> Path:
    """Return ``VeOmni/profile`` based on this script's location."""

    return Path(__file__).resolve().parents[1]


def step_from_row(row: dict, fallback_step: int) -> int:
    """Extract the training step from a monitor row."""

    if isinstance(row.get("step"), int):
        return int(row["step"])
    step_range = row.get("step_range")
    if isinstance(step_range, list) and step_range:
        return int(step_range[-1])
    return fallback_step


def group_counts_from_rank_to_rank(row: dict, layer: int) -> list[int] | None:
    """Return destination expert-group counts from rank-to-rank payload.

    Args:
        row: One monitor JSON object.
        layer: Zero-based layer index.

    Returns:
        A list whose ``i``-th value is the token-expert assignment count routed
        to destination EP rank ``i``.  Returns ``None`` when rank-to-rank data
        is unavailable.
    """

    matrices = row.get("rank_to_rank_token_expert_counts")
    if not isinstance(matrices, list) or layer >= len(matrices):
        return None

    layer_matrix = matrices[layer]
    if not layer_matrix:
        return None

    group_count = len(layer_matrix[0])
    counts = [0 for _ in range(group_count)]
    for src_counts in layer_matrix:
        for dst_rank, value in enumerate(src_counts):
            counts[dst_rank] += int(value)
    return counts


def group_counts_from_experts(row: dict, layer: int, expert_groups: int | None) -> list[int]:
    """Group contiguous expert counts according to the default EP placement.

    Args:
        row: One monitor JSON object containing ``expert_counts``.
        layer: Zero-based layer index.
        expert_groups: Number of contiguous expert groups.  If omitted, it is
            inferred from ``rank_to_rank_token_expert_counts`` when present,
            otherwise defaults to 8 for the current EP=8 experiments.

    Returns:
        Token-expert assignment counts per expert group.
    """

    expert_counts = row.get("expert_counts")
    if not isinstance(expert_counts, list) or layer >= len(expert_counts):
        raise ValueError(f"Layer {layer} is missing from expert_counts.")

    counts = [int(value) for value in expert_counts[layer]]
    if expert_groups is None:
        rank_to_rank = row.get("rank_to_rank_token_expert_counts")
        if isinstance(rank_to_rank, list) and rank_to_rank and rank_to_rank[0]:
            expert_groups = len(rank_to_rank[0])
        else:
            expert_groups = 8

    if len(counts) % expert_groups != 0:
        raise ValueError(
            f"Cannot split {len(counts)} experts into {expert_groups} equal groups."
        )

    group_size = len(counts) // expert_groups
    return [
        sum(counts[group * group_size : (group + 1) * group_size])
        for group in range(expert_groups)
    ]


def iter_distribution_points(
    monitor_jsonl: Path,
    layers: Iterable[int],
    expert_groups: int | None,
    group_source: str,
) -> list[LayerGroupPoint]:
    """Load monitor rows and return normalized layer/group time series.

    Args:
        monitor_jsonl: Path to ``moe_monitor_rank0.jsonl``.
        layers: Zero-based layer indices to extract.
        expert_groups: Optional number of contiguous expert groups for payloads
            without rank-to-rank matrices, or when ``group_source`` is
            ``expert_counts``.
        group_source: ``auto``, ``rank_to_rank``, or ``expert_counts``.

    Returns:
        A flat list of ``LayerGroupPoint`` records.
    """

    points: list[LayerGroupPoint] = []
    target_layers = list(layers)
    with monitor_jsonl.open(encoding="utf-8") as reader:
        for row_index, line in enumerate(reader, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            step = step_from_row(row, fallback_step=row_index)
            for layer in target_layers:
                if group_source == "expert_counts":
                    counts = group_counts_from_experts(row, layer, expert_groups)
                else:
                    counts = group_counts_from_rank_to_rank(row, layer)
                    if counts is None:
                        if group_source == "rank_to_rank":
                            raise ValueError(
                                f"Layer {layer} at step {step} has no rank-to-rank data."
                            )
                        counts = group_counts_from_experts(row, layer, expert_groups)
                total = sum(counts)
                if total <= 0:
                    raise ValueError(f"Layer {layer} at step {step} has no routed tokens.")
                for expert_group, count in enumerate(counts):
                    points.append(
                        LayerGroupPoint(
                            step=step,
                            layer=layer,
                            expert_group=expert_group,
                            token_expert_assignments=count,
                            token_distribution=count / total,
                        )
                    )
    return points


def write_distribution_csv(points: list[LayerGroupPoint], output_path: Path) -> None:
    """Write normalized group distributions for downstream analysis."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(
            writer_file,
            fieldnames=[
                "step",
                "layer",
                "expert_group",
                "token_expert_assignments",
                "token_distribution",
            ],
        )
        writer.writeheader()
        for point in points:
            writer.writerow(point.__dict__)


def average_top_group_rows(
    points: list[LayerGroupPoint],
    layer: int,
    layer_label: int,
    top_groups: int,
) -> list[dict[str, int | float | str | bool]]:
    """Return top group shares for one layer over the full training run."""

    layer_points = [point for point in points if point.layer == layer]
    if not layer_points:
        return []

    steps = sorted({point.step for point in layer_points})
    groups = sorted({point.expert_group for point in layer_points})
    group_token_sums = {
        group: sum(
            point.token_expert_assignments
            for point in layer_points
            if point.expert_group == group
        )
        for group in groups
    }
    group_mean_distributions = {}
    for group in groups:
        values_by_step = {
            point.step: point.token_distribution
            for point in layer_points
            if point.expert_group == group
        }
        group_mean_distributions[group] = sum(values_by_step.get(step, 0.0) for step in steps) / len(steps)

    total_tokens = sum(group_token_sums.values())
    if total_tokens <= 0:
        return []

    top_group_count = max(0, min(top_groups, len(groups)))
    top_group_ids = [
        group
        for group, _ in sorted(
            group_token_sums.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_group_count]
    ]
    rows: list[dict[str, int | float | str | bool]] = []
    for rank, group in enumerate(top_group_ids, start=1):
        token_sum = group_token_sums[group]
        rows.append(
            {
                "layer": layer,
                "layer_label": layer_label,
                "display_rank": rank,
                "expert_group": group,
                "display_name": f"Group {group}",
                "is_others": False,
                "steps": len(steps),
                "token_expert_assignments_sum": token_sum,
                "total_token_distribution": token_sum / total_tokens,
                "mean_step_token_distribution": group_mean_distributions[group],
            }
        )

    other_groups = [group for group in groups if group not in set(top_group_ids)]
    if other_groups:
        other_token_sum = sum(group_token_sums[group] for group in other_groups)
        rows.append(
            {
                "layer": layer,
                "layer_label": layer_label,
                "display_rank": len(rows) + 1,
                "expert_group": -1,
                "display_name": "Others",
                "is_others": True,
                "steps": len(steps),
                "token_expert_assignments_sum": other_token_sum,
                "total_token_distribution": other_token_sum / total_tokens,
                "mean_step_token_distribution": sum(
                    group_mean_distributions[group] for group in other_groups
                ),
            }
        )
    return rows


def write_average_top_groups_csv(rows: list[dict[str, int | float | str | bool]], output_path: Path) -> None:
    """Write average top-group token shares for downstream analysis."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layer",
        "layer_label",
        "display_rank",
        "expert_group",
        "display_name",
        "is_others",
        "steps",
        "token_expert_assignments_sum",
        "total_token_distribution",
        "mean_step_token_distribution",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def step_top_group_rows(
    points: list[LayerGroupPoint],
    layer: int,
    layer_label: int,
    step: int,
    top_groups: int,
) -> list[dict[str, int | float | str | bool]]:
    """Return top group shares for one layer at a selected step."""

    layer_points = [point for point in points if point.layer == layer]
    step_points = [point for point in layer_points if point.step == step]
    if not step_points:
        available_steps = sorted({point.step for point in layer_points})
        if not available_steps:
            raise ValueError(f"Layer {layer_label} has no token-distribution points.")
        raise ValueError(
            f"Layer {layer_label} has no token-distribution points at step {step}; "
            f"available range is {available_steps[0]}..{available_steps[-1]}."
        )

    total_tokens = sum(point.token_expert_assignments for point in step_points)
    if total_tokens <= 0:
        return []

    top_group_count = max(0, min(top_groups, len(step_points)))
    top_points = sorted(
        step_points,
        key=lambda point: (-point.token_expert_assignments, point.expert_group),
    )[:top_group_count]
    top_group_ids = {point.expert_group for point in top_points}

    rows: list[dict[str, int | float | str | bool]] = []
    for rank, point in enumerate(top_points, start=1):
        rows.append(
            {
                "step": step,
                "layer": layer,
                "layer_label": layer_label,
                "display_rank": rank,
                "expert_group": point.expert_group,
                "display_name": f"Group {point.expert_group}",
                "is_others": False,
                "token_expert_assignments": point.token_expert_assignments,
                "token_distribution": point.token_expert_assignments / total_tokens,
            }
        )

    other_points = [point for point in step_points if point.expert_group not in top_group_ids]
    if other_points:
        other_tokens = sum(point.token_expert_assignments for point in other_points)
        rows.append(
            {
                "step": step,
                "layer": layer,
                "layer_label": layer_label,
                "display_rank": len(rows) + 1,
                "expert_group": -1,
                "display_name": "Others",
                "is_others": True,
                "token_expert_assignments": other_tokens,
                "token_distribution": other_tokens / total_tokens,
            }
        )
    return rows


def write_step_top_groups_csv(rows: list[dict[str, int | float | str | bool]], output_path: Path) -> None:
    """Write selected-step top-group token shares for downstream analysis."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "layer",
        "layer_label",
        "display_rank",
        "expert_group",
        "display_name",
        "is_others",
        "token_expert_assignments",
        "token_distribution",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_distribution(
    points: list[LayerGroupPoint],
    layers: list[int],
    layer_labels: list[int],
    output_path: Path,
    dpi: int,
) -> None:
    """Render a stacked area chart for selected layers.

    Args:
        points: Flat layer/group observations from ``iter_distribution_points``.
        layers: Zero-based layer indices to plot.
        layer_labels: Reader-facing layer labels to render in subplot titles.
        output_path: Destination PNG path.
        dpi: PNG resolution.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    layer_count = len(layers)
    fig, axes = plt.subplots(1, layer_count, figsize=(5.0 * layer_count, 3.8), sharey=True)
    if layer_count == 1:
        axes = [axes]

    max_group = max((point.expert_group for point in points), default=0)
    color_map = "tab20" if max_group >= 10 else "tab10"
    colors = plt.get_cmap(color_map).colors
    for axis, layer, layer_label in zip(axes, layers, layer_labels, strict=True):
        layer_points = [point for point in points if point.layer == layer]
        steps = sorted({point.step for point in layer_points})
        groups = sorted({point.expert_group for point in layer_points})
        series = []
        for group in groups:
            values_by_step = {
                point.step: point.token_distribution
                for point in layer_points
                if point.expert_group == group
            }
            series.append([values_by_step.get(step, 0.0) for step in steps])

        axis.stackplot(
            steps,
            series,
            labels=[f"Group {group}" for group in groups],
            colors=[colors[group % len(colors)] for group in groups],
            linewidth=0.0,
            alpha=0.86,
        )
        axis.set_title(f"Layer {layer_label}", fontsize=13, weight="bold")
        axis.set_xlabel("Training Iterations")
        axis.set_xlim(min(steps), max(steps))
        axis.set_ylim(0.0, 1.0)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        axis.grid(axis="y", color="#d7d7d7", linewidth=0.6, alpha=0.8)

    axes[0].set_ylabel("Token Distribution")
    handles, labels = axes[-1].get_legend_handles_labels()
    legend_cols = min(8, len(labels))
    legend_rows = max(1, math.ceil(len(labels) / legend_cols))
    legend_band_inches = 0.38 * legend_rows + 0.35
    figure_height = max(3.8, 2.8 + legend_band_inches)
    fig.set_size_inches(5.2 * layer_count, figure_height, forward=True)
    bottom_margin = min(0.62, (legend_band_inches + 0.20) / figure_height)
    legend_y = max(0.025, (0.12 * legend_rows) / figure_height)
    fig.tight_layout(rect=(0.02, bottom_margin, 1.0, 0.98))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=legend_cols,
        frameon=False,
        bbox_to_anchor=(0.5, legend_y),
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.6,
        labelspacing=0.6,
        borderaxespad=0.0,
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_average_top_groups(
    rows: list[dict[str, int | float | str | bool]],
    layer_label: int,
    output_path: Path,
    dpi: int,
) -> None:
    """Render a single-layer average top-group stacked bar chart."""

    if not rows:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: int(row["display_rank"]))
    color_map = plt.get_cmap("tab20").colors
    colors = [
        "#cfcfcf" if bool(row["is_others"]) else color_map[int(row["expert_group"]) % len(color_map)]
        for row in rows
    ]
    labels = [
        f"{row['display_name']} ({float(row['total_token_distribution']) * 100.0:.1f}%)"
        for row in rows
    ]

    legend_cols = min(4, len(labels))
    legend_rows = max(1, math.ceil(len(labels) / legend_cols))
    fig_height = 2.5 + 0.34 * legend_rows
    fig, axis = plt.subplots(figsize=(10.8, fig_height))

    left = 0.0
    handles = []
    for row, color, label in zip(rows, colors, labels, strict=True):
        width = float(row["total_token_distribution"])
        handle = axis.barh(
            [0],
            [width],
            left=[left],
            color=color,
            edgecolor="white",
            linewidth=0.7,
            height=0.42,
            label=label,
        )[0]
        handles.append(handle)
        left += width

    axis.set_xlim(0.0, 1.0)
    axis.set_yticks([0])
    axis.set_yticklabels([f"Layer {layer_label} avg"])
    axis.set_xlabel("Average token share over training")
    axis.set_title(f"Average token distribution for Layer {layer_label}", pad=12)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.grid(axis="x", color="#d7d7d7", linewidth=0.6, alpha=0.8)
    axis.set_axisbelow(True)

    top_margin = max(0.40, 1.0 - (0.34 * legend_rows + 0.28) / fig_height)
    fig.subplots_adjust(top=top_margin, left=0.12, right=0.985, bottom=0.22)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_cols,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.4,
        labelspacing=0.55,
        borderaxespad=0.0,
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_step_top_groups(
    rows: list[dict[str, int | float | str | bool]],
    layer_label: int,
    step: int,
    output_path: Path,
    dpi: int,
) -> None:
    """Render a single-layer selected-step top-group stacked bar chart."""

    if not rows:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: int(row["display_rank"]))
    color_map = plt.get_cmap("tab20").colors
    colors = [
        "#cfcfcf" if bool(row["is_others"]) else color_map[int(row["expert_group"]) % len(color_map)]
        for row in rows
    ]
    labels = [
        f"{row['display_name']} ({float(row['token_distribution']) * 100.0:.1f}%)"
        for row in rows
    ]

    legend_cols = min(4, len(labels))
    legend_rows = max(1, math.ceil(len(labels) / legend_cols))
    fig_height = 2.5 + 0.34 * legend_rows
    fig, axis = plt.subplots(figsize=(10.8, fig_height))

    left = 0.0
    handles = []
    for row, color, label in zip(rows, colors, labels, strict=True):
        width = float(row["token_distribution"])
        handle = axis.barh(
            [0],
            [width],
            left=[left],
            color=color,
            edgecolor="white",
            linewidth=0.7,
            height=0.42,
            label=label,
        )[0]
        handles.append(handle)
        left += width

    axis.set_xlim(0.0, 1.0)
    axis.set_yticks([0])
    axis.set_yticklabels([f"Layer {layer_label} step {step}"])
    axis.set_xlabel(f"Token share at training step {step}")
    axis.set_title(f"Token distribution for Layer {layer_label} at Step {step}", pad=12)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.grid(axis="x", color="#d7d7d7", linewidth=0.6, alpha=0.8)
    axis.set_axisbelow(True)

    top_margin = max(0.40, 1.0 - (0.34 * legend_rows + 0.28) / fig_height)
    fig.subplots_adjust(top=top_margin, left=0.13, right=0.985, bottom=0.22)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_cols,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.4,
        labelspacing=0.55,
        borderaxespad=0.0,
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    """Load monitor data, write CSV, and save the expert-group distribution plot."""

    args = parse_args()
    layers = [layer - 1 for layer in args.layers] if args.one_based_layers else list(args.layers)
    layer_labels = list(args.layers) if args.one_based_layers else list(layers)
    if any(layer < 0 for layer in layers):
        raise ValueError(f"Layer indices must be non-negative after conversion: {layers}")

    monitor_jsonl = resolve_monitor_path(args.run_dir, args.monitor_jsonl)
    run_name = infer_run_name(args.run_dir, monitor_jsonl)
    profile_root = profile_root_from_script()
    output_relative_dir = infer_output_relative_dir(args.run_dir, monitor_jsonl, profile_root)
    output_dir = args.output_dir or profile_root / "figures" / output_relative_dir
    processed_dir = args.processed_dir or profile_root / "processed" / output_relative_dir
    layer_suffix = "_".join(str(layer_label) for layer_label in layer_labels)
    source_suffix = args.group_source
    if args.expert_groups is not None:
        source_suffix = f"{source_suffix}_{args.expert_groups}groups"
    if args.group_source == "auto" and args.expert_groups is None:
        default_stem = f"expert_group_token_distribution_layers_{layer_suffix}"
    else:
        default_stem = f"expert_group_token_distribution_{source_suffix}_layers_{layer_suffix}"
    figure_name = args.figure_name or f"{default_stem}.png"

    points = iter_distribution_points(monitor_jsonl, layers, args.expert_groups, args.group_source)
    output_stem = Path(figure_name).stem if args.figure_name else default_stem
    csv_path = processed_dir / f"{output_stem}.csv"
    figure_path = output_dir / figure_name
    write_distribution_csv(points, csv_path)
    plot_distribution(points, layers, layer_labels, figure_path, dpi=args.dpi)

    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote figure: {figure_path}")

    if args.plot_average_top_groups:
        if args.top_groups <= 0:
            raise ValueError("--top-groups must be positive.")
        average_rows = []
        for layer, layer_label in zip(layers, layer_labels, strict=True):
            average_rows.extend(
                average_top_group_rows(
                    points,
                    layer=layer,
                    layer_label=layer_label,
                    top_groups=args.top_groups,
                )
            )
        average_stem = f"expert_group_token_average_top{args.top_groups}_layers_{layer_suffix}"
        average_csv_path = processed_dir / f"{average_stem}.csv"
        write_average_top_groups_csv(average_rows, average_csv_path)
        print(f"Wrote average CSV: {average_csv_path}")

        for layer, layer_label in zip(layers, layer_labels, strict=True):
            layer_rows = [row for row in average_rows if int(row["layer"]) == layer]
            average_figure_path = output_dir / f"expert_group_token_average_top{args.top_groups}_layer_{layer_label}.png"
            plot_average_top_groups(layer_rows, layer_label, average_figure_path, dpi=args.dpi)
            print(f"Wrote average figure: {average_figure_path}")

    if args.plot_step_top_groups:
        if args.top_groups <= 0:
            raise ValueError("--top-groups must be positive.")
        if not args.target_steps:
            raise ValueError("--target-steps is required when --plot-step-top-groups is set.")
        step_rows = []
        for target_step in args.target_steps:
            for layer, layer_label in zip(layers, layer_labels, strict=True):
                step_rows.extend(
                    step_top_group_rows(
                        points,
                        layer=layer,
                        layer_label=layer_label,
                        step=target_step,
                        top_groups=args.top_groups,
                    )
                )

        step_suffix = "_".join(str(step) for step in args.target_steps)
        step_stem = f"expert_group_token_step_top{args.top_groups}_layers_{layer_suffix}_steps_{step_suffix}"
        step_csv_path = processed_dir / f"{step_stem}.csv"
        write_step_top_groups_csv(step_rows, step_csv_path)
        print(f"Wrote step CSV: {step_csv_path}")

        for target_step in args.target_steps:
            for layer, layer_label in zip(layers, layer_labels, strict=True):
                layer_step_rows = [
                    row
                    for row in step_rows
                    if int(row["layer"]) == layer and int(row["step"]) == target_step
                ]
                step_figure_path = (
                    output_dir
                    / f"expert_group_token_step_top{args.top_groups}_layer_{layer_label}_step_{target_step}.png"
                )
                plot_step_top_groups(layer_step_rows, layer_label, target_step, step_figure_path, dpi=args.dpi)
                print(f"Wrote step figure: {step_figure_path}")


if __name__ == "__main__":
    main()
