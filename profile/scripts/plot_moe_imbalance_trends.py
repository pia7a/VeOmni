#!/usr/bin/env python3
"""Plot MoE imbalance trends from VeOmni router monitor payloads."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--calibration-json", type=Path, action="append")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--intra-node-bandwidth-gbps", type=float, default=300.0)
    parser.add_argument("--inter-node-bandwidth-gbps", type=float, default=100.0)
    parser.add_argument("--expert-tflops", type=float, default=100.0)
    parser.add_argument("--f-ckpt", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=None,
        help="Optional layer labels to plot separately. Use with --one-based-layers for reader-facing layer numbers.",
    )
    parser.add_argument(
        "--one-based-layers",
        action="store_true",
        help="Interpret --layers as one-based labels and convert them to zero-based indices.",
    )
    parser.add_argument(
        "--plot-token-imbalance",
        action="store_true",
        help="Also plot rank received-token max/mean imbalance trends.",
    )
    parser.add_argument(
        "--plot-balance-speedup",
        action="store_true",
        help="Also estimate fixed-traffic all-to-all balance speedup from communication imbalance.",
    )
    parser.add_argument(
        "--plot-perfect-local-speedup",
        action="store_true",
        help=(
            "Also estimate an optimistic all-to-all ceiling with perfectly balanced "
            "per-rank tokens and only intra-node communication."
        ),
    )
    parser.add_argument(
        "--all-to-all-fraction",
        type=float,
        default=None,
        help=(
            "Fraction of end-to-end training time spent in MoE all-to-all. "
            "Defaults to reading MoE all-to-all from training_e2e_detailed_composition_summary.csv."
        ),
    )
    parser.add_argument(
        "--comm-direction",
        choices=("dispatch", "dispatch_combine"),
        default="dispatch_combine",
        help="dispatch_combine evaluates S and S^T; dispatch evaluates only S.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def infer_relative_output(run_dir: Path, output_root: str) -> Path:
    parts = run_dir.parts
    if "runs" not in parts:
        return Path(output_root) / run_dir.name
    idx = parts.index("runs")
    suffix = parts[idx + 1 :]
    return Path(*parts[:idx], output_root, *suffix)


def load_json(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_calibration(paths: list[Path] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for path in paths or []:
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8-sig")))
    return merged


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def interpolation_points(curve: Any, x_key: str, y_key: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    if not isinstance(curve, list):
        return points
    for item in curve:
        if not isinstance(item, dict):
            continue
        x = as_float(item.get(x_key))
        y = as_float(item.get(y_key))
        if x > 0 and y > 0:
            points.append((x, y))
    return sorted(points)


def linear_interpolate(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def interpolate(points: list[tuple[float, float]], x: float, *, clamp: bool = False) -> float:
    if not points or x <= 0:
        return 0.0
    if len(points) == 1:
        x0, y0 = points[0]
        if clamp:
            return y0
        return y0 * x / x0 if x0 > 0 else y0
    if x <= points[0][0]:
        if clamp:
            return points[0][1]
        x0, y0 = points[0]
        x1, y1 = points[1]
        return linear_interpolate(x, x0, y0, x1, y1)
    if x >= points[-1][0]:
        if clamp:
            return points[-1][1]
        x0, y0 = points[-2]
        x1, y1 = points[-1]
        return linear_interpolate(x, x0, y0, x1, y1)
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if x0 <= x <= x1:
            return linear_interpolate(x, x0, y0, x1, y1)
    return points[-1][1]


def infer_rank_to_node(ep_size: int, ranks_per_node: int) -> list[int]:
    return [rank // max(1, ranks_per_node) for rank in range(ep_size)]


def round_robin_matchings(world_size: int) -> list[list[tuple[int, int]]]:
    if world_size <= 1:
        return []
    if world_size % 2 != 0:
        raise ValueError("round_robin_matchings requires an even world_size")
    ranks = list(range(world_size))
    rounds: list[list[tuple[int, int]]] = []
    for _ in range(world_size - 1):
        pairs = []
        for idx in range(world_size // 2):
            src = ranks[idx]
            dst = ranks[world_size - 1 - idx]
            pairs.append((min(src, dst), max(src, dst)))
        rounds.append(pairs)
        ranks = [ranks[0]] + [ranks[-1]] + ranks[1:-1]
    return rounds


def iter_monitor_payloads(run_dir: Path) -> list[dict[str, Any]]:
    monitor_dir = run_dir / "moe_monitor"
    payloads: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for path in sorted(monitor_dir.glob("moe_monitor_rank*.jsonl")):
        with path.open(encoding="utf-8") as reader:
            for line_index, line in enumerate(reader, start=1):
                if not line.strip():
                    continue
                payload = json.loads(line)
                matrices = payload.get("rank_to_rank_token_expert_counts")
                if not matrices:
                    continue
                step = payload.get("step", line_index)
                # The rank-to-rank matrix is all-gathered inside the EP group, so
                # monitor files from multiple ranks can contain duplicate payloads.
                key = (step, json.dumps(payload.get("step_range", [])))
                if key in seen:
                    continue
                seen.add(key)
                payloads.append(payload)
    return sorted(payloads, key=lambda row: int(row.get("step", 0)))


def normalize_matrices(payload: dict[str, Any]) -> list[list[list[int]]]:
    matrices = payload.get("rank_to_rank_token_expert_counts") or []
    if matrices and isinstance(matrices[0], list) and matrices[0] and isinstance(matrices[0][0], int):
        matrices = [matrices]
    out = []
    for matrix in matrices:
        if matrix:
            out.append([[int(value) for value in row] for row in matrix])
    return out


def load_model_dims(args: argparse.Namespace, calibration: dict[str, Any]) -> tuple[int, int]:
    config = load_json(args.model_config)
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    hidden = args.hidden_size or int(
        config.get("hidden_size") or text_config.get("hidden_size") or calibration.get("hidden_size") or 0
    )
    intermediate = args.intermediate_size or int(
        config.get("moe_intermediate_size")
        or text_config.get("moe_intermediate_size")
        or config.get("intermediate_size")
        or text_config.get("intermediate_size")
        or calibration.get("intermediate_size")
        or calibration.get("moe_intermediate_size")
        or 0
    )
    return hidden, intermediate


def pair_bandwidth_gbps(
    src: int,
    dst: int,
    *,
    bytes_value: float,
    rank_to_node: list[int],
    calibration: dict[str, Any],
    intra_gbps: float,
    inter_gbps: float,
) -> float:
    if src == dst:
        return 1e12
    curves = calibration.get("pair_bandwidth_curves")
    if isinstance(curves, list):
        points: list[tuple[float, float]] = []
        for curve in curves:
            if not isinstance(curve, dict):
                continue
            matrix = curve.get("bandwidth_matrix_GBps")
            x = as_float(curve.get("bytes_per_peer"))
            if x <= 0 or not isinstance(matrix, list):
                continue
            try:
                bandwidth = float(matrix[src][dst])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(bandwidth) and bandwidth > 0:
                points.append((x, bandwidth))
        # Pair-bandwidth benchmarks only cover a finite message-size range.
        # Clamp outside the measured range instead of linearly extrapolating,
        # otherwise large training messages can produce unrealistic bandwidth.
        value = interpolate(sorted(points), bytes_value, clamp=True)
        if value > 0:
            return value

    matrix = (
        calibration.get("laer_model_bandwidth_matrix_GBps")
        or calibration.get("bandwidth_matrix_GBps")
        or calibration.get("bandwidth_matrix_gbps")
    )
    if isinstance(matrix, list):
        try:
            value = float(matrix[src][dst])
            if math.isfinite(value) and value > 0:
                return value
        except (TypeError, ValueError, IndexError):
            pass
    return intra_gbps if rank_to_node[src] == rank_to_node[dst] else inter_gbps


def average_intra_bandwidth_gbps(
    *,
    bytes_value: float,
    rank_to_node: list[int],
    calibration: dict[str, Any],
    intra_gbps: float,
    inter_gbps: float,
) -> float:
    values = []
    for src, src_node in enumerate(rank_to_node):
        for dst, dst_node in enumerate(rank_to_node):
            if src == dst or src_node != dst_node:
                continue
            values.append(
                pair_bandwidth_gbps(
                    src,
                    dst,
                    bytes_value=bytes_value,
                    rank_to_node=rank_to_node,
                    calibration=calibration,
                    intra_gbps=intra_gbps,
                    inter_gbps=inter_gbps,
                )
            )
    return mean(values) if values else intra_gbps


def compute_rank_times(tokens_on_rank: list[int], *, v_comp_flops: float, f_ckpt: int, tflops_curve: list[tuple[float, float]], fallback_tflops: float) -> list[float]:
    times = []
    for tokens in tokens_on_rank:
        if tokens <= 0:
            times.append(0.0)
            continue
        tflops = interpolate(tflops_curve, float(tokens)) or fallback_tflops
        times.append((3 + f_ckpt) * tokens * v_comp_flops / (max(tflops, 1e-12) * 1e12) * 1000.0)
    return times


def communication_rank_times(
    matrix: list[list[int]],
    *,
    bytes_per_token: int,
    rank_to_node: list[int],
    calibration: dict[str, Any],
    intra_gbps: float,
    inter_gbps: float,
    include_combine: bool,
) -> list[float]:
    ep_size = len(matrix)
    pair_ms = [[0.0 for _ in range(ep_size)] for _ in range(ep_size)]
    for src, row in enumerate(matrix):
        for dst, count in enumerate(row):
            if src == dst or count <= 0:
                continue
            bytes_value = int(count) * bytes_per_token
            bw = pair_bandwidth_gbps(
                src,
                dst,
                bytes_value=bytes_value,
                rank_to_node=rank_to_node,
                calibration=calibration,
                intra_gbps=intra_gbps,
                inter_gbps=inter_gbps,
            )
            pair_ms[src][dst] += bytes_value / (bw * 1e9) * 1000.0

    rank_times = [0.0 for _ in range(ep_size)]
    for matching in round_robin_matchings(ep_size):
        for src, dst in matching:
            dispatch_time = max(pair_ms[src][dst], pair_ms[dst][src])
            if include_combine:
                combine_time = max(pair_ms[dst][src], pair_ms[src][dst])
            else:
                combine_time = 0.0
            rank_times[src] += dispatch_time + combine_time
            rank_times[dst] += dispatch_time + combine_time
    return rank_times


def perfect_local_communication_time_ms(
    total_tokens: int,
    *,
    ep_size: int,
    bytes_per_token: int,
    rank_to_node: list[int],
    calibration: dict[str, Any],
    intra_gbps: float,
    inter_gbps: float,
    include_combine: bool,
) -> float:
    if total_tokens <= 0 or ep_size <= 0:
        return 0.0
    bytes_per_rank = (float(total_tokens) / ep_size) * bytes_per_token
    bw = average_intra_bandwidth_gbps(
        bytes_value=bytes_per_rank,
        rank_to_node=rank_to_node,
        calibration=calibration,
        intra_gbps=intra_gbps,
        inter_gbps=inter_gbps,
    )
    direction_factor = 2.0 if include_combine else 1.0
    return direction_factor * bytes_per_rank / (max(bw, 1e-12) * 1e9) * 1000.0


def ratio(values: list[float]) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    mean_value = sum(values) / len(values)
    max_value = max(values)
    min_value = min(values)
    return max_value / mean_value if mean_value > 0 else 0.0, max_value, mean_value, min_value


def compute_native_vio(expert_load: list[list[float]]) -> list[dict[str, float]]:
    rows = []
    for layer, loads in enumerate(expert_load):
        if not loads:
            continue
        num_experts = len(loads)
        deviation = [float(value) * num_experts - 1.0 for value in loads]
        rows.append(
            {
                "layer": layer,
                "max_vio": max(deviation),
                "min_vio": min(deviation),
                "avg_vio": sum(abs(value) for value in deviation) / len(deviation),
            }
        )
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_all_to_all_fraction(output_dir: Path, explicit_fraction: float | None) -> float:
    if explicit_fraction is not None:
        if explicit_fraction < 0.0 or explicit_fraction > 1.0:
            raise ValueError(f"--all-to-all-fraction must be in [0, 1], got {explicit_fraction}")
        return explicit_fraction

    summary_path = output_dir / "training_e2e_detailed_composition_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Cannot infer all-to-all fraction: {summary_path} does not exist. "
            "Pass --all-to-all-fraction explicitly or run summarize_full_timing.py first."
        )

    with summary_path.open(newline="", encoding="utf-8") as reader_file:
        for row in csv.DictReader(reader_file):
            if row.get("component") != "MoE all-to-all":
                continue
            pct = as_float(row.get("pct_of_train_step_total_cuda"))
            if pct > 0:
                return pct / 100.0
            value = as_float(row.get("cuda_ms_sum"))
            total = as_float(row.get("train_step_total_cuda_ms_sum"))
            if value > 0 and total > 0:
                return value / total
    raise ValueError(f"Cannot find MoE all-to-all row in {summary_path}")


def amdahl_speedup(component_fraction: float, component_speedup: float) -> tuple[float, float]:
    if component_speedup <= 0:
        return 0.0, 0.0
    denominator = (1.0 - component_fraction) + component_fraction / component_speedup
    overall_speedup = 1.0 / denominator if denominator > 0 else 0.0
    reduction_pct = (1.0 - 1.0 / overall_speedup) * 100.0 if overall_speedup > 0 else 0.0
    return overall_speedup, reduction_pct


def build_balance_speedup_rows(step_rows: list[dict[str, Any]], all_to_all_fraction: float) -> list[dict[str, Any]]:
    rows = []
    for row in step_rows:
        fixed_traffic_a2a_speedup = as_float(row.get("communication_imbalance_weighted"))
        fixed_overall_speedup, fixed_reduction_pct = amdahl_speedup(
            all_to_all_fraction,
            fixed_traffic_a2a_speedup,
        )
        perfect_local_a2a_speedup = as_float(row.get("perfect_local_all_to_all_speedup"))
        perfect_overall_speedup, perfect_reduction_pct = amdahl_speedup(
            all_to_all_fraction,
            perfect_local_a2a_speedup,
        )
        rows.append(
            {
                "step": int(row["step"]),
                "all_to_all_fraction": all_to_all_fraction,
                "communication_imbalance_weighted": fixed_traffic_a2a_speedup,
                "communication_time_actual_ms_sum": as_float(row.get("communication_time_actual_ms_sum")),
                "communication_time_mean_ms_sum": as_float(row.get("communication_time_mean_ms_sum")),
                "communication_time_perfect_local_ms_sum": as_float(row.get("communication_time_perfect_local_ms_sum")),
                "estimated_all_to_all_speedup": fixed_traffic_a2a_speedup,
                "estimated_fixed_traffic_all_to_all_speedup": fixed_traffic_a2a_speedup,
                "estimated_fixed_traffic_overall_training_speedup": fixed_overall_speedup,
                "estimated_fixed_traffic_overall_time_reduction_pct": fixed_reduction_pct,
                "estimated_overall_training_speedup": fixed_overall_speedup,
                "estimated_overall_time_reduction_pct": fixed_reduction_pct,
                "estimated_perfect_local_all_to_all_speedup": perfect_local_a2a_speedup,
                "estimated_perfect_local_overall_training_speedup": perfect_overall_speedup,
                "estimated_perfect_local_overall_time_reduction_pct": perfect_reduction_pct,
            }
        )
    return rows


def plot_line(path: Path, rows: list[dict[str, Any]], y_fields: list[tuple[str, str]], *, title: str, ylabel: str, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [int(row["step"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for field, label in y_fields:
        ax.plot(steps, [float(row.get(field, 0.0) or 0.0) for row in rows], linewidth=1.8, label=label)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_layer_metric(
    path: Path,
    rows: list[dict[str, Any]],
    selected_layers: list[tuple[int, int]],
    metric: str,
    *,
    title: str,
    ylabel: str,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_layer[int(row["layer"])].append(row)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for layer_idx, layer_label in selected_layers:
        layer_rows = sorted(by_layer.get(layer_idx, []), key=lambda row: int(row["step"]))
        if not layer_rows:
            continue
        ax.plot(
            [int(row["step"]) for row in layer_rows],
            [float(row.get(metric, 0.0) or 0.0) for row in layer_rows],
            linewidth=1.8,
            label=f"Layer {layer_label}",
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_native_layer_vio(
    path: Path,
    rows: list[dict[str, Any]],
    selected_layers: list[tuple[int, int]],
    *,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_layer[int(row["layer"])].append(row)

    fig, axes = plt.subplots(len(selected_layers), 1, figsize=(9, max(3.0, 2.6 * len(selected_layers))), sharex=True)
    if len(selected_layers) == 1:
        axes = [axes]
    for axis, (layer_idx, layer_label) in zip(axes, selected_layers, strict=True):
        layer_rows = sorted(by_layer.get(layer_idx, []), key=lambda row: int(row["step"]))
        if not layer_rows:
            axis.set_title(f"Layer {layer_label} (no data)")
            continue
        steps = [int(row["step"]) for row in layer_rows]
        axis.plot(steps, [float(row.get("max_vio", 0.0) or 0.0) for row in layer_rows], label="max_vio", linewidth=1.8)
        axis.plot(steps, [float(row.get("min_vio", 0.0) or 0.0) for row in layer_rows], label="min_vio", linewidth=1.8)
        axis.plot(steps, [float(row.get("avg_vio", 0.0) or 0.0) for row in layer_rows], label="avg_vio", linewidth=1.8)
        axis.axhline(0.0, color="#777777", linewidth=0.8, alpha=0.7)
        axis.set_ylabel("Violation")
        axis.set_title(f"Layer {layer_label}")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, loc="best")
    axes[-1].set_xlabel("Training step")
    fig.suptitle("VeOmni native expert-load balance violation by layer", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or infer_relative_output(args.run_dir, "processed")
    figure_dir = args.figure_dir or infer_relative_output(args.run_dir, "figures")
    calibration = load_calibration(args.calibration_json)
    hidden_size, intermediate_size = load_model_dims(args, calibration)
    if hidden_size <= 0:
        hidden_size = 1
    if intermediate_size <= 0:
        intermediate_size = 1

    expert_curve = interpolation_points(calibration.get("expert_latency_curve"), "total_routed_tokens", "effective_expert_TFLOPS")
    if not expert_curve:
        expert_curve = interpolation_points(calibration.get("expert_latency_curve"), "total_routed_tokens", "expert_tflops")
    v_comp_flops = 6 * hidden_size * intermediate_size
    bytes_per_token = hidden_size * args.dtype_bytes

    layer_rows: list[dict[str, Any]] = []
    step_values: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    native_rows: list[dict[str, Any]] = []

    payloads = iter_monitor_payloads(args.run_dir)
    if not payloads:
        raise SystemExit(f"No rank_to_rank_token_expert_counts found under {args.run_dir / 'moe_monitor'}")

    for payload in payloads:
        step = int(payload.get("step", 0))
        matrices = normalize_matrices(payload)
        expert_load = payload.get("expert_load") or []
        for vio_row in compute_native_vio(expert_load):
            native_rows.append({"step": step, **vio_row})
            step_values[step]["native_max_vio"].append(vio_row["max_vio"])
            step_values[step]["native_min_vio"].append(vio_row["min_vio"])
            step_values[step]["native_avg_vio"].append(vio_row["avg_vio"])

        for layer, matrix in enumerate(matrices):
            ep_size = len(matrix)
            if ep_size <= 1:
                continue
            rank_to_node = infer_rank_to_node(ep_size, args.ranks_per_node)
            tokens_on_rank = [sum(int(matrix[src][dst]) for src in range(ep_size)) for dst in range(ep_size)]
            comp_times = compute_rank_times(
                tokens_on_rank,
                v_comp_flops=v_comp_flops,
                f_ckpt=args.f_ckpt,
                tflops_curve=expert_curve,
                fallback_tflops=args.expert_tflops,
            )
            comm_times = communication_rank_times(
                matrix,
                bytes_per_token=bytes_per_token,
                rank_to_node=rank_to_node,
                calibration=calibration,
                intra_gbps=args.intra_node_bandwidth_gbps,
                inter_gbps=args.inter_node_bandwidth_gbps,
                include_combine=args.comm_direction == "dispatch_combine",
            )
            perfect_local_comm_time = perfect_local_communication_time_ms(
                sum(tokens_on_rank),
                ep_size=ep_size,
                bytes_per_token=bytes_per_token,
                rank_to_node=rank_to_node,
                calibration=calibration,
                intra_gbps=args.intra_node_bandwidth_gbps,
                inter_gbps=args.inter_node_bandwidth_gbps,
                include_combine=args.comm_direction == "dispatch_combine",
            )
            comp_ratio, comp_max, comp_mean, comp_min = ratio(comp_times)
            token_ratio, token_max, token_mean, token_min = ratio([float(value) for value in tokens_on_rank])
            comm_ratio, comm_max, comm_mean, comm_min = ratio(comm_times)
            layer_row = {
                "step": step,
                "layer": layer,
                "ep_size": ep_size,
                "compute_imbalance_max_mean": comp_ratio,
                "token_imbalance_max_mean": token_ratio,
                "communication_imbalance_max_mean": comm_ratio,
                "compute_time_max_ms": comp_max,
                "compute_time_mean_ms": comp_mean,
                "compute_time_min_ms": comp_min,
                "communication_time_max_ms": comm_max,
                "communication_time_mean_ms": comm_mean,
                "communication_time_min_ms": comm_min,
                "communication_time_perfect_local_ms": perfect_local_comm_time,
                "perfect_local_all_to_all_speedup": comm_max / perfect_local_comm_time
                if perfect_local_comm_time > 0
                else 0.0,
                "tokens_max_rank": token_max,
                "tokens_mean_rank": token_mean,
                "tokens_min_rank": token_min,
                "total_routed_assignments": sum(tokens_on_rank),
            }
            layer_rows.append(layer_row)
            for key in (
                "compute_imbalance_max_mean",
                "token_imbalance_max_mean",
                "communication_imbalance_max_mean",
                "compute_time_max_ms",
                "compute_time_mean_ms",
                "communication_time_max_ms",
                "communication_time_mean_ms",
                "communication_time_perfect_local_ms",
                "perfect_local_all_to_all_speedup",
            ):
                step_values[step][key].append(float(layer_row[key]))

    step_rows: list[dict[str, Any]] = []
    for step in sorted(step_values):
        values = step_values[step]
        row: dict[str, Any] = {"step": step}
        for key, nums in values.items():
            row[f"{key}_layer_mean"] = mean(nums)
            row[f"{key}_layer_max"] = max(nums) if nums else 0.0
        comp_mean_sum = sum(values.get("compute_time_mean_ms", []))
        comm_actual_sum = sum(values.get("communication_time_max_ms", []))
        comm_mean_sum = sum(values.get("communication_time_mean_ms", []))
        comm_perfect_local_sum = sum(values.get("communication_time_perfect_local_ms", []))
        row["communication_time_actual_ms_sum"] = comm_actual_sum
        row["communication_time_mean_ms_sum"] = comm_mean_sum
        row["communication_time_perfect_local_ms_sum"] = comm_perfect_local_sum
        row["compute_imbalance_weighted"] = (
            sum(values.get("compute_time_max_ms", [])) / comp_mean_sum if comp_mean_sum > 0 else 0.0
        )
        row["communication_imbalance_weighted"] = (
            comm_actual_sum / comm_mean_sum if comm_mean_sum > 0 else 0.0
        )
        row["perfect_local_all_to_all_speedup"] = (
            comm_actual_sum / comm_perfect_local_sum if comm_perfect_local_sum > 0 else 0.0
        )
        step_rows.append(row)

    write_csv(output_dir / "moe_imbalance_by_layer.csv", layer_rows)
    write_csv(output_dir / "moe_imbalance_by_step.csv", step_rows)
    write_csv(output_dir / "moe_native_expert_load_vio_by_layer.csv", native_rows)

    plot_line(
        figure_dir / "moe_compute_imbalance_trend.png",
        step_rows,
        [
            ("compute_imbalance_max_mean_layer_mean", "layer mean max/mean"),
            ("compute_imbalance_weighted", "time-weighted max/mean"),
        ],
        title="MoE expert-compute imbalance over training",
        ylabel="Rank imbalance ratio",
        dpi=args.dpi,
    )
    plot_line(
        figure_dir / "moe_communication_imbalance_trend.png",
        step_rows,
        [
            ("communication_imbalance_max_mean_layer_mean", "layer mean max/mean"),
            ("communication_imbalance_weighted", "time-weighted max/mean"),
        ],
        title="MoE round-robin all-to-all imbalance over training",
        ylabel="Rank imbalance ratio",
        dpi=args.dpi,
    )
    plot_line(
        figure_dir / "moe_native_expert_load_balance_trend.png",
        step_rows,
        [
            ("native_max_vio_layer_mean", "mean max_vio"),
            ("native_min_vio_layer_mean", "mean min_vio"),
            ("native_avg_vio_layer_mean", "mean avg_vio"),
        ],
        title="VeOmni native expert-load balance violation",
        ylabel="Violation",
        dpi=args.dpi,
    )
    if args.plot_token_imbalance:
        plot_line(
            figure_dir / "moe_token_receive_imbalance_trend.png",
            step_rows,
            [
                ("token_imbalance_max_mean_layer_mean", "layer mean max/mean"),
            ],
            title="MoE received-token imbalance over training",
            ylabel="Rank received-token max/mean",
            dpi=args.dpi,
        )
    if args.plot_balance_speedup or args.plot_perfect_local_speedup:
        all_to_all_fraction = load_all_to_all_fraction(output_dir, args.all_to_all_fraction)
        speedup_rows = build_balance_speedup_rows(step_rows, all_to_all_fraction)
        write_csv(output_dir / "moe_all_to_all_balance_speedup_by_step.csv", speedup_rows)
        if args.plot_balance_speedup:
            plot_line(
                figure_dir / "moe_fixed_traffic_all_to_all_balance_speedup_trend.png",
                speedup_rows,
                [
                    ("estimated_fixed_traffic_all_to_all_speedup", "all-to-all speedup"),
                    ("estimated_fixed_traffic_overall_training_speedup", "overall speedup"),
                ],
                title="Estimated speedup from ideal fixed-traffic all-to-all balance",
                ylabel="Estimated speedup",
                dpi=args.dpi,
            )
        if args.plot_perfect_local_speedup:
            plot_line(
                figure_dir / "moe_perfect_local_all_to_all_balance_speedup_trend.png",
                speedup_rows,
                [
                    (
                        "estimated_perfect_local_all_to_all_speedup",
                        "all-to-all speedup",
                    ),
                    (
                        "estimated_perfect_local_overall_training_speedup",
                        "overall speedup",
                    ),
                ],
                title="Estimated speedup from perfect-local all-to-all balance",
                ylabel="Estimated speedup",
                dpi=args.dpi,
            )

    if args.layers:
        selected_layers = []
        for layer in args.layers:
            layer_idx = layer - 1 if args.one_based_layers else layer
            if layer_idx < 0:
                raise ValueError(f"Layer index must be non-negative after conversion: {layer}")
            selected_layers.append((layer_idx, layer))
        suffix = "_".join(str(layer_label) for _, layer_label in selected_layers)
        plot_layer_metric(
            figure_dir / f"moe_compute_imbalance_layers_{suffix}.png",
            layer_rows,
            selected_layers,
            "compute_imbalance_max_mean",
            title="MoE expert-compute imbalance by selected layer",
            ylabel="Rank imbalance ratio",
            dpi=args.dpi,
        )
        plot_layer_metric(
            figure_dir / f"moe_communication_imbalance_layers_{suffix}.png",
            layer_rows,
            selected_layers,
            "communication_imbalance_max_mean",
            title="MoE round-robin all-to-all imbalance by selected layer",
            ylabel="Rank imbalance ratio",
            dpi=args.dpi,
        )
        plot_native_layer_vio(
            figure_dir / f"moe_native_expert_load_balance_layers_{suffix}.png",
            native_rows,
            selected_layers,
            dpi=args.dpi,
        )
        if args.plot_token_imbalance:
            plot_layer_metric(
                figure_dir / f"moe_token_receive_imbalance_layers_{suffix}.png",
                layer_rows,
                selected_layers,
                "token_imbalance_max_mean",
                title="MoE received-token imbalance by selected layer",
                ylabel="Rank received-token max/mean",
                dpi=args.dpi,
            )
        print(f"Wrote {figure_dir / f'moe_compute_imbalance_layers_{suffix}.png'}")
        print(f"Wrote {figure_dir / f'moe_communication_imbalance_layers_{suffix}.png'}")
        print(f"Wrote {figure_dir / f'moe_native_expert_load_balance_layers_{suffix}.png'}")
        if args.plot_token_imbalance:
            print(f"Wrote {figure_dir / f'moe_token_receive_imbalance_layers_{suffix}.png'}")

    print(f"Wrote {output_dir / 'moe_imbalance_by_layer.csv'}")
    print(f"Wrote {output_dir / 'moe_imbalance_by_step.csv'}")
    print(f"Wrote {output_dir / 'moe_native_expert_load_vio_by_layer.csv'}")
    print(f"Wrote {figure_dir / 'moe_compute_imbalance_trend.png'}")
    print(f"Wrote {figure_dir / 'moe_communication_imbalance_trend.png'}")
    print(f"Wrote {figure_dir / 'moe_native_expert_load_balance_trend.png'}")
    if args.plot_token_imbalance:
        print(f"Wrote {figure_dir / 'moe_token_receive_imbalance_trend.png'}")
    if args.plot_balance_speedup or args.plot_perfect_local_speedup:
        print(f"Wrote {output_dir / 'moe_all_to_all_balance_speedup_by_step.csv'}")
    if args.plot_balance_speedup:
        print(f"Wrote {figure_dir / 'moe_fixed_traffic_all_to_all_balance_speedup_trend.png'}")
    if args.plot_perfect_local_speedup:
        print(f"Wrote {figure_dir / 'moe_perfect_local_all_to_all_balance_speedup_trend.png'}")


if __name__ == "__main__":
    main()
