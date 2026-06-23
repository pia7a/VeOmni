#!/usr/bin/env python3
"""Validate MoE profile timings with the LAER-MoE Sec. 3.2 cost model.

The script consumes:
  * moe_validator/routing_rank*.jsonl: optional R[src_rank, expert_id] traces.
  * moe_timing/moe_timing_rank*.jsonl: actual all-to-all and expert timings.

It writes per-layer CSV rows plus a JSON summary.  The predicted time follows
the LAER-MoE model:

  T_comm = a2a_factor * V_comm * sum_{i,j,k}(S[i,j,k] / bw[i,k])
  T_comp = (3 + F_ckpt) * max_k(tokens_on_rank[k] * V_comp / B_comp(tokens_on_rank[k]))

For ordinary EP, S is nonzero only when k == expert_owner[j].
When an expert benchmark curve is provided, B_comp(N) is interpolated from
measured effective TFLOPS versus routed tokens; the scalar --b-comp-tflops
formula remains available as a fallback.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def iter_jsonl(files: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for file in sorted(files):
        with file.open(encoding="utf-8-sig") as reader:
            for line in reader:
                line = line.strip()
                if line:
                    yield json.loads(line)


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def mape(pred: float, prof: float) -> float:
    return abs(pred - prof) / prof * 100.0 if prof > 0 else 0.0


def load_model_dims(model_config: Path | None) -> dict[str, int]:
    if model_config is None:
        return {}
    data = json.loads(model_config.read_text(encoding="utf-8-sig"))
    candidates = [data]
    for key in ("text_config", "llm_config", "model_config"):
        value = data.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    out: dict[str, int] = {}
    for item in candidates:
        for src, dst in (
            ("hidden_size", "hidden_size"),
            ("moe_intermediate_size", "intermediate_size"),
            ("intermediate_size", "intermediate_size"),
            ("num_experts", "num_experts"),
            ("num_experts_per_tok", "top_k"),
            ("num_selected_experts", "top_k"),
        ):
            if dst not in out and item.get(src) is not None:
                out[dst] = int(item[src])
    return out


def load_calibration(paths: list[Path] | None) -> dict[str, Any]:
    if not paths:
        return {}
    merged: dict[str, Any] = {}
    for path in paths:
        merged.update(json.loads(path.read_text(encoding="utf-8-sig")))
    return merged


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


def interpolate(points: list[tuple[float, float]], x: float) -> float:
    if not points or x <= 0:
        return 0.0
    if len(points) == 1:
        x0, y0 = points[0]
        return y0 * x / x0 if x0 > 0 else y0
    if x <= points[0][0]:
        x0, y0 = points[0]
        x1, y1 = points[1]
        return linear_interpolate(x, x0, y0, x1, y1)
    if x >= points[-1][0]:
        x0, y0 = points[-2]
        x1, y1 = points[-1]
        return linear_interpolate(x, x0, y0, x1, y1)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return linear_interpolate(x, x0, y0, x1, y1)
    return points[-1][1]


def linear_interpolate(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def predict_expert_ms_from_tflops_curve(
    expert_tflops_curve: list[tuple[float, float]] | None,
    routed_tokens: float,
    *,
    v_comp_flops: float,
    f_ckpt: int,
) -> tuple[float, float]:
    """Predict expert time by interpolating effective TFLOPS at routed_tokens."""
    tflops = interpolate(expert_tflops_curve or [], routed_tokens)
    if routed_tokens <= 0 or tflops <= 0:
        return 0.0, 0.0
    ms = (3 + int(f_ckpt)) * routed_tokens * v_comp_flops / (tflops * 1e12) * 1000.0
    return ms, tflops


def interpolate_pair_bandwidth(pair_curves: Any, src: int, dst: int, message_bytes: float) -> float:
    if not isinstance(pair_curves, list) or message_bytes <= 0:
        return 0.0
    points: list[tuple[float, float]] = []
    for curve in pair_curves:
        if not isinstance(curve, dict):
            continue
        matrix = curve.get("bandwidth_matrix_GBps")
        bytes_per_peer = as_float(curve.get("bytes_per_peer"))
        if bytes_per_peer <= 0 or not isinstance(matrix, list):
            continue
        try:
            bandwidth = float(matrix[src][dst])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(bandwidth) and 0 < bandwidth < 1e11:
            points.append((bytes_per_peer, bandwidth))
    return interpolate(sorted(points), message_bytes)


def bandwidth_gbps(
    src: int,
    dst: int,
    *,
    rank_to_node: list[int],
    matrix: list[list[float]] | None,
    pair_bandwidth_curves: Any = None,
    message_bytes: float = 0.0,
    intra_gbps: float,
    inter_gbps: float,
) -> float:
    curve_bw = interpolate_pair_bandwidth(pair_bandwidth_curves, src, dst, message_bytes)
    if curve_bw > 0:
        return max(1e-12, curve_bw)
    if matrix is not None:
        return max(1e-12, float(matrix[src][dst]))
    if rank_to_node[src] == rank_to_node[dst]:
        return max(1e-12, intra_gbps)
    return max(1e-12, inter_gbps)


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
        pairs: list[tuple[int, int]] = []
        for idx in range(world_size // 2):
            src = ranks[idx]
            dst = ranks[world_size - 1 - idx]
            pairs.append((min(src, dst), max(src, dst)))
        rounds.append(pairs)
        ranks = [ranks[0]] + [ranks[-1]] + ranks[1:-1]
    return rounds


def add_matrix(a: list[list[int]] | None, b: list[list[int]]) -> list[list[int]]:
    if a is None:
        return [list(row) for row in b]
    for i, row in enumerate(b):
        for j, value in enumerate(row):
            a[i][j] += int(value)
    return a


def load_routing(run_dir: Path, routing_phase: str, routing_source: str) -> dict[tuple[int, int, int], dict[str, Any]]:
    if routing_source == "monitor":
        return load_monitor_routing(run_dir)

    validator_dir = run_dir / "moe_validator"
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    if not validator_dir.exists():
        return load_monitor_routing(run_dir) if routing_source == "auto" else grouped

    seen_for_phase = 0
    fallback_records: list[tuple[int, dict[str, Any]]] = []
    for payload in iter_jsonl(validator_dir.glob("moe_validator_rank*.jsonl")):
        step = as_int(payload.get("step"))
        for record in payload.get("records", []):
            fallback_records.append((step, record))
            if routing_phase != "all" and str(record.get("phase")) != routing_phase:
                continue
            seen_for_phase += 1
            add_routing_record(grouped, step, record)

    if not grouped and routing_phase != "all":
        for step, record in fallback_records:
            add_routing_record(grouped, step, record)

    if not grouped and routing_source == "auto":
        return load_monitor_routing(run_dir)
    return grouped


def load_monitor_routing(run_dir: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
    """Fallback for older runs that only have monitor-level S[src,dst].

    MoERouterMonitor emits rank_to_rank_token_expert_counts with shape
    [layer][src_rank][dst_rank].  This is not the full R[src_rank, expert_id],
    but for ordinary contiguous EP it is exactly sum_j S[src,j,dst], which is
    sufficient for the LAER-MoE communication model and for tokens_on_rank.
    """

    monitor_dir = run_dir / "moe_monitor"
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    if not monitor_dir.exists():
        return grouped

    for payload in iter_jsonl(monitor_dir.glob("moe_monitor_rank*.jsonl")):
        step = as_int(payload.get("step"))
        counts_by_layer = payload.get("rank_to_rank_token_expert_counts") or []
        if counts_by_layer and isinstance(counts_by_layer[0], list) and counts_by_layer[0]:
            if isinstance(counts_by_layer[0][0], int):
                counts_by_layer = [counts_by_layer]
        num_layers = as_int(payload.get("num_layers"), len(counts_by_layer))
        num_experts = as_int(payload.get("num_experts"))
        ep_size = as_int(payload.get("expert_parallel_size"))
        for layer, matrix in enumerate(counts_by_layer):
            if not matrix:
                continue
            rank_to_rank_counts = [[int(value) for value in row] for row in matrix]
            if ep_size <= 0:
                ep_size = len(rank_to_rank_counts)
            tokens_on_rank = [0 for _ in range(ep_size)]
            total_assignments = 0
            for src_row in rank_to_rank_counts:
                for dst, count in enumerate(src_row):
                    if dst < ep_size:
                        tokens_on_rank[dst] += int(count)
                    total_assignments += int(count)
            grouped[(step, -1, layer)] = {
                "step": step,
                "micro_batch": -1,
                "layer": layer,
                "rank_to_rank_counts": rank_to_rank_counts,
                "routing_histogram": None,
                "expert_owner": [],
                "ep_size": ep_size,
                "num_experts": num_experts,
                "num_layers": num_layers,
                "records": 1,
                "tokens": 0,
                "token_expert_assignments": total_assignments,
                "tokens_on_rank": tokens_on_rank,
                "routing_source": "moe_monitor_rank_to_rank_token_expert_counts",
            }
    return grouped


def add_routing_record(grouped: dict[tuple[int, int, int], dict[str, Any]], step: int, record: dict[str, Any]) -> None:
    layer = as_int(record.get("layer"), as_int(record.get("call_index")))
    micro_batch = as_int(record.get("micro_batch"), -1)
    key = (step, micro_batch, layer)
    row = grouped.get(key)
    hist = [[int(value) for value in src_row] for src_row in record.get("routing_histogram", [])]
    if not hist:
        return
    if row is None:
        row = {
            "step": step,
            "micro_batch": micro_batch,
            "layer": layer,
            "routing_histogram": None,
            "expert_owner": list(record.get("expert_owner", [])),
            "ep_size": as_int(record.get("ep_size"), len(hist)),
            "num_experts": as_int(record.get("num_experts"), len(hist[0])),
            "records": 0,
            "tokens": 0,
            "token_expert_assignments": 0,
        }
        grouped[key] = row
    row["routing_histogram"] = add_matrix(row["routing_histogram"], hist)
    row["records"] += 1
    row["tokens"] += as_int(record.get("tokens"))
    row["token_expert_assignments"] += as_int(record.get("token_expert_assignments"))


def load_profile_times(run_dir: Path, time_field: str, profile_grain: str) -> dict[tuple[int, int, int], dict[str, Any]]:
    moe_dir = run_dir / "moe_timing"
    per_rank: dict[tuple[int, int, int, int, str], float] = defaultdict(float)
    per_rank_sections: dict[tuple[int, int, int, int, str], float] = defaultdict(float)

    for payload in iter_jsonl(moe_dir.glob("moe_timing_rank*.jsonl")):
        step = as_int(payload.get("step"))
        rank = as_int(payload.get("rank"))
        spans = (
            payload.get("span_calls_by_phase")
            or payload.get("span_calls")
            or payload.get("span_layers_by_phase")
            or payload.get("span_layers")
            or []
        )
        for span in spans:
            call_index = as_int(span.get("call_index"), -1)
            layer = as_int(span.get("layer"))
            micro_batch = as_int(span.get("micro_batch"), -1)
            if micro_batch < 0 and call_index >= 0:
                micro_batch = call_index
            component = str(span.get("component"))
            direction = str(span.get("direction"))
            section = str(span.get("section"))
            ms = as_float(span.get(time_field), as_float(span.get("cuda_ms_sum")))
            if component == "all_to_all":
                per_rank[(step, micro_batch, layer, rank, "comm_pure")] += ms
                if direction == "forward" and section == "pre_all_to_all":
                    per_rank_sections[(step, micro_batch, layer, rank, "dispatch_a2a")] += ms
                elif direction == "forward" and section == "post_all_to_all":
                    per_rank_sections[(step, micro_batch, layer, rank, "combine_a2a")] += ms
                elif direction == "backward":
                    per_rank_sections[(step, micro_batch, layer, rank, "backward_a2a")] += ms
                    per_rank[(step, micro_batch, layer, rank, "comm_region")] += ms
            elif component == "moe_comm_region":
                per_rank[(step, micro_batch, layer, rank, "comm_region")] += ms
                per_rank[(step, micro_batch, layer, rank, "forward_comm_region")] += ms
            elif component == "expert_compute":
                per_rank[(step, micro_batch, layer, rank, "comp")] += ms
                if direction == "forward":
                    per_rank_sections[(step, micro_batch, layer, rank, "expert_forward")] += ms
                elif direction == "backward":
                    per_rank_sections[(step, micro_batch, layer, rank, "expert_backward")] += ms

    if profile_grain == "layer_step":
        per_rank = rollup_per_rank_to_layer_step(per_rank)
        per_rank_sections = rollup_per_rank_to_layer_step(per_rank_sections)

    keys = {(step, micro_batch, layer) for step, micro_batch, layer, _rank, _name in per_rank}
    out: dict[tuple[int, int, int], dict[str, Any]] = {}
    for key in sorted(keys):
        step, micro_batch, layer = key
        row: dict[str, Any] = {"step": step, "micro_batch": micro_batch, "layer": layer}
        for name in ("comm_pure", "comm_region", "forward_comm_region", "comp"):
            values = [
                value
                for (s, mb, l, _r, n), value in per_rank.items()
                if s == step and mb == micro_batch and l == layer and n == name
            ]
            row[f"prof_{name}_ms"] = max(values) if values else 0.0
            row[f"prof_{name}_sum_ms"] = sum(values) if values else 0.0
        for name in ("dispatch_a2a", "combine_a2a", "backward_a2a", "expert_forward", "expert_backward"):
            values = [
                value
                for (s, mb, l, _r, n), value in per_rank_sections.items()
                if s == step and mb == micro_batch and l == layer and n == name
            ]
            row[f"prof_{name}_ms"] = max(values) if values else 0.0
        out[key] = row
    return out


def rollup_per_rank_to_layer_step(
    values: dict[tuple[int, int, int, int, str], float],
) -> dict[tuple[int, int, int, int, str], float]:
    rolled: dict[tuple[int, int, int, int, str], float] = defaultdict(float)
    for (step, _micro_batch, layer, rank, name), value in values.items():
        rolled[(step, -1, layer, rank, name)] += float(value)
    return rolled


def predict_row(
    routing: dict[str, Any],
    *,
    hidden_size: int,
    intermediate_size: int,
    dtype_bytes: int,
    a2a_factor: float,
    f_ckpt: int,
    b_comp_tflops: float,
    rank_to_node: list[int],
    bw_matrix: list[list[float]] | None,
    intra_gbps: float,
    inter_gbps: float,
    pair_bandwidth_curves: Any = None,
    pair_comm_aggregation: str = "sum",
    expert_curve: list[tuple[float, float]] | None = None,
    comm_curve: list[tuple[float, float]] | None = None,
    split_comm_by_layer: dict[str, Any] | None = None,
    calibration_mode: str = "auto",
) -> dict[str, Any]:
    ep_size = int(routing["ep_size"])
    v_comm_bytes = hidden_size * dtype_bytes
    v_comp_flops = 6 * hidden_size * intermediate_size

    comm_ms = 0.0
    total_assignments = 0
    tokens_on_rank = [0 for _ in range(ep_size)]
    rank_to_rank_matrix = [[0 for _ in range(ep_size)] for _ in range(ep_size)]
    rank_to_rank_counts = routing.get("rank_to_rank_counts")
    if rank_to_rank_counts:
        for src, src_row in enumerate(rank_to_rank_counts):
            for dst, count in enumerate(src_row):
                count = int(count)
                if count == 0:
                    continue
                rank_to_rank_matrix[src][dst] += count
                bw = bandwidth_gbps(
                    src,
                    dst,
                    rank_to_node=rank_to_node,
                    matrix=bw_matrix,
                    pair_bandwidth_curves=pair_bandwidth_curves,
                    message_bytes=count * v_comm_bytes,
                    intra_gbps=intra_gbps,
                    inter_gbps=inter_gbps,
                )
                comm_ms += count * v_comm_bytes / (bw * 1e9) * 1000.0
                if dst < ep_size:
                    tokens_on_rank[dst] += count
                total_assignments += count
    else:
        hist: list[list[int]] = routing["routing_histogram"]
        owner: list[int] = [int(value) for value in routing["expert_owner"]]
        for src, src_row in enumerate(hist):
            for expert_id, count in enumerate(src_row):
                count = int(count)
                if count == 0:
                    continue
                dst = owner[expert_id]
                rank_to_rank_matrix[src][dst] += count
                bw = bandwidth_gbps(
                    src,
                    dst,
                    rank_to_node=rank_to_node,
                    matrix=bw_matrix,
                    pair_bandwidth_curves=pair_bandwidth_curves,
                    message_bytes=count * v_comm_bytes,
                    intra_gbps=intra_gbps,
                    inter_gbps=inter_gbps,
                )
                comm_ms += count * v_comm_bytes / (bw * 1e9) * 1000.0
                tokens_on_rank[dst] += count
                total_assignments += count
    max_tokens = max(tokens_on_rank) if tokens_on_rank else 0
    mean_tokens = sum(tokens_on_rank) / len(tokens_on_rank) if tokens_on_rank else 0.0
    comm_pair_round_ms = 0.0
    if pair_bandwidth_curves and pair_comm_aggregation == "round_max":
        for matching in round_robin_matchings(ep_size):
            round_times = []
            for src, dst in matching:
                bytes_ab = rank_to_rank_matrix[src][dst] * v_comm_bytes
                bytes_ba = rank_to_rank_matrix[dst][src] * v_comm_bytes
                time_ab = 0.0
                time_ba = 0.0
                if bytes_ab > 0:
                    bw_ab = bandwidth_gbps(
                        src,
                        dst,
                        rank_to_node=rank_to_node,
                        matrix=bw_matrix,
                        pair_bandwidth_curves=pair_bandwidth_curves,
                        message_bytes=bytes_ab,
                        intra_gbps=intra_gbps,
                        inter_gbps=inter_gbps,
                    )
                    time_ab = bytes_ab / (bw_ab * 1e9) * 1000.0
                if bytes_ba > 0:
                    bw_ba = bandwidth_gbps(
                        dst,
                        src,
                        rank_to_node=rank_to_node,
                        matrix=bw_matrix,
                        pair_bandwidth_curves=pair_bandwidth_curves,
                        message_bytes=bytes_ba,
                        intra_gbps=intra_gbps,
                        inter_gbps=inter_gbps,
                    )
                    time_ba = bytes_ba / (bw_ba * 1e9) * 1000.0
                round_times.append(max(time_ab, time_ba))
            comm_pair_round_ms += max(round_times) if round_times else 0.0
    comm_formula_ms = (comm_pair_round_ms if comm_pair_round_ms > 0 else comm_ms) * a2a_factor
    comp_formula_ms = (3 + int(f_ckpt)) * max_tokens * v_comp_flops / (max(1e-12, b_comp_tflops) * 1e12) * 1000.0

    use_curves = calibration_mode in {"auto", "curve"}
    bytes_per_peer = total_assignments * v_comm_bytes / max(1, ep_size * ep_size)
    comm_curve_ms = interpolate(comm_curve or [], bytes_per_peer) * a2a_factor if use_curves else 0.0
    comp_curve_ms, comp_curve_tflops = (
        predict_expert_ms_from_tflops_curve(
            expert_curve,
            max_tokens,
            v_comp_flops=v_comp_flops,
            f_ckpt=f_ckpt,
        )
        if use_curves
        else (0.0, 0.0)
    )
    split_item = (split_comm_by_layer or {}).get(str(routing.get("layer")))
    comm_split_ms = 0.0
    if use_curves and isinstance(split_item, dict):
        pair_ms = as_float(split_item.get("pair_ms"))
        if pair_ms > 0:
            comm_split_ms = pair_ms * float(a2a_factor) / 2.0
    comm_ms = comm_split_ms if comm_split_ms > 0 else (comm_curve_ms if comm_curve_ms > 0 else comm_formula_ms)
    comp_ms = comp_curve_ms if comp_curve_ms > 0 else comp_formula_ms

    return {
        "pred_comm_ms": comm_ms,
        "pred_comp_ms": comp_ms,
        "pred_comm_formula_ms": comm_formula_ms,
        "pred_comm_pair_round_ms": comm_pair_round_ms * a2a_factor,
        "pred_comp_formula_ms": comp_formula_ms,
        "pred_comm_curve_ms": comm_curve_ms,
        "pred_comp_curve_ms": comp_curve_ms,
        "comp_curve_effective_TFLOPS": comp_curve_tflops,
        "pred_comm_split_ms": comm_split_ms,
        "comm_curve_bytes_per_peer": bytes_per_peer,
        "comp_curve_tokens": max_tokens,
        "pred_comm_source": (
            "split"
            if comm_split_ms > 0
            else (
                "pair_round_max"
                if comm_pair_round_ms > 0
                else ("curve" if comm_curve_ms > 0 else ("pair_sum" if pair_bandwidth_curves else "formula"))
            )
        ),
        "pred_comp_source": "tflops_curve" if comp_curve_ms > 0 else "formula",
        "max_tokens_per_rank": max_tokens,
        "mean_tokens_per_rank": mean_tokens,
        "min_tokens_per_rank": min(tokens_on_rank) if tokens_on_rank else 0,
        "token_imbalance_ratio": max_tokens / mean_tokens if mean_tokens > 0 else 0.0,
        "total_routed_assignments": total_assignments,
        "v_comm_bytes": v_comm_bytes,
        "v_comp_flops": v_comp_flops,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "layer_id",
        "iter",
        "micro_batch",
        "pred_comm_ms",
        "prof_comm_ms",
        "pred_comp_ms",
        "prof_comp_ms",
        "pred_comm_formula_ms",
        "pred_comp_formula_ms",
        "pred_comm_curve_ms",
        "pred_comp_curve_ms",
        "comp_curve_effective_TFLOPS",
        "pred_comm_split_ms",
        "pred_comm_pair_round_ms",
        "pred_comm_source",
        "pred_comp_source",
        "comm_curve_bytes_per_peer",
        "comp_curve_tokens",
        "pred_comm_ratio",
        "prof_comm_ratio",
        "pred_comp_ratio",
        "prof_comp_ratio",
        "comm_abs_error",
        "comp_abs_error",
        "comm_mape",
        "comp_mape",
        "max_tokens_per_rank",
        "mean_tokens_per_rank",
        "min_tokens_per_rank",
        "token_imbalance_ratio",
        "prof_comm_region_ms",
        "prof_forward_comm_region_ms",
        "prof_dispatch_a2a_ms",
        "prof_combine_a2a_ms",
        "prof_backward_a2a_ms",
        "prof_expert_forward_ms",
        "prof_expert_backward_ms",
        "prof_comm_region_minus_pure_ms",
        "effective_bandwidth_GBps_from_profile",
        "effective_expert_TFLOPS_from_profile",
        "routing_records",
        "total_routed_assignments",
        "routing_source",
    ]
    extras = sorted({field for row in rows for field in row if field not in fields})
    with path.open("w", newline="", encoding="utf-8") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fields + extras, extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def mean_nonzero(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return sum(values) / len(values) if values else 0.0


def validation_warnings(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[str]:
    warnings: list[str] = []
    inferred_tflops = mean_nonzero([as_float(row.get("effective_expert_TFLOPS_from_profile")) for row in rows])
    if args.b_comp_tflops and inferred_tflops > float(args.b_comp_tflops) * 3.0:
        warnings.append(
            "Profiled expert_compute is likely undercounted: inferred expert throughput "
            f"{inferred_tflops:.2f} TFLOPS is >3x the grouped-GEMM benchmark "
            f"{float(args.b_comp_tflops):.2f} TFLOPS. Check NPU grouped GEMM stream/event attribution "
            "or missing expert kernel spans before using prof_comp_ms as ground truth."
        )
    region_minus_pure = mean_nonzero([as_float(row.get("prof_comm_region_minus_pure_ms")) for row in rows])
    if region_minus_pure < -1e-6:
        warnings.append(
            "MoE communication region is smaller than pure all-to-all on average; "
            "region spans are incomplete for this run, so treat prof_comm_region_ms as diagnostic only."
        )
    return warnings


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    comm_mapes = [as_float(row.get("comm_mape")) for row in rows if as_float(row.get("prof_comm_ms")) > 0]
    comp_mapes = [as_float(row.get("comp_mape")) for row in rows if as_float(row.get("prof_comp_ms")) > 0]
    worst_comm = max(rows, key=lambda row: as_float(row.get("comm_mape")), default={})
    worst_comp = max(rows, key=lambda row: as_float(row.get("comp_mape")), default={})
    routing_sources: dict[str, int] = defaultdict(int)
    for row in rows:
        routing_sources[str(row.get("routing_source", "unknown"))] += 1
    return {
        "run_dir": str(args.run_dir),
        "row_count": len(rows),
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "dtype_bytes": args.dtype_bytes,
        "a2a_factor": args.a2a_factor,
        "f_ckpt": args.f_ckpt,
        "b_comp_tflops": args.b_comp_tflops,
        "profile_time_field": args.profile_time_field,
        "profile_grain": args.profile_grain,
        "calibration_mode": args.calibration_mode,
        "pair_comm_aggregation": args.pair_comm_aggregation,
        "intra_node_bandwidth_GBps": args.intra_node_bandwidth_gbps,
        "inter_node_bandwidth_GBps": args.inter_node_bandwidth_gbps,
        "overall_comm_mape": mean_nonzero(comm_mapes),
        "overall_comp_mape": mean_nonzero(comp_mapes),
        "pred_comm_ms_mean": mean_nonzero([as_float(row.get("pred_comm_ms")) for row in rows]),
        "pred_comp_ms_mean": mean_nonzero([as_float(row.get("pred_comp_ms")) for row in rows]),
        "prof_comm_ms_mean": mean_nonzero([as_float(row.get("prof_comm_ms")) for row in rows]),
        "prof_comp_ms_mean": mean_nonzero([as_float(row.get("prof_comp_ms")) for row in rows]),
        "prof_comm_region_ms_mean": mean_nonzero([as_float(row.get("prof_comm_region_ms")) for row in rows]),
        "prof_forward_comm_region_ms_mean": mean_nonzero(
            [as_float(row.get("prof_forward_comm_region_ms")) for row in rows]
        ),
        "prof_comm_region_minus_pure_ms_mean": mean_nonzero(
            [as_float(row.get("prof_comm_region_minus_pure_ms")) for row in rows]
        ),
        "prof_dispatch_a2a_ms_mean": mean_nonzero([as_float(row.get("prof_dispatch_a2a_ms")) for row in rows]),
        "prof_combine_a2a_ms_mean": mean_nonzero([as_float(row.get("prof_combine_a2a_ms")) for row in rows]),
        "prof_backward_a2a_ms_mean": mean_nonzero([as_float(row.get("prof_backward_a2a_ms")) for row in rows]),
        "prof_expert_forward_ms_mean": mean_nonzero([as_float(row.get("prof_expert_forward_ms")) for row in rows]),
        "prof_expert_backward_ms_mean": mean_nonzero([as_float(row.get("prof_expert_backward_ms")) for row in rows]),
        "routing_sources": dict(sorted(routing_sources.items())),
        "prediction_sources": {
            "comm": dict(
                sorted(
                    {
                        source: sum(1 for row in rows if row.get("pred_comm_source") == source)
                        for source in {str(row.get("pred_comm_source", "unknown")) for row in rows}
                    }.items()
                )
            ),
            "comp": dict(
                sorted(
                    {
                        source: sum(1 for row in rows if row.get("pred_comp_source") == source)
                        for source in {str(row.get("pred_comp_source", "unknown")) for row in rows}
                    }.items()
                )
            ),
        },
        "worst_comm_error": {
            "layer_id": worst_comm.get("layer_id"),
            "iter": worst_comm.get("iter"),
            "micro_batch": worst_comm.get("micro_batch"),
            "comm_mape": worst_comm.get("comm_mape"),
            "pred_comm_ms": worst_comm.get("pred_comm_ms"),
            "prof_comm_ms": worst_comm.get("prof_comm_ms"),
        },
        "worst_comp_error": {
            "layer_id": worst_comp.get("layer_id"),
            "iter": worst_comp.get("iter"),
            "micro_batch": worst_comp.get("micro_batch"),
            "comp_mape": worst_comp.get("comp_mape"),
            "pred_comp_ms": worst_comp.get("pred_comp_ms"),
            "prof_comp_ms": worst_comp.get("prof_comp_ms"),
        },
        "token_imbalance_ratio_mean": mean_nonzero([as_float(row.get("token_imbalance_ratio")) for row in rows]),
        "token_imbalance_ratio_max": max([as_float(row.get("token_imbalance_ratio")) for row in rows], default=0.0),
        "effective_bandwidth_GBps_from_profile_mean": mean_nonzero(
            [as_float(row.get("effective_bandwidth_GBps_from_profile")) for row in rows]
        ),
        "effective_expert_TFLOPS_from_profile_mean": mean_nonzero(
            [as_float(row.get("effective_expert_TFLOPS_from_profile")) for row in rows]
        ),
        "warnings": validation_warnings(rows, args),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--calibration-json", type=Path, action="append")
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--a2a-factor", type=float, default=4.0)
    parser.add_argument("--f-ckpt", type=int, choices=(0, 1), default=1)
    parser.add_argument("--b-comp-tflops", type=float)
    parser.add_argument("--intra-node-bandwidth-gbps", type=float)
    parser.add_argument("--inter-node-bandwidth-gbps", type=float)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--routing-phase", default="forward", choices=("forward", "backward", "None", "all"))
    parser.add_argument(
        "--profile-grain",
        default="call",
        choices=("call", "layer_step"),
        help=(
            "call compares each recorded MoE call. layer_step sums all profile calls for the same step/layer; "
            "use it with --routing-phase forward for activation-checkpointed full-layer validation."
        ),
    )
    parser.add_argument(
        "--calibration-mode",
        default="auto",
        choices=("auto", "formula", "curve"),
        help="auto uses calibration curves when present, otherwise LAER formula with scalar bandwidth/TFLOPS.",
    )
    parser.add_argument(
        "--pair-comm-aggregation",
        default="sum",
        choices=("sum", "round_max"),
        help="Aggregation for pair_bandwidth_curves: sum follows the LAER pair sum; round_max models all-to-all pair parallelism.",
    )
    parser.add_argument(
        "--routing-source",
        default="auto",
        choices=("auto", "validator", "monitor"),
        help="auto prefers moe_validator/R[src,expert], then falls back to older moe_monitor/S[src,dst].",
    )
    parser.add_argument(
        "--profile-time-field",
        default="cuda_ms_sum",
        choices=("cuda_ms_sum", "wall_ms_sum"),
        help="Timing field to compare against. Use wall_ms_sum to sanity-check accelerator event timing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dims = load_model_dims(args.model_config)
    calib = load_calibration(args.calibration_json)

    args.hidden_size = args.hidden_size or dims.get("hidden_size")
    args.intermediate_size = args.intermediate_size or dims.get("intermediate_size")
    if not args.hidden_size or not args.intermediate_size:
        raise SystemExit("hidden_size and intermediate_size are required; pass them or --model-config.")

    args.b_comp_tflops = args.b_comp_tflops or as_float(
        calib.get("expert_tflops", calib.get("effective_expert_TFLOPS", calib.get("b_comp_tflops"))),
        100.0,
    )
    args.intra_node_bandwidth_gbps = args.intra_node_bandwidth_gbps or as_float(
        calib.get(
            "laer_model_intra_node_bandwidth_GBps",
            calib.get("intra_node_bandwidth_GBps", calib.get("intra_node_bandwidth_gbps")),
        ),
        as_float(calib.get("laer_model_effective_bandwidth_GBps", calib.get("effective_bandwidth_GBps")), 300.0),
    )
    args.inter_node_bandwidth_gbps = args.inter_node_bandwidth_gbps or as_float(
        calib.get(
            "laer_model_inter_node_bandwidth_GBps",
            calib.get("inter_node_bandwidth_GBps", calib.get("inter_node_bandwidth_gbps")),
        ),
        as_float(calib.get("laer_model_effective_bandwidth_GBps", calib.get("effective_bandwidth_GBps")), 100.0),
    )
    bw_matrix = (
        calib.get("laer_model_bandwidth_matrix_GBps")
        or calib.get("laer_model_bandwidth_matrix_gbps")
        or calib.get("bandwidth_matrix_GBps")
        or calib.get("bandwidth_matrix_gbps")
    )
    expert_curve = None
    comm_curve = None
    if args.calibration_mode != "formula":
        expert_curve = interpolation_points(
            calib.get("expert_latency_curve"),
            "total_routed_tokens",
            "effective_expert_TFLOPS",
        )
        if not expert_curve:
            expert_curve = interpolation_points(calib.get("expert_latency_curve"), "total_routed_tokens", "expert_tflops")
        comm_curve = interpolation_points(calib.get("all_to_all_latency_curve"), "bytes_per_peer", "global_latency_ms_mean")
    pair_bandwidth_curves = calib.get("pair_bandwidth_curves") if args.calibration_mode != "formula" else None
    split_comm_by_layer = calib.get("moe_all_to_all_split_latency_by_layer") if args.calibration_mode != "formula" else None

    routing = load_routing(args.run_dir, args.routing_phase, args.routing_source)
    profile = load_profile_times(args.run_dir, args.profile_time_field, args.profile_grain)
    if not routing:
        raise SystemExit(
            f"No routing records found under {args.run_dir / 'moe_validator'} or {args.run_dir / 'moe_monitor'}. "
            "Run training with VEOMNI_MOE_VALIDATOR_ENABLE=1, or use a run with moe_monitor rank-to-rank counts."
        )

    rows: list[dict[str, Any]] = []
    for key, routing_row in sorted(routing.items()):
        ep_size = int(routing_row["ep_size"])
        rank_to_node = infer_rank_to_node(ep_size, args.ranks_per_node)
        pred = predict_row(
            routing_row,
            hidden_size=int(args.hidden_size),
            intermediate_size=int(args.intermediate_size),
            dtype_bytes=int(args.dtype_bytes),
            a2a_factor=float(args.a2a_factor),
            f_ckpt=int(args.f_ckpt),
            b_comp_tflops=float(args.b_comp_tflops),
            rank_to_node=rank_to_node,
            bw_matrix=bw_matrix,
            intra_gbps=float(args.intra_node_bandwidth_gbps),
            inter_gbps=float(args.inter_node_bandwidth_gbps),
            pair_bandwidth_curves=pair_bandwidth_curves,
            pair_comm_aggregation=args.pair_comm_aggregation,
            expert_curve=expert_curve,
            comm_curve=comm_curve,
            split_comm_by_layer=split_comm_by_layer,
            calibration_mode=args.calibration_mode,
        )
        prof = profile.get(key, profile.get((key[0], -1, key[2]), {}))
        prof_comm = as_float(prof.get("prof_comm_pure_ms"))
        prof_comp = as_float(prof.get("prof_comp_ms"))
        pred_total = pred["pred_comm_ms"] + pred["pred_comp_ms"]
        prof_total = prof_comm + prof_comp
        comm_abs = abs(pred["pred_comm_ms"] - prof_comm)
        comp_abs = abs(pred["pred_comp_ms"] - prof_comp)
        prof_comm_sec = prof_comm / 1000.0
        prof_comp_sec = prof_comp / 1000.0
        total_bytes = pred["total_routed_assignments"] * pred["v_comm_bytes"] * float(args.a2a_factor)
        effective_bw = total_bytes / prof_comm_sec / 1e9 if prof_comm_sec > 0 else 0.0
        effective_tflops = (
            (3 + int(args.f_ckpt)) * pred["max_tokens_per_rank"] * pred["v_comp_flops"] / prof_comp_sec / 1e12
            if prof_comp_sec > 0
            else 0.0
        )
        row = {
            "layer_id": key[2],
            "iter": key[0],
            "micro_batch": key[1],
            "pred_comm_ms": pred["pred_comm_ms"],
            "prof_comm_ms": prof_comm,
            "pred_comp_ms": pred["pred_comp_ms"],
            "prof_comp_ms": prof_comp,
            "pred_comm_formula_ms": pred["pred_comm_formula_ms"],
            "pred_comp_formula_ms": pred["pred_comp_formula_ms"],
            "pred_comm_curve_ms": pred["pred_comm_curve_ms"],
            "pred_comp_curve_ms": pred["pred_comp_curve_ms"],
            "comp_curve_effective_TFLOPS": pred["comp_curve_effective_TFLOPS"],
            "pred_comm_split_ms": pred["pred_comm_split_ms"],
            "pred_comm_pair_round_ms": pred["pred_comm_pair_round_ms"],
            "pred_comm_source": pred["pred_comm_source"],
            "pred_comp_source": pred["pred_comp_source"],
            "comm_curve_bytes_per_peer": pred["comm_curve_bytes_per_peer"],
            "comp_curve_tokens": pred["comp_curve_tokens"],
            "pred_comm_ratio": pred["pred_comm_ms"] / pred_total if pred_total > 0 else 0.0,
            "prof_comm_ratio": prof_comm / prof_total if prof_total > 0 else 0.0,
            "pred_comp_ratio": pred["pred_comp_ms"] / pred_total if pred_total > 0 else 0.0,
            "prof_comp_ratio": prof_comp / prof_total if prof_total > 0 else 0.0,
            "comm_abs_error": comm_abs,
            "comp_abs_error": comp_abs,
            "comm_mape": mape(pred["pred_comm_ms"], prof_comm),
            "comp_mape": mape(pred["pred_comp_ms"], prof_comp),
            "max_tokens_per_rank": pred["max_tokens_per_rank"],
            "mean_tokens_per_rank": pred["mean_tokens_per_rank"],
            "min_tokens_per_rank": pred["min_tokens_per_rank"],
            "token_imbalance_ratio": pred["token_imbalance_ratio"],
            "prof_comm_region_ms": as_float(prof.get("prof_comm_region_ms")),
            "prof_forward_comm_region_ms": as_float(prof.get("prof_forward_comm_region_ms")),
            "prof_dispatch_a2a_ms": as_float(prof.get("prof_dispatch_a2a_ms")),
            "prof_combine_a2a_ms": as_float(prof.get("prof_combine_a2a_ms")),
            "prof_backward_a2a_ms": as_float(prof.get("prof_backward_a2a_ms")),
            "prof_expert_forward_ms": as_float(prof.get("prof_expert_forward_ms")),
            "prof_expert_backward_ms": as_float(prof.get("prof_expert_backward_ms")),
            "prof_comm_region_minus_pure_ms": as_float(prof.get("prof_comm_region_ms")) - prof_comm,
            "effective_bandwidth_GBps_from_profile": effective_bw,
            "effective_expert_TFLOPS_from_profile": effective_tflops,
            "routing_records": routing_row["records"],
            "total_routed_assignments": pred["total_routed_assignments"],
            "routing_source": routing_row.get("routing_source", "moe_validator_routing_histogram"),
        }
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "laer_moe_cost_model_validation.csv", rows)
    summary = summarize(rows, args)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'laer_moe_cost_model_validation.csv'}")
    print(f"Wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
