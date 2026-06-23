#!/usr/bin/env python3
"""Benchmark all-to-all with real MoE split matrices.

Uniform message-size sweeps are useful for a bandwidth curve, but MoE traffic is
often dominated by imbalanced variable splits.  This script consumes split
matrices derived from routing records and measures the exact
dist.all_to_all_single pattern for each layer.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def init_device() -> tuple[str, torch.device]:
    local_rank = env_int("LOCAL_RANK", 0)
    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass

    if hasattr(torch, "npu"):
        is_available = getattr(torch.npu, "is_available", None)
        if callable(is_available) and is_available():
            torch.npu.set_device(local_rank)
            return "npu", torch.device(f"npu:{local_rank}")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return "cuda", torch.device(f"cuda:{local_rank}")
    return "cpu", torch.device("cpu")


def auto_backend(device_type: str) -> str:
    if device_type == "npu":
        return "hccl"
    if device_type == "cuda":
        return "nccl"
    return "gloo"


def sync_device(device_type: str) -> None:
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()
    elif device_type == "cuda":
        torch.cuda.synchronize()


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] * (high - pos) + ordered[high] * (pos - low))


def summarize_latencies(latencies_ms: list[float], measure_last_n: int) -> dict[str, Any]:
    selected = latencies_ms[-measure_last_n:] if measure_last_n > 0 else latencies_ms
    if not selected:
        selected = latencies_ms
    return {
        "latencies_ms": latencies_ms,
        "selected_latencies_ms": selected,
        "latency_ms_mean": statistics.fmean(selected) if selected else 0.0,
        "latency_ms_median": statistics.median(selected) if selected else 0.0,
        "latency_ms_p90": percentile(selected, 0.90),
        "latency_ms_max": max(selected) if selected else 0.0,
        "measured_iters": len(latencies_ms),
        "measured_iters_used": len(selected),
    }


def transpose_matrix(matrix: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*matrix)]


def normalize_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_cases = payload.get("split_cases") or payload.get("cases") or []
    cases: list[dict[str, Any]] = []
    for item in raw_cases:
        matrix = item.get("rank_to_rank_counts")
        if not matrix:
            continue
        base = dict(item)
        base["direction"] = str(base.get("direction", "dispatch"))
        base["rank_to_rank_counts"] = [[int(value) for value in row] for row in matrix]
        cases.append(base)
        if item.get("include_transpose", True):
            transposed = dict(base)
            transposed["case"] = f"{base.get('case', 'case')}_transpose"
            transposed["direction"] = "transpose"
            transposed["rank_to_rank_counts"] = transpose_matrix(base["rank_to_rank_counts"])
            cases.append(transposed)
    return cases


def benchmark_case(
    *,
    matrix: list[list[int]],
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
    device_type: str,
    warmup: int,
    iters: int,
    measure_last_n: int,
) -> dict[str, Any]:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if len(matrix) != world_size:
        raise SystemExit(f"split matrix rank count {len(matrix)} != world_size {world_size}")
    input_tokens = [int(value) for value in matrix[rank]]
    output_tokens = [int(matrix[src][rank]) for src in range(world_size)]
    input_splits = [value * hidden_size for value in input_tokens]
    output_splits = [value * hidden_size for value in output_tokens]
    input_tensor = torch.empty(sum(input_splits), dtype=dtype, device=device)
    output_tensor = torch.empty(sum(output_splits), dtype=dtype, device=device)
    input_tensor.fill_(1)

    dist.barrier()
    for _ in range(warmup):
        dist.all_to_all_single(
            output_tensor,
            input_tensor,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
        )
    sync_device(device_type)
    dist.barrier()

    latencies_ms: list[float] = []
    for _ in range(iters):
        dist.barrier()
        sync_device(device_type)
        start = time.perf_counter()
        dist.all_to_all_single(
            output_tensor,
            input_tensor,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
        )
        sync_device(device_type)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    dist.barrier()

    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    sent_tokens = sum(input_tokens)
    recv_tokens = sum(output_tokens)
    sent_remote_tokens = sent_tokens - input_tokens[rank]
    recv_remote_tokens = recv_tokens - output_tokens[rank]
    stats = summarize_latencies(latencies_ms, measure_last_n)
    return {
        **stats,
        "rank": rank,
        "sent_tokens": sent_tokens,
        "recv_tokens": recv_tokens,
        "sent_remote_bytes": sent_remote_tokens * hidden_size * dtype_bytes,
        "recv_remote_bytes": recv_remote_tokens * hidden_size * dtype_bytes,
        "max_peer_tokens": max(input_tokens) if input_tokens else 0,
        "max_peer_bytes": (max(input_tokens) if input_tokens else 0) * hidden_size * dtype_bytes,
    }


def gather_case_result(local: dict[str, Any], device: torch.device) -> list[dict[str, float]]:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tensor = torch.tensor(
        [
            1.0,
            float(local["latency_ms_mean"]),
            float(local["sent_remote_bytes"]),
            float(local["recv_remote_bytes"]),
            float(local["max_peer_bytes"]),
        ],
        dtype=torch.float64,
        device=device,
    )
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    if rank != 0:
        return []
    rows: list[dict[str, float]] = []
    for item_rank, item in enumerate(gathered):
        valid, latency, sent, recv, max_peer = item.detach().cpu().tolist()
        if valid > 0:
            rows.append(
                {
                    "rank": float(item_rank),
                    "latency_ms": float(latency),
                    "sent_remote_bytes": float(sent),
                    "recv_remote_bytes": float(recv),
                    "max_peer_bytes": float(max_peer),
                }
            )
    return rows


def summarize_case(case: dict[str, Any], rank_rows: list[dict[str, float]]) -> dict[str, Any]:
    latencies = [row["latency_ms"] for row in rank_rows]
    sent = [row["sent_remote_bytes"] for row in rank_rows]
    recv = [row["recv_remote_bytes"] for row in rank_rows]
    max_peer = [row["max_peer_bytes"] for row in rank_rows]
    latency = max(latencies) if latencies else 0.0
    max_sent = max(sent) if sent else 0.0
    effective_gbps = max_sent / (latency / 1000.0) / 1e9 if latency > 0 else 0.0
    return {
        "case": case.get("case"),
        "step": case.get("step"),
        "layer": case.get("layer"),
        "micro_batch": case.get("micro_batch"),
        "phase": case.get("phase"),
        "direction": case.get("direction"),
        "latency_ms_mean": latency,
        "latency_ms_rank_mean": statistics.fmean(latencies) if latencies else 0.0,
        "latency_ms_rank_max": latency,
        "max_rank_sent_remote_bytes": max_sent,
        "mean_rank_sent_remote_bytes": statistics.fmean(sent) if sent else 0.0,
        "max_rank_recv_remote_bytes": max(recv) if recv else 0.0,
        "max_peer_bytes": max(max_peer) if max_peer else 0.0,
        "effective_GBps_by_max_rank_send": effective_gbps,
        "per_rank": rank_rows,
    }


def by_layer_pair(cases: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, float]] = {}
    for row in cases:
        layer = row.get("layer")
        if layer is None:
            continue
        key = str(layer)
        item = grouped.setdefault(key, {"dispatch_ms": 0.0, "transpose_ms": 0.0, "pair_ms": 0.0})
        direction = str(row.get("direction"))
        latency = float(row.get("latency_ms_mean", 0.0))
        if direction == "transpose":
            item["transpose_ms"] = latency
        else:
            item["dispatch_ms"] = latency
        item["pair_ms"] = item.get("dispatch_ms", 0.0) + item.get("transpose_ms", 0.0)
    return grouped


def render_plot(path: Path, cases: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot: matplotlib unavailable ({exc})")
        return
    dispatch_cases = [row for row in cases if str(row.get("direction")) != "transpose"]
    if not dispatch_cases:
        return
    xs = [float(row.get("max_rank_sent_remote_bytes", 0.0)) for row in dispatch_cases]
    ys = [float(row.get("latency_ms_mean", 0.0)) for row in dispatch_cases]
    labels = [str(row.get("layer")) for row in dispatch_cases]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    ax.scatter(xs, ys, s=24)
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), fontsize=7, alpha=0.7)
    ax.set_xlabel("max rank sent remote bytes")
    ax.set_ylabel("all-to-all latency ms")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--split-cases-json", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--measure-last-n", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=Path("all_to_all_split_benchmark_summary.json"))
    parser.add_argument("--plot-png", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)
    device_type, device = init_device()
    backend = auto_backend(device_type) if args.backend == "auto" else args.backend
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    payload = json.loads(args.split_cases_json.read_text(encoding="utf-8-sig"))
    cases = normalize_cases(payload)
    summaries: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        matrix = case["rank_to_rank_counts"]
        local = benchmark_case(
            matrix=matrix,
            hidden_size=args.hidden_size,
            dtype=dtype,
            device=device,
            device_type=device_type,
            warmup=args.warmup,
            iters=args.iters,
            measure_last_n=args.measure_last_n,
        )
        rows = gather_case_result(local, device)
        if rank == 0:
            summary = summarize_case(case, rows)
            summaries.append(summary)
            print(
                f"[{index + 1}/{len(cases)}] layer={summary.get('layer')} "
                f"direction={summary.get('direction')} latency_ms={summary['latency_ms_mean']:.3f}"
            )

    if rank == 0:
        out: dict[str, Any] = {
            "benchmark": "all_to_all_split_matrices",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "backend": backend,
            "device_type": device_type,
            "world_size": world_size,
            "dtype": args.dtype,
            "hidden_size": args.hidden_size,
            "warmup": args.warmup,
            "iters": args.iters,
            "measure_last_n": args.measure_last_n,
            "all_to_all_split_cases": summaries,
            "moe_all_to_all_split_latency_by_layer": by_layer_pair(summaries),
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")
        if args.plot_png:
            render_plot(args.plot_png, summaries)
            print(f"Wrote {args.plot_png}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
