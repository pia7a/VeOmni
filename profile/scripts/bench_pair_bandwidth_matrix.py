#!/usr/bin/env python3
"""Benchmark pair bandwidth matrices for LAER-MoE communication validation.

For every rank pair, the script creates a two-rank process group and measures a
two-way all_to_all_single at one or more per-peer message sizes.  The output is a
size-dependent bandwidth matrix that validate_moe_cost_model.py can interpolate
with the real MoE rank-to-rank token matrix.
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
        return "cuda", torch.device("cuda", local_rank)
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


def parse_message_sizes(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def bench_pair(
    *,
    group: dist.ProcessGroup,
    message_bytes: int,
    dtype: torch.dtype,
    device: torch.device,
    device_type: str,
    warmup: int,
    iters: int,
    measure_last_n: int,
) -> dict[str, Any]:
    element_size = torch.empty((), dtype=dtype).element_size()
    chunk_elements = max(1, math.ceil(message_bytes / element_size))
    input_tensor = torch.empty(2 * chunk_elements, dtype=dtype, device=device)
    output_tensor = torch.empty_like(input_tensor)
    input_tensor.fill_(1)

    dist.barrier(group=group)
    for _ in range(warmup):
        dist.all_to_all_single(output_tensor, input_tensor, group=group)
    sync_device(device_type)
    dist.barrier(group=group)

    latencies_ms: list[float] = []
    for _ in range(iters):
        dist.barrier(group=group)
        sync_device(device_type)
        start = time.perf_counter()
        dist.all_to_all_single(output_tensor, input_tensor, group=group)
        sync_device(device_type)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    dist.barrier(group=group)

    stats = summarize_latencies(latencies_ms, measure_last_n)
    latency_s = float(stats["latency_ms_mean"]) / 1000.0
    actual_message_bytes = chunk_elements * element_size
    gbps = actual_message_bytes / latency_s / 1e9 if latency_s > 0 else 0.0
    return {
        **stats,
        "bytes_per_peer": actual_message_bytes,
        "chunk_elements_per_peer": chunk_elements,
        "bandwidth_GBps": gbps,
    }


def render_heatmap(path: Path, matrix: list[list[float]], title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot: matplotlib unavailable ({exc})")
        return
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160)
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("dst rank")
    ax.set_ylabel("src rank")
    fig.colorbar(image, ax=ax, label="GB/s")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def round_robin_matchings(world_size: int) -> list[list[tuple[int, int]]]:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--message-bytes-csv", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--measure-last-n", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=Path("pair_bandwidth_matrix.json"))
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
    message_sizes = parse_message_sizes(args.message_bytes_csv)

    curves: list[dict[str, Any]] = []
    matchings = round_robin_matchings(world_size)
    for message_index, message_bytes in enumerate(message_sizes):
        bandwidth_matrix = [[0.0 for _ in range(world_size)] for _ in range(world_size)]
        latency_matrix = [[0.0 for _ in range(world_size)] for _ in range(world_size)]
        pair_records: list[dict[str, Any]] = []
        for round_index, pairs in enumerate(matchings):
            groups: list[dist.ProcessGroup] = []
            active_pair: tuple[int, int] | None = None
            active_group: dist.ProcessGroup | None = None
            for src, dst in pairs:
                group = dist.new_group(ranks=[src, dst])
                groups.append(group)
                if rank in (src, dst):
                    active_pair = (src, dst)
                    active_group = group

            local = torch.zeros(6, dtype=torch.float64, device=device)
            if active_pair is not None and active_group is not None:
                src, dst = active_pair
                result = bench_pair(
                    group=active_group,
                    message_bytes=message_bytes,
                    dtype=dtype,
                    device=device,
                    device_type=device_type,
                    warmup=args.warmup,
                    iters=args.iters,
                    measure_last_n=args.measure_last_n,
                )
                local[:] = torch.tensor(
                    [
                        1.0,
                        float(src),
                        float(dst),
                        float(result["latency_ms_mean"]),
                        float(result["bandwidth_GBps"]),
                        float(result["bytes_per_peer"]),
                    ],
                    dtype=torch.float64,
                    device=device,
                )

            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local)
            if rank == 0:
                by_pair: dict[tuple[int, int], list[list[float]]] = {}
                for item in gathered:
                    values = item.detach().cpu().tolist()
                    if values[0] > 0:
                        pair = (int(values[1]), int(values[2]))
                        by_pair.setdefault(pair, []).append(values)
                for (src, dst), values in sorted(by_pair.items()):
                    latency_ms = statistics.fmean([item[3] for item in values]) if values else 0.0
                    gbps = statistics.fmean([item[4] for item in values]) if values else 0.0
                    bandwidth_matrix[src][dst] = gbps
                    bandwidth_matrix[dst][src] = gbps
                    latency_matrix[src][dst] = latency_ms
                    latency_matrix[dst][src] = latency_ms
                    pair_records.append(
                        {
                            "src": src,
                            "dst": dst,
                            "latency_ms": latency_ms,
                            "bandwidth_GBps": gbps,
                        }
                    )
                print(
                    f"[size {message_index + 1}/{len(message_sizes)} bytes={message_bytes}] "
                    f"round {round_index + 1}/{len(matchings)} done",
                    flush=True,
                )
            dist.barrier()
            for group in groups:
                try:
                    dist.destroy_process_group(group)
                except Exception:
                    pass
        if rank == 0:
            for idx in range(world_size):
                bandwidth_matrix[idx][idx] = 1e12
                latency_matrix[idx][idx] = 0.0
            bandwidths = [row["bandwidth_GBps"] for row in pair_records if row["bandwidth_GBps"] > 0]
            curve = {
                "bytes_per_peer": message_bytes,
                "bandwidth_matrix_GBps": bandwidth_matrix,
                "latency_matrix_ms": latency_matrix,
                "bandwidth_GBps_mean": statistics.fmean(bandwidths) if bandwidths else 0.0,
                "bandwidth_GBps_min": min(bandwidths) if bandwidths else 0.0,
                "bandwidth_GBps_max": max(bandwidths) if bandwidths else 0.0,
                "pair_records": pair_records,
            }
            curves.append(curve)
            print(
                f"[{message_index + 1}/{len(message_sizes)}] bytes={message_bytes} "
                f"mean_GBps={curve['bandwidth_GBps_mean']:.3f} "
                f"min_GBps={curve['bandwidth_GBps_min']:.3f} "
                f"max_GBps={curve['bandwidth_GBps_max']:.3f}",
                flush=True,
            )

    if rank == 0:
        selected = curves[-1] if curves else {}
        payload: dict[str, Any] = {
            "benchmark": "pair_bandwidth_matrix",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "backend": backend,
            "device_type": device_type,
            "world_size": world_size,
            "dtype": args.dtype,
            "warmup": args.warmup,
            "iters": args.iters,
            "measure_last_n": args.measure_last_n,
            "pair_bandwidth_curves": curves,
            "laer_model_bandwidth_matrix_GBps": selected.get("bandwidth_matrix_GBps"),
            "bandwidth_matrix_GBps": selected.get("bandwidth_matrix_GBps"),
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")
        if args.plot_png and selected.get("bandwidth_matrix_GBps"):
            render_heatmap(
                args.plot_png,
                selected["bandwidth_matrix_GBps"],
                f"Pair bandwidth GB/s at {selected.get('bytes_per_peer')} bytes",
            )
            print(f"Wrote {args.plot_png}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
