#!/usr/bin/env python3
"""Calibrate MoE all-to-all bandwidth for the LAER-MoE validator.

Run with torchrun on the same rank layout used by training.  The benchmark
measures three scopes:

* global: all ranks in one collective.
* intra_node: ranks sharing rank // ranks_per_node.
* inter_node: ranks with the same local rank across nodes.

The JSON output contains top-level calibration keys consumed directly by
validate_moe_cost_model.py.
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


def create_group_specs(world_size: int, ranks_per_node: int, scope: str) -> list[tuple[str, list[int]]]:
    specs: list[tuple[str, list[int]]] = []
    if scope in {"all", "global"}:
        specs.append(("global", list(range(world_size))))
    if scope in {"all", "intra"}:
        num_nodes = math.ceil(world_size / ranks_per_node)
        for node in range(num_nodes):
            ranks = [rank for rank in range(node * ranks_per_node, min(world_size, (node + 1) * ranks_per_node))]
            if len(ranks) > 1:
                specs.append((f"intra_node_{node}", ranks))
    if scope in {"all", "inter"}:
        num_nodes = math.ceil(world_size / ranks_per_node)
        for local_rank in range(ranks_per_node):
            ranks = [node * ranks_per_node + local_rank for node in range(num_nodes)]
            ranks = [rank for rank in ranks if rank < world_size]
            if len(ranks) > 1:
                specs.append((f"inter_node_local_rank_{local_rank}", ranks))
    return specs


def bench_group(
    *,
    group: dist.ProcessGroup,
    group_size: int,
    chunk_elements: int,
    dtype: torch.dtype,
    device: torch.device,
    device_type: str,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    input_tensor = torch.empty(group_size * chunk_elements, dtype=dtype, device=device)
    output_tensor = torch.empty_like(input_tensor)
    input_tensor.fill_(1)

    dist.barrier(group=group)
    for _ in range(warmup):
        dist.all_to_all_single(output_tensor, input_tensor, group=group)
    sync_device(device_type)
    dist.barrier(group=group)

    start = time.perf_counter()
    for _ in range(iters):
        dist.all_to_all_single(output_tensor, input_tensor, group=group)
    sync_device(device_type)
    elapsed_s = (time.perf_counter() - start) / max(1, iters)
    dist.barrier(group=group)

    bytes_including_self = input_tensor.numel() * input_tensor.element_size()
    bytes_excluding_self = chunk_elements * input_tensor.element_size() * max(0, group_size - 1)
    gbps_excluding_self = bytes_excluding_self / elapsed_s / 1e9 if elapsed_s > 0 else 0.0
    gbps_including_self = bytes_including_self / elapsed_s / 1e9 if elapsed_s > 0 else 0.0
    return elapsed_s * 1000.0, gbps_excluding_self, gbps_including_self


def summarize_records(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    gbps = [float(row["gbps_excluding_self"]) for row in records]
    ms = [float(row["latency_ms"]) for row in records]
    return {
        "rank_count": float(len(records)),
        "latency_ms_mean": statistics.fmean(ms),
        "latency_ms_max": max(ms),
        "GBps_mean": statistics.fmean(gbps),
        "GBps_min": min(gbps),
        "GBps_max": max(gbps),
    }


def aggregate_scope(group_summaries: dict[str, dict[str, float]], prefix: str) -> float:
    values = [float(row["GBps_mean"]) for name, row in group_summaries.items() if name.startswith(prefix) and row]
    return statistics.fmean(values) if values else 0.0


def aggregate_scope_laer(group_summaries: dict[str, dict[str, float]], prefix: str) -> float:
    values = [
        float(row["GBps_mean"]) * float(row.get("rank_count", 0.0) or 0.0)
        for name, row in group_summaries.items()
        if name.startswith(prefix) and row
    ]
    return statistics.fmean(values) if values else 0.0


def build_bandwidth_matrix(world_size: int, ranks_per_node: int, intra_gbps: float, inter_gbps: float) -> list[list[float]]:
    matrix: list[list[float]] = []
    for src in range(world_size):
        src_node = src // ranks_per_node
        row: list[float] = []
        for dst in range(world_size):
            dst_node = dst // ranks_per_node
            row.append(float(intra_gbps if src_node == dst_node else inter_gbps))
        matrix.append(row)
    return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--chunk-elements", type=int, default=1_048_576)
    parser.add_argument("--message-bytes-per-peer", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--scope", choices=("all", "global", "intra", "inter"), default="all")
    parser.add_argument("--output-json", type=Path, default=Path("all_to_all_benchmark_summary.json"))
    parser.add_argument("--emit-matrix", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)
    device_type, device = init_device()
    backend = auto_backend(device_type) if args.backend == "auto" else args.backend

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if args.message_bytes_per_peer:
        element_size = torch.empty((), dtype=dtype).element_size()
        args.chunk_elements = max(1, math.ceil(args.message_bytes_per_peer / element_size))

    specs = create_group_specs(world_size, args.ranks_per_node, args.scope)
    groups: list[tuple[str, list[int], Any]] = []
    for _name, ranks in specs:
        group = dist.new_group(ranks=ranks) if len(ranks) > 1 else None
        groups.append((_name, ranks, group))

    local_result = torch.zeros(4, dtype=torch.float64, device=device)
    gather_list = [torch.empty_like(local_result) for _ in range(world_size)] if rank == 0 else None
    group_summaries: dict[str, dict[str, float]] = {}
    group_records: dict[str, list[dict[str, float]]] = {}

    for group_index, (name, ranks, group) in enumerate(groups):
        dist.barrier()
        local_result.zero_()
        if group is not None and rank in ranks:
            latency_ms, gbps_excl, gbps_incl = bench_group(
                group=group,
                group_size=len(ranks),
                chunk_elements=args.chunk_elements,
                dtype=dtype,
                device=device,
                device_type=device_type,
                warmup=args.warmup,
                iters=args.iters,
            )
            local_result[:] = torch.tensor([1.0, latency_ms, gbps_excl, gbps_incl], dtype=torch.float64, device=device)
        dist.gather(local_result, gather_list=gather_list, dst=0)
        if rank == 0 and gather_list is not None:
            records: list[dict[str, float]] = []
            for record_rank, item in enumerate(gather_list):
                values = item.detach().cpu().tolist()
                if values[0] > 0:
                    records.append(
                        {
                            "rank": float(record_rank),
                            "latency_ms": float(values[1]),
                            "gbps_excluding_self": float(values[2]),
                            "gbps_including_self": float(values[3]),
                        }
                    )
            group_records[name] = records
            group_summaries[name] = summarize_records(records)
            print(
                f"[{group_index + 1}/{len(groups)}] {name}: "
                f"{group_summaries[name].get('GBps_mean', 0.0):.3f} GB/s"
            )
        dist.barrier()

    if rank == 0:
        intra_gbps = aggregate_scope(group_summaries, "intra_node")
        inter_gbps = aggregate_scope(group_summaries, "inter_node")
        global_gbps = aggregate_scope(group_summaries, "global")
        laer_intra_gbps = aggregate_scope_laer(group_summaries, "intra_node")
        laer_inter_gbps = aggregate_scope_laer(group_summaries, "inter_node")
        laer_global_gbps = aggregate_scope_laer(group_summaries, "global")
        payload: dict[str, Any] = {
            "benchmark": "all_to_all",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "backend": backend,
            "device_type": device_type,
            "world_size": world_size,
            "ranks_per_node": args.ranks_per_node,
            "dtype": args.dtype,
            "chunk_elements_per_peer": args.chunk_elements,
            "bytes_per_peer": args.chunk_elements * torch.empty((), dtype=dtype).element_size(),
            "warmup": args.warmup,
            "iters": args.iters,
            "effective_bandwidth_GBps": global_gbps,
            "intra_node_bandwidth_GBps": intra_gbps or global_gbps,
            "inter_node_bandwidth_GBps": inter_gbps or global_gbps,
            "laer_model_effective_bandwidth_GBps": laer_global_gbps or global_gbps,
            "laer_model_intra_node_bandwidth_GBps": laer_intra_gbps or intra_gbps or global_gbps,
            "laer_model_inter_node_bandwidth_GBps": laer_inter_gbps or inter_gbps or global_gbps,
            "group_summaries": group_summaries,
            "group_records": group_records,
        }
        if args.emit_matrix:
            payload["bandwidth_matrix_GBps"] = build_bandwidth_matrix(
                world_size,
                args.ranks_per_node,
                float(payload["intra_node_bandwidth_GBps"]),
                float(payload["inter_node_bandwidth_GBps"]),
            )
            payload["laer_model_bandwidth_matrix_GBps"] = build_bandwidth_matrix(
                world_size,
                args.ranks_per_node,
                float(payload["laer_model_intra_node_bandwidth_GBps"]),
                float(payload["laer_model_inter_node_bandwidth_GBps"]),
            )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
