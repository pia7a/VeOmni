#!/usr/bin/env python3
"""Summarize torch profiler Chrome traces by VeOmni attribution ranges.

This is intended for short CPU+CUDA validation traces. It groups user
annotations named ``veomni/...`` and attributes CUDA kernels whose timestamps
fall inside each range. Long production runs should continue to use the JSONL
CUDA-event summaries.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _open_trace(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _event_duration_ms(event: dict[str, Any]) -> float:
    return float(event.get("dur") or 0.0) / 1000.0


def _is_complete_event(event: dict[str, Any]) -> bool:
    return event.get("ph") == "X" and float(event.get("dur") or 0.0) > 0.0


def _is_veomni_range(event: dict[str, Any]) -> bool:
    return _is_complete_event(event) and str(event.get("name", "")).startswith("veomni/")


def _is_cuda_kernel(event: dict[str, Any]) -> bool:
    if not _is_complete_event(event):
        return False
    name = str(event.get("name", "")).lower()
    cat = str(event.get("cat", "")).lower()
    if name.startswith("veomni/"):
        return False
    return "kernel" in cat or "cuda_runtime" in cat or "cuda_driver" in cat or "nccl" in name


def _union_ms(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged) / 1000.0


def _range_key(name: str, collapse_steps: bool) -> str:
    if not collapse_steps:
        return name
    kept = []
    for part in name.split("/"):
        if part.startswith("step=") or part.startswith("rank=") or part.startswith("call_index="):
            continue
        kept.append(part)
    return "/".join(kept)


def summarize_trace(trace_path: Path, output_path: Path, collapse_steps: bool) -> None:
    with _open_trace(trace_path) as reader:
        trace = json.load(reader)

    events = trace.get("traceEvents", [])
    ranges = [event for event in events if _is_veomni_range(event)]
    kernels = [event for event in events if _is_cuda_kernel(event)]

    rows: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "range_count": 0,
            "range_ms_sum": 0.0,
            "range_ms_max": 0.0,
            "kernel_count": 0,
            "kernel_ms_sum": 0.0,
            "kernel_union_ms_sum": 0.0,
            "nccl_kernel_count": 0,
            "nccl_kernel_ms_sum": 0.0,
            "nccl_kernel_union_ms_sum": 0.0,
        }
    )

    for range_event in ranges:
        name = str(range_event.get("name", ""))
        key = _range_key(name, collapse_steps)
        start = float(range_event.get("ts") or 0.0)
        end = start + float(range_event.get("dur") or 0.0)
        row = rows[key]
        row["range_count"] += 1
        range_ms = _event_duration_ms(range_event)
        row["range_ms_sum"] += range_ms
        row["range_ms_max"] = max(float(row["range_ms_max"]), range_ms)

        kernel_intervals = []
        nccl_intervals = []
        for kernel in kernels:
            k_start = float(kernel.get("ts") or 0.0)
            k_end = k_start + float(kernel.get("dur") or 0.0)
            if k_start < start or k_end > end:
                continue
            k_ms = _event_duration_ms(kernel)
            row["kernel_count"] += 1
            row["kernel_ms_sum"] += k_ms
            kernel_intervals.append((k_start, k_end))
            if "nccl" in str(kernel.get("name", "")).lower():
                row["nccl_kernel_count"] += 1
                row["nccl_kernel_ms_sum"] += k_ms
                nccl_intervals.append((k_start, k_end))
        row["kernel_union_ms_sum"] += _union_ms(kernel_intervals)
        row["nccl_kernel_union_ms_sum"] += _union_ms(nccl_intervals)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "range_name",
        "range_count",
        "range_ms_sum",
        "range_ms_mean",
        "range_ms_max",
        "kernel_count",
        "kernel_ms_sum",
        "kernel_union_ms_sum",
        "nccl_kernel_count",
        "nccl_kernel_ms_sum",
        "nccl_kernel_union_ms_sum",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=fieldnames)
        writer.writeheader()
        for key, row in sorted(rows.items()):
            count = max(1, int(row["range_count"]))
            writer.writerow(
                {
                    "range_name": key,
                    **row,
                    "range_ms_mean": float(row["range_ms_sum"]) / count,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-collapse-steps", action="store_true")
    args = parser.parse_args()
    summarize_trace(args.trace, args.output, collapse_steps=not args.no_collapse_steps)


if __name__ == "__main__":
    main()
