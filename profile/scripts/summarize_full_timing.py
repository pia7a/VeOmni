#!/usr/bin/env python3
"""Summarize VeOmni full_timing JSONL into CSVs and lightweight QA plots."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


TEXT_CHILD_SECTIONS = ["input_layernorm", "attention", "post_attention_layernorm", "router_gate", "moe_block", "mlp"]
TEXT_PARENT_SECTIONS = ["decoder_layer"]
VISION_CHILD_SECTIONS = ["vision_attention", "vision_mlp"]
VISION_PARENT_SECTIONS = ["vision_block"]
LAYER_SCOPE_CONFIG = {
    "text": ("decoder_layer", TEXT_CHILD_SECTIONS),
    "vision": ("vision_block", VISION_CHILD_SECTIONS),
}
STEP_LEAF_SECTIONS = [
    "data_wait",
    "preforward",
    "forward",
    "loss",
    "backward",
    "grad_clip",
    "optimizer_step",
    "lr_scheduler",
    "zero_grad",
]
MOE_TIMING_MS_KEYS = [
    "preprocess_ms_sum",
    "pre_all2all_ms_sum",
    "expert_compute_ms_sum",
    "post_all2all_ms_sum",
    "all_to_all_ms_sum",
    "other_ms_sum",
    "total_ms_sum",
]
MOE_TIMING_COUNT_KEYS = ["calls", "tokens", "token_expert_assignments"]
MOE_SPAN_MS_KEYS = ["cuda_ms_sum", "cuda_ms_max"]
MOE_SPAN_COUNT_KEYS = ["calls", "tokens", "token_expert_assignments"]


def normalize_moe_section(section: Any) -> tuple[str, str] | None:
    raw = str(section or "")
    if raw.endswith("_backward"):
        raw = raw[: -len("_backward")]
    mapping = {
        "pre_all_to_all": ("baseline", "dispatch"),
        "post_all_to_all": ("baseline", "combine"),
        "expert_compute": ("baseline", "expert_compute"),
        "hiermoe_pre_all_to_all": ("hiermoe", "dispatch"),
        "hiermoe_post_all_to_all": ("hiermoe", "combine"),
        "hiermoe_expert_compute": ("hiermoe", "expert_compute"),
        "hiermoe_expert_swap": ("hiermoe", "expert_swap"),
    }
    return mapping.get(raw)


def infer_relative_output(run_dir: Path, output_root: str) -> Path:
    parts = run_dir.parts
    if "runs" not in parts:
        return Path(output_root) / run_dir.name
    idx = parts.index("runs")
    suffix = parts[idx + 1 :]
    return Path(*parts[:idx], output_root, *suffix)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for file in sorted(path.glob("*.jsonl")):
        with file.open(encoding="utf-8") as reader:
            for line in reader:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fields, extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def summarize(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    out = []
    for group_key, vals in sorted(groups.items(), key=lambda item: tuple(_sort_key(v) for v in item[0])):
        item = dict(zip(keys, group_key, strict=True))
        item["count"] = len(vals)
        for metric in ("cuda_ms", "wall_ms", "tokens", "token_expert_assignments"):
            nums = [float(row[metric]) for row in vals if row.get(metric) is not None]
            if nums:
                item[f"{metric}_mean"] = mean(nums)
                item[f"{metric}_max"] = max(nums)
                item[f"{metric}_sum"] = sum(nums)
        out.append(item)
    return out


def _sort_key(value: Any) -> tuple[int, int | str]:
    if value in (None, "", "None"):
        return (2, "")
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def module_scope(module_name: str | None) -> str:
    name = module_name or ""
    if ".language_model.layers." in name or name.startswith("model.language_model.layers."):
        return "text"
    if ".visual.blocks." in name or name.startswith("model.visual.blocks."):
        return "vision"
    if name == "model.visual" or ".visual." in name or name.startswith("model.visual."):
        return "vision_global"
    if "embed_tokens" in name or "embedding" in name.lower():
        return "embedding"
    return "other"


def enrich_module_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched = []
    for row in rows:
        item = dict(row)
        item["module_scope"] = module_scope(item.get("module_name"))
        enriched.append(item)
    return enriched


def summarize_moe_internal(run_dir: Path) -> list[dict[str, Any]]:
    rows = read_moe_internal_rows(run_dir)
    if not rows:
        return []
    return summarize_moe_rows(rows, ["layer_idx"])


def filter_rows_to_sampled_steps(
    rows: list[dict[str, Any]],
    step_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sampled = {
        (str(row.get("step")), str(row.get("rank")))
        for row in step_records
        if row.get("section") == "train_step_total"
    }
    if not sampled:
        return rows
    return [row for row in rows if (str(row.get("step")), str(row.get("rank"))) in sampled]


def read_moe_internal_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    moe_dir = run_dir / "moe_timing"
    for file in sorted(moe_dir.glob("moe_timing_rank*.jsonl")):
        with file.open(encoding="utf-8") as reader:
            for line in reader:
                if not line.strip():
                    continue
                payload = json.loads(line)
                for layer in payload.get("layers", []):
                    row = {
                        "step": payload.get("step"),
                        "rank": payload.get("rank"),
                        "layer_idx": layer.get("layer"),
                    }
                    row.update(layer)
                    rows.append(row)
    return rows


def read_moe_span_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    moe_dir = run_dir / "moe_timing"
    for file in sorted(moe_dir.glob("moe_timing_rank*.jsonl")):
        with file.open(encoding="utf-8") as reader:
            for line in reader:
                if not line.strip():
                    continue
                payload = json.loads(line)
                spans = payload.get("span_layers_by_phase") or payload.get("span_layers", [])
                for span in spans:
                    row = {
                        "step": payload.get("step"),
                        "rank": payload.get("rank"),
                        "phase": span.get("phase"),
                        "layer_idx": span.get("layer"),
                    }
                    row.update(span)
                    rows.append(row)
    return rows


def summarize_moe_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)

    out = []
    for group_key, vals in sorted(groups.items(), key=lambda item: tuple(_sort_key(v) for v in item[0])):
        item = dict(zip(keys, group_key, strict=True))
        item["count"] = len(vals)
        for key in MOE_TIMING_MS_KEYS + MOE_TIMING_COUNT_KEYS:
            nums = [float(row.get(key, 0.0) or 0.0) for row in vals]
            item[key] = sum(nums)
            item[f"{key}_mean_per_record"] = mean(nums) if nums else 0.0
            item[f"{key}_max_record"] = max(nums) if nums else 0.0
        calls = max(1.0, float(item.get("calls", 0.0) or 0.0))
        for key in MOE_TIMING_MS_KEYS:
            item[key.replace("_sum", "_avg_per_call")] = float(item.get(key, 0.0) or 0.0) / calls
        total = float(item.get("total_ms_sum", 0.0) or 0.0)
        if total > 0:
            item["all_to_all_pct"] = float(item.get("all_to_all_ms_sum", 0.0) or 0.0) / total * 100.0
            item["expert_compute_pct"] = float(item.get("expert_compute_ms_sum", 0.0) or 0.0) / total * 100.0
            item["other_pct"] = float(item.get("other_ms_sum", 0.0) or 0.0) / total * 100.0
        out.append(item)
    return out


def summarize_moe_span_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)

    out = []
    for group_key, vals in sorted(groups.items(), key=lambda item: tuple(_sort_key(v) for v in item[0])):
        item = dict(zip(keys, group_key, strict=True))
        item["count"] = len(vals)
        for key in MOE_SPAN_MS_KEYS + MOE_SPAN_COUNT_KEYS:
            nums = [float(row.get(key, 0.0) or 0.0) for row in vals]
            item[key] = sum(nums)
            item[f"{key}_mean_per_record"] = mean(nums) if nums else 0.0
            item[f"{key}_max_record"] = max(nums) if nums else 0.0
        calls = max(1.0, float(item.get("calls", 0.0) or 0.0))
        item["cuda_ms_avg_per_call"] = float(item.get("cuda_ms_sum", 0.0) or 0.0) / calls
        out.append(item)
    return out


def build_moe_logical_rows(
    step_records: list[dict[str, Any]], moe_span_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in step_records:
        normalized = normalize_moe_section(row.get("section"))
        if normalized is None:
            continue
        backend_path, logical_section = normalized
        rows.append(
            {
                "step": row.get("step"),
                "backend_path": backend_path,
                "logical_section": logical_section,
                "cuda_ms_sum": float(row.get("cuda_ms") or 0.0),
                "cuda_ms_max": float(row.get("cuda_ms") or 0.0),
                "calls": 1.0,
                "tokens": 0.0,
                "token_expert_assignments": 0.0,
            }
        )
    for row in moe_span_rows:
        normalized = normalize_moe_section(row.get("section"))
        if normalized is None:
            continue
        backend_path, logical_section = normalized
        rows.append(
            {
                "step": row.get("step"),
                "backend_path": backend_path,
                "logical_section": logical_section,
                "cuda_ms_sum": float(row.get("cuda_ms_sum") or 0.0),
                "cuda_ms_max": float(row.get("cuda_ms_max") or 0.0),
                "calls": float(row.get("calls") or 0.0),
                "tokens": float(row.get("tokens") or 0.0),
                "token_expert_assignments": float(row.get("token_expert_assignments") or 0.0),
            }
        )
    return rows


def summarize_training_moe_composition(
    step_records: list[dict[str, Any]],
    moe_rows: list[dict[str, Any]],
    moe_span_rows: list[dict[str, Any]] | None = None,
    label: str = "default",
) -> list[dict[str, Any]]:
    if not step_records or (not moe_rows and not moe_span_rows):
        return []

    train_step_records = [row for row in step_records if row.get("section") == "train_step_total"]
    training_total_cuda = sum(float(row.get("cuda_ms") or 0.0) for row in train_step_records)
    training_total_wall = sum(float(row.get("wall_ms") or 0.0) for row in train_step_records)
    if moe_span_rows:
        all_to_all = sum(
            float(row.get("cuda_ms_sum", 0.0) or 0.0) for row in moe_span_rows if row.get("component") == "all_to_all"
        )
        expert = sum(
            float(row.get("cuda_ms_sum", 0.0) or 0.0)
            for row in moe_span_rows
            if row.get("component") == "expert_compute"
        )
        forward_all_to_all = sum(
            float(row.get("cuda_ms_sum", 0.0) or 0.0)
            for row in moe_span_rows
            if row.get("direction") == "forward" and row.get("component") == "all_to_all"
        )
        forward_expert = sum(
            float(row.get("cuda_ms_sum", 0.0) or 0.0)
            for row in moe_span_rows
            if row.get("direction") == "forward" and row.get("component") == "expert_compute"
        )
        moe_forward_total = sum(
            float(row.get("cuda_ms_sum", 0.0) or 0.0)
            for row in moe_span_rows
            if row.get("direction") == "forward" and row.get("component") == "moe_total"
        )
        legacy_forward_other = sum(float(row.get("other_ms_sum", 0.0) or 0.0) for row in moe_rows)
        moe_internal_other = (
            max(0.0, moe_forward_total - forward_all_to_all - forward_expert)
            if moe_forward_total
            else legacy_forward_other
        )
        moe_total = all_to_all + expert
        timing_source = "moe_span_forward_backward"
        note = (
            "others_ms_sum is full sampled training CUDA time minus MoE all-to-all and expert compute "
            "spans. all_to_all_ms_sum/expert_compute_ms_sum include EP MoE forward and backward spans. "
            "moe_forward_total_ms_sum is forward-only and should not be added to backward components."
        )
    else:
        all_to_all = sum(float(row.get("all_to_all_ms_sum", 0.0) or 0.0) for row in moe_rows)
        expert = sum(float(row.get("expert_compute_ms_sum", 0.0) or 0.0) for row in moe_rows)
        moe_internal_other = sum(float(row.get("other_ms_sum", 0.0) or 0.0) for row in moe_rows)
        moe_total = sum(float(row.get("total_ms_sum", 0.0) or 0.0) for row in moe_rows)
        forward_all_to_all = all_to_all
        forward_expert = expert
        moe_forward_total = moe_total
        timing_source = "legacy_moe_forward_only"
        note = (
            "others_ms_sum is full sampled training CUDA time minus legacy MoE forward all-to-all and expert compute."
        )
    training_other_raw = training_total_cuda - all_to_all - expert

    item: dict[str, Any] = {
        "label": label,
        "basis": "sum_train_step_total_cuda_ms_across_sampled_steps_and_ranks",
        "timing_source": timing_source,
        "note": note,
        "count_moe_records": len(moe_rows),
        "count_moe_span_records": len(moe_span_rows or []),
        "count_train_step_records": len(train_step_records),
        "training_total_cuda_ms_sum": training_total_cuda,
        "training_total_wall_ms_sum": training_total_wall,
        "moe_total_ms_sum": moe_total,
        "moe_measured_component_ms_sum": all_to_all + expert,
        "moe_forward_total_ms_sum": moe_forward_total,
        "moe_forward_all_to_all_ms_sum": forward_all_to_all,
        "moe_forward_expert_compute_ms_sum": forward_expert,
        "moe_forward_internal_other_ms_sum": moe_internal_other,
        "all_to_all_ms_sum": all_to_all,
        "expert_compute_ms_sum": expert,
        "moe_internal_other_ms_sum": moe_internal_other,
        "others_ms_sum_raw": training_other_raw,
        "others_ms_sum": max(0.0, training_other_raw),
    }
    if training_total_cuda > 0:
        item["all_to_all_pct_of_training"] = all_to_all / training_total_cuda * 100.0
        item["expert_compute_pct_of_training"] = expert / training_total_cuda * 100.0
        item["others_pct_of_training"] = max(0.0, training_other_raw) / training_total_cuda * 100.0
        item["moe_total_pct_of_training"] = moe_total / training_total_cuda * 100.0
    if moe_total > 0:
        item["all_to_all_pct_of_moe_total"] = all_to_all / moe_total * 100.0
        item["expert_compute_pct_of_moe_total"] = expert / moe_total * 100.0
        if timing_source == "legacy_moe_forward_only":
            item["moe_internal_other_pct_of_moe_total"] = moe_internal_other / moe_total * 100.0
    if moe_forward_total > 0:
        item["forward_all_to_all_pct_of_moe_forward_total"] = forward_all_to_all / moe_forward_total * 100.0
        item["forward_expert_compute_pct_of_moe_forward_total"] = forward_expert / moe_forward_total * 100.0
        item["forward_internal_other_pct_of_moe_forward_total"] = moe_internal_other / moe_forward_total * 100.0
    return [item]


def _sum_step_section(step_records: list[dict[str, Any]], section: str, field: str = "cuda_ms") -> float:
    return sum(float(row.get(field) or 0.0) for row in step_records if row.get("section") == section)


def _sum_moe_span(
    moe_span_rows: list[dict[str, Any]],
    *,
    phase: str | None = None,
    direction: str | None = None,
    component: str | None = None,
) -> float:
    total = 0.0
    for row in moe_span_rows:
        if phase is not None and row.get("phase") != phase:
            continue
        if direction is not None and row.get("direction") != direction:
            continue
        if component is not None and row.get("component") != component:
            continue
        total += float(row.get("cuda_ms_sum", 0.0) or 0.0)
    return total


def summarize_training_others_breakdown(
    step_records: list[dict[str, Any]],
    moe_span_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not step_records:
        return []

    train_total = _sum_step_section(step_records, "train_step_total")
    if train_total <= 0:
        return []

    forward_total = _sum_step_section(step_records, "forward")
    backward_total = _sum_step_section(step_records, "backward")
    micro_batch_total = _sum_step_section(step_records, "micro_batch")

    forward_moe_all_to_all = _sum_moe_span(moe_span_rows, phase="forward", direction="forward", component="all_to_all")
    forward_moe_expert = _sum_moe_span(moe_span_rows, phase="forward", direction="forward", component="expert_compute")
    recompute_moe_all_to_all = _sum_moe_span(
        moe_span_rows, phase="backward", direction="forward", component="all_to_all"
    )
    recompute_moe_expert = _sum_moe_span(
        moe_span_rows, phase="backward", direction="forward", component="expert_compute"
    )
    backward_moe_all_to_all = _sum_moe_span(
        moe_span_rows, phase="backward", direction="backward", component="all_to_all"
    )
    backward_moe_expert = _sum_moe_span(
        moe_span_rows, phase="backward", direction="backward", component="expert_compute"
    )

    # Backward-time forward spans are activation-checkpoint recompute, not normal forward work.
    forward_moe = forward_moe_all_to_all + forward_moe_expert
    recompute_moe = recompute_moe_all_to_all + recompute_moe_expert
    backward_moe = backward_moe_all_to_all + backward_moe_expert
    measured_moe = forward_moe + recompute_moe + backward_moe

    sections = {
        "data_wait": _sum_step_section(step_records, "data_wait"),
        "preforward": _sum_step_section(step_records, "preforward"),
        "loss": _sum_step_section(step_records, "loss"),
        "grad_clip": _sum_step_section(step_records, "grad_clip"),
        "optimizer_step": _sum_step_section(step_records, "optimizer_step"),
        "lr_scheduler": _sum_step_section(step_records, "lr_scheduler"),
        "zero_grad": _sum_step_section(step_records, "zero_grad"),
        "forward_moe_all_to_all": forward_moe_all_to_all,
        "forward_moe_expert_compute": forward_moe_expert,
        "recompute_forward_moe_all_to_all": recompute_moe_all_to_all,
        "recompute_forward_moe_expert_compute": recompute_moe_expert,
        "backward_moe_all_to_all": backward_moe_all_to_all,
        "backward_moe_expert_compute": backward_moe_expert,
        "forward_non_moe_cuda_observed": max(0.0, forward_total - forward_moe),
        "backward_non_moe_cuda_observed": max(0.0, backward_total - recompute_moe - backward_moe),
        "micro_batch_non_moe_cuda_observed": max(0.0, micro_batch_total - measured_moe),
        "training_others_total": max(0.0, train_total - measured_moe),
    }

    rows: list[dict[str, Any]] = []
    loss_total = sections["loss"]
    lr_scheduler_total = sections["lr_scheduler"]
    zero_grad_total = sections["zero_grad"]
    data_wait_total = sections["data_wait"]
    preforward_total = sections["preforward"]
    grad_clip_total = sections["grad_clip"]
    optimizer_total = sections["optimizer_step"]
    micro_batch_overhead = max(0.0, micro_batch_total - forward_total - loss_total - backward_total)
    outer_known = (
        data_wait_total
        + preforward_total
        + micro_batch_total
        + grad_clip_total
        + optimizer_total
        + lr_scheduler_total
        + zero_grad_total
    )
    step_outer_overhead = max(0.0, train_total - outer_known)
    additive_components = {
        "data_wait",
        "preforward",
        "forward_non_moe_cuda_observed",
        "forward_moe_all_to_all",
        "forward_moe_expert_compute",
        "loss",
        "recompute_forward_moe_all_to_all",
        "recompute_forward_moe_expert_compute",
        "backward_moe_all_to_all",
        "backward_moe_expert_compute",
        "backward_non_moe_cuda_observed",
        "micro_batch_overhead",
        "grad_clip",
        "optimizer_step",
        "lr_scheduler",
        "zero_grad",
        "step_outer_overhead",
    }
    sections["micro_batch_overhead"] = micro_batch_overhead
    sections["step_outer_overhead"] = step_outer_overhead
    for name, value in sections.items():
        if value == 0.0:
            continue
        is_additive = name in additive_components
        row: dict[str, Any] = {
            "component": name,
            "breakdown_kind": "additive_component" if is_additive else "diagnostic_overlap_or_total",
            "is_additive_component": is_additive,
            "cuda_ms_sum": value,
            "pct_of_train_step_total_cuda": value / train_total * 100.0,
            "train_step_total_cuda_ms_sum": train_total,
            "count_train_step_records": len([row for row in step_records if row.get("section") == "train_step_total"]),
            "note": "",
        }
        if name.endswith("_observed"):
            row["note"] = (
                "Derived from coarse phase CUDA events minus measured MoE all-to-all/expert spans; includes dense compute, unhooked kernels, FSDP/NCCL, and launch/scheduling effects."
            )
        elif name == "training_others_total":
            row["note"] = (
                "This matches the stacked plot Others: train_step_total - measured MoE all-to-all - measured MoE expert compute."
            )
        rows.append(row)

    additive_sum = sum(float(row.get("cuda_ms_sum", 0.0) or 0.0) for row in rows if row.get("is_additive_component"))
    rows.append(
        {
            "component": "additive_component_sum",
            "breakdown_kind": "validation",
            "is_additive_component": False,
            "cuda_ms_sum": additive_sum,
            "pct_of_train_step_total_cuda": additive_sum / train_total * 100.0,
            "train_step_total_cuda_ms_sum": train_total,
            "count_train_step_records": len([row for row in step_records if row.get("section") == "train_step_total"]),
            "note": "Sum of rows with is_additive_component=True. It should be close to train_step_total_cuda_ms_sum; small differences come from clipping negative derived residuals to zero.",
        }
    )
    rows.append(
        {
            "component": "breakdown_note",
            "breakdown_kind": "note",
            "is_additive_component": False,
            "cuda_ms_sum": 0.0,
            "pct_of_train_step_total_cuda": 0.0,
            "train_step_total_cuda_ms_sum": train_total,
            "count_train_step_records": len([row for row in step_records if row.get("section") == "train_step_total"]),
            "note": "Rows marked is_additive_component=True form the additive train-step breakdown. training_others_total and micro_batch_non_moe_cuda_observed are retained as diagnostic totals and overlap with additive rows.",
        }
    )
    return rows


def _sum_cuda(rows: list[dict[str, Any]], **filters: Any) -> float:
    total = 0.0
    for row in rows:
        match = True
        for key, expected in filters.items():
            choices = expected if isinstance(expected, tuple) else (expected,)
            if row.get(key) not in choices:
                match = False
                break
        if match:
            total += float(row.get("cuda_ms") or row.get("cuda_ms_sum") or 0.0)
    return total


def _sum_layer_other(rows: list[dict[str, Any]], *, module_scope: str) -> float:
    return sum(float(row.get("layer_other_cuda_ms") or 0.0) for row in rows if row.get("module_scope") == module_scope)


def summarize_training_e2e_detailed_composition(
    step_records: list[dict[str, Any]],
    module_forward: list[dict[str, Any]],
    module_backward: list[dict[str, Any]],
    layer_other_rows: list[dict[str, Any]],
    moe_span_rows: list[dict[str, Any]],
    label: str = "default",
) -> list[dict[str, Any]]:
    train_total = _sum_cuda(step_records, section="train_step_total")
    if train_total <= 0:
        return []

    moe_all_to_all = _sum_cuda(moe_span_rows, component="all_to_all")
    moe_expert = _sum_cuda(moe_span_rows, component="expert_compute")
    moe_block_total = _sum_cuda(module_forward, module_scope="text", section="moe_block") + _sum_cuda(
        module_backward, module_scope="text", section="moe_block"
    )
    moe_block_other = max(0.0, moe_block_total - moe_all_to_all - moe_expert)

    text_attention = _sum_cuda(module_forward, module_scope="text", section="attention") + _sum_cuda(
        module_backward, module_scope="text", section="attention"
    )
    text_norm_router = (
        _sum_cuda(
            module_forward, module_scope="text", section=("router_gate", "input_layernorm", "post_attention_layernorm")
        )
        + _sum_cuda(
            module_backward,
            module_scope="text",
            section=("router_gate", "input_layernorm", "post_attention_layernorm"),
        )
        + _sum_layer_other(layer_other_rows, module_scope="text")
    )

    vision_attention = _sum_cuda(module_forward, module_scope="vision", section="vision_attention") + _sum_cuda(
        module_backward, module_scope="vision", section="vision_attention"
    )
    vision_mlp = _sum_cuda(module_forward, module_scope="vision", section="vision_mlp") + _sum_cuda(
        module_backward, module_scope="vision", section="vision_mlp"
    )
    vision_patch_merge = (
        _sum_cuda(
            module_forward,
            module_scope="vision_global",
            section=(
                "vision_patch_embed",
                "vision_patch_embed_flat_view",
                "vision_patch_embed_to_dtype",
                "vision_patch_embed_linear",
                "vision_patch_merger",
            ),
        )
        + _sum_cuda(
            module_backward,
            module_scope="vision_global",
            section=(
                "vision_patch_embed",
                "vision_patch_embed_flat_view",
                "vision_patch_embed_to_dtype",
                "vision_patch_embed_linear",
                "vision_patch_merger",
            ),
        )
        + _sum_layer_other(layer_other_rows, module_scope="vision")
    )

    components = [
        ("MoE all-to-all", moe_all_to_all, "measured_moe_span"),
        ("MoE expert compute", moe_expert, "measured_moe_span"),
        ("MoE block other", moe_block_other, "derived_moe_block_residual"),
        ("Text attention", text_attention, "module_hook"),
        ("Text norm/router/layer-other", text_norm_router, "module_hook_and_layer_residual"),
        ("Vision attention", vision_attention, "module_hook"),
        ("Vision MLP", vision_mlp, "module_hook"),
        ("Vision patch/merge + layer-other", vision_patch_merge, "module_hook_and_layer_residual"),
        ("Data wait", _sum_cuda(step_records, section="data_wait"), "step_phase"),
        (
            "Optimizer/grad clip",
            _sum_cuda(step_records, section="optimizer_step") + _sum_cuda(step_records, section="grad_clip"),
            "step_phase",
        ),
        (
            "Loss/preforward/other step",
            _sum_cuda(step_records, section="loss")
            + _sum_cuda(step_records, section="preforward")
            + _sum_cuda(step_records, section="lr_scheduler")
            + _sum_cuda(step_records, section="zero_grad"),
            "step_phase",
        ),
    ]
    known = sum(value for _, value, _ in components)
    components.append(("FSDP/unattributed/residual", max(0.0, train_total - known), "residual"))

    rows = []
    for component, value, source in components:
        if value <= 0:
            continue
        rows.append(
            {
                "label": label,
                "component": component,
                "source": source,
                "cuda_ms_sum": value,
                "pct_of_train_step_total_cuda": value / train_total * 100.0,
                "train_step_total_cuda_ms_sum": train_total,
                "note": (
                    "End-to-end rank-sum CUDA composition. Parent modules are avoided where possible to reduce "
                    "double counting. The residual includes FSDP communication, unhooked kernels, overlap effects, "
                    "and profiler attribution gaps."
                ),
            }
        )
    return rows


def average_e2e_rows_over_sampled_steps(
    rows: list[dict[str, Any]],
    step_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    steps = sorted(
        {
            int(row["step"])
            for row in step_records
            if row.get("section") == "train_step_total" and row.get("step") is not None
        }
    )
    if not rows or not steps:
        return rows
    step_count = len(steps)
    step_label = (
        f"avg step {steps[0]}-{steps[-1]}" if steps == list(range(steps[0], steps[-1] + 1)) else "avg sampled steps"
    )
    out = []
    for row in rows:
        item = dict(row)
        item["label"] = step_label
        item["cuda_ms_sum"] = float(item.get("cuda_ms_sum", 0.0) or 0.0) / step_count
        item["train_step_total_cuda_ms_sum"] = float(item.get("train_step_total_cuda_ms_sum", 0.0) or 0.0) / step_count
        item["sampled_steps"] = ",".join(str(step) for step in steps)
        item["sampled_step_count"] = step_count
        item["value_basis"] = "average_rank_sum_per_sampled_step"
        out.append(item)
    return out


def derive_step_unattributed(step_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in step_records:
        groups[(row.get("step"), row.get("rank"))].append(row)

    rows = []
    for (step, rank), vals in sorted(groups.items(), key=lambda item: (_sort_key(item[0][0]), _sort_key(item[0][1]))):
        sections = defaultdict(list)
        for row in vals:
            sections[str(row.get("section"))].append(row)

        total_rows = sections.get("train_step_total", [])
        if not total_rows:
            continue
        total_cuda = sum(float(row.get("cuda_ms") or 0.0) for row in total_rows)
        total_wall = sum(float(row.get("wall_ms") or 0.0) for row in total_rows)
        known_cuda = sum(
            float(row.get("cuda_ms") or 0.0) for section in STEP_LEAF_SECTIONS for row in sections.get(section, [])
        )
        known_wall = sum(
            float(row.get("wall_ms") or 0.0) for section in STEP_LEAF_SECTIONS for row in sections.get(section, [])
        )
        cuda_raw = total_cuda - known_cuda
        wall_raw = total_wall - known_wall
        rows.append(
            {
                "step": step,
                "rank": rank,
                "total_cuda_ms": total_cuda,
                "known_leaf_cuda_ms": known_cuda,
                "step_unattributed_cuda_raw_ms": cuda_raw,
                "step_unattributed_cuda_ms": max(0.0, cuda_raw),
                "total_wall_ms": total_wall,
                "known_leaf_wall_ms": known_wall,
                "step_unattributed_wall_raw_ms": wall_raw,
                "step_unattributed_wall_ms": max(0.0, wall_raw),
                "known_leaf_sections": ",".join(STEP_LEAF_SECTIONS),
            }
        )
    return rows


def derive_layer_other(module_rows: list[dict[str, Any]], direction: str) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, Any, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in module_rows:
        scope = row.get("module_scope")
        if scope not in LAYER_SCOPE_CONFIG:
            continue
        layer_idx = row.get("layer_idx")
        if layer_idx in (None, "", "None"):
            continue
        groups[(row.get("step"), row.get("rank"), str(scope), layer_idx)].append(row)

    out = []
    for (step, rank, scope, layer_idx), vals in sorted(
        groups.items(),
        key=lambda item: (_sort_key(item[0][0]), _sort_key(item[0][1]), item[0][2], _sort_key(item[0][3])),
    ):
        parent_section, child_sections = LAYER_SCOPE_CONFIG[scope]
        parent_rows = [row for row in vals if row.get("section") == parent_section]
        if not parent_rows:
            continue
        child_rows = [row for row in vals if row.get("section") in child_sections]
        parent_cuda = sum(float(row.get("cuda_ms") or 0.0) for row in parent_rows)
        parent_wall = sum(float(row.get("wall_ms") or 0.0) for row in parent_rows)
        child_cuda = sum(float(row.get("cuda_ms") or 0.0) for row in child_rows)
        child_wall = sum(float(row.get("wall_ms") or 0.0) for row in child_rows)
        cuda_raw = parent_cuda - child_cuda
        wall_raw = parent_wall - child_wall
        out.append(
            {
                "direction": direction,
                "step": step,
                "rank": rank,
                "module_scope": scope,
                "layer_idx": layer_idx,
                "parent_section": parent_section,
                "child_sections": ",".join(child_sections),
                "parent_cuda_ms": parent_cuda,
                "measured_child_cuda_ms": child_cuda,
                "layer_other_cuda_raw_ms": cuda_raw,
                "layer_other_cuda_ms": max(0.0, cuda_raw),
                "parent_wall_ms": parent_wall,
                "measured_child_wall_ms": child_wall,
                "layer_other_wall_raw_ms": wall_raw,
                "layer_other_wall_ms": max(0.0, wall_raw),
            }
        )
    return out


def summarize_derived(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    out = []
    metric_keys = sorted(
        key
        for row in rows
        for key, value in row.items()
        if isinstance(value, (int, float)) and key not in {"step", "rank", "layer_idx"}
    )
    for group_key, vals in sorted(groups.items(), key=lambda item: tuple(_sort_key(v) for v in item[0])):
        item = dict(zip(keys, group_key, strict=True))
        item["count"] = len(vals)
        for metric in metric_keys:
            nums = [float(row[metric]) for row in vals if row.get(metric) is not None]
            if nums:
                item[f"{metric}_mean"] = mean(nums)
                item[f"{metric}_max"] = max(nums)
                item[f"{metric}_sum"] = sum(nums)
        out.append(item)
    return out


def _row_mean(row: dict[str, Any], metric: str) -> float:
    return float(row.get(f"{metric}_mean", 0.0) or 0.0)


def _layer_num(row: dict[str, Any]) -> int | None:
    try:
        return int(row.get("layer_idx"))
    except (TypeError, ValueError):
        return None


def _plot_stacked_layers(
    plt: Any,
    fig_dir: Path,
    rows: list[dict[str, Any]],
    *,
    scope: str,
    sections: list[str],
    metric: str,
    title: str,
    filename: str,
) -> None:
    layer_values: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        layer_idx = _layer_num(row)
        if layer_idx is None or row.get("module_scope") != scope or row.get("section") not in sections:
            continue
        layer_values[layer_idx][str(row.get("section"))] += _row_mean(row, metric)

    if not layer_values:
        return

    layers = sorted(layer_values)
    fig, ax = plt.subplots(figsize=(max(9, len(layers) * 0.55), 4.5))
    bottoms = [0.0 for _ in layers]
    colors = {
        "input_layernorm": "#64748b",
        "attention": "#2563eb",
        "post_attention_layernorm": "#94a3b8",
        "router_gate": "#f59e0b",
        "mlp": "#16a34a",
        "moe_block": "#16a34a",
        "decoder_layer": "#475569",
        "vision_attention": "#7c3aed",
        "vision_mlp": "#db2777",
        "vision_block": "#0f766e",
    }
    for section in sections:
        values = [layer_values[layer].get(section, 0.0) for layer in layers]
        if not any(values):
            continue
        ax.bar([str(layer) for layer in layers], values, bottom=bottoms, label=section, color=colors.get(section))
        bottoms = [bottom + value for bottom, value in zip(bottoms, values, strict=True)]

    ax.set_xlabel("layer index")
    ax.set_ylabel(f"{metric} mean ms")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / filename, dpi=180)
    plt.close(fig)


def _plot_step_phases(plt: Any, fig_dir: Path, step_rows: list[dict[str, Any]]) -> None:
    by_section = {str(row.get("section")): row for row in step_rows}
    labels = [section for section in STEP_LEAF_SECTIONS if section in by_section]
    if not labels:
        return
    values = [_row_mean(by_section[section], "wall_ms") for section in labels]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.75), 4))
    ax.bar(labels, values, color="#2563eb")
    ax.set_ylabel("wall ms mean")
    ax.set_title("Step leaf phase timing (nested totals excluded)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(fig_dir / "step_phase_wall_time.png", dpi=180)
    plt.close(fig)


def _plot_training_moe_composition(plt: Any, fig_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    labels = [str(row.get("label", "default")) for row in rows]
    all_to_all = [float(row.get("all_to_all_ms_sum", 0.0) or 0.0) for row in rows]
    expert = [float(row.get("expert_compute_ms_sum", 0.0) or 0.0) for row in rows]
    others = [float(row.get("others_ms_sum", 0.0) or 0.0) for row in rows]
    totals = [a + e + o for a, e, o in zip(all_to_all, expert, others, strict=True)]

    fig, ax = plt.subplots(figsize=(8.5, max(1.8, len(rows) * 0.75 + 0.7)))
    y_pos = list(range(len(rows)))
    colors = {
        "all_to_all": "#3498db",
        "expert": "#e74c3c",
        "others": "#f5a623",
    }
    ax.barh(y_pos, all_to_all, label="All-to-All Comm.", color=colors["all_to_all"])
    ax.barh(y_pos, expert, left=all_to_all, label="Expert Comp.", color=colors["expert"])
    ax.barh(
        y_pos,
        others,
        left=[a + e for a, e in zip(all_to_all, expert, strict=True)],
        label="Others",
        color=colors["others"],
    )

    for y, total, a, e, o in zip(y_pos, totals, all_to_all, expert, others, strict=True):
        if total <= 0:
            continue
        segments = [
            (a, a / 2.0, a / total * 100.0),
            (e, a + e / 2.0, e / total * 100.0),
            (o, a + e + o / 2.0, o / total * 100.0),
        ]
        tiny_label_idx = 0
        for width, x, pct in segments:
            if width <= 0:
                continue
            if pct >= 4.0:
                ax.text(
                    x,
                    y,
                    f"{pct:.1f}%",
                    va="center",
                    ha="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.7, edgecolor="none"),
                )
            else:
                tiny_label_idx += 1
                label_x = min(total * 0.28, total * (0.04 + 0.10 * tiny_label_idx))
                ax.annotate(
                    f"{pct:.2f}%",
                    xy=(x, y),
                    xytext=(label_x, y - 0.35),
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.9, edgecolor="black", lw=0.5),
                )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.invert_yaxis()
    ax.margins(y=0.8)
    ax.set_xlabel("Time (ms)", fontweight="bold")
    ax.set_title("Training time composition: MoE all-to-all / expert / others")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.30), frameon=False, borderaxespad=0.0)
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(top=0.76, bottom=0.22, left=0.20, right=0.98)
    fig.savefig(fig_dir / "training_moe_composition.png", dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def _plot_training_breakdown_additive(plt: Any, fig_dir: Path, rows: list[dict[str, Any]]) -> None:
    additive = [row for row in rows if str(row.get("is_additive_component")).lower() == "true"]
    if not additive:
        return
    additive.sort(key=lambda row: float(row.get("cuda_ms_sum", 0.0) or 0.0))

    labels = [str(row.get("component", "")) for row in additive]
    values = [float(row.get("cuda_ms_sum", 0.0) or 0.0) for row in additive]
    pcts = [float(row.get("pct_of_train_step_total_cuda", 0.0) or 0.0) for row in additive]

    fig_height = max(4.0, 0.34 * len(additive) + 1.4)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(labels, values, color="#4C78A8")
    ax.set_title("Additive train-step CUDA breakdown")
    ax.set_xlabel("CUDA time (ms)")
    ax.grid(axis="x", alpha=0.2)
    xmax = max(values) if values else 1.0
    for bar, pct in zip(bars, pcts, strict=True):
        width = bar.get_width()
        ax.text(width + xmax * 0.01, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_breakdown_additive.png", dpi=180)
    plt.close(fig)


def _plot_training_e2e_detailed_composition(plt: Any, fig_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    rows = [row for row in rows if float(row.get("cuda_ms_sum", 0.0) or 0.0) > 0.0]
    if not rows:
        return

    label = str(rows[0].get("label", "default"))
    left = 0.0
    colors = {
        "MoE all-to-all": "#3498db",
        "MoE expert compute": "#e74c3c",
        "MoE block other": "#f59e0b",
        "Text attention": "#7c3aed",
        "Text norm/router/layer-other": "#a78bfa",
        "Vision attention": "#10b981",
        "Vision MLP": "#84cc16",
        "Vision patch/merge + layer-other": "#14b8a6",
        "Data wait": "#64748b",
        "Optimizer/grad clip": "#0f766e",
        "Loss/preforward/other step": "#94a3b8",
        "FSDP/unattributed/residual": "#d4d4d8",
    }

    fig, ax = plt.subplots(figsize=(13.5, 4.2))
    total = sum(float(row.get("cuda_ms_sum", 0.0) or 0.0) for row in rows)
    for row in rows:
        component = str(row.get("component", ""))
        value = float(row.get("cuda_ms_sum", 0.0) or 0.0)
        pct = float(row.get("pct_of_train_step_total_cuda", 0.0) or 0.0)
        ax.barh([0], [value], left=[left], label=f"{component} ({pct:.1f}%)", color=colors.get(component, "#999999"))
        left += value

    ax.set_yticks([0])
    ax.set_yticklabels([label], fontweight="bold")
    ax.set_xlabel("Time (ms)", fontweight="bold")
    ax.set_title("End-to-end training NPU composition", pad=14)
    ax.set_xlim(0, total * 1.02)
    ax.grid(axis="x", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.98),
        frameon=False,
        fontsize=8,
        columnspacing=1.8,
        labelspacing=0.7,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(top=0.58, bottom=0.28, left=0.13, right=0.98)
    fig.savefig(fig_dir / "training_e2e_detailed_composition.png", dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def maybe_plot(fig_dir: Path, summaries: dict[str, list[dict[str, Any]]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir.mkdir(parents=True, exist_ok=True)

    _plot_step_phases(plt, fig_dir, summaries.get("step_timing_summary", []))
    _plot_training_moe_composition(plt, fig_dir, summaries.get("training_moe_composition_summary", []))
    _plot_training_breakdown_additive(plt, fig_dir, summaries.get("training_others_breakdown_summary", []))
    _plot_training_e2e_detailed_composition(
        plt, fig_dir, summaries.get("training_e2e_detailed_composition_summary", [])
    )

    for key, direction, legacy_filename in (
        ("layer_forward_summary", "forward", "layer_forward_cuda_time.png"),
        ("layer_backward_summary", "backward", "layer_backward_cuda_time.png"),
        ("layer_recompute_forward_summary", "recompute-forward", "layer_recompute_forward_cuda_time.png"),
    ):
        rows = summaries.get(key, [])
        _plot_stacked_layers(
            plt,
            fig_dir,
            rows,
            scope="text",
            sections=TEXT_CHILD_SECTIONS,
            metric="cuda_ms",
            title=f"Text decoder child-module {direction} timing",
            filename=legacy_filename,
        )
        _plot_stacked_layers(
            plt,
            fig_dir,
            rows,
            scope="text",
            sections=TEXT_PARENT_SECTIONS,
            metric="cuda_ms",
            title=f"Text decoder parent-total {direction} timing",
            filename=f"text_layer_total_{direction}_cuda_time.png",
        )
        _plot_stacked_layers(
            plt,
            fig_dir,
            rows,
            scope="vision",
            sections=VISION_CHILD_SECTIONS,
            metric="cuda_ms",
            title=f"Vision block child-module {direction} timing",
            filename=f"vision_layer_{direction}_cuda_time.png",
        )
        _plot_stacked_layers(
            plt,
            fig_dir,
            rows,
            scope="vision",
            sections=VISION_PARENT_SECTIONS,
            metric="cuda_ms",
            title=f"Vision block parent-total {direction} timing",
            filename=f"vision_layer_total_{direction}_cuda_time.png",
        )

    note = (
        "Plots separate text and vision scopes. layer_forward_cuda_time.png contains only "
        "normal forward-phase module hooks. layer_recompute_forward_cuda_time.png contains "
        "forward hooks executed during backward activation recompute. layer_backward_cuda_time.png "
        "contains backward hooks. Parent totals are written separately because parent modules "
        "include child time and are not additive.\n"
        "training_moe_composition.png uses full sampled train_step_total CUDA time as the denominator: "
        "Others = train_step_total - MoE all-to-all - MoE expert compute. When span data is "
        "present, all-to-all and expert compute include EP MoE forward and backward spans. "
        "The MoE internal other field remains in CSVs only as a kernel-local diagnostic.\n"
    )
    (fig_dir / "README.txt").write_text(note, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument(
        "--only-e2e",
        action="store_true",
        help="Only write the end-to-end detailed composition CSV/PNG.",
    )
    parser.add_argument(
        "--average-sampled-steps",
        action="store_true",
        help="For --only-e2e, divide component times by the number of sampled train steps.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    full_dir = run_dir / "full_timing"
    output_dir = args.output_dir or infer_relative_output(run_dir, "processed")
    figure_dir = args.figure_dir or infer_relative_output(run_dir, "figures")

    step_rows = read_jsonl(full_dir)
    step_records = [row for row in step_rows if row.get("record_type") == "step"]
    module_forward = enrich_module_rows([row for row in step_rows if row.get("record_type") == "module_forward"])
    module_backward = enrich_module_rows([row for row in step_rows if row.get("record_type") == "module_backward"])
    normal_forward = [row for row in module_forward if row.get("phase") in (None, "", "forward")]
    recompute_forward = [row for row in module_forward if row.get("phase") == "backward"]
    rl_phase = [row for row in step_rows if row.get("record_type") == "rl_phase"]
    moe_span_rows = read_moe_span_rows(run_dir)
    moe_span_rows = filter_rows_to_sampled_steps(moe_span_rows, step_records)
    layer_other_rows = derive_layer_other(normal_forward, "forward") + derive_layer_other(module_backward, "backward")

    if args.only_e2e:
        rows = summarize_training_e2e_detailed_composition(
            step_records, module_forward, module_backward, layer_other_rows, moe_span_rows
        )
        if args.average_sampled_steps:
            rows = average_e2e_rows_over_sampled_steps(rows, step_records)
        write_rows(output_dir / "training_e2e_detailed_composition_summary.csv", rows)
        maybe_plot(figure_dir, {"training_e2e_detailed_composition_summary": rows})
        print(f"Wrote {output_dir / 'training_e2e_detailed_composition_summary.csv'}")
        print(f"Wrote {figure_dir / 'training_e2e_detailed_composition.png'}")
        return

    moe_rows = read_moe_internal_rows(run_dir)
    moe_rows = filter_rows_to_sampled_steps(moe_rows, step_records)
    moe_logical_rows = build_moe_logical_rows(step_records, moe_span_rows)
    step_unattributed_rows = derive_step_unattributed(step_records)

    summaries = {
        "step_timing_summary": summarize(step_records, ["section"]),
        "layer_forward_summary": summarize(normal_forward, ["module_scope", "layer_idx", "section", "module_type"]),
        "layer_recompute_forward_summary": summarize(
            recompute_forward, ["module_scope", "layer_idx", "section", "module_type"]
        ),
        "layer_backward_summary": summarize(module_backward, ["module_scope", "layer_idx", "section", "module_type"]),
        "module_forward_summary": summarize(
            module_forward, ["phase", "module_scope", "layer_idx", "section", "module_type", "module_name"]
        ),
        "module_backward_summary": summarize(
            module_backward, ["module_scope", "layer_idx", "section", "module_type", "module_name"]
        ),
        "rl_phase_summary": summarize(rl_phase, ["section"]),
        "moe_internal_summary": summarize_moe_rows(moe_rows, ["layer_idx"]),
        "moe_internal_by_step_summary": summarize_moe_rows(moe_rows, ["step"]),
        "moe_span_summary": summarize_moe_span_rows(
            moe_span_rows, ["phase", "layer_idx", "direction", "component", "section"]
        ),
        "moe_span_component_summary": summarize_moe_span_rows(moe_span_rows, ["direction", "component"]),
        "moe_span_phase_component_summary": summarize_moe_span_rows(
            moe_span_rows, ["phase", "direction", "component"]
        ),
        "moe_span_by_step_summary": summarize_moe_span_rows(
            moe_span_rows, ["step", "phase", "direction", "component"]
        ),
        "moe_logical_section_summary": summarize_moe_span_rows(moe_logical_rows, ["backend_path", "logical_section"]),
        "moe_logical_section_by_step_summary": summarize_moe_span_rows(
            moe_logical_rows, ["step", "backend_path", "logical_section"]
        ),
        "training_moe_composition_summary": summarize_training_moe_composition(step_records, moe_rows, moe_span_rows),
        "training_others_breakdown_summary": summarize_training_others_breakdown(step_records, moe_span_rows),
        "training_e2e_detailed_composition_summary": summarize_training_e2e_detailed_composition(
            step_records, module_forward, module_backward, layer_other_rows, moe_span_rows
        ),
        "layer_other_summary": summarize_derived(layer_other_rows, ["direction", "module_scope", "layer_idx"]),
        "step_unattributed_summary": summarize_derived(step_unattributed_rows, []),
    }

    for name, rows in summaries.items():
        write_rows(output_dir / f"{name}.csv", rows)
        print(f"Wrote {output_dir / f'{name}.csv'}")

    maybe_plot(figure_dir, summaries)
    print(f"Wrote figures under {figure_dir}")


if __name__ == "__main__":
    main()
