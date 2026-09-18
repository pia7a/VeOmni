#!/usr/bin/env python3
"""Fast NPU MoE profile summarizer.

This script focuses on the lightweight NPU event spans emitted under
``moe_timing`` plus sampled step timings under ``full_timing``. It avoids the
heavier full module-name summaries in ``summarize_full_timing.py`` so 32-rank
NPU smoke/profile runs can be processed quickly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


MOE_COMPONENTS = {"all_to_all", "moe_comm_region", "expert_compute", "moe_total", "hiermoe_internal"}
LOGICAL_SECTION_COLORS = {
    "dispatch": "#3498db",
    "combine": "#22a6b3",
    "expert_compute": "#e74c3c",
    "expert_swap": "#8e44ad",
}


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


def sort_key(value: Any) -> tuple[int, int | str]:
    if value in (None, "", "None"):
        return (2, "")
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def iter_jsonl(files: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for file in sorted(files):
        with file.open(encoding="utf-8") as reader:
            for line in reader:
                if line.strip():
                    yield json.loads(line)


def ensure_row(
    table: dict[tuple[Any, ...], dict[str, Any]], key: tuple[Any, ...], names: tuple[str, ...]
) -> dict[str, Any]:
    row = table.get(key)
    if row is None:
        row = dict(zip(names, key, strict=True))
        row.update(
            {
                "records": 0,
                "cuda_ms_sum": 0.0,
                "cuda_ms_max": 0.0,
                "wall_ms_sum": 0.0,
                "wall_ms_max": 0.0,
                "calls": 0.0,
                "tokens": 0.0,
                "token_expert_assignments": 0.0,
            }
        )
        table[key] = row
    return row


def add_stat(
    table: dict[tuple[Any, ...], dict[str, Any]],
    key: tuple[Any, ...],
    names: tuple[str, ...],
    *,
    cuda_ms: float = 0.0,
    wall_ms: float = 0.0,
    calls: float = 0.0,
    tokens: float = 0.0,
    token_expert_assignments: float = 0.0,
) -> None:
    row = ensure_row(table, key, names)
    row["records"] += 1
    row["cuda_ms_sum"] += cuda_ms
    row["cuda_ms_max"] = max(float(row["cuda_ms_max"]), cuda_ms)
    row["wall_ms_sum"] += wall_ms
    row["wall_ms_max"] = max(float(row["wall_ms_max"]), wall_ms)
    row["calls"] += calls
    row["tokens"] += tokens
    row["token_expert_assignments"] += token_expert_assignments


def finalize_rows(table: dict[tuple[Any, ...], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for _key, row in sorted(table.items(), key=lambda item: tuple(sort_key(value) for value in item[0])):
        item = dict(row)
        records = max(1.0, float(item.get("records", 0.0) or 0.0))
        calls = max(1.0, float(item.get("calls", 0.0) or 0.0))
        item["cuda_ms_mean_per_record"] = float(item.get("cuda_ms_sum", 0.0) or 0.0) / records
        item["wall_ms_mean_per_record"] = float(item.get("wall_ms_sum", 0.0) or 0.0) / records
        item["cuda_ms_avg_per_call"] = float(item.get("cuda_ms_sum", 0.0) or 0.0) / calls
        rows.append(item)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fields, extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def component_color(component: str) -> str:
    if component in LOGICAL_SECTION_COLORS:
        return LOGICAL_SECTION_COLORS[component]
    return {
        "all_to_all": "#3498db",
        "moe_comm_region": "#22a6b3",
        "expert_compute": "#e74c3c",
        "moe_total": "#7f8c8d",
        "others": "#f5a623",
    }.get(component, "#64748b")


def _matches_measurement(
    row: dict[str, Any],
    *,
    measurement_rank: int | None,
    start_step: int | None,
    end_step: int | None,
) -> bool:
    rank = row.get("rank", row.get("global_rank"))
    step = row.get("step")
    if measurement_rank is not None and (rank is None or int(rank) != measurement_rank):
        return False
    if start_step is not None and (step is None or int(step) < start_step):
        return False
    return end_step is None or (step is not None and int(step) <= end_step)


def load_profile(
    run_dir: Path,
    *,
    measurement_rank: int | None = None,
    start_step: int | None = None,
    end_step: int | None = None,
    require_train_steps: int | None = None,
) -> dict[str, Any]:
    full_dir = run_dir / "full_timing"
    moe_dir = run_dir / "moe_timing"

    step_summary: dict[tuple[Any, ...], dict[str, Any]] = {}
    step_by_rank: dict[tuple[Any, Any, Any], float] = defaultdict(float)
    sampled_pairs: set[tuple[str, str]] = set()
    train_step_keys: set[tuple[int, int]] = set()
    logical_section: dict[tuple[Any, ...], dict[str, Any]] = {}
    logical_section_by_step: dict[tuple[Any, ...], dict[str, Any]] = {}

    for row in iter_jsonl(full_dir.glob("step_timing_rank*.jsonl")):
        if row.get("record_type") != "step":
            continue
        if not _matches_measurement(
            row,
            measurement_rank=measurement_rank,
            start_step=start_step,
            end_step=end_step,
        ):
            continue
        section = row.get("section")
        step = row.get("step")
        rank = row.get("rank", row.get("global_rank"))
        cuda_ms = float(row.get("cuda_ms") or 0.0)
        wall_ms = float(row.get("wall_ms") or 0.0)
        add_stat(step_summary, (section,), ("section",), cuda_ms=cuda_ms, wall_ms=wall_ms)
        step_by_rank[(step, rank, section)] += cuda_ms
        normalized = normalize_moe_section(section)
        if normalized is not None:
            backend_path, logical_name = normalized
            add_stat(
                logical_section,
                (backend_path, logical_name),
                ("backend_path", "logical_section"),
                cuda_ms=cuda_ms,
                calls=1.0,
            )
            add_stat(
                logical_section_by_step,
                (step, backend_path, logical_name),
                ("step", "backend_path", "logical_section"),
                cuda_ms=cuda_ms,
                calls=1.0,
            )
        if section == "train_step_total":
            key = (int(step), int(rank))
            if key in train_step_keys:
                raise ValueError(f"Duplicate train_step_total record for step={step}, rank={rank}.")
            train_step_keys.add(key)
            sampled_pairs.add((str(step), str(rank)))

    if require_train_steps is not None and len(train_step_keys) != require_train_steps:
        raise ValueError(
            f"Expected {require_train_steps} train_step_total records, found {len(train_step_keys)} "
            f"under {full_dir}."
        )

    span_summary: dict[tuple[Any, ...], dict[str, Any]] = {}
    span_component: dict[tuple[Any, ...], dict[str, Any]] = {}
    span_by_step: dict[tuple[Any, ...], dict[str, Any]] = {}
    span_by_step_phase: dict[tuple[Any, ...], dict[str, Any]] = {}
    layer_component: dict[tuple[Any, ...], dict[str, Any]] = {}
    rank_step_component: dict[tuple[Any, ...], float] = defaultdict(float)
    rank_step_phase_component: dict[tuple[Any, ...], float] = defaultdict(float)
    sampled_component_totals: dict[str, float] = defaultdict(float)

    for payload in iter_jsonl(moe_dir.glob("moe_timing_rank*.jsonl")):
        if not _matches_measurement(
            payload,
            measurement_rank=measurement_rank,
            start_step=start_step,
            end_step=end_step,
        ):
            continue
        step = payload.get("step")
        rank = payload.get("rank")
        spans = payload.get("span_layers_by_phase") or payload.get("span_layers") or []
        for span in spans:
            component = str(span.get("component"))
            if component not in MOE_COMPONENTS:
                continue
            phase = span.get("phase")
            direction = span.get("direction")
            section = span.get("section")
            layer = span.get("layer")
            cuda_ms = float(span.get("cuda_ms_sum") or 0.0)
            calls = float(span.get("calls") or 0.0)
            tokens = float(span.get("tokens") or 0.0)
            assignments = float(span.get("token_expert_assignments") or 0.0)
            kwargs = {
                "cuda_ms": cuda_ms,
                "calls": calls,
                "tokens": tokens,
                "token_expert_assignments": assignments,
            }
            add_stat(
                span_summary,
                (phase, layer, direction, component, section),
                ("phase", "layer_idx", "direction", "component", "section"),
                **kwargs,
            )
            add_stat(span_component, (direction, component), ("direction", "component"), **kwargs)
            add_stat(span_by_step, (step, component), ("step", "component"), **kwargs)
            add_stat(
                span_by_step_phase,
                (step, phase, direction, component),
                ("step", "phase", "direction", "component"),
                **kwargs,
            )
            add_stat(layer_component, (layer, component), ("layer_idx", "component"), **kwargs)
            normalized = normalize_moe_section(section)
            if normalized is not None:
                backend_path, logical_name = normalized
                add_stat(
                    logical_section,
                    (backend_path, logical_name),
                    ("backend_path", "logical_section"),
                    **kwargs,
                )
                add_stat(
                    logical_section_by_step,
                    (step, backend_path, logical_name),
                    ("step", "backend_path", "logical_section"),
                    **kwargs,
                )
            rank_step_component[(step, rank, component)] += cuda_ms
            rank_step_phase_component[(step, rank, phase, direction, component)] += cuda_ms
            if not sampled_pairs or (str(step), str(rank)) in sampled_pairs:
                sampled_component_totals[component] += cuda_ms

    return {
        "step_summary": finalize_rows(step_summary),
        "span_summary": finalize_rows(span_summary),
        "span_component": finalize_rows(span_component),
        "span_by_step": finalize_rows(span_by_step),
        "span_by_step_phase": finalize_rows(span_by_step_phase),
        "layer_component": finalize_rows(layer_component),
        "logical_section": finalize_rows(logical_section),
        "logical_section_by_step": finalize_rows(logical_section_by_step),
        "rank_step_component": rank_step_component,
        "rank_step_phase_component": rank_step_phase_component,
        "sampled_component_totals": sampled_component_totals,
        "train_step_total_ms": sum(
            value for (step, rank, section), value in step_by_rank.items() if section == "train_step_total"
        ),
        "sampled_pairs": sampled_pairs,
        "measurement": {
            "rank": measurement_rank,
            "start_step": start_step,
            "end_step": end_step,
            "train_step_records": len(train_step_keys),
        },
    }


def imbalance_rows(rank_values: dict[tuple[Any, ...], float], key_names: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for key, value in rank_values.items():
        group_key = tuple(key[index] for index in range(len(key)) if key_names[index] != "rank")
        groups[group_key].append(float(value))

    out = []
    group_names = tuple(name for name in key_names if name != "rank")
    for group_key, values in sorted(groups.items(), key=lambda item: tuple(sort_key(value) for value in item[0])):
        if not values:
            continue
        mean_value = sum(values) / len(values)
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        row = dict(zip(group_names, group_key, strict=True))
        row.update(
            {
                "rank_count": len(values),
                "cuda_ms_sum_across_ranks": sum(values),
                "cuda_ms_mean_rank": mean_value,
                "cuda_ms_min_rank": min(values),
                "cuda_ms_max_rank": max(values),
                "cuda_ms_std_rank": math.sqrt(variance),
                "max_mean_ratio": max(values) / mean_value if mean_value > 0 else 0.0,
                "coefficient_of_variation": math.sqrt(variance) / mean_value if mean_value > 0 else 0.0,
            }
        )
        out.append(row)
    return out


def composition_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    total = float(profile["train_step_total_ms"] or 0.0)
    all_to_all = float(profile["sampled_component_totals"].get("all_to_all", 0.0))
    expert = float(profile["sampled_component_totals"].get("expert_compute", 0.0))
    others = max(0.0, total - all_to_all - expert)
    measurement = profile["measurement"]
    basis = "sampled full_timing train_step_total accelerator-event ms"
    if measurement["rank"] is None:
        basis += " across included ranks"
    else:
        basis += f" on global rank {measurement['rank']}"
    if measurement["start_step"] is not None or measurement["end_step"] is not None:
        basis += f" for steps {measurement['start_step']}..{measurement['end_step']}"
    row = {
        "basis": basis,
        "train_step_total_ms_sum": total,
        "all_to_all_ms_sum": all_to_all,
        "expert_compute_ms_sum": expert,
        "others_ms_sum": others,
        "measured_moe_component_ms_sum": all_to_all + expert,
    }
    if total > 0:
        row.update(
            {
                "all_to_all_pct_of_training": all_to_all / total * 100.0,
                "expert_compute_pct_of_training": expert / total * 100.0,
                "others_pct_of_training": others / total * 100.0,
            }
        )
    moe_total = all_to_all + expert
    if moe_total > 0:
        row.update(
            {
                "all_to_all_pct_of_measured_moe": all_to_all / moe_total * 100.0,
                "expert_compute_pct_of_measured_moe": expert / moe_total * 100.0,
            }
        )
    return [row]


def plot_outputs(fig_dir: Path, outputs: dict[str, list[dict[str, Any]]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir.mkdir(parents=True, exist_ok=True)

    composition = outputs.get("training_moe_composition_summary", [])
    if composition:
        row = composition[0]
        labels = ["all_to_all", "expert_compute", "others"]
        values = [
            float(row.get("all_to_all_ms_sum", 0.0) or 0.0),
            float(row.get("expert_compute_ms_sum", 0.0) or 0.0),
            float(row.get("others_ms_sum", 0.0) or 0.0),
        ]
        total = sum(values) or 1.0
        fig, ax = plt.subplots(figsize=(9, 2.5))
        left = 0.0
        for label, value in zip(labels, values, strict=True):
            ax.barh([0], [value], left=[left], label=label, color=component_color(label))
            pct = value / total * 100.0
            if pct >= 4.0:
                ax.text(
                    left + value / 2.0, 0, f"{pct:.1f}%", ha="center", va="center", color="white", fontweight="bold"
                )
            left += value
        ax.set_yticks([0])
        ax.set_yticklabels(["sampled train steps"])
        ax.set_xlabel("accelerator-event ms")
        ax.set_title("Training time composition")
        ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.35), frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "training_moe_composition.png", dpi=180)
        plt.close(fig)

    by_step = outputs.get("moe_span_by_step_summary", [])
    step_values: dict[Any, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in by_step:
        component = row.get("component")
        if component in {"all_to_all", "expert_compute"}:
            step_values[row.get("step")][str(component)] += float(row.get("cuda_ms_sum", 0.0) or 0.0)
    if step_values:
        steps = sorted(step_values, key=sort_key)
        x = list(range(len(steps)))
        all_to_all = [step_values[step].get("all_to_all", 0.0) for step in steps]
        expert = [step_values[step].get("expert_compute", 0.0) for step in steps]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, all_to_all, marker="o", label="all_to_all", color=component_color("all_to_all"))
        ax.plot(x, expert, marker="o", label="expert_compute", color=component_color("expert_compute"))
        ax.set_xticks(x)
        ax.set_xticklabels([str(step) for step in steps])
        ax.set_xlabel("training step")
        ax.set_ylabel("accelerator-event ms sum across ranks")
        ax.set_title("MoE component time by training step")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "moe_component_by_step.png", dpi=180)
        plt.close(fig)

    logical_rows = outputs.get("moe_logical_section_by_step_summary", [])
    logical_values: dict[tuple[Any, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in logical_rows:
        logical_section = str(row.get("logical_section"))
        if logical_section not in LOGICAL_SECTION_COLORS:
            continue
        key = (row.get("step"), str(row.get("backend_path")))
        logical_values[key][logical_section] += float(row.get("cuda_ms_sum", 0.0) or 0.0)
    if logical_values:
        ordered_keys = sorted(logical_values, key=lambda item: (sort_key(item[0]), sort_key(item[1])))
        labels = [f"{step}:{backend}" for step, backend in ordered_keys]
        x = list(range(len(ordered_keys)))
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 4))
        bottom = [0.0 for _ in x]
        for logical_section in ("dispatch", "combine", "expert_compute", "expert_swap"):
            values = [logical_values[key].get(logical_section, 0.0) for key in ordered_keys]
            if not any(values):
                continue
            ax.bar(x, values, bottom=bottom, label=logical_section, color=component_color(logical_section))
            bottom = [prev + value for prev, value in zip(bottom, values, strict=True)]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("accelerator-event ms sum")
        ax.set_title("MoE logical section time by step")
        ax.legend(frameon=False, ncol=4)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "moe_logical_section_by_step.png", dpi=180)
        plt.close(fig)

    imbalance = outputs.get("moe_rank_imbalance_by_step.csv", [])
    imbalance_values: dict[str, list[tuple[Any, float]]] = defaultdict(list)
    for row in imbalance:
        component = row.get("component")
        if component in {"all_to_all", "expert_compute"}:
            imbalance_values[str(component)].append((row.get("step"), float(row.get("max_mean_ratio", 0.0) or 0.0)))
    if imbalance_values:
        fig, ax = plt.subplots(figsize=(8, 4))
        for component, pairs in sorted(imbalance_values.items()):
            pairs.sort(key=lambda item: sort_key(item[0]))
            x = list(range(len(pairs)))
            ax.plot(x, [value for _, value in pairs], marker="o", label=component, color=component_color(component))
            ax.set_xticks(x)
            ax.set_xticklabels([str(step) for step, _ in pairs])
        ax.set_xlabel("training step")
        ax.set_ylabel("rank max / mean")
        ax.set_title("MoE rank imbalance by step")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "moe_rank_imbalance_by_step.png", dpi=180)
        plt.close(fig)

    layer_rows = outputs.get("moe_layer_component_summary", [])
    layer_values: dict[Any, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in layer_rows:
        component = row.get("component")
        if component in {"all_to_all", "expert_compute"}:
            layer_values[row.get("layer_idx")][str(component)] += float(row.get("cuda_ms_sum", 0.0) or 0.0)
    if layer_values:
        layers = sorted(layer_values, key=sort_key)
        x = list(range(len(layers)))
        fig, ax = plt.subplots(figsize=(max(9, len(layers) * 0.28), 4))
        for component in ("all_to_all", "expert_compute"):
            ax.plot(
                x,
                [layer_values[layer].get(component, 0.0) for layer in layers],
                marker=".",
                label=component,
                color=component_color(component),
            )
        ax.set_xticks(x[:: max(1, len(x) // 16)])
        ax.set_xticklabels([str(layers[index]) for index in x[:: max(1, len(x) // 16)]])
        ax.set_xlabel("MoE layer")
        ax.set_ylabel("accelerator-event ms sum across ranks/steps")
        ax.set_title("MoE all-to-all and expert compute by layer")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "moe_layer_component_time.png", dpi=180)
        plt.close(fig)

    step_rows = outputs.get("step_timing_summary", [])
    if step_rows:
        labels = [str(row.get("section")) for row in step_rows]
        values = [float(row.get("wall_ms_mean_per_record", 0.0) or 0.0) for row in step_rows]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.75), 4))
        ax.bar(labels, values, color="#4C78A8")
        ax.set_ylabel("wall ms mean")
        ax.set_title("Step phase wall time")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(fig_dir / "step_phase_wall_time.png", dpi=180)
        plt.close(fig)

    note = (
        "NPU profile plots use accelerator-event fields retained as cuda_ms for GPU summarizer compatibility. "
        "all_to_all and expert_compute spans include forward, recompute-forward, and backward MoE spans where present.\n"
    )
    (fig_dir / "README.txt").write_text(note, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--baseline-run-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    parser.add_argument("--measurement-rank", type=int)
    parser.add_argument("--start-step", type=int)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--require-train-steps", type=int)
    args = parser.parse_args()

    load_kwargs = {
        "measurement_rank": args.measurement_rank,
        "start_step": args.start_step,
        "end_step": args.end_step,
        "require_train_steps": args.require_train_steps,
    }
    profile = load_profile(args.run_dir, **load_kwargs)
    outputs = {
        "step_timing_summary": profile["step_summary"],
        "moe_span_summary": profile["span_summary"],
        "moe_span_component_summary": profile["span_component"],
        "moe_span_by_step_summary": profile["span_by_step"],
        "moe_span_by_step_phase_summary": profile["span_by_step_phase"],
        "moe_layer_component_summary": profile["layer_component"],
        "moe_logical_section_summary": profile["logical_section"],
        "moe_logical_section_by_step_summary": profile["logical_section_by_step"],
        "moe_rank_imbalance_by_step.csv": imbalance_rows(
            profile["rank_step_component"], ("step", "rank", "component")
        ),
        "moe_rank_imbalance_by_step_phase.csv": imbalance_rows(
            profile["rank_step_phase_component"], ("step", "rank", "phase", "direction", "component")
        ),
        "training_moe_composition_summary": composition_rows(profile),
    }

    for name, rows in outputs.items():
        filename = name if name.endswith(".csv") else f"{name}.csv"
        write_csv(args.output_dir / filename, rows)
        print(f"Wrote {args.output_dir / filename}")

    summary = {
        "sampled_rank_step_pairs": len(profile["sampled_pairs"]),
        "train_step_total_ms": profile["train_step_total_ms"],
        "all_to_all_ms": profile["sampled_component_totals"].get("all_to_all", 0.0),
        "expert_compute_ms": profile["sampled_component_totals"].get("expert_compute", 0.0),
        "measurement": profile["measurement"],
    }
    if args.baseline_run_dir is not None:
        baseline = load_profile(args.baseline_run_dir, **load_kwargs)
        baseline_train = float(baseline["train_step_total_ms"])
        baseline_a2a = float(baseline["sampled_component_totals"].get("all_to_all", 0.0))
        current_train = float(profile["train_step_total_ms"])
        current_a2a = float(profile["sampled_component_totals"].get("all_to_all", 0.0))
        summary["baseline_run_dir"] = str(args.baseline_run_dir)
        summary["baseline_train_step_total_ms"] = baseline_train
        summary["baseline_all_to_all_ms"] = baseline_a2a
        summary["e2e_speedup_vs_baseline"] = baseline_train / current_train if current_train > 0.0 else None
        summary["all_to_all_speedup_vs_baseline"] = baseline_a2a / current_a2a if current_a2a > 0.0 else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    plot_outputs(args.figure_dir, outputs)
    print(f"Wrote figures under {args.figure_dir}")


if __name__ == "__main__":
    main()
