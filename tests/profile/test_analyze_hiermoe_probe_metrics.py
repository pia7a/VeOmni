import importlib.util
import json
from pathlib import Path


def _load_analyzer_module():
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "profile" / "scripts" / "analyze_hiermoe_probe_metrics.py"
    spec = importlib.util.spec_from_file_location("analyze_hiermoe_probe_metrics", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as writer:
        for row in rows:
            writer.write(json.dumps(row) + "\n")


def test_probe_analyzer_reports_below_required_comm_headroom(tmp_path):
    module = _load_analyzer_module()
    metrics_dir = tmp_path / "run" / "hiermoe_metrics"
    _write_jsonl(
        metrics_dir / "hiermoe_metrics_rank0.jsonl",
        [
            {
                "step": 1,
                "rank": 0,
                "hiermoe/slot_op_probe_layers": 2,
                "hiermoe/slot_op_probe_candidate_count": 4,
                "hiermoe/slot_op_probe_total_candidate_count": 8,
                "hiermoe/slot_op_probe_round_count": 4,
                "hiermoe/slot_op_probe_selected_ops": 3,
                "hiermoe/slot_op_probe_positive_layers": 1,
                "hiermoe/slot_op_probe_best_gain_sum": 120.0,
                "hiermoe/slot_op_probe_best_gain_max": 90.0,
                "hiermoe/slot_op_probe_best_comm_gain_sum": 80.0,
                "hiermoe/slot_op_probe_best_comm_gain_max": 70.0,
                "hiermoe/slot_op_probe_current_comm_cost_sum": 1000.0,
                "hiermoe/slot_op_probe_cost_scope": "local",
                "hiermoe/slot_op_probe_max_candidates": 4,
                "hiermoe/slot_op_probe_max_layers_per_step": 4,
                "hiermoe/slot_op_probe_max_rounds": 2,
                "hiermoe/slot_op_probe_max_copy_groups": 2,
                "hiermoe/slot_op_global_gain_checks": 1,
                "hiermoe/slot_op_global_gain_accepts": 0,
                "hiermoe/slot_op_global_gain_rejects": 1,
                "hiermoe/expert_swap_non_none_count": 1,
                "hiermoe/slot_op_dupfree_layers": 1,
                "hiermoe/slot_op_dupfree_round_count": 1,
                "hiermoe/slot_op_dupfree_layers_with_accept": 1,
                "hiermoe/slot_op_dupfree_candidate_count": 4,
                "hiermoe/slot_op_dupfree_total_candidate_count": 8,
                "hiermoe/slot_op_dupfree_max_candidates": 4,
                "hiermoe/slot_op_dupfree_accepts": 1,
                "hiermoe/slot_op_dupfree_rejects": 0,
                "hiermoe/slot_op_dupfree_best_gain_sum": 30.0,
                "hiermoe/slot_op_dupfree_best_gain_max": 30.0,
                "hiermoe/slot_op_dupfree_current_cost_sum": 100.0,
                "hiermoe/slot_op_committed_layers": 1,
                "hiermoe/slot_op_committed_ops": 2,
                "hiermoe/slot_op_committed_covers": 1,
                "hiermoe/slot_op_committed_swaps": 1,
                "hiermoe/slot_op_committed_retargets": 1,
                "hiermoe/expert_swap_committed_layers": 1,
                "hiermoe/expert_swap_committed_pairs": 1,
                "hiermoe/slot_op_slot_layout_layers": 12,
                "hiermoe/slot_op_non_identity_layers": 1,
                "hiermoe/slot_op_active_redundant_copy_groups": 1,
                "hiermoe/slot_op_active_redundant_copy_slots": 1,
                "hiermoe/slot_op_active_physical_slots": 768,
                "hiermoe/slot_op_empty_physical_slots": 0,
            }
        ],
    )
    _write_jsonl(
        metrics_dir / "hiermoe_metrics_rank1.jsonl",
        [
            {
                "step": 1,
                "rank": 1,
                "hiermoe/slot_op_probe_layers": 1,
                "hiermoe/slot_op_probe_candidate_count": 2,
                "hiermoe/slot_op_probe_total_candidate_count": 4,
                "hiermoe/slot_op_probe_round_count": 2,
                "hiermoe/slot_op_probe_selected_ops": 1,
                "hiermoe/slot_op_probe_positive_layers": 1,
                "hiermoe/slot_op_probe_best_gain_sum": 60.0,
                "hiermoe/slot_op_probe_best_gain_max": 60.0,
                "hiermoe/slot_op_probe_best_comm_gain_sum": 45.0,
                "hiermoe/slot_op_probe_best_comm_gain_max": 45.0,
                "hiermoe/slot_op_probe_current_comm_cost_sum": 500.0,
                "hiermoe/slot_op_probe_cost_scope": "local",
                "hiermoe/slot_op_probe_max_candidates": 4,
                "hiermoe/slot_op_probe_max_layers_per_step": 4,
                "hiermoe/slot_op_probe_max_rounds": 2,
                "hiermoe/slot_op_probe_max_copy_groups": 2,
                "hiermoe/slot_op_global_gain_checks": 1,
                "hiermoe/slot_op_global_gain_accepts": 0,
                "hiermoe/slot_op_global_gain_rejects": 1,
                "hiermoe/slot_op_dupfree_layers": 1,
                "hiermoe/slot_op_dupfree_round_count": 1,
                "hiermoe/slot_op_dupfree_layers_with_accept": 0,
                "hiermoe/slot_op_dupfree_candidate_count": 2,
                "hiermoe/slot_op_dupfree_total_candidate_count": 4,
                "hiermoe/slot_op_dupfree_max_candidates": 4,
                "hiermoe/slot_op_dupfree_accepts": 0,
                "hiermoe/slot_op_dupfree_rejects": 1,
                "hiermoe/slot_op_dupfree_best_gain_sum": 10.0,
                "hiermoe/slot_op_dupfree_best_gain_max": 10.0,
                "hiermoe/slot_op_dupfree_current_cost_sum": 100.0,
                "hiermoe/slot_op_committed_layers": 1,
                "hiermoe/slot_op_committed_ops": 1,
                "hiermoe/slot_op_committed_covers": 1,
                "hiermoe/slot_op_committed_swaps": 0,
                "hiermoe/slot_op_committed_retargets": 0,
                "hiermoe/slot_op_slot_layout_layers": 12,
                "hiermoe/slot_op_non_identity_layers": 2,
                "hiermoe/slot_op_active_redundant_copy_groups": 2,
                "hiermoe/slot_op_active_redundant_copy_slots": 2,
                "hiermoe/slot_op_active_physical_slots": 769,
                "hiermoe/slot_op_empty_physical_slots": 1,
            }
        ],
    )

    analysis = module.load_analysis(
        [tmp_path / "run"],
        baseline_all_to_all_ms=4489.7029,
        baseline_train_step_ms=15146.6468,
        required_step_saving_ms=1376.968,
    )
    summary = analysis["summary"]

    assert len(analysis["files"]) == 2
    assert summary["record_count"] == 2
    assert summary["rank_count"] == 2
    assert summary["step_count"] == 1
    assert summary["slot_op_probe_layers"] == 3.0
    assert summary["slot_op_probe_best_comm_gain_ratio"] == 125.0 / 1500.0
    assert summary["slot_op_probe_evaluated_candidate_ratio"] == 0.5
    assert summary["slot_op_probe_positive_layer_ratio"] == 2.0 / 3.0
    assert summary["slot_op_probe_rounds_per_layer"] == 2.0
    assert summary["slot_op_probe_selected_ops_per_layer"] == 4.0 / 3.0
    assert summary["slot_op_global_gain_accept_ratio"] == 0.0
    assert summary["slot_op_dupfree_layers"] == 2.0
    assert summary["slot_op_dupfree_round_count"] == 2.0
    assert summary["slot_op_dupfree_layers_with_accept"] == 1.0
    assert summary["slot_op_dupfree_accept_ratio"] == 0.5
    assert summary["slot_op_dupfree_layer_accept_ratio"] == 0.5
    assert summary["slot_op_dupfree_evaluated_candidate_ratio"] == 0.5
    assert summary["slot_op_dupfree_best_gain_ratio"] == 0.2
    assert summary["slot_op_dupfree_best_gain_max"] == 30.0
    assert summary["slot_op_committed_layers"] == 2.0
    assert summary["slot_op_committed_ops"] == 3.0
    assert summary["slot_op_committed_covers"] == 2.0
    assert summary["slot_op_committed_swaps"] == 1.0
    assert summary["slot_op_committed_retargets"] == 1.0
    assert summary["slot_op_committed_ops_per_layer"] == 1.5
    assert summary["slot_op_committed_cover_ratio"] == 2.0 / 3.0
    assert summary["slot_op_committed_retarget_ratio"] == 0.5
    assert summary["slot_op_committed_ops_per_rank_step"] == 1.5
    assert summary["expert_swap_committed_pairs"] == 1.0
    assert summary["expert_swap_committed_pairs_per_rank_step"] == 0.5
    assert summary["slot_op_active_redundant_copy_groups"] == 2.0
    assert summary["slot_op_active_redundant_copy_slots"] == 2.0
    assert summary["slot_op_non_identity_layers"] == 2.0
    assert summary["dupfree_selector_diagnosis"] == "dupfree_candidate_cap_limited"
    assert 0.65 < summary["dupfree_ratio_to_required"] < 0.66
    assert summary["required_comm_reduction_ratio"] == 1376.968 / 4489.7029
    assert summary["conclusion"] == "below_required_comm_headroom"
    assert summary["probe_diagnosis"] == "probe_candidate_cap_limited"
    assert summary["estimated_step_saving_gap_ms"] > 900.0
    assert 1.025 < summary["probe_comm_estimated_e2e_speedup"] < 1.026
    assert 1.063 < summary["dupfree_cost_equiv_estimated_e2e_speedup"] < 1.064
    assert analysis["by_rank"][0]["slot_op_probe_best_comm_gain_ratio"] == 0.08


def test_probe_analyzer_keeps_repeated_delta_rows_by_default(tmp_path):
    module = _load_analyzer_module()
    metrics_dir = tmp_path / "run" / "hiermoe_metrics"
    row = {
        "step": 1,
        "rank": 0,
        "hiermoe/slot_op_probe_layers": 1,
        "hiermoe/slot_op_probe_candidate_count": 1,
        "hiermoe/slot_op_probe_total_candidate_count": 1,
        "hiermoe/slot_op_probe_round_count": 1,
        "hiermoe/slot_op_probe_selected_ops": 1,
        "hiermoe/slot_op_probe_positive_layers": 1,
        "hiermoe/slot_op_probe_best_gain_sum": 50.0,
        "hiermoe/slot_op_probe_best_comm_gain_sum": 40.0,
        "hiermoe/slot_op_probe_current_comm_cost_sum": 100.0,
    }
    second = dict(row)
    second["step"] = 2
    _write_jsonl(metrics_dir / "hiermoe_metrics_rank0.jsonl", [row, second])

    analysis = module.load_analysis([tmp_path / "run"], required_comm_reduction_ratio=0.31)
    summary = analysis["summary"]

    assert summary["record_count"] == 2
    assert summary["slot_op_probe_layers"] == 2.0
    assert summary["slot_op_probe_best_comm_gain_sum"] == 80.0
    assert summary["slot_op_probe_current_comm_cost_sum"] == 200.0
    assert summary["slot_op_probe_best_comm_gain_ratio"] == 0.4


def test_probe_analyzer_normalizes_cumulative_jsonl_snapshots(tmp_path):
    module = _load_analyzer_module()
    metrics_dir = tmp_path / "run" / "hiermoe_metrics"
    first_snapshot = {
        "step": 1,
        "rank": 0,
        "hiermoe/slot_op_probe_layers": 1,
        "hiermoe/slot_op_probe_candidate_count": 2,
        "hiermoe/slot_op_probe_total_candidate_count": 4,
        "hiermoe/slot_op_probe_round_count": 2,
        "hiermoe/slot_op_probe_selected_ops": 1,
        "hiermoe/slot_op_probe_positive_layers": 1,
        "hiermoe/slot_op_probe_best_gain_sum": 60.0,
        "hiermoe/slot_op_probe_best_gain_max": 60.0,
        "hiermoe/slot_op_probe_best_comm_gain_sum": 45.0,
        "hiermoe/slot_op_probe_best_comm_gain_max": 45.0,
        "hiermoe/slot_op_probe_current_comm_cost_sum": 500.0,
        "hiermoe/slot_op_probe_max_rounds": 2,
        "hiermoe/slot_op_dupfree_layers": 1,
        "hiermoe/slot_op_dupfree_round_count": 1,
        "hiermoe/slot_op_dupfree_layers_with_accept": 1,
        "hiermoe/slot_op_dupfree_candidate_count": 2,
        "hiermoe/slot_op_dupfree_total_candidate_count": 4,
        "hiermoe/slot_op_dupfree_accepts": 1,
        "hiermoe/slot_op_dupfree_rejects": 0,
        "hiermoe/slot_op_dupfree_best_gain_sum": 20.0,
        "hiermoe/slot_op_dupfree_best_gain_max": 20.0,
        "hiermoe/slot_op_dupfree_current_cost_sum": 100.0,
        "hiermoe/slot_op_committed_layers": 1,
        "hiermoe/slot_op_committed_ops": 1,
        "hiermoe/slot_op_committed_covers": 1,
        "hiermoe/slot_op_committed_swaps": 0,
        "hiermoe/slot_op_committed_retargets": 0,
        "hiermoe/slot_op_active_redundant_copy_groups": 1,
        "hiermoe/slot_op_active_redundant_copy_slots": 1,
    }
    second_snapshot = dict(first_snapshot)
    second_snapshot["step"] = 2
    third_snapshot = dict(first_snapshot)
    third_snapshot.update(
        {
            "step": 3,
            "hiermoe/slot_op_probe_layers": 2,
            "hiermoe/slot_op_probe_candidate_count": 4,
            "hiermoe/slot_op_probe_total_candidate_count": 8,
            "hiermoe/slot_op_probe_round_count": 4,
            "hiermoe/slot_op_probe_selected_ops": 2,
            "hiermoe/slot_op_probe_positive_layers": 2,
            "hiermoe/slot_op_probe_best_gain_sum": 100.0,
            "hiermoe/slot_op_probe_best_gain_max": 60.0,
            "hiermoe/slot_op_probe_best_comm_gain_sum": 75.0,
            "hiermoe/slot_op_probe_best_comm_gain_max": 45.0,
            "hiermoe/slot_op_probe_current_comm_cost_sum": 900.0,
            "hiermoe/slot_op_dupfree_layers": 2,
            "hiermoe/slot_op_dupfree_round_count": 2,
            "hiermoe/slot_op_dupfree_layers_with_accept": 1,
            "hiermoe/slot_op_dupfree_candidate_count": 4,
            "hiermoe/slot_op_dupfree_total_candidate_count": 8,
            "hiermoe/slot_op_dupfree_accepts": 1,
            "hiermoe/slot_op_dupfree_rejects": 1,
            "hiermoe/slot_op_dupfree_best_gain_sum": 30.0,
            "hiermoe/slot_op_dupfree_best_gain_max": 20.0,
            "hiermoe/slot_op_dupfree_current_cost_sum": 200.0,
            "hiermoe/slot_op_committed_layers": 2,
            "hiermoe/slot_op_committed_ops": 2,
            "hiermoe/slot_op_committed_covers": 2,
        }
    )
    _write_jsonl(
        metrics_dir / "hiermoe_metrics_rank0.jsonl",
        [first_snapshot, second_snapshot, third_snapshot],
    )

    analysis = module.load_analysis(
        [tmp_path / "run"],
        required_comm_reduction_ratio=0.31,
        metric_row_mode="cumulative",
    )
    summary = analysis["summary"]

    assert summary["record_count"] == 3
    assert summary["step_count"] == 3
    assert summary["slot_op_probe_layers"] == 2.0
    assert summary["slot_op_probe_best_comm_gain_sum"] == 75.0
    assert summary["slot_op_probe_current_comm_cost_sum"] == 900.0
    assert summary["slot_op_probe_best_comm_gain_ratio"] == 75.0 / 900.0
    assert summary["slot_op_dupfree_layers"] == 2.0
    assert summary["slot_op_dupfree_round_count"] == 2.0
    assert summary["slot_op_dupfree_accepts"] == 1.0
    assert summary["slot_op_committed_ops"] == 2.0
    assert analysis["by_step"][1]["slot_op_probe_layers"] == 0.0


def test_probe_analyzer_normalizes_cumulative_rows_per_source_file(tmp_path):
    module = _load_analyzer_module()
    row = {
        "step": 1,
        "rank": 0,
        "hiermoe/slot_op_probe_layers": 1,
        "hiermoe/slot_op_probe_candidate_count": 1,
        "hiermoe/slot_op_probe_total_candidate_count": 1,
        "hiermoe/slot_op_probe_round_count": 1,
        "hiermoe/slot_op_probe_selected_ops": 1,
        "hiermoe/slot_op_probe_positive_layers": 1,
        "hiermoe/slot_op_probe_best_gain_sum": 50.0,
        "hiermoe/slot_op_probe_best_comm_gain_sum": 40.0,
        "hiermoe/slot_op_probe_current_comm_cost_sum": 100.0,
    }
    _write_jsonl(tmp_path / "run_a" / "hiermoe_metrics_rank0.jsonl", [row])
    _write_jsonl(tmp_path / "run_b" / "hiermoe_metrics_rank0.jsonl", [row])

    analysis = module.load_analysis([tmp_path], required_comm_reduction_ratio=0.31, metric_row_mode="cumulative")
    summary = analysis["summary"]

    assert summary["record_count"] == 2
    assert summary["rank_count"] == 1
    assert summary["slot_op_probe_layers"] == 2.0
    assert summary["slot_op_probe_best_comm_gain_sum"] == 80.0
    assert summary["slot_op_probe_current_comm_cost_sum"] == 200.0


def test_probe_analyzer_marks_meeting_required_headroom():
    module = _load_analyzer_module()
    rows = [
        {
            "step": 2,
            "rank": 0,
            "hiermoe/slot_op_probe_layers": 1,
            "hiermoe/slot_op_probe_candidate_count": 1,
            "hiermoe/slot_op_probe_total_candidate_count": 1,
            "hiermoe/slot_op_probe_round_count": 1,
            "hiermoe/slot_op_probe_selected_ops": 1,
            "hiermoe/slot_op_probe_max_rounds": 1,
            "hiermoe/slot_op_probe_positive_layers": 1,
            "hiermoe/slot_op_probe_best_gain_sum": 50.0,
            "hiermoe/slot_op_probe_best_comm_gain_sum": 40.0,
            "hiermoe/slot_op_probe_current_comm_cost_sum": 100.0,
        }
    ]

    summary = module.analyze_rows(rows, required_comm_reduction_ratio=0.31)

    assert summary["slot_op_probe_best_comm_gain_ratio"] == 0.4
    assert summary["ratio_to_required"] > 1.0
    assert summary["conclusion"] == "meets_required_comm_headroom"
    assert summary["probe_diagnosis"] == "probe_gain_meets_required"


def test_probe_analyzer_handles_missing_probe_data():
    module = _load_analyzer_module()

    summary = module.analyze_rows([], required_comm_reduction_ratio=0.31)

    assert summary["record_count"] == 0
    assert summary["slot_op_probe_layers"] == 0.0
    assert summary["conclusion"] == "insufficient_probe_data"
    assert summary["probe_diagnosis"] == "no_probe_data"
