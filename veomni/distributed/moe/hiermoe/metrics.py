# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from typing import Any


_HIERMOE_METRIC_RECORDS: list[dict[str, Any]] = []


def record_hiermoe_metrics(record: dict[str, Any]) -> None:
    _HIERMOE_METRIC_RECORDS.append(record)


def _aggregate_hiermoe_metrics(records: list[dict[str, Any]]) -> dict[str, float | int | str]:
    if not records:
        return {}

    totals: dict[str, float] = defaultdict(float)
    averages: dict[str, list[float]] = defaultdict(list)
    latest: dict[str, Any] = {}
    expert_swap_non_none_count = 0
    expert_swap_samples: list[str] = []
    slot_op_global_gain_max: float | None = None
    slot_op_probe_best_gain_max: float | None = None
    slot_op_probe_best_comm_gain_max: float | None = None
    slot_op_dupfree_best_gain_max: float | None = None
    slot_op_total_keys = (
        "slot_op_global_gain_checks",
        "slot_op_global_gain_accepts",
        "slot_op_global_gain_rejects",
        "slot_op_global_gain_sum",
        "slot_op_global_gain_accept_sum",
        "slot_op_global_gain_reject_sum",
        "slot_op_probe_layers",
        "slot_op_probe_candidate_count",
        "slot_op_probe_total_candidate_count",
        "slot_op_probe_round_count",
        "slot_op_probe_selected_ops",
        "slot_op_probe_positive_layers",
        "slot_op_probe_best_gain_sum",
        "slot_op_probe_best_comm_gain_sum",
        "slot_op_probe_current_comm_cost_sum",
        "slot_op_dupfree_layers",
        "slot_op_dupfree_round_count",
        "slot_op_dupfree_layers_with_accept",
        "slot_op_dupfree_candidate_count",
        "slot_op_dupfree_total_candidate_count",
        "slot_op_dupfree_accepts",
        "slot_op_dupfree_rejects",
        "slot_op_dupfree_best_gain_sum",
        "slot_op_dupfree_current_cost_sum",
        "slot_op_committed_layers",
        "slot_op_committed_ops",
        "slot_op_committed_covers",
        "slot_op_committed_swaps",
        "slot_op_committed_retargets",
        "expert_swap_committed_layers",
        "expert_swap_committed_pairs",
        "replica_assignment_calls",
        "replica_assignment_eligible_assignments",
        "replica_assignment_copy_assignments",
        "replica_assignment_rank_changes",
        "replica_assignment_local_assignments",
        "replica_assignment_canonical_local_assignments",
        "replica_assignment_local_gain_assignments",
        "replica_assignment_local_loss_assignments",
        "replica_assignment_locality_improved_assignments",
        "replica_assignment_locality_worsened_assignments",
        "replica_assignment_locality_gain_sum",
        "replica_assignment_locality_loss_sum",
        "replica_assignment_load_penalty_eligible_assignments",
        "replica_assignment_load_penalty_changed_assignments",
        "replica_assignment_load_penalty_nonmin_locality_assignments",
        "replica_assignment_load_penalty_locality_excess_sum",
    )

    for record in records:
        for key in ("dispatch_wall_ms", "combine_wall_ms", "local_expert_compute_wall_ms"):
            totals[key] += float(record.get(key, 0.0))
        if "baseline_original_all_to_all_ms" in record:
            totals["baseline_original_all_to_all_ms"] += float(record["baseline_original_all_to_all_ms"])
        for key in slot_op_total_keys:
            if key in record:
                totals[key] += float(record[key])
        if "slot_op_global_gain_max" in record:
            gain_max = float(record["slot_op_global_gain_max"])
            slot_op_global_gain_max = (
                gain_max
                if slot_op_global_gain_max is None
                else max(
                    slot_op_global_gain_max,
                    gain_max,
                )
            )
        if "slot_op_probe_best_gain_max" in record:
            best_gain_max = float(record["slot_op_probe_best_gain_max"])
            slot_op_probe_best_gain_max = (
                best_gain_max
                if slot_op_probe_best_gain_max is None
                else max(slot_op_probe_best_gain_max, best_gain_max)
            )
        if "slot_op_probe_best_comm_gain_max" in record:
            best_comm_gain_max = float(record["slot_op_probe_best_comm_gain_max"])
            slot_op_probe_best_comm_gain_max = (
                best_comm_gain_max
                if slot_op_probe_best_comm_gain_max is None
                else max(slot_op_probe_best_comm_gain_max, best_comm_gain_max)
            )
        if "slot_op_dupfree_best_gain_max" in record:
            dupfree_best_gain_max = float(record["slot_op_dupfree_best_gain_max"])
            slot_op_dupfree_best_gain_max = (
                dupfree_best_gain_max
                if slot_op_dupfree_best_gain_max is None
                else max(slot_op_dupfree_best_gain_max, dupfree_best_gain_max)
            )
        for key in ("dedup_ratio_dispatch", "dedup_ratio_combine", "selected_dim"):
            if key in record:
                averages[key].append(float(record[key]))
        for key in (
            "enable",
            "expert_swap_pair",
            "expert_swap_interval",
            "expert_swap_max_pairs_per_layer",
            "perf_model_source",
            "slot_op_min_global_gain",
            "slot_op_min_global_gain_ratio",
            "slot_op_probe_cost_scope",
            "slot_op_probe_max_candidates",
            "slot_op_probe_max_layers_per_step",
            "slot_op_probe_max_rounds",
            "slot_op_probe_max_copy_groups",
            "slot_op_dupfree_max_candidates",
            "slot_op_max_redundant_copy_groups_per_layer",
            "slot_op_redundant_copy_group_ramp_interval_steps",
            "slot_op_redundant_copy_group_ramp_start_step",
        ):
            if key in record:
                latest[key] = record[key]
        expert_swap_pair = str(record.get("expert_swap_pair", "none"))
        if expert_swap_pair and expert_swap_pair not in {"none", "not_implemented"}:
            expert_swap_non_none_count += 1
            if len(expert_swap_samples) < 8:
                expert_swap_samples.append(expert_swap_pair)

    payload: dict[str, float | int | str] = {
        "hiermoe/enable": int(bool(latest.get("enable", True))),
        "hiermoe/dispatch_wall_ms": totals["dispatch_wall_ms"],
        "hiermoe/combine_wall_ms": totals["combine_wall_ms"],
        "hiermoe/local_expert_compute_wall_ms": totals["local_expert_compute_wall_ms"],
        "hiermoe/expert_swap_interval": int(latest.get("expert_swap_interval", 0)),
        "hiermoe/expert_swap_max_pairs_per_layer": int(latest.get("expert_swap_max_pairs_per_layer", 1)),
        "hiermoe/expert_swap_pair": str(latest.get("expert_swap_pair", "not_implemented")),
        "hiermoe/expert_swap_non_none_count": int(expert_swap_non_none_count),
        "hiermoe/expert_swap_pair_samples": ";".join(expert_swap_samples),
        "hiermoe/perf_model_source": str(latest.get("perf_model_source", "unknown")),
        "hiermoe/slot_op_max_redundant_copy_groups_per_layer": int(
            latest.get("slot_op_max_redundant_copy_groups_per_layer", 1)
        ),
        "hiermoe/slot_op_redundant_copy_group_ramp_interval_steps": int(
            latest.get("slot_op_redundant_copy_group_ramp_interval_steps", 0)
        ),
        "hiermoe/slot_op_redundant_copy_group_ramp_start_step": int(
            latest.get("slot_op_redundant_copy_group_ramp_start_step", 0)
        ),
    }
    if "baseline_original_all_to_all_ms" in totals:
        payload["baseline/original_all_to_all_ms"] = totals["baseline_original_all_to_all_ms"]
    if totals["slot_op_global_gain_checks"] > 0.0:
        checks = int(totals["slot_op_global_gain_checks"])
        accepts = int(totals["slot_op_global_gain_accepts"])
        rejects = int(totals["slot_op_global_gain_rejects"])
        payload["hiermoe/slot_op_global_gain_checks"] = checks
        payload["hiermoe/slot_op_global_gain_accepts"] = accepts
        payload["hiermoe/slot_op_global_gain_rejects"] = rejects
        payload["hiermoe/slot_op_global_gain_sum"] = totals["slot_op_global_gain_sum"]
        payload["hiermoe/slot_op_global_gain_accept_sum"] = totals["slot_op_global_gain_accept_sum"]
        payload["hiermoe/slot_op_global_gain_reject_sum"] = totals["slot_op_global_gain_reject_sum"]
        payload["hiermoe/slot_op_global_gain_max"] = (
            slot_op_global_gain_max if slot_op_global_gain_max is not None else 0.0
        )
        payload["hiermoe/slot_op_global_gain_accept_avg"] = totals["slot_op_global_gain_accept_sum"] / max(1, accepts)
        payload["hiermoe/slot_op_global_gain_reject_avg"] = totals["slot_op_global_gain_reject_sum"] / max(1, rejects)
        payload["hiermoe/slot_op_global_gain_avg"] = totals["slot_op_global_gain_sum"] / max(1, checks)
        payload["hiermoe/slot_op_min_global_gain"] = float(latest.get("slot_op_min_global_gain", 0.0))
        payload["hiermoe/slot_op_min_global_gain_ratio"] = float(latest.get("slot_op_min_global_gain_ratio", 0.0))
    if totals["slot_op_probe_layers"] > 0.0:
        probe_layers = int(totals["slot_op_probe_layers"])
        probe_candidates = int(totals["slot_op_probe_candidate_count"])
        positive_layers = int(totals["slot_op_probe_positive_layers"])
        current_comm_cost_sum = totals["slot_op_probe_current_comm_cost_sum"]
        total_candidates = int(totals["slot_op_probe_total_candidate_count"])
        round_count = int(totals["slot_op_probe_round_count"])
        selected_ops = int(totals["slot_op_probe_selected_ops"])
        payload["hiermoe/slot_op_probe_layers"] = probe_layers
        payload["hiermoe/slot_op_probe_candidate_count"] = probe_candidates
        payload["hiermoe/slot_op_probe_total_candidate_count"] = total_candidates
        payload["hiermoe/slot_op_probe_round_count"] = round_count
        payload["hiermoe/slot_op_probe_selected_ops"] = selected_ops
        payload["hiermoe/slot_op_probe_max_candidates"] = int(latest.get("slot_op_probe_max_candidates", 0))
        payload["hiermoe/slot_op_probe_max_layers_per_step"] = int(latest.get("slot_op_probe_max_layers_per_step", 0))
        payload["hiermoe/slot_op_probe_max_rounds"] = int(latest.get("slot_op_probe_max_rounds", 0))
        payload["hiermoe/slot_op_probe_max_copy_groups"] = int(latest.get("slot_op_probe_max_copy_groups", -2))
        payload["hiermoe/slot_op_probe_cost_scope"] = str(latest.get("slot_op_probe_cost_scope", "unknown"))
        payload["hiermoe/slot_op_probe_positive_layers"] = positive_layers
        payload["hiermoe/slot_op_probe_best_gain_sum"] = totals["slot_op_probe_best_gain_sum"]
        payload["hiermoe/slot_op_probe_best_gain_max"] = (
            slot_op_probe_best_gain_max if slot_op_probe_best_gain_max is not None else 0.0
        )
        payload["hiermoe/slot_op_probe_best_gain_avg"] = totals["slot_op_probe_best_gain_sum"] / max(
            1,
            probe_layers,
        )
        payload["hiermoe/slot_op_probe_best_comm_gain_sum"] = totals["slot_op_probe_best_comm_gain_sum"]
        payload["hiermoe/slot_op_probe_best_comm_gain_max"] = (
            slot_op_probe_best_comm_gain_max if slot_op_probe_best_comm_gain_max is not None else 0.0
        )
        payload["hiermoe/slot_op_probe_best_comm_gain_avg"] = totals["slot_op_probe_best_comm_gain_sum"] / max(
            1,
            probe_layers,
        )
        payload["hiermoe/slot_op_probe_positive_layer_ratio"] = positive_layers / max(1, probe_layers)
        payload["hiermoe/slot_op_probe_rounds_per_layer"] = round_count / max(1, probe_layers)
        payload["hiermoe/slot_op_probe_selected_ops_per_layer"] = selected_ops / max(1, probe_layers)
        payload["hiermoe/slot_op_probe_candidates_per_layer"] = probe_candidates / max(1, probe_layers)
        payload["hiermoe/slot_op_probe_total_candidates_per_layer"] = total_candidates / max(1, probe_layers)
        payload["hiermoe/slot_op_probe_evaluated_candidate_ratio"] = probe_candidates / max(1, total_candidates)
        payload["hiermoe/slot_op_probe_current_comm_cost_sum"] = current_comm_cost_sum
        payload["hiermoe/slot_op_probe_best_comm_gain_ratio"] = totals["slot_op_probe_best_comm_gain_sum"] / max(
            1.0, current_comm_cost_sum
        )
    if totals["slot_op_dupfree_layers"] > 0.0:
        dupfree_layers = int(totals["slot_op_dupfree_layers"])
        dupfree_candidates = int(totals["slot_op_dupfree_candidate_count"])
        dupfree_total_candidates = int(totals["slot_op_dupfree_total_candidate_count"])
        dupfree_accepts = int(totals["slot_op_dupfree_accepts"])
        dupfree_rejects = int(totals["slot_op_dupfree_rejects"])
        dupfree_round_count = int(totals["slot_op_dupfree_round_count"] or dupfree_layers)
        dupfree_layers_with_accept = int(
            totals["slot_op_dupfree_layers_with_accept"] or min(dupfree_accepts, dupfree_layers)
        )
        dupfree_current_cost_sum = totals["slot_op_dupfree_current_cost_sum"]
        payload["hiermoe/slot_op_dupfree_layers"] = dupfree_layers
        payload["hiermoe/slot_op_dupfree_round_count"] = dupfree_round_count
        payload["hiermoe/slot_op_dupfree_layers_with_accept"] = dupfree_layers_with_accept
        payload["hiermoe/slot_op_dupfree_candidate_count"] = dupfree_candidates
        payload["hiermoe/slot_op_dupfree_total_candidate_count"] = dupfree_total_candidates
        payload["hiermoe/slot_op_dupfree_max_candidates"] = int(latest.get("slot_op_dupfree_max_candidates", 0))
        payload["hiermoe/slot_op_dupfree_accepts"] = dupfree_accepts
        payload["hiermoe/slot_op_dupfree_rejects"] = dupfree_rejects
        payload["hiermoe/slot_op_dupfree_accept_ratio"] = dupfree_accepts / max(1, dupfree_round_count)
        payload["hiermoe/slot_op_dupfree_layer_accept_ratio"] = dupfree_layers_with_accept / max(1, dupfree_layers)
        payload["hiermoe/slot_op_dupfree_candidates_per_layer"] = dupfree_candidates / max(1, dupfree_layers)
        payload["hiermoe/slot_op_dupfree_candidates_per_round"] = dupfree_candidates / max(1, dupfree_round_count)
        payload["hiermoe/slot_op_dupfree_total_candidates_per_layer"] = dupfree_total_candidates / max(
            1,
            dupfree_layers,
        )
        payload["hiermoe/slot_op_dupfree_total_candidates_per_round"] = dupfree_total_candidates / max(
            1,
            dupfree_round_count,
        )
        payload["hiermoe/slot_op_dupfree_evaluated_candidate_ratio"] = dupfree_candidates / max(
            1,
            dupfree_total_candidates,
        )
        payload["hiermoe/slot_op_dupfree_best_gain_sum"] = totals["slot_op_dupfree_best_gain_sum"]
        payload["hiermoe/slot_op_dupfree_best_gain_max"] = (
            slot_op_dupfree_best_gain_max if slot_op_dupfree_best_gain_max is not None else 0.0
        )
        payload["hiermoe/slot_op_dupfree_best_gain_avg"] = totals["slot_op_dupfree_best_gain_sum"] / max(
            1,
            dupfree_layers,
        )
        payload["hiermoe/slot_op_dupfree_current_cost_sum"] = dupfree_current_cost_sum
        payload["hiermoe/slot_op_dupfree_best_gain_ratio"] = totals["slot_op_dupfree_best_gain_sum"] / max(
            1.0,
            dupfree_current_cost_sum,
        )
    if totals["slot_op_committed_ops"] > 0.0:
        committed_layers = int(totals["slot_op_committed_layers"])
        committed_ops = int(totals["slot_op_committed_ops"])
        committed_covers = int(totals["slot_op_committed_covers"])
        committed_retargets = int(totals["slot_op_committed_retargets"])
        payload["hiermoe/slot_op_committed_layers"] = committed_layers
        payload["hiermoe/slot_op_committed_ops"] = committed_ops
        payload["hiermoe/slot_op_committed_covers"] = committed_covers
        payload["hiermoe/slot_op_committed_swaps"] = int(totals["slot_op_committed_swaps"])
        payload["hiermoe/slot_op_committed_retargets"] = committed_retargets
        payload["hiermoe/slot_op_committed_ops_per_layer"] = committed_ops / max(1, committed_layers)
        payload["hiermoe/slot_op_committed_cover_ratio"] = committed_covers / max(1, committed_ops)
        payload["hiermoe/slot_op_committed_retarget_ratio"] = committed_retargets / max(1, committed_covers)
    if totals["expert_swap_committed_pairs"] > 0.0:
        committed_layers = int(totals["expert_swap_committed_layers"])
        committed_pairs = int(totals["expert_swap_committed_pairs"])
        payload["hiermoe/expert_swap_committed_layers"] = committed_layers
        payload["hiermoe/expert_swap_committed_pairs"] = committed_pairs
        payload["hiermoe/expert_swap_committed_pairs_per_layer"] = committed_pairs / max(1, committed_layers)
    if totals["replica_assignment_calls"] > 0.0:
        eligible = totals["replica_assignment_eligible_assignments"]
        copy_assignments = totals["replica_assignment_copy_assignments"]
        rank_changes = totals["replica_assignment_rank_changes"]
        local_assignments = totals["replica_assignment_local_assignments"]
        canonical_local = totals["replica_assignment_canonical_local_assignments"]
        local_gains = totals["replica_assignment_local_gain_assignments"]
        local_losses = totals["replica_assignment_local_loss_assignments"]
        locality_improved = totals["replica_assignment_locality_improved_assignments"]
        locality_worsened = totals["replica_assignment_locality_worsened_assignments"]
        locality_gain_sum = totals["replica_assignment_locality_gain_sum"]
        locality_loss_sum = totals["replica_assignment_locality_loss_sum"]
        load_penalty_eligible = totals["replica_assignment_load_penalty_eligible_assignments"]
        load_penalty_changed = totals["replica_assignment_load_penalty_changed_assignments"]
        load_penalty_nonmin = totals["replica_assignment_load_penalty_nonmin_locality_assignments"]
        load_penalty_excess = totals["replica_assignment_load_penalty_locality_excess_sum"]
        payload["hiermoe/replica_assignment_calls"] = int(totals["replica_assignment_calls"])
        payload["hiermoe/replica_assignment_eligible_assignments"] = int(eligible)
        payload["hiermoe/replica_assignment_copy_assignments"] = int(copy_assignments)
        payload["hiermoe/replica_assignment_rank_changes"] = int(rank_changes)
        payload["hiermoe/replica_assignment_local_assignments"] = int(local_assignments)
        payload["hiermoe/replica_assignment_canonical_local_assignments"] = int(canonical_local)
        payload["hiermoe/replica_assignment_local_gain_assignments"] = int(local_gains)
        payload["hiermoe/replica_assignment_local_loss_assignments"] = int(local_losses)
        payload["hiermoe/replica_assignment_locality_improved_assignments"] = int(locality_improved)
        payload["hiermoe/replica_assignment_locality_worsened_assignments"] = int(locality_worsened)
        payload["hiermoe/replica_assignment_locality_gain_sum"] = locality_gain_sum
        payload["hiermoe/replica_assignment_locality_loss_sum"] = locality_loss_sum
        payload["hiermoe/replica_assignment_load_penalty_eligible_assignments"] = int(load_penalty_eligible)
        payload["hiermoe/replica_assignment_load_penalty_changed_assignments"] = int(load_penalty_changed)
        payload["hiermoe/replica_assignment_load_penalty_nonmin_locality_assignments"] = int(load_penalty_nonmin)
        payload["hiermoe/replica_assignment_load_penalty_locality_excess_sum"] = load_penalty_excess
        payload["hiermoe/replica_assignment_copy_ratio"] = copy_assignments / max(1.0, eligible)
        payload["hiermoe/replica_assignment_rank_change_ratio"] = rank_changes / max(1.0, eligible)
        payload["hiermoe/replica_assignment_local_ratio"] = local_assignments / max(1.0, eligible)
        payload["hiermoe/replica_assignment_canonical_local_ratio"] = canonical_local / max(1.0, eligible)
        payload["hiermoe/replica_assignment_local_gain_ratio"] = local_gains / max(1.0, eligible)
        payload["hiermoe/replica_assignment_local_loss_ratio"] = local_losses / max(1.0, eligible)
        payload["hiermoe/replica_assignment_locality_improved_ratio"] = locality_improved / max(1.0, eligible)
        payload["hiermoe/replica_assignment_locality_worsened_ratio"] = locality_worsened / max(1.0, eligible)
        payload["hiermoe/replica_assignment_locality_gain_avg"] = locality_gain_sum / max(1.0, eligible)
        payload["hiermoe/replica_assignment_locality_loss_avg"] = locality_loss_sum / max(1.0, eligible)
        payload["hiermoe/replica_assignment_locality_net_gain_avg"] = (locality_gain_sum - locality_loss_sum) / max(
            1.0,
            eligible,
        )
        payload["hiermoe/replica_assignment_load_penalty_changed_ratio"] = load_penalty_changed / max(
            1.0,
            load_penalty_eligible,
        )
        payload["hiermoe/replica_assignment_load_penalty_nonmin_locality_ratio"] = load_penalty_nonmin / max(
            1.0,
            load_penalty_eligible,
        )
        payload["hiermoe/replica_assignment_load_penalty_locality_excess_avg"] = load_penalty_excess / max(
            1.0,
            load_penalty_eligible,
        )
    if averages["selected_dim"]:
        payload["hiermoe/selected_dim"] = int(round(sum(averages["selected_dim"]) / len(averages["selected_dim"])))
    if averages["dedup_ratio_dispatch"]:
        payload["hiermoe/dedup_ratio_dispatch"] = sum(averages["dedup_ratio_dispatch"]) / len(
            averages["dedup_ratio_dispatch"]
        )
    if averages["dedup_ratio_combine"]:
        payload["hiermoe/dedup_ratio_combine"] = sum(averages["dedup_ratio_combine"]) / len(
            averages["dedup_ratio_combine"]
        )
    return payload


def peek_hiermoe_metrics() -> dict[str, float | int | str]:
    return _aggregate_hiermoe_metrics(_HIERMOE_METRIC_RECORDS)


def flush_hiermoe_metrics() -> dict[str, float | int | str]:
    global _HIERMOE_METRIC_RECORDS
    records = _HIERMOE_METRIC_RECORDS
    _HIERMOE_METRIC_RECORDS = []
    return _aggregate_hiermoe_metrics(records)
