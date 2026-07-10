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

import json
import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed._tensor import Shard

from tests.tools.launch_utils import torchrun
from veomni.arguments import HierMoEConfig, TrainingArguments, VeOmniArguments, parse_args
from veomni.distributed.moe.hiermoe import (
    HierMoERelibraReplayAdapter,
    assert_hiermoe_trainable_only_checkpoint_safe,
    hiermoe_has_non_identity_placement,
    hiermoe_state_dict,
    load_hiermoe_state_dict,
    stage_hiermoe_relibra_layer_routing,
)
from veomni.distributed.moe.hiermoe import all_to_all as hiermoe_all_to_all
from veomni.distributed.moe.hiermoe import expert_swap as expert_swap_module
from veomni.distributed.moe.hiermoe import state as hiermoe_state_module
from veomni.distributed.moe.hiermoe.all_to_all import rank_dedup_combine, rank_dedup_dispatch
from veomni.distributed.moe.hiermoe.metrics import flush_hiermoe_metrics, record_hiermoe_metrics
from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel, LinkCost
from veomni.distributed.moe.hiermoe.routing import duplicate_free_counts_by_expert_group
from veomni.distributed.moe.hiermoe.state import HierMoEState, configure_hiermoe, get_hiermoe_state
from veomni.distributed.moe.hiermoe.topology import Hierarchy
from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.parallel_plan import _is_hiermoe_redundant_slot_expert_param as plan_allows_slot_padding
from veomni.models.module_utils import _is_hiermoe_redundant_slot_expert_param as loader_allows_slot_padding


def test_hiermoe_config_defaults_and_cli_override(tmp_path, monkeypatch):
    assert TrainingArguments().hiermoe.enable is False
    assert TrainingArguments().hiermoe.expert_swap is True
    assert TrainingArguments().hiermoe.expert_swap_max_pairs_per_layer == 1
    assert TrainingArguments().hiermoe.redundant_slot_increment_per_device == 0
    assert TrainingArguments().hiermoe.max_slot_op_search_rounds == 1
    assert TrainingArguments().hiermoe.expert_swap_mode == "step"
    assert TrainingArguments().hiermoe.relibra_compute_cost_per_token == 0.0

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
model:
  config_path: Qwen/Qwen3-VL-30B-A3B-Instruct
  ops_implementation:
    moe_implementation: fused_npu
    cross_entropy_loss_implementation: npu
    rms_norm_implementation: npu
    rotary_pos_emb_implementation: npu
    rotary_pos_emb_vision_implementation: npu
    swiglu_mlp_implementation: eager
    load_balancing_loss_implementation: eager
train:
  hiermoe:
    enable: false
data:
  train_path: /tmp/hiermoe_dummy.jsonl
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pytest",
            str(config_path),
            "--train.hiermoe.enable",
            "true",
            "--train.hiermoe.expert_swap",
            "false",
            "--train.hiermoe.expert_swap_max_pairs_per_layer",
            "2",
            "--train.hiermoe.redundant_slot_increment_per_device",
            "1",
            "--train.hiermoe.max_slot_op_search_rounds",
            "3",
            "--train.hiermoe.expert_swap_mode",
            "layer",
            "--train.hiermoe.relibra_compute_cost_per_token",
            "1.25",
        ],
    )
    args = parse_args(VeOmniArguments)
    assert args.train.hiermoe.enable is True
    assert args.train.hiermoe.expert_swap is False
    assert args.train.hiermoe.expert_swap_max_pairs_per_layer == 2
    assert args.train.hiermoe.redundant_slot_increment_per_device == 1
    assert args.train.hiermoe.max_slot_op_search_rounds == 3
    assert args.train.hiermoe.expert_swap_mode == "layer"
    assert args.train.hiermoe.relibra_compute_cost_per_token == 1.25


def test_hiermoe_config_rejects_negative_relibra_compute_cost():
    with pytest.raises(ValueError, match="relibra_compute_cost_per_token must be non-negative"):
        HierMoEConfig(relibra_compute_cost_per_token=-1.0)


def test_hiermoe_metrics_reports_non_none_slot_decisions():
    flush_hiermoe_metrics()
    record_hiermoe_metrics({"expert_swap_pair": "none", "enable": True})
    record_hiermoe_metrics({"expert_swap_pair": "layers.0.mlp.experts:COVER(4->2)[1:1,0:2]", "enable": True})
    record_hiermoe_metrics({"expert_swap_pair": "not_implemented", "enable": True})
    record_hiermoe_metrics({"expert_swap_pair": "layers.1.mlp.experts:COVER(5->3)[1:2,0:3]", "enable": True})

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/expert_swap_non_none_count"] == 2
    assert "layers.0.mlp.experts:COVER(4->2)[1:1,0:2]" in payload["hiermoe/expert_swap_pair_samples"]
    assert "layers.1.mlp.experts:COVER(5->3)[1:2,0:3]" in payload["hiermoe/expert_swap_pair_samples"]
    flush_hiermoe_metrics()


def test_hiermoe_metrics_reports_slot_op_global_gain_counters():
    flush_hiermoe_metrics()
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_global_gain_checks": 2,
            "slot_op_global_gain_accepts": 1,
            "slot_op_global_gain_rejects": 1,
            "slot_op_global_gain_sum": 14.0,
            "slot_op_global_gain_accept_sum": 11.0,
            "slot_op_global_gain_reject_sum": 3.0,
            "slot_op_global_gain_max": 11.0,
            "slot_op_min_global_gain": 5.0,
            "slot_op_min_global_gain_ratio": 0.1,
        }
    )

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/slot_op_global_gain_checks"] == 2
    assert payload["hiermoe/slot_op_global_gain_accepts"] == 1
    assert payload["hiermoe/slot_op_global_gain_rejects"] == 1
    assert payload["hiermoe/slot_op_global_gain_avg"] == 7.0
    assert payload["hiermoe/slot_op_global_gain_accept_avg"] == 11.0
    assert payload["hiermoe/slot_op_global_gain_reject_avg"] == 3.0
    assert payload["hiermoe/slot_op_global_gain_max"] == 11.0
    assert payload["hiermoe/slot_op_min_global_gain"] == 5.0
    assert payload["hiermoe/slot_op_min_global_gain_ratio"] == 0.1
    flush_hiermoe_metrics()


def test_hiermoe_metrics_preserves_negative_slot_op_global_gain_max():
    flush_hiermoe_metrics()
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_global_gain_checks": 1,
            "slot_op_global_gain_accepts": 0,
            "slot_op_global_gain_rejects": 1,
            "slot_op_global_gain_sum": -3.0,
            "slot_op_global_gain_accept_sum": 0.0,
            "slot_op_global_gain_reject_sum": -3.0,
            "slot_op_global_gain_max": -3.0,
        }
    )

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/slot_op_global_gain_max"] == -3.0
    assert payload["hiermoe/slot_op_global_gain_avg"] == -3.0
    assert payload["hiermoe/slot_op_global_gain_reject_avg"] == -3.0
    flush_hiermoe_metrics()


def test_hiermoe_metrics_reports_slot_op_probe_capacity():
    flush_hiermoe_metrics()
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_probe_layers": 2,
            "slot_op_probe_candidate_count": 10,
            "slot_op_probe_total_candidate_count": 20,
            "slot_op_probe_round_count": 4,
            "slot_op_probe_selected_ops": 3,
            "slot_op_probe_max_candidates": 8,
            "slot_op_probe_max_layers_per_step": 4,
            "slot_op_probe_max_rounds": 2,
            "slot_op_probe_max_copy_groups": 2,
            "slot_op_probe_cost_scope": "local",
            "slot_op_probe_positive_layers": 1,
            "slot_op_probe_best_gain_sum": 12.0,
            "slot_op_probe_best_gain_max": 9.0,
            "slot_op_probe_best_comm_gain_sum": 8.0,
            "slot_op_probe_best_comm_gain_max": 6.0,
            "slot_op_probe_current_comm_cost_sum": 100.0,
        }
    )

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/slot_op_probe_layers"] == 2
    assert payload["hiermoe/slot_op_probe_candidate_count"] == 10
    assert payload["hiermoe/slot_op_probe_total_candidate_count"] == 20
    assert payload["hiermoe/slot_op_probe_round_count"] == 4
    assert payload["hiermoe/slot_op_probe_selected_ops"] == 3
    assert payload["hiermoe/slot_op_probe_max_candidates"] == 8
    assert payload["hiermoe/slot_op_probe_max_layers_per_step"] == 4
    assert payload["hiermoe/slot_op_probe_max_rounds"] == 2
    assert payload["hiermoe/slot_op_probe_max_copy_groups"] == 2
    assert payload["hiermoe/slot_op_probe_cost_scope"] == "local"
    assert payload["hiermoe/slot_op_probe_positive_layers"] == 1
    assert payload["hiermoe/slot_op_probe_best_gain_avg"] == 6.0
    assert payload["hiermoe/slot_op_probe_best_gain_max"] == 9.0
    assert payload["hiermoe/slot_op_probe_best_comm_gain_avg"] == 4.0
    assert payload["hiermoe/slot_op_probe_best_comm_gain_max"] == 6.0
    assert payload["hiermoe/slot_op_probe_positive_layer_ratio"] == 0.5
    assert payload["hiermoe/slot_op_probe_rounds_per_layer"] == 2.0
    assert payload["hiermoe/slot_op_probe_selected_ops_per_layer"] == 1.5
    assert payload["hiermoe/slot_op_probe_candidates_per_layer"] == 5.0
    assert payload["hiermoe/slot_op_probe_total_candidates_per_layer"] == 10.0
    assert payload["hiermoe/slot_op_probe_evaluated_candidate_ratio"] == 0.5
    assert payload["hiermoe/slot_op_probe_best_comm_gain_ratio"] == 0.08
    flush_hiermoe_metrics()


def test_hiermoe_metrics_reports_slot_op_dupfree_capacity():
    flush_hiermoe_metrics()
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_dupfree_layers": 2,
            "slot_op_dupfree_round_count": 3,
            "slot_op_dupfree_layers_with_accept": 1,
            "slot_op_dupfree_candidate_count": 12,
            "slot_op_dupfree_total_candidate_count": 24,
            "slot_op_dupfree_max_candidates": 8,
            "slot_op_dupfree_accepts": 1,
            "slot_op_dupfree_rejects": 1,
            "slot_op_dupfree_best_gain_sum": 15.0,
            "slot_op_dupfree_best_gain_max": 11.0,
            "slot_op_dupfree_current_cost_sum": 100.0,
        }
    )

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/slot_op_dupfree_layers"] == 2
    assert payload["hiermoe/slot_op_dupfree_round_count"] == 3
    assert payload["hiermoe/slot_op_dupfree_layers_with_accept"] == 1
    assert payload["hiermoe/slot_op_dupfree_candidate_count"] == 12
    assert payload["hiermoe/slot_op_dupfree_total_candidate_count"] == 24
    assert payload["hiermoe/slot_op_dupfree_max_candidates"] == 8
    assert payload["hiermoe/slot_op_dupfree_accepts"] == 1
    assert payload["hiermoe/slot_op_dupfree_rejects"] == 1
    assert payload["hiermoe/slot_op_dupfree_accept_ratio"] == 1 / 3
    assert payload["hiermoe/slot_op_dupfree_layer_accept_ratio"] == 0.5
    assert payload["hiermoe/slot_op_dupfree_candidates_per_layer"] == 6.0
    assert payload["hiermoe/slot_op_dupfree_candidates_per_round"] == 4.0
    assert payload["hiermoe/slot_op_dupfree_total_candidates_per_layer"] == 12.0
    assert payload["hiermoe/slot_op_dupfree_total_candidates_per_round"] == 8.0
    assert payload["hiermoe/slot_op_dupfree_evaluated_candidate_ratio"] == 0.5
    assert payload["hiermoe/slot_op_dupfree_best_gain_avg"] == 7.5
    assert payload["hiermoe/slot_op_dupfree_best_gain_max"] == 11.0
    assert payload["hiermoe/slot_op_dupfree_best_gain_ratio"] == 0.15
    flush_hiermoe_metrics()


def test_hiermoe_metrics_reports_committed_swap_and_slot_counts():
    flush_hiermoe_metrics()
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_committed_layers": 1,
            "slot_op_committed_ops": 2,
            "slot_op_committed_covers": 1,
            "slot_op_committed_swaps": 1,
            "slot_op_committed_retargets": 1,
            "expert_swap_committed_layers": 1,
            "expert_swap_committed_pairs": 1,
        }
    )
    record_hiermoe_metrics(
        {
            "enable": True,
            "slot_op_committed_layers": 1,
            "slot_op_committed_ops": 1,
            "slot_op_committed_covers": 1,
            "slot_op_committed_swaps": 0,
            "slot_op_committed_retargets": 0,
        }
    )

    payload = flush_hiermoe_metrics()

    assert payload["hiermoe/slot_op_committed_layers"] == 2
    assert payload["hiermoe/slot_op_committed_ops"] == 3
    assert payload["hiermoe/slot_op_committed_covers"] == 2
    assert payload["hiermoe/slot_op_committed_swaps"] == 1
    assert payload["hiermoe/slot_op_committed_retargets"] == 1
    assert payload["hiermoe/slot_op_committed_ops_per_layer"] == 1.5
    assert payload["hiermoe/slot_op_committed_cover_ratio"] == 2 / 3
    assert payload["hiermoe/slot_op_committed_retarget_ratio"] == 0.5
    assert payload["hiermoe/expert_swap_committed_layers"] == 1
    assert payload["hiermoe/expert_swap_committed_pairs"] == 1
    assert payload["hiermoe/expert_swap_committed_pairs_per_layer"] == 1.0
    flush_hiermoe_metrics()


def test_maybe_log_hiermoe_metrics_writes_jsonl_without_flushing(tmp_path, monkeypatch):
    flush_hiermoe_metrics()
    prior = hiermoe_state_module.get_hiermoe_state()
    monkeypatch.setenv("VEOMNI_HIERMOE_METRICS_DIR", str(tmp_path))
    monkeypatch.setattr(hiermoe_state_module.dist, "is_initialized", lambda: False)
    try:
        hiermoe_state_module._STATE = HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=1,
            max_slot_op_search_rounds=1,
            expert_swap_mode="layer",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
            perf_model=HierMoEPerfModel.default(),
            active=True,
            expert_swap_pair="none",
        )
        record_hiermoe_metrics(
            {
                "enable": True,
                "slot_op_probe_layers": 1,
                "slot_op_probe_candidate_count": 2,
                "slot_op_probe_total_candidate_count": 2,
                "slot_op_probe_cost_scope": "local",
                "slot_op_probe_positive_layers": 1,
                "slot_op_probe_best_gain_sum": 7.0,
                "slot_op_probe_best_gain_max": 7.0,
                "slot_op_probe_best_comm_gain_sum": 3.0,
                "slot_op_probe_best_comm_gain_max": 3.0,
                "slot_op_probe_current_comm_cost_sum": 30.0,
            }
        )

        hiermoe_state_module.maybe_log_hiermoe_metrics(2)

        payload_path = tmp_path / "hiermoe_metrics_rank0.jsonl"
        payload = json.loads(payload_path.read_text(encoding="utf-8").strip())
        assert payload["step"] == 2
        assert payload["rank"] == 0
        assert payload["hiermoe/metric_row_mode"] == "delta"
        assert payload["hiermoe/slot_op_probe_layers"] == 1
        assert payload["hiermoe/slot_op_probe_best_comm_gain_ratio"] == 0.1

        flushed = flush_hiermoe_metrics()
        assert flushed["hiermoe/slot_op_probe_layers"] == 1
    finally:
        hiermoe_state_module._STATE = prior
        flush_hiermoe_metrics()


def test_maybe_log_hiermoe_metrics_records_pending_manager_counters(tmp_path, monkeypatch):
    flush_hiermoe_metrics()
    prior = hiermoe_state_module.get_hiermoe_state()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    monkeypatch.setenv("VEOMNI_HIERMOE_METRICS_DIR", str(tmp_path))
    monkeypatch.setattr(hiermoe_state_module.dist, "is_initialized", lambda: False)
    try:
        hiermoe_state_module._STATE = HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=1,
            max_slot_op_search_rounds=1,
            expert_swap_mode="global",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
            perf_model=HierMoEPerfModel.default(),
            active=True,
            expert_swap_manager=manager,
            expert_swap_pair="layers.0.mlp.experts:COVER(4->2)[1:1,0:2]",
        )

        hiermoe_state_module.maybe_log_hiermoe_metrics(1)

        payload = json.loads((tmp_path / "hiermoe_metrics_rank0.jsonl").read_text(encoding="utf-8").strip())
        assert payload["hiermoe/slot_op_committed_layers"] == 1
        assert payload["hiermoe/slot_op_committed_ops"] == 1
        assert payload["hiermoe/slot_op_committed_covers"] == 1
        assert payload["hiermoe/slot_op_active_redundant_copy_groups"] == 1

        flushed = flush_hiermoe_metrics()
        assert flushed["hiermoe/slot_op_committed_ops"] == 1
        assert manager.consume_slot_op_metrics() == {}
    finally:
        hiermoe_state_module._STATE = prior
        flush_hiermoe_metrics()


def test_configure_hiermoe_passes_relibra_compute_cost_to_manager(monkeypatch):
    class _FakeGroup:
        pass

    fake_group = _FakeGroup()
    prior = hiermoe_state_module.get_hiermoe_state()
    monkeypatch.setattr(hiermoe_state_module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(hiermoe_state_module.dist, "get_rank", lambda group: 0)
    try:
        state = configure_hiermoe(
            HierMoEConfig(
                enable=True,
                token_dedup=True,
                expert_swap=True,
                hierarchy_group_sizes=[2],
                relibra_compute_cost_per_token=3.5,
            ),
            fake_group,
        )
    finally:
        hiermoe_state_module._STATE = prior

    assert state.relibra_compute_cost_per_token == 3.5
    assert state.expert_swap_manager is not None
    assert state.expert_swap_manager.relibra_compute_cost_per_token == 3.5


def test_hiermoe_env_int_allows_negative_minimum(monkeypatch):
    monkeypatch.setenv("VEOMNI_TEST_ENV_INT", "-1")
    assert expert_swap_module._env_int("VEOMNI_TEST_ENV_INT", 1, minimum=-1) == -1
    monkeypatch.setenv("VEOMNI_TEST_ENV_INT", "0")
    assert expert_swap_module._env_int("VEOMNI_TEST_ENV_INT", 1, minimum=-1) == 0
    monkeypatch.setenv("VEOMNI_TEST_ENV_INT", "3")
    assert expert_swap_module._env_int("VEOMNI_TEST_ENV_INT", 1, minimum=-1) == 3


def test_stage_hiermoe_relibra_layer_routing_noops_without_manager():
    prior = hiermoe_state_module.get_hiermoe_state()
    try:
        hiermoe_state_module._STATE = None

        assert not stage_hiermoe_relibra_layer_routing(
            layer_key="layers.0.mlp.experts",
            selected_experts=torch.tensor([[0, 1]], dtype=torch.long),
            hidden_size=2,
            bytes_per_element=2,
        )
    finally:
        hiermoe_state_module._STATE = prior


def test_stage_hiermoe_relibra_layer_routing_forwards_to_manager():
    prior = hiermoe_state_module.get_hiermoe_state()

    class _FakeManager:
        def __init__(self):
            self.calls = []

        def stage_relibra_layer_routing(self, **kwargs):
            self.calls.append(kwargs)
            return True

    manager = _FakeManager()
    selected = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)
    try:
        hiermoe_state_module._STATE = HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=1,
            max_slot_op_search_rounds=1,
            expert_swap_mode="layer",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
            perf_model=HierMoEPerfModel.default(),
            active=True,
            expert_swap_manager=manager,
        )

        assert stage_hiermoe_relibra_layer_routing(
            layer_key="layers.0.mlp.experts",
            selected_experts=selected,
            hidden_size=2,
            bytes_per_element=2,
        )
    finally:
        hiermoe_state_module._STATE = prior

    assert len(manager.calls) == 1
    call = manager.calls[0]
    assert call["layer_key"] == "layers.0.mlp.experts"
    assert call["selected_experts"] is selected
    assert call["hidden_size"] == 2
    assert call["bytes_per_element"] == 2
    assert call["step"] == 0


def _eager_linear_moe(hidden_states, selected_experts, routing_weights, expert_weight):
    output = torch.zeros_like(hidden_states)
    for token_idx in range(hidden_states.shape[0]):
        for slot_idx in range(selected_experts.shape[1]):
            expert_idx = int(selected_experts[token_idx, slot_idx].item())
            y = hidden_states[token_idx] @ expert_weight[expert_idx]
            output[token_idx] = output[token_idx] + y * routing_weights[token_idx, slot_idx]
    return output


def _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, local_weight):
    chunks = []
    offset = 0
    for local_expert, count in enumerate(tokens_per_local_expert.tolist()):
        count = int(count)
        chunk = permuted_tokens[offset : offset + count]
        chunks.append(chunk @ local_weight[local_expert])
        offset += count
    return torch.cat(chunks, dim=0) if chunks else torch.empty_like(permuted_tokens)


def _rank_dedup_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(enable=True, token_dedup=True, expert_swap=False, hierarchy_group_sizes=[2, world_size]),
        dist.group.WORLD,
    )
    torch.manual_seed(1234 + rank)
    num_experts = 8
    hidden_size = 3
    routing_patterns = [
        [[0, 1], [2, 3], [4, 5], [6, 7]],
        [[1, 0], [3, 2], [5, 4], [7, 6]],
        [[0, 2], [1, 3], [4, 6], [5, 7]],
        [[2, 0], [3, 1], [6, 4], [7, 5]],
    ]
    selected_experts = torch.tensor(routing_patterns[rank], dtype=torch.long)

    hidden = torch.randn(4, hidden_size, dtype=torch.double, requires_grad=True)
    routing_logits = torch.randn(4, 2, dtype=torch.double, requires_grad=True)
    routing_weights = torch.softmax(routing_logits, dim=-1)
    full_weight_seed = torch.Generator().manual_seed(17)
    full_weight = torch.randn(num_experts, hidden_size, hidden_size, dtype=torch.double, generator=full_weight_seed)

    baseline_hidden = hidden.detach().clone().requires_grad_(True)
    baseline_logits = routing_logits.detach().clone().requires_grad_(True)
    baseline_weights = torch.softmax(baseline_logits, dim=-1)
    baseline_expert_weight = full_weight.detach().clone().requires_grad_(True)
    baseline_output = _eager_linear_moe(
        baseline_hidden,
        selected_experts,
        baseline_weights,
        baseline_expert_weight,
    )
    baseline_loss = baseline_output.square().sum()
    baseline_loss.backward()
    dist.all_reduce(baseline_expert_weight.grad)

    local_experts = num_experts // world_size
    local_start = rank * local_experts
    local_weight = full_weight[local_start : local_start + local_experts].detach().clone().requires_grad_(True)
    permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
    )
    expert_outputs = _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, local_weight)
    output = rank_dedup_combine(expert_outputs, ctx)
    loss = output.square().sum()
    loss.backward()

    assert output.shape == baseline_output.shape
    assert output.dtype == baseline_output.dtype
    assert output.device == baseline_output.device
    torch.testing.assert_close(output, baseline_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, baseline_hidden.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(routing_logits.grad, baseline_logits.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        local_weight.grad,
        baseline_expert_weight.grad[local_start : local_start + local_experts],
        atol=1e-5,
        rtol=1e-5,
    )
    assert ctx.dedup_ratio_dispatch > 0.0
    assert ctx.dedup_ratio_combine > 0.0


def test_rank_dedup_dispatch_combine_forward_backward():
    torchrun(_rank_dedup_worker, world_size=4, backend="gloo")


def _rank_dedup_3d_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(enable=True, token_dedup=True, expert_swap=False, hierarchy_group_sizes=[2, 4, world_size]),
        dist.group.WORLD,
    )
    state = get_hiermoe_state()
    assert state is not None
    state.perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=1000.0, beta=1000.0),
        inter=(LinkCost(alpha=0.0, beta=0.001), LinkCost(alpha=0.0, beta=0.001)),
        intra=LinkCost(alpha=0.0, beta=10.0),
        source="test-force-3d",
    )
    torch.manual_seed(2345 + rank)
    num_experts = 16
    hidden_size = 4
    base_routes = torch.tensor(
        [
            [0, 2, 8, 10],
            [1, 3, 9, 11],
            [4, 6, 12, 14],
            [5, 7, 13, 15],
            [0, 5, 10, 15],
        ],
        dtype=torch.long,
    )
    selected_experts = (base_routes + rank) % num_experts

    hidden = torch.randn(5, hidden_size, dtype=torch.double, requires_grad=True)
    routing_logits = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    routing_weights = torch.softmax(routing_logits, dim=-1)
    full_weight_seed = torch.Generator().manual_seed(23)
    full_weight = torch.randn(num_experts, hidden_size, hidden_size, dtype=torch.double, generator=full_weight_seed)

    baseline_hidden = hidden.detach().clone().requires_grad_(True)
    baseline_logits = routing_logits.detach().clone().requires_grad_(True)
    baseline_weights = torch.softmax(baseline_logits, dim=-1)
    baseline_expert_weight = full_weight.detach().clone().requires_grad_(True)
    baseline_output = _eager_linear_moe(
        baseline_hidden,
        selected_experts,
        baseline_weights,
        baseline_expert_weight,
    )
    baseline_loss = baseline_output.square().sum()
    baseline_loss.backward()
    dist.all_reduce(baseline_expert_weight.grad)

    local_experts = num_experts // world_size
    local_start = rank * local_experts
    local_weight = full_weight[local_start : local_start + local_experts].detach().clone().requires_grad_(True)
    permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
    )
    expert_outputs = _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, local_weight)
    output = rank_dedup_combine(expert_outputs, ctx)
    loss = output.square().sum()
    loss.backward()

    assert ctx.mode == "hierarchical3d"
    assert output.shape == baseline_output.shape
    assert output.dtype == baseline_output.dtype
    assert output.device == baseline_output.device
    torch.testing.assert_close(output, baseline_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, baseline_hidden.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(routing_logits.grad, baseline_logits.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        local_weight.grad,
        baseline_expert_weight.grad[local_start : local_start + local_experts],
        atol=1e-5,
        rtol=1e-5,
    )
    assert ctx.dedup_ratio_dispatch > 0.0
    assert ctx.dedup_ratio_combine > 0.0


def test_rank_dedup_3d_dispatch_combine_forward_backward():
    torchrun(_rank_dedup_3d_worker, world_size=8, backend="gloo")


def test_duplicate_free_counts_keeps_or_semantics():
    selected_experts = torch.tensor(
        [
            [0, 1, 2],
            [0, 0, 3],
            [4, 5, 7],
        ],
        dtype=torch.long,
    )
    counts = duplicate_free_counts_by_expert_group(selected_experts, num_experts=8, group_size=2)
    torch.testing.assert_close(counts, torch.tensor([2, 2, 1, 1], dtype=torch.int64))


def test_repeat_ranks_and_combine_key_stride_keep_rank_token_keys_distinct():
    ranks = hiermoe_all_to_all._repeat_ranks([2, 0, 3], torch.device("cpu"))
    torch.testing.assert_close(ranks, torch.tensor([0, 0, 2, 2, 2], dtype=torch.long))

    weighted_outputs = torch.tensor([[1.0], [2.0]])
    source_token_indices = torch.tensor([3, 0], dtype=torch.long)
    combined, splits = hiermoe_all_to_all._aggregate_weighted_outputs(
        weighted_outputs,
        source_token_indices,
        [1, 1],
        key_stride=4,
    )
    assert splits == [1, 1]
    torch.testing.assert_close(combined, weighted_outputs)


def test_local_expert_sort_indices_is_a_permutation_and_tracks_counts():
    local_expert_ids = torch.tensor([3, 1, 0, 3, 2, 1, 2, 0, 3], dtype=torch.long)
    sort_indices, unsort_indices, tokens_per_local_expert = hiermoe_all_to_all._local_expert_sort_indices(
        local_expert_ids,
        num_local_experts=4,
        device=torch.device("cpu"),
    )

    sorted_ids = local_expert_ids.index_select(0, sort_indices)
    torch.testing.assert_close(sorted_ids, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 3], dtype=torch.long))
    torch.testing.assert_close(tokens_per_local_expert, torch.tensor([2, 2, 2, 3], dtype=torch.long))
    torch.testing.assert_close(
        sorted_ids.index_select(0, unsort_indices),
        local_expert_ids,
    )


def test_default_perf_model_caps_auto_hierarchy_to_2d(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    hierarchy = Hierarchy(ep_size=64, group_sizes=(8, 16, 64), source="test")
    monkeypatch.setattr(
        hiermoe_state_module,
        "_STATE",
        HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=False,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=0,
            max_slot_op_search_rounds=1,
            expert_swap_mode="step",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=hierarchy,
            perf_model=HierMoEPerfModel.default(),
            active=True,
        ),
    )

    selected_experts = torch.tensor([[0, 63], [8, 16], [32, 40]], dtype=torch.long)
    selected_dim = hiermoe_all_to_all._select_dimension(
        selected_experts=selected_experts,
        num_experts=64,
        hidden_size=8,
        bytes_per_element=2,
        group=None,
    )
    assert selected_dim == 2


def test_vectorized_expert_swap_cost_matches_scalar_estimator():
    selected_experts = torch.tensor(
        [
            [0, 3],
            [1, 4],
            [2, 5],
            [6, 7],
            [0, 7],
        ],
        dtype=torch.long,
    )
    placement = torch.tensor([2, 1, 0, 3, 5, 4, 7, 6], dtype=torch.long)
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=1.0, beta=10.0),
        inter=(LinkCost(alpha=0.1, beta=0.1),),
        intra=LinkCost(alpha=0.1, beta=0.1),
        source="test",
    )
    candidate_pairs = [(0, 6), (2, 4), (3, 7), (1, 5)]

    pair, cost = expert_swap_module.estimate_best_swap_pair(
        selected_experts=selected_experts,
        num_experts=8,
        hidden_size=8,
        bytes_per_element=2,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        placement=placement,
        candidate_pairs=candidate_pairs,
    )

    current_cost = expert_swap_module._estimate_mapping_cost(
        selected_experts,
        placement,
        8,
        8,
        2,
        hierarchy,
        perf_model,
        10.0,
    )
    expected_pair = None
    expected_cost = current_cost
    for lhs, rhs in candidate_pairs:
        swapped = placement.clone()
        swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
        candidate_cost = expert_swap_module._estimate_mapping_cost(
            selected_experts,
            swapped,
            8,
            8,
            2,
            hierarchy,
            perf_model,
            10.0,
        )
        if candidate_cost < expected_cost:
            expected_pair = (lhs, rhs)
            expected_cost = candidate_cost

    assert pair == expected_pair
    assert cost == pytest.approx(expected_cost)


def test_fast_2d_expert_swap_cost_matches_generic_estimator():
    selected_experts = torch.tensor(
        [
            [0, 3],
            [1, 4],
            [2, 5],
            [6, 7],
            [0, 7],
        ],
        dtype=torch.long,
    )
    placement = torch.tensor([2, 1, 0, 3, 5, 4, 7, 6], dtype=torch.long)
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=1.0, beta=10.0),
        inter=(LinkCost(alpha=0.1, beta=0.1),),
        intra=LinkCost(alpha=0.1, beta=0.1),
        source="test",
    )
    candidate_pairs = torch.tensor([(0, 6), (2, 4), (3, 7), (1, 5)], dtype=torch.long)

    result = expert_swap_module._estimate_swap_pair_costs_fast_2d(
        selected_experts=selected_experts,
        num_experts=8,
        hidden_size=8,
        bytes_per_element=2,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        logical_to_physical=placement,
        candidate_pairs=candidate_pairs,
    )
    assert result is not None
    current_cost, pairs, costs = result

    expected_current = expert_swap_module._estimate_mapping_cost(
        selected_experts,
        placement,
        8,
        8,
        2,
        hierarchy,
        perf_model,
        10.0,
    )
    assert float(current_cost.item()) == pytest.approx(expected_current)
    torch.testing.assert_close(pairs.cpu(), candidate_pairs)

    expected_costs = []
    for lhs, rhs in candidate_pairs.tolist():
        swapped = placement.clone()
        swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
        expected_costs.append(
            expert_swap_module._estimate_mapping_cost(
                selected_experts,
                swapped,
                8,
                8,
                2,
                hierarchy,
                perf_model,
                10.0,
            )
        )
    torch.testing.assert_close(costs.cpu(), torch.tensor(expected_costs, dtype=torch.float32))


def test_fast_2d_expert_swap_cost_uses_rank_max_for_intra_stage():
    selected_experts = torch.tensor([[0], [0], [0], [0], [1], [1], [1], [1], [4], [4], [4], [4]])
    placement = torch.arange(8, dtype=torch.long)
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=0.0, beta=0.0),
        inter=(LinkCost(alpha=0.0, beta=0.0),),
        intra=LinkCost(alpha=0.0, beta=1.0),
        source="test",
    )
    candidate_pairs = torch.tensor([(1, 2)], dtype=torch.long)

    result = expert_swap_module._estimate_swap_pair_costs_fast_2d(
        selected_experts=selected_experts,
        num_experts=8,
        hidden_size=1,
        bytes_per_element=1,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        logical_to_physical=placement,
        candidate_pairs=candidate_pairs,
    )
    assert result is not None
    current_cost, _pairs, costs = result

    assert float(current_cost.item()) == pytest.approx(16.0)
    assert float(costs[0].item()) == pytest.approx(8.0)


def test_global_2d_expert_swap_cost_uses_rank_max_for_intra_stage():
    selected_experts = torch.tensor([[0], [0], [0], [0], [1], [1], [1], [1], [4], [4], [4], [4]])
    placement = torch.arange(8, dtype=torch.long)
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=0.0, beta=0.0),
        inter=(LinkCost(alpha=0.0, beta=0.0),),
        intra=LinkCost(alpha=0.0, beta=1.0),
        source="test",
    )
    candidate_pairs = torch.tensor([(1, 2)], dtype=torch.long)
    rank_by_logical = torch.div(placement, 2, rounding_mode="floor")
    group_by_logical = torch.div(placement, 4, rounding_mode="floor")
    expert_counts, base_group_counts, expert_group_counts = expert_swap_module._selector_stats_2d(
        selected_experts,
        num_experts=8,
        group_by_logical=group_by_logical,
        num_groups=2,
    )
    base_rank_counts, expert_rank_counts = expert_swap_module._selector_group_stats(
        selected_experts,
        num_experts=8,
        group_by_logical=rank_by_logical,
        num_groups=4,
    )
    pair_counts = expert_swap_module._candidate_pair_token_counts(selected_experts, candidate_pairs, num_experts=8)

    current_cost, costs = expert_swap_module._costs_from_global_2d_stats(
        expert_counts=expert_counts,
        base_group_counts=base_group_counts,
        expert_group_counts=expert_group_counts,
        base_rank_counts=base_rank_counts,
        expert_rank_counts=expert_rank_counts,
        pair_counts=pair_counts,
        pairs=candidate_pairs,
        num_experts=8,
        hidden_size=1,
        bytes_per_element=1,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        logical_to_physical=placement,
    )

    assert float(current_cost.item()) == pytest.approx(16.0)
    assert float(costs[0].item()) == pytest.approx(8.0)


def test_fast_hierarchy_expert_swap_cost_matches_generic_estimator():
    selected_experts = torch.tensor(
        [
            [12, 15],
            [5, 0],
            [3, 11],
            [3, 7],
            [9, 3],
            [5, 2],
            [4, 7],
            [6, 8],
            [8, 12],
            [10, 1],
            [6, 7],
            [7, 14],
        ],
        dtype=torch.long,
    )
    placement = torch.arange(16, dtype=torch.long)
    hierarchy = Hierarchy(ep_size=8, group_sizes=(2, 4, 8), source="test-3d")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=1.0, beta=10.0),
        inter=(LinkCost(alpha=0.1, beta=0.1), LinkCost(alpha=0.2, beta=0.05)),
        intra=LinkCost(alpha=0.1, beta=0.1),
        source="test",
    )
    candidate_pairs = torch.tensor([(0, 15), (4, 6), (4, 12), (1, 14), (2, 8), (5, 10)], dtype=torch.long)
    expert_counts = torch.bincount(selected_experts.reshape(-1), minlength=16).to(torch.float32)
    level_base_group_counts = []
    level_expert_group_counts = []
    for u_i, num_groups in expert_swap_module._hierarchy_level_group_shapes(hierarchy, 16):
        expert_group_size = max(1, 16 // max(1, hierarchy.ep_size // u_i))
        group_by_logical = torch.div(placement, expert_group_size, rounding_mode="floor")
        base_counts, expert_group_counts = expert_swap_module._selector_group_stats(
            selected_experts,
            16,
            group_by_logical,
            num_groups,
        )
        level_base_group_counts.append(base_counts)
        level_expert_group_counts.append(expert_group_counts)
    rank_by_logical = torch.div(placement, 2, rounding_mode="floor")
    base_rank_counts, expert_rank_counts = expert_swap_module._selector_group_stats(
        selected_experts,
        16,
        rank_by_logical,
        hierarchy.ep_size,
    )
    pair_counts = expert_swap_module._candidate_pair_token_counts(selected_experts, candidate_pairs, 16)

    current_cost, costs = expert_swap_module._costs_from_global_hierarchy_stats(
        expert_counts=expert_counts,
        base_rank_counts=base_rank_counts,
        expert_rank_counts=expert_rank_counts,
        level_base_group_counts=level_base_group_counts,
        level_expert_group_counts=level_expert_group_counts,
        pair_counts=pair_counts,
        pairs=candidate_pairs,
        num_experts=16,
        hidden_size=8,
        bytes_per_element=2,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        logical_to_physical=placement,
    )

    expected_current = expert_swap_module._estimate_mapping_cost(
        selected_experts,
        placement,
        16,
        8,
        2,
        hierarchy,
        perf_model,
        10.0,
    )
    assert float(current_cost.item()) == pytest.approx(expected_current)
    expected_costs = []
    for lhs, rhs in candidate_pairs.tolist():
        swapped = placement.clone()
        swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
        expected_costs.append(
            expert_swap_module._estimate_mapping_cost(
                selected_experts,
                swapped,
                16,
                8,
                2,
                hierarchy,
                perf_model,
                10.0,
            )
        )
    torch.testing.assert_close(costs.cpu(), torch.tensor(expected_costs, dtype=torch.float32))
    assert costs[1] < current_cost


def test_candidate_pair_token_counts_match_naive_topk_hits():
    selected_experts = torch.tensor(
        [
            [0, 1, 3, 5],
            [1, 2, 3, 7],
            [0, 4, 6, 15],
            [2, 3, 4, 12],
            [0, 3, 5, 11],
            [1, 1, 3, 3],
        ],
        dtype=torch.long,
    )
    pairs = torch.triu_indices(16, 16, offset=1).t().contiguous()[:40]
    pairs = torch.cat((pairs, torch.tensor([[3, 1]], dtype=torch.long)), dim=0)
    counts = expert_swap_module._candidate_pair_token_counts(selected_experts, pairs, num_experts=16)
    expected = []
    for lhs, rhs in pairs.tolist():
        expected.append(sum(lhs in row.tolist() and rhs in row.tolist() for row in selected_experts))
    torch.testing.assert_close(counts.cpu(), torch.tensor(expected, dtype=torch.float32))


def test_expert_swap_candidate_shards_auto_large_experts_only():
    original_candidate_shards = expert_swap_module._SWAP_CANDIDATE_SHARDS
    original_max_candidates = expert_swap_module._MAX_SWAP_CANDIDATES
    try:
        expert_swap_module._SWAP_CANDIDATE_SHARDS = 0
        expert_swap_module._MAX_SWAP_CANDIDATES = 96
        assert expert_swap_module._resolve_candidate_shards(ep_size=32, num_experts=64) == 1
        assert expert_swap_module._resolve_candidate_shards(ep_size=32, num_experts=128) == 32

        expert_swap_module._SWAP_CANDIDATE_SHARDS = 8
        assert expert_swap_module._resolve_candidate_shards(ep_size=32, num_experts=128) == 8
    finally:
        expert_swap_module._SWAP_CANDIDATE_SHARDS = original_candidate_shards
        expert_swap_module._MAX_SWAP_CANDIDATES = original_max_candidates


def _rank_dedup_call_count_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(enable=True, token_dedup=True, expert_swap=False, hierarchy_group_sizes=[2, world_size]),
        dist.group.WORLD,
    )

    num_experts = 8
    hidden_size = 3
    routing_patterns = [
        [[0, 1], [2, 3], [4, 5], [6, 7]],
        [[1, 0], [3, 2], [5, 4], [7, 6]],
        [[0, 2], [1, 3], [4, 6], [5, 7]],
        [[2, 0], [3, 1], [6, 4], [7, 5]],
    ]
    selected_experts = torch.tensor(routing_patterns[rank], dtype=torch.long)
    hidden = torch.randn(4, hidden_size, dtype=torch.double)
    routing_weights = torch.full((4, 2), 0.5, dtype=torch.double)
    local_experts = num_experts // world_size
    local_weight = torch.randn(local_experts, hidden_size, hidden_size, dtype=torch.double)

    original_all_to_all_single = dist.all_to_all_single
    all_to_all_call_count = 0

    def _count_all_to_all_single(*args, **kwargs):
        nonlocal all_to_all_call_count
        all_to_all_call_count += 1
        return original_all_to_all_single(*args, **kwargs)

    dist.all_to_all_single = _count_all_to_all_single
    try:
        permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
            hidden,
            selected_experts,
            routing_weights,
            num_experts,
            dist.group.WORLD,
        )
        expert_outputs = _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, local_weight)
        rank_dedup_combine(expert_outputs, ctx)
    finally:
        dist.all_to_all_single = original_all_to_all_single

    assert all_to_all_call_count <= 8


def test_rank_dedup_packs_metadata_weights_to_reduce_collectives():
    torchrun(_rank_dedup_call_count_worker, world_size=4, backend="gloo")


def test_dimension_selection_prefers_expected_dimension():
    selected_experts = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], dtype=torch.long)
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    fast_hierarchy = HierMoEPerfModel(
        a2a=LinkCost(alpha=1.0, beta=10.0),
        inter=(LinkCost(alpha=0.1, beta=0.1),),
        intra=LinkCost(alpha=0.1, beta=0.1),
        source="test-fast-hierarchy",
    )
    assert fast_hierarchy.select_dimension(selected_experts, 4, 8, 2, hierarchy) == 2

    fast_a2a = HierMoEPerfModel(
        a2a=LinkCost(alpha=0.1, beta=0.01),
        inter=(LinkCost(alpha=100.0, beta=100.0),),
        intra=LinkCost(alpha=100.0, beta=100.0),
        source="test-fast-a2a",
    )
    assert fast_a2a.select_dimension(selected_experts, 4, 8, 2, hierarchy) == 1


def test_duplicate_free_cost_estimator_matches_existing_communication_cost():
    physical_experts = torch.tensor(
        [
            [[0, 3], [1, 4], [5, 7]],
            [[2, 6], [0, 4], [3, 7]],
        ],
        dtype=torch.long,
    )
    hierarchy = Hierarchy(ep_size=4, group_sizes=(2, 4), source="test")
    perf_model = HierMoEPerfModel(
        a2a=LinkCost(alpha=1.0, beta=10.0),
        inter=(LinkCost(alpha=0.1, beta=0.2),),
        intra=LinkCost(alpha=0.3, beta=0.4),
        source="test",
    )

    estimate = expert_swap_module._estimate_duplicate_free_cost(
        physical_experts,
        num_experts=8,
        hidden_size=8,
        bytes_per_element=2,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
    )
    communication = expert_swap_module._estimate_physical_costs(
        physical_experts,
        8,
        8,
        2,
        hierarchy,
        perf_model,
        10.0,
    )

    torch.testing.assert_close(estimate.communication, communication)
    torch.testing.assert_close(estimate.compute, torch.zeros_like(communication))
    torch.testing.assert_close(estimate.reconfiguration, torch.zeros_like(communication))
    torch.testing.assert_close(estimate.total, communication)


def test_duplicate_free_cost_estimator_adds_compute_and_reconfiguration_terms():
    physical_experts = torch.tensor(
        [
            [[0, 1], [2, 3]],
            [[0, 2], [2, 2]],
        ],
        dtype=torch.long,
    )
    hierarchy = Hierarchy(ep_size=2, group_sizes=(2,), source="test")
    perf_model = HierMoEPerfModel.default()

    estimate = expert_swap_module._estimate_duplicate_free_cost(
        physical_experts,
        num_experts=4,
        hidden_size=4,
        bytes_per_element=2,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=10.0,
        compute_cost_per_token=torch.tensor([0.5, 1.0]),
        reconfiguration_overhead=torch.tensor([1.0, 2.0]),
    )

    torch.testing.assert_close(estimate.compute, torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(estimate.reconfiguration, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(estimate.total, estimate.communication + estimate.compute + estimate.reconfiguration)


def test_duplicate_free_cost_estimator_rejects_invalid_physical_rank():
    hierarchy = Hierarchy(ep_size=2, group_sizes=(2,), source="test")

    with pytest.raises(ValueError, match="invalid expert-parallel rank"):
        expert_swap_module._estimate_duplicate_free_cost(
            torch.tensor([[0, 4]], dtype=torch.long),
            num_experts=4,
            hidden_size=4,
            bytes_per_element=2,
            hierarchy=hierarchy,
            perf_model=HierMoEPerfModel.default(),
            gamma=10.0,
        )


def test_duplicate_free_cost_estimator_rejects_uneven_rank_ownership():
    hierarchy = Hierarchy(ep_size=2, group_sizes=(2,), source="test")

    with pytest.raises(ValueError, match="divisible by expert-parallel size"):
        expert_swap_module._estimate_duplicate_free_cost(
            torch.tensor([[0, 1]], dtype=torch.long),
            num_experts=5,
            hidden_size=4,
            bytes_per_element=2,
            hierarchy=hierarchy,
            perf_model=HierMoEPerfModel.default(),
            gamma=10.0,
        )


class _FakeExperts(torch.nn.Module):
    def __init__(self, num_experts, local_start, local_experts, hidden_size):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = torch.nn.Parameter(torch.empty(local_experts, hidden_size, hidden_size))
        self.down_proj = torch.nn.Parameter(torch.empty(local_experts, hidden_size, hidden_size))
        self.reset_values(local_start)

    @torch.no_grad()
    def reset_values(self, local_start):
        for local_idx in range(self.gate_up_proj.shape[0]):
            expert_id = local_start + local_idx
            self.gate_up_proj[local_idx].fill_(float(expert_id + 1))
            self.down_proj[local_idx].fill_(float(expert_id + 101))


class _FakeSparseMoeBlock(torch.nn.Module):
    def __init__(self, *, num_experts: int, local_start: int, local_experts: int, hidden_size: int):
        super().__init__()
        self.gate = torch.nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = _FakeExperts(
            num_experts=num_experts,
            local_start=local_start,
            local_experts=local_experts,
            hidden_size=hidden_size,
        )


class _FakeMoeModel(torch.nn.Module):
    def __init__(self, block: torch.nn.Module):
        super().__init__()
        self.layers = torch.nn.ModuleList([block])


def test_register_model_maps_router_gate_to_expert_layer_key():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    block = _FakeSparseMoeBlock(num_experts=4, local_start=0, local_experts=3, hidden_size=2)

    manager.register_model(_FakeMoeModel(block))

    assert manager.get_layer_key(block.experts) == "layers.0.experts"
    assert manager.get_layer_key(block.gate) == "layers.0.experts"


def test_relibra_replay_adapter_stages_delegate_indices_for_hiermoe():
    prior = hiermoe_state_module.get_hiermoe_state()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    block = _FakeSparseMoeBlock(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_model(_FakeMoeModel(block))

    native = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    planned = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    class _Delegate:
        def on_router_forward(self, module, routing_scores, top_indices):
            assert module is block.gate
            assert top_indices is native
            return planned

    try:
        hiermoe_state_module._STATE = HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=1,
            max_slot_op_search_rounds=1,
            expert_swap_mode="layer",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
            perf_model=HierMoEPerfModel.default(),
            active=True,
            expert_swap_manager=manager,
        )
        adapter = HierMoERelibraReplayAdapter(delegate=_Delegate(), bytes_per_element=2, step_getter=lambda: 7)

        out = adapter.on_router_forward(block.gate, torch.ones((2, 4), dtype=torch.float32), native)
    finally:
        hiermoe_state_module._STATE = prior

    assert out is planned
    layer = manager.layers["layers.0.experts"]
    torch.testing.assert_close(layer.relibra_planned_selected_experts, planned)
    assert layer.relibra_planned_hidden_size == 2
    assert layer.relibra_planned_bytes_per_element == 2
    assert layer.relibra_planned_step == 7


def test_redundant_slot_expansion_preserves_existing_experts_and_zeros_tail():
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=2, hidden_size=2)

    expanded = expert_swap_module.expand_redundant_expert_slots(
        module,
        ep_size=2,
        redundant_slot_increment_per_device=1,
    )

    assert expanded == 1
    assert tuple(module.gate_up_proj.shape) == (3, 2, 2)
    assert tuple(module.down_proj.shape) == (3, 2, 2)
    torch.testing.assert_close(module.gate_up_proj[:, 0, 0], torch.tensor([1.0, 2.0, 0.0]))
    torch.testing.assert_close(module.down_proj[:, 0, 0], torch.tensor([101.0, 102.0, 0.0]))


def test_redundant_slot_identity_layout_uses_compact_dispatch_until_copy_exists():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    assert layer.slot_to_logical is not None
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, -1, 2, 3, -1]))
    selected = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    assert manager.num_physical_slots("layers.0.mlp.experts", 4) == 4
    torch.testing.assert_close(mapped, selected)

    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])

    assert manager.num_physical_slots("layers.0.mlp.experts", 4) == 6
    mapped_with_copy = manager.map_logical_to_physical("layers.0.mlp.experts", selected)
    torch.testing.assert_close(mapped_with_copy, torch.tensor([[0, 3], [1, 2]], dtype=torch.long))


def test_slot_commit_metrics_count_covers_retargets_swaps_and_replicas():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)

    committed = manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )

    assert len(committed) == 1
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_committed_layers"] == 1
    assert metrics["slot_op_committed_ops"] == 1
    assert metrics["slot_op_committed_covers"] == 1
    assert metrics["slot_op_committed_swaps"] == 0
    assert metrics["slot_op_committed_retargets"] == 0
    assert manager.placement_metrics()["slot_op_active_redundant_copy_groups"] == 1
    assert manager.placement_metrics()["slot_op_active_redundant_copy_slots"] == 1

    manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 0, 2)],
    )
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_committed_covers"] == 1
    assert metrics["slot_op_committed_retargets"] == 1

    manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("swap", 0, 1)],
    )
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_committed_swaps"] == 1
    assert metrics["slot_op_committed_covers"] == 0

    placement = manager.placement_metrics()
    assert placement["slot_op_slot_layout_layers"] == 1
    assert placement["slot_op_non_identity_layers"] == 1
    assert placement["slot_op_active_physical_slots"] == 5
    assert placement["slot_op_empty_physical_slots"] == 1


def test_maybe_log_hiermoe_metrics_includes_current_replica_layout(tmp_path, monkeypatch):
    flush_hiermoe_metrics()
    prior = hiermoe_state_module.get_hiermoe_state()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    manager.consume_slot_op_metrics()
    monkeypatch.setenv("VEOMNI_HIERMOE_METRICS_DIR", str(tmp_path))
    monkeypatch.setattr(hiermoe_state_module.dist, "is_initialized", lambda: False)
    try:
        hiermoe_state_module._STATE = HierMoEState(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=1,
            max_slot_op_search_rounds=1,
            expert_swap_mode="layer",
            debug_validate=False,
            current_step=0,
            log_interval=1,
            hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
            perf_model=HierMoEPerfModel.default(),
            active=True,
            expert_swap_manager=manager,
        )
        record_hiermoe_metrics({"enable": True, "dispatch_wall_ms": 1.0})

        hiermoe_state_module.maybe_log_hiermoe_metrics(1)

        payload_path = tmp_path / "hiermoe_metrics_rank0.jsonl"
        payload = json.loads(payload_path.read_text(encoding="utf-8").strip())
        assert payload["hiermoe/metric_row_mode"] == "delta"
        assert payload["hiermoe/slot_op_slot_layout_layers"] == 1
        assert payload["hiermoe/slot_op_active_redundant_copy_groups"] == 1
        assert payload["hiermoe/slot_op_active_redundant_copy_slots"] == 1
        assert payload["hiermoe/slot_op_non_identity_layers"] == 1
    finally:
        hiermoe_state_module._STATE = prior
        flush_hiermoe_metrics()


def test_redundant_slot_mapping_prefers_duplicate_copy_that_reuses_token_groups():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    assert layer.slot_to_logical is not None
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, -1, 2, 3, -1]))
    assert expert_swap_module._SlotOpCandidate("cover", 4, 2) in manager._enumerate_slot_ops(
        layer,
        layer.slot_to_logical,
    )
    layer.slot_to_logical[2] = 3
    manager._refresh_layer_mapping_from_slots(layer)

    selected = torch.tensor([[3, 0], [0, 3]], dtype=torch.long)
    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped, torch.tensor([[2, 0], [0, 2]], dtype=torch.long))


def test_redundant_slot_mapping_resolves_copies_in_topk_order():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    layer.slot_to_logical = torch.tensor([0, 1, 3, 2, 3, 0], dtype=torch.long)
    manager._refresh_layer_mapping_from_slots(layer)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", torch.tensor([[3, 0]], dtype=torch.long))

    torch.testing.assert_close(mapped, torch.tensor([[2, 0]], dtype=torch.long))


def test_redundant_slot_mapping_splits_equal_dedup_signatures(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DEDUP_AWARE_TOKEN_SPLITTING", True)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=4,
        ep_rank=2,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=8, local_start=4, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical[2] = 3
    manager._refresh_layer_mapping_from_slots(layer)
    selected = torch.tensor([[0, 2, 3], [0, 2, 3], [0, 2, 3], [0, 2, 3]], dtype=torch.long)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped[:, :2], torch.tensor([[0, 3], [0, 3], [0, 3], [0, 3]]))
    torch.testing.assert_close(mapped[:, 2], torch.tensor([2, 4, 2, 4]))


def test_redundant_slot_mapping_splits_sparse_matching_tokens(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DEDUP_AWARE_TOKEN_SPLITTING", True)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=4,
        ep_rank=2,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=8, local_start=4, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical[2] = 3
    manager._refresh_layer_mapping_from_slots(layer)
    selected = torch.tensor(
        [[0, 2, 3], [0, 2, 1], [0, 2, 3], [0, 2, 1], [0, 2, 3], [0, 2, 1]],
        dtype=torch.long,
    )

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped[:, :2], torch.tensor([[0, 3], [0, 3], [0, 3], [0, 3], [0, 3], [0, 3]]))
    torch.testing.assert_close(mapped[::2, 2], torch.tensor([2, 4, 2]))


def test_redundant_slot_mapping_relibra_load_penalty_preserves_better_communication_copy(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DEDUP_AWARE_TOKEN_SPLITTING", True)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_RELAX_COMM", False)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_SCALE", 1.0)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_MAX_BIAS", 1.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical[5] = 0
    manager._refresh_layer_mapping_from_slots(layer)
    selected = torch.zeros((6, 1), dtype=torch.long)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped.flatten(), torch.tensor([0, 0, 0, 0, 0, 0]))
    resolved_logical = layer.slot_to_logical.index_select(0, mapped.flatten()).view_as(mapped)
    torch.testing.assert_close(resolved_logical, selected)


def test_redundant_slot_mapping_relibra_relaxed_load_splits_overloaded_local_copy(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DEDUP_AWARE_TOKEN_SPLITTING", True)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_RELAX_COMM", True)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_SCALE", 1.0)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_MAX_BIAS", 1.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical[5] = 0
    manager._refresh_layer_mapping_from_slots(layer)
    selected = torch.zeros((4, 1), dtype=torch.long)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped.flatten(), torch.tensor([0, 5, 0, 5]))
    resolved_logical = layer.slot_to_logical.index_select(0, mapped.flatten()).view_as(mapped)
    torch.testing.assert_close(resolved_logical, selected)


def test_redundant_slot_mapping_relibra_load_penalty_breaks_equivalent_copy_ties(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DEDUP_AWARE_TOKEN_SPLITTING", True)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_RELAX_COMM", False)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_SCALE", 1.0)
    monkeypatch.setattr(expert_swap_module, "_TOKEN_SPLIT_LOAD_MAX_BIAS", 1.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=4,
        ep_rank=2,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=8, local_start=4, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical[2] = 3
    manager._refresh_layer_mapping_from_slots(layer)
    selected = torch.tensor([[0, 2, 3], [0, 2, 3], [0, 2, 3], [0, 2, 3]], dtype=torch.long)

    mapped = manager.map_logical_to_physical("layers.0.mlp.experts", selected)

    torch.testing.assert_close(mapped[:, :2], torch.tensor([[0, 3], [0, 3], [0, 3], [0, 3]]))
    torch.testing.assert_close(mapped[:, 2], torch.tensor([2, 2, 2, 2]))
    resolved_logical = layer.slot_to_logical.index_select(0, mapped.flatten()).view_as(mapped)
    torch.testing.assert_close(resolved_logical, selected)


def test_slot_layout_cost_restores_miss_cooldown_after_temporary_mapping():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    original_mapping = layer.logical_to_physical.clone()
    layer.latest_selected_experts = torch.tensor([[0, 3], [3, 0]], dtype=torch.long)
    layer.latest_hidden_size = 2
    layer.latest_bytes_per_element = 4
    layer.slot_op_miss_cooldown_remaining = 5

    manager._slot_layout_cost(
        layer,
        torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long),
        reduce=False,
    )

    assert layer.slot_op_miss_cooldown_remaining == 5
    torch.testing.assert_close(layer.logical_to_physical, original_mapping)


def test_slot_layout_cost_estimate_keeps_zero_compute_scalar_reduce(monkeypatch):
    fake_group = object()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=fake_group,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    layer.latest_hidden_size = 2
    layer.latest_bytes_per_element = 4

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_group
        assert tensor.ndim == 0

    monkeypatch.setattr(expert_swap_module.dist, "all_reduce", _fake_all_reduce)

    estimate = manager._slot_layout_cost_estimate(layer, layer.slot_to_logical, reduce=True)

    torch.testing.assert_close(estimate.compute, torch.zeros_like(estimate.compute))
    torch.testing.assert_close(estimate.total, estimate.communication)


def test_slot_layout_cost_estimate_includes_relibra_compute_term():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=2.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 2], [0, 2], [0, 3]], dtype=torch.long)
    layer.latest_hidden_size = 2
    layer.latest_bytes_per_element = 4

    estimate = manager._slot_layout_cost_estimate(layer, layer.slot_to_logical, reduce=False)
    cost = manager._slot_layout_cost(layer, layer.slot_to_logical, reduce=False)

    torch.testing.assert_close(estimate.compute, torch.tensor([6.0]))
    torch.testing.assert_close(estimate.reconfiguration, torch.zeros_like(estimate.compute))
    torch.testing.assert_close(estimate.total, estimate.communication + estimate.compute + estimate.reconfiguration)
    torch.testing.assert_close(cost, estimate.total[0])


def test_slot_layout_cost_estimate_reduces_rank_counts_before_compute(monkeypatch):
    fake_group = object()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=fake_group,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=2.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    layer.latest_hidden_size = 2
    layer.latest_bytes_per_element = 4

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_group
        if tuple(tensor.shape) == (1, 2):
            tensor.add_(torch.tensor([[0.0, 5.0]], dtype=tensor.dtype, device=tensor.device))
            return
        if tuple(tensor.shape) == (2,):
            return
        raise AssertionError(f"unexpected all_reduce tensor shape {tuple(tensor.shape)}")

    monkeypatch.setattr(expert_swap_module.dist, "all_reduce", _fake_all_reduce)

    estimate = manager._slot_layout_cost_estimate(layer, layer.slot_to_logical, reduce=True)

    torch.testing.assert_close(estimate.compute, torch.tensor([10.0]))
    torch.testing.assert_close(estimate.total, estimate.communication + estimate.compute + estimate.reconfiguration)


def test_slot_layout_costs_reduce_rank_counts_per_candidate_before_compute(monkeypatch):
    fake_group = object()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=fake_group,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=2.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    layer.latest_hidden_size = 2
    layer.latest_bytes_per_element = 4

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_group
        if tuple(tensor.shape) == (3, 2):
            tensor.copy_(torch.tensor([[1.0, 5.0], [2.0, 1.0], [3.0, 0.0]], device=tensor.device))
            return
        if tuple(tensor.shape) == (2, 3):
            tensor.zero_()
            return
        raise AssertionError(f"unexpected all_reduce tensor shape {tuple(tensor.shape)}")

    monkeypatch.setattr(expert_swap_module.dist, "all_reduce", _fake_all_reduce)

    costs = manager._slot_layout_costs(
        layer,
        [layer.slot_to_logical, layer.slot_to_logical, layer.slot_to_logical],
        reduce=True,
    )

    torch.testing.assert_close(costs, torch.tensor([10.0, 4.0, 6.0]))


def test_checkpoint_slot_layout_restores_canonical_physical_slots():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    manager.load_state_dict(
        {
            "version": 1,
            "ep_size": 2,
            "layers": {
                "layers.0.mlp.experts": {
                    "num_experts": 4,
                    "logical_to_physical": [4, 1, 3, 0],
                    "slot_to_logical": [3, 1, -1, 2, 0, -1],
                }
            },
        }
    )

    assert layer.canonical_physical_slots is not None
    torch.testing.assert_close(layer.canonical_physical_slots, torch.tensor([4, 1, 3, 0], dtype=torch.long))
    torch.testing.assert_close(layer.logical_to_physical, torch.tensor([4, 1, 3, 0], dtype=torch.long))


def test_checkpoint_slot_layout_rejects_mismatched_logical_to_physical():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)

    with pytest.raises(ValueError, match="does not match its slot layout"):
        manager.load_state_dict(
            {
                "version": 1,
                "ep_size": 2,
                "layers": {
                    "layers.0.mlp.experts": {
                        "num_experts": 4,
                        "logical_to_physical": [0, 1, 3, 4],
                        "slot_to_logical": [3, 1, -1, 2, 0, -1],
                    }
                },
            }
        )


def test_checkpoint_slot_layout_rejects_wrong_sized_logical_to_physical():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)

    with pytest.raises(ValueError, match="has 3 entries"):
        manager.load_state_dict(
            {
                "version": 1,
                "ep_size": 2,
                "layers": {
                    "layers.0.mlp.experts": {
                        "num_experts": 4,
                        "logical_to_physical": [4, 1, 3],
                        "slot_to_logical": [3, 1, -1, 2, 0, -1],
                    }
                },
            }
        )


def test_redundant_copy_groups_cache_invalidates_with_layout():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    layer.slot_to_logical = torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long)
    layer.invalidate_cache()
    groups = layer.redundant_copy_groups()
    assert groups == ((3, (2, 4)),)
    assert layer.redundant_copy_groups() is groups

    layer.slot_to_logical = torch.tensor([0, 1, 0, 2, 3, -1], dtype=torch.long)
    layer.invalidate_cache()
    assert layer.redundant_copy_groups() == ((0, (0, 2)),)


def test_fast_slot_cover_candidate_prefers_empty_slot_with_local_demand(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    route_counts_by_rank = torch.tensor(
        [
            [0.0, 0.0, 0.0, 8.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    op = manager._select_fast_slot_cover_candidate(layer, layer.slot_to_logical, route_counts_by_rank)

    assert op == expert_swap_module._SlotOpCandidate("cover", 4, 2)


def test_fast_slot_cover_candidate_requires_positive_gain(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    route_counts_by_rank = torch.zeros((2, 4), dtype=torch.float32)

    assert manager._select_fast_slot_cover_candidate(layer, layer.slot_to_logical, route_counts_by_rank) is None


def test_fast_slot_cover_candidate_from_local_counts_skips_weak_local_demand(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 0], [0, 0], [0, 0], [3, 0]], dtype=torch.long)

    op = manager._select_fast_slot_cover_candidate_from_local_counts(layer, layer.slot_to_logical)

    assert op is None


def test_fast_slot_cover_candidate_retarget_penalizes_victim_demand_on_other_ranks(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR", 1.25)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=4,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=8, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.slot_to_logical = torch.tensor([0, 1, 5, 2, 3, -1, 4, 5, -1, 6, 7, -1], dtype=torch.long)
    manager._refresh_layer_mapping_from_slots(layer)
    route_counts_by_rank = torch.tensor(
        [
            [0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 16.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    op = manager._select_fast_slot_cover_candidate(
        layer,
        layer.slot_to_logical,
        route_counts_by_rank,
        allow_new_copy=False,
        allow_retarget=True,
    )

    assert op is None


def test_fast_slot_selector_relibra_score_uses_duplicate_free_rank_gain(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    assert manager._select_fast_slot_ops(layer) == []


def test_fast_slot_selector_relibra_score_keeps_true_duplicate_free_gain(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3], [0, 3], [1, 3]], dtype=torch.long)
    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", lambda *_args, **_kwargs: True)

    assert manager._select_fast_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 4, 2)]


def test_fast_slot_selector_relibra_gate_can_use_duplicate_free_scale(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 16.0)
    monkeypatch.setattr(expert_swap_module, "_RELIBRA_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3], [0, 3], [1, 3]], dtype=torch.long)
    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", lambda *_args, **_kwargs: True)

    assert manager._select_fast_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 4, 2)]


def test_relibra_slot_cover_candidate_targets_bottleneck_expert_and_least_loaded_rank(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 16.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=3,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=3, group_sizes=(3,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=10.0,
    )
    module = _FakeExperts(num_experts=6, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None

    route_counts_by_rank = torch.tensor(
        [
            [60.0, 0.0, 40.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 40.0, 20.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    op = manager._select_relibra_slot_cover_candidate_from_route_counts(
        layer,
        layer.slot_to_logical,
        route_counts_by_rank,
    )

    assert op == expert_swap_module._SlotOpCandidate("cover", 3, 8)


def test_fast_slot_selector_verifies_relibra_candidate(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_USE_RELIBRA_GLOBAL_SLOT_SELECTOR", True)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)
    candidate = expert_swap_module._SlotOpCandidate("cover", 4, 2)
    calls = []

    monkeypatch.setattr(manager, "_gather_route_counts_by_rank", lambda _layer: torch.ones((2, 4)))
    monkeypatch.setattr(
        manager,
        "_select_relibra_slot_cover_candidate_from_route_counts",
        lambda *_args, **_kwargs: candidate,
    )

    def _reject_relibra_candidate(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", _reject_relibra_candidate)

    assert manager._select_fast_slot_ops(layer) == []
    assert len(calls) == 1


def test_fast_slot_selector_verifies_relibra_duplicate_free_cover(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_USE_RELIBRA_GLOBAL_SLOT_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 16.0)
    monkeypatch.setattr(expert_swap_module, "_RELIBRA_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3], [0, 3], [1, 3]], dtype=torch.long)
    calls = []

    def _reject_cover(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", _reject_cover)

    assert manager._select_fast_slot_ops(layer) == []
    assert len(calls) == 1


def test_slot_op_global_gain_gate_requires_absolute_or_relative_threshold(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN", 5.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN_RATIO", 0.1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    op = expert_swap_module._SlotOpCandidate("cover", 4, 2)

    monkeypatch.setattr(
        manager,
        "_slot_op_global_gain",
        lambda *_args, **_kwargs: (torch.tensor(6.0), torch.tensor(100.0)),
    )
    assert not manager._slot_op_has_positive_global_gain(layer, layer.slot_to_logical, op)

    reject_metrics = manager.consume_slot_op_metrics()
    assert reject_metrics["slot_op_global_gain_checks"] == 1
    assert reject_metrics["slot_op_global_gain_rejects"] == 1
    assert reject_metrics["slot_op_global_gain_reject_sum"] == 6.0
    assert reject_metrics["slot_op_min_global_gain"] == 5.0
    assert reject_metrics["slot_op_min_global_gain_ratio"] == 0.1

    monkeypatch.setattr(
        manager,
        "_slot_op_global_gain",
        lambda *_args, **_kwargs: (torch.tensor(11.0), torch.tensor(100.0)),
    )
    assert manager._slot_op_has_positive_global_gain(layer, layer.slot_to_logical, op)

    accept_metrics = manager.consume_slot_op_metrics()
    assert accept_metrics["slot_op_global_gain_checks"] == 1
    assert accept_metrics["slot_op_global_gain_accepts"] == 1
    assert accept_metrics["slot_op_global_gain_accept_sum"] == 11.0

    monkeypatch.setattr(
        manager,
        "_slot_op_global_gain",
        lambda *_args, **_kwargs: (torch.tensor(-2.0), torch.tensor(100.0)),
    )
    assert not manager._slot_op_has_positive_global_gain(layer, layer.slot_to_logical, op)

    negative_metrics = manager.consume_slot_op_metrics()
    assert negative_metrics["slot_op_global_gain_checks"] == 1
    assert negative_metrics["slot_op_global_gain_rejects"] == 1
    assert negative_metrics["slot_op_global_gain_reject_sum"] == -2.0
    assert negative_metrics["slot_op_global_gain_max"] == -2.0


def test_slot_op_probe_records_best_total_and_communication_gain(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_BEST_GAIN", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_CANDIDATES", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3]], dtype=torch.long)
    candidates = [
        expert_swap_module._SlotOpCandidate("cover", 4, 2),
        expert_swap_module._SlotOpCandidate("cover", 5, 2),
    ]

    monkeypatch.setattr(manager, "_enumerate_slot_ops", lambda *_args, **_kwargs: list(candidates))
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)

    def _fake_layout_costs(_layer, layouts, *, reduce=True):
        del reduce
        layout_count = len(list(layouts))
        if manager.relibra_compute_cost_per_token == 0.0:
            return torch.tensor([50.0, 45.0, 55.0], dtype=torch.float32)[:layout_count]
        return torch.tensor([100.0, 80.0, 110.0], dtype=torch.float32)[:layout_count]

    monkeypatch.setattr(manager, "_slot_layout_costs", _fake_layout_costs)

    manager._probe_best_slot_cover_gain(layer)

    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_probe_layers"] == 1
    assert metrics["slot_op_probe_candidate_count"] == 1
    assert metrics["slot_op_probe_total_candidate_count"] == 2
    assert metrics["slot_op_probe_round_count"] == 1
    assert metrics["slot_op_probe_selected_ops"] == 1
    assert metrics["slot_op_probe_max_rounds"] == 1
    assert metrics["slot_op_probe_max_copy_groups"] == -2
    assert metrics["slot_op_probe_cost_scope"] == "local"
    assert metrics["slot_op_probe_positive_layers"] == 1
    assert metrics["slot_op_probe_best_gain_sum"] == 20.0
    assert metrics["slot_op_probe_best_gain_max"] == 20.0
    assert metrics["slot_op_probe_best_comm_gain_sum"] == 5.0
    assert metrics["slot_op_probe_best_comm_gain_max"] == 5.0
    assert metrics["slot_op_probe_current_comm_cost_sum"] == 50.0
    assert manager.relibra_compute_cost_per_token == 1.0


def test_slot_op_probe_can_simulate_larger_copy_group_budget(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_BEST_GAIN", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_CANDIDATES", 2)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_ROUNDS", 2)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_COPY_GROUPS", 2)
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 2]], dtype=torch.long)

    def _enumerate(_layer, layout):
        if int(layout[2].item()) < 0:
            return [expert_swap_module._SlotOpCandidate("cover", 4, 2)]
        if int(layout[5].item()) < 0:
            return [expert_swap_module._SlotOpCandidate("cover", 3, 5)]
        return []

    monkeypatch.setattr(manager, "_enumerate_slot_ops", _enumerate)
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)

    def _fake_layout_costs(_layer, layouts, *, reduce=True):
        del reduce
        costs = []
        for candidate_layout in layouts:
            group_count = manager._redundant_copy_group_count_for_layout(layer, candidate_layout)
            costs.append(100.0 - 20.0 * group_count)
        return torch.tensor(costs, dtype=torch.float32)

    monkeypatch.setattr(manager, "_slot_layout_costs", _fake_layout_costs)

    manager._probe_best_slot_cover_gain(layer)

    assert len(layer.redundant_copy_groups()) == 0
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_probe_layers"] == 1
    assert metrics["slot_op_probe_candidate_count"] == 2
    assert metrics["slot_op_probe_total_candidate_count"] == 2
    assert metrics["slot_op_probe_round_count"] == 2
    assert metrics["slot_op_probe_selected_ops"] == 2
    assert metrics["slot_op_probe_max_rounds"] == 2
    assert metrics["slot_op_probe_max_copy_groups"] == 2
    assert metrics["slot_op_probe_best_gain_sum"] == 40.0
    assert metrics["slot_op_probe_best_comm_gain_sum"] == 40.0
    assert metrics["slot_op_probe_current_comm_cost_sum"] == 100.0


def test_slot_op_probe_budget_limits_recorded_layers_per_step(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_BEST_GAIN", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_CANDIDATES", 1)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    for idx in range(2):
        module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
        manager.register_layer(f"layers.{idx}.mlp.experts", module)
        layer = manager.layers[f"layers.{idx}.mlp.experts"]
        layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3]], dtype=torch.long)

    monkeypatch.setattr(
        manager,
        "_enumerate_slot_ops",
        lambda *_args, **_kwargs: [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)
    monkeypatch.setattr(
        manager,
        "_slot_layout_costs",
        lambda _layer, layouts, *, reduce=True: torch.tensor([100.0, 80.0], dtype=torch.float32)[: len(list(layouts))],
    )

    manager._probe_best_slot_cover_gain(manager.layers["layers.0.mlp.experts"], step=7)
    manager._probe_best_slot_cover_gain(manager.layers["layers.1.mlp.experts"], step=7)
    manager._probe_best_slot_cover_gain(manager.layers["layers.1.mlp.experts"], step=8)

    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_probe_layers"] == 2
    assert metrics["slot_op_probe_max_layers_per_step"] == 1


def test_duplicate_free_slot_selector_uses_best_replayed_cost(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DUPFREE_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_DUPFREE_SLOT_OP_MAX_CANDIDATES", 2)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN_RATIO", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3]], dtype=torch.long)
    first = expert_swap_module._SlotOpCandidate("cover", 4, 2)
    second = expert_swap_module._SlotOpCandidate("cover", 3, 5)

    monkeypatch.setattr(manager, "_enumerate_slot_ops", lambda *_args, **_kwargs: [first, second])
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)

    def _fake_layout_costs(_layer, layouts, *, reduce=True):
        assert reduce is True
        return torch.tensor([100.0, 95.0, 80.0], dtype=torch.float32)[: len(list(layouts))]

    monkeypatch.setattr(manager, "_slot_layout_costs", _fake_layout_costs)

    def _unexpected_fast_selector(_layer):
        raise AssertionError("duplicate-free selector should run before fast selector")

    monkeypatch.setattr(manager, "_select_fast_slot_ops", _unexpected_fast_selector)

    assert manager._select_layer_slot_ops(layer) == [second]
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_global_gain_checks"] == 1
    assert metrics["slot_op_global_gain_accepts"] == 1
    assert metrics["slot_op_global_gain_accept_sum"] == 20.0
    assert metrics["slot_op_dupfree_layers"] == 1
    assert metrics["slot_op_dupfree_round_count"] == 1
    assert metrics["slot_op_dupfree_layers_with_accept"] == 1
    assert metrics["slot_op_dupfree_candidate_count"] == 2
    assert metrics["slot_op_dupfree_total_candidate_count"] == 2
    assert metrics["slot_op_dupfree_max_candidates"] == 2
    assert metrics["slot_op_dupfree_accepts"] == 1
    assert metrics["slot_op_dupfree_rejects"] == 0
    assert metrics["slot_op_dupfree_best_gain_sum"] == 20.0
    assert metrics["slot_op_dupfree_best_gain_max"] == 20.0
    assert metrics["slot_op_dupfree_current_cost_sum"] == 100.0


def test_duplicate_free_slot_selector_counts_layer_once_across_rounds(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DUPFREE_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_DUPFREE_SLOT_OP_MAX_CANDIDATES", 1)
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 2)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN_RATIO", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=2,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 2]], dtype=torch.long)
    first = expert_swap_module._SlotOpCandidate("cover", 4, 2)
    second = expert_swap_module._SlotOpCandidate("cover", 3, 5)

    def _enumerate(_layer, layout):
        if int(layout[2].item()) < 0:
            return [first]
        if int(layout[5].item()) < 0:
            return [second]
        return []

    monkeypatch.setattr(manager, "_enumerate_slot_ops", _enumerate)
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)

    def _fake_layout_costs(_layer, layouts, *, reduce=True):
        assert reduce is True
        costs = []
        for candidate_layout in layouts:
            group_count = manager._redundant_copy_group_count_for_layout(layer, candidate_layout)
            costs.append(100.0 - 20.0 * group_count)
        return torch.tensor(costs, dtype=torch.float32)

    monkeypatch.setattr(manager, "_slot_layout_costs", _fake_layout_costs)

    assert manager._select_layer_slot_ops(layer) == [first, second]
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_global_gain_checks"] == 2
    assert metrics["slot_op_global_gain_accepts"] == 2
    assert metrics["slot_op_global_gain_accept_sum"] == 40.0
    assert metrics["slot_op_dupfree_layers"] == 1
    assert metrics["slot_op_dupfree_round_count"] == 2
    assert metrics["slot_op_dupfree_layers_with_accept"] == 1
    assert metrics["slot_op_dupfree_candidate_count"] == 2
    assert metrics["slot_op_dupfree_total_candidate_count"] == 2
    assert metrics["slot_op_dupfree_accepts"] == 2
    assert metrics["slot_op_dupfree_rejects"] == 0
    assert metrics["slot_op_dupfree_best_gain_sum"] == 40.0
    assert metrics["slot_op_dupfree_best_gain_max"] == 20.0
    assert metrics["slot_op_dupfree_current_cost_sum"] == 180.0


def test_duplicate_free_slot_selector_respects_candidate_cap(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DUPFREE_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_DUPFREE_SLOT_OP_MAX_CANDIDATES", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3]], dtype=torch.long)
    first = expert_swap_module._SlotOpCandidate("cover", 4, 2)
    second = expert_swap_module._SlotOpCandidate("cover", 3, 5)

    monkeypatch.setattr(manager, "_enumerate_slot_ops", lambda *_args, **_kwargs: [first, second])
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)

    def _fake_layout_costs(_layer, layouts, *, reduce=True):
        assert reduce is True
        return torch.tensor([100.0, 95.0], dtype=torch.float32)[: len(list(layouts))]

    monkeypatch.setattr(manager, "_slot_layout_costs", _fake_layout_costs)

    assert manager._select_layer_slot_ops(layer) == [first]
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_global_gain_accept_sum"] == 5.0
    assert metrics["slot_op_dupfree_layers"] == 1
    assert metrics["slot_op_dupfree_round_count"] == 1
    assert metrics["slot_op_dupfree_layers_with_accept"] == 1
    assert metrics["slot_op_dupfree_candidate_count"] == 1
    assert metrics["slot_op_dupfree_total_candidate_count"] == 2
    assert metrics["slot_op_dupfree_max_candidates"] == 1
    assert metrics["slot_op_dupfree_accepts"] == 1


def test_duplicate_free_slot_selector_rejects_below_gain_threshold(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_DUPFREE_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_DUPFREE_SLOT_OP_MAX_CANDIDATES", 2)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN", 25.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_GLOBAL_GAIN_RATIO", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
        relibra_compute_cost_per_token=1.0,
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[0, 3], [1, 3]], dtype=torch.long)
    candidate = expert_swap_module._SlotOpCandidate("cover", 4, 2)

    monkeypatch.setattr(manager, "_enumerate_slot_ops", lambda *_args, **_kwargs: [candidate])
    monkeypatch.setattr(manager, "_prioritize_slot_ops", lambda _layer, _layout, ops: ops)
    monkeypatch.setattr(
        manager,
        "_slot_layout_costs",
        lambda _layer, layouts, *, reduce=True: torch.tensor([100.0, 80.0], dtype=torch.float32)[: len(list(layouts))],
    )

    assert manager._select_layer_slot_ops(layer) == []
    metrics = manager.consume_slot_op_metrics()
    assert metrics["slot_op_global_gain_checks"] == 1
    assert metrics["slot_op_global_gain_rejects"] == 1
    assert metrics["slot_op_global_gain_reject_sum"] == 20.0
    assert metrics["slot_op_min_global_gain"] == 25.0
    assert metrics["slot_op_dupfree_layers"] == 1
    assert metrics["slot_op_dupfree_round_count"] == 1
    assert metrics["slot_op_dupfree_layers_with_accept"] == 0
    assert metrics["slot_op_dupfree_accepts"] == 0
    assert metrics["slot_op_dupfree_rejects"] == 1
    assert metrics["slot_op_dupfree_best_gain_sum"] == 20.0


def test_fast_slot_cover_candidate_payload_uses_device_static_cache(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    payload = manager._local_slot_cover_candidate_payload(layer, layer.slot_to_logical, use_static_cache=True)

    assert payload[0].item() > 0.0
    assert int(payload[1].item()) == 4
    assert int(payload[2].item()) == 4
    assert int(payload[3].item()) == 2
    assert int(payload[4].item()) == 3
    assert layer._device_local_slot_cover_static_cache

    layer.invalidate_cache()
    assert not layer._device_local_slot_cover_static_cache


def test_fast_slot_selector_skips_global_verifier_by_default(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    def _unexpected_verifier(*_args, **_kwargs):
        raise AssertionError("fast slot selector should not run the global verifier by default")

    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", _unexpected_verifier)

    assert manager._select_fast_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 4, 2)]


def test_slot_selector_stops_at_redundant_copy_group_budget(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=3,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    layer.latest_selected_experts = torch.tensor([[3, 3], [0, 0]], dtype=torch.long)

    assert manager._select_layer_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 4, 2)]

    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    assert manager._select_layer_slot_ops(layer) == []


def test_fast_slot_selector_retargets_saturated_copy_when_new_demand_is_hot(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR", 1.25)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=3,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    layer.latest_selected_experts = torch.tensor([[2, 2], [2, 2], [2, 3]], dtype=torch.long)
    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", lambda *_args, **_kwargs: True)

    assert manager._select_fast_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 3, 2)]

    committed = manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 3, 2)],
    )
    assert committed
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 2, 2, 3, -1], dtype=torch.long))


def test_fast_slot_selector_keeps_saturated_copy_when_retarget_gain_is_weak(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR", 1.25)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=3,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    layer.latest_selected_experts = torch.tensor([[2, 2], [3, 3], [3, 3]], dtype=torch.long)

    assert manager._select_fast_slot_ops(layer) == []
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long))


def test_fast_slot_selector_verifies_retarget_global_gain_by_default(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=3,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    layer.latest_selected_experts = torch.tensor([[2, 2], [2, 2], [2, 3]], dtype=torch.long)

    calls = 0

    def _reject_retarget(_layer, _layout, _op):
        nonlocal calls
        calls += 1
        return False

    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", _reject_retarget)

    assert manager._select_fast_slot_ops(layer) == []
    assert calls == 1
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long))


def test_slot_selector_leaves_saturated_layout_unchanged_when_fast_selector_is_disabled(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=3,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    layer.latest_selected_experts = torch.tensor([[2, 2], [2, 2], [2, 3]], dtype=torch.long)

    assert manager._select_layer_slot_ops(layer) == []
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long))


def test_layer_slot_op_retargets_when_copy_group_budget_is_exhausted(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR", 1.25)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])
    monkeypatch.setattr(manager, "_slot_op_has_positive_global_gain", lambda *_args, **_kwargs: True)

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[2, 2], [2, 2], [2, 3]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert "COVER(3->2)" in result
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 2, 2, 3, -1], dtype=torch.long))


def test_layer_slot_op_uses_staged_relibra_routing_once(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    actual_selected = torch.tensor([[0, 0], [0, 0]], dtype=torch.long)
    planned_selected = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    assert manager.stage_relibra_layer_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=planned_selected,
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=actual_selected,
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert "COVER(4->2)" in result
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 3, 2, 3, -1], dtype=torch.long))
    torch.testing.assert_close(layer.latest_selected_experts, actual_selected)
    assert layer.relibra_planned_selected_experts is None

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=actual_selected,
        hidden_size=2,
        bytes_per_element=2,
        step=2,
    )

    assert result == "none"


def test_layer_slot_op_discards_stale_staged_relibra_routing(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    assert manager.stage_relibra_layer_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[3, 3], [0, 3]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[0, 0], [0, 0]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=2,
    )

    assert result == "none"
    assert layer.relibra_planned_selected_experts is None
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, -1, 2, 3, -1], dtype=torch.long))


def test_layer_slot_op_clears_staged_relibra_routing_on_skipped_interval():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=2,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    assert manager.stage_relibra_layer_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[3, 3], [0, 3]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[0, 0], [0, 0]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert layer.relibra_planned_selected_experts is None


def test_layer_slot_op_discards_mismatched_staged_relibra_routing(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 0.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    initial_layout = layer.slot_to_logical.clone()

    assert manager.stage_relibra_layer_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[3, 3], [0, 3]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[0, 0]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert result == "none"
    torch.testing.assert_close(layer.slot_to_logical, initial_layout)
    assert layer.relibra_planned_selected_experts is None


def test_layer_slot_op_skips_commit_when_gradients_are_accumulated(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_USE_FAST_SLOT_OP_SELECTOR", True)
    monkeypatch.setattr(expert_swap_module, "_VERIFY_FAST_SLOT_OP_SELECTOR", False)
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 4.0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    initial_layout = layer.slot_to_logical.clone()
    selected_experts = torch.tensor([[3, 3], [0, 3]], dtype=torch.long)

    layer.latest_selected_experts = selected_experts
    assert manager._select_layer_slot_ops(layer) == [expert_swap_module._SlotOpCandidate("cover", 4, 2)]
    module.gate_up_proj.grad = torch.ones_like(module.gate_up_proj)

    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=selected_experts,
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert result == "none"
    torch.testing.assert_close(layer.slot_to_logical, initial_layout)


def test_layer_slot_op_skips_search_when_copy_group_budget_is_exhausted(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER", 1)
    monkeypatch.setattr(expert_swap_module, "_USE_REDUNDANT_SLOT_RETARGET", False)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])

    def _unexpected_selector(_layer, *, step=None):
        del step
        raise AssertionError("budget-exhausted layer should not search slot ops")

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _unexpected_selector)
    result = manager.maybe_swap_layer_on_routing(
        layer_key="layers.0.mlp.experts",
        selected_experts=torch.tensor([[3, 3]], dtype=torch.long),
        hidden_size=2,
        bytes_per_element=2,
        step=1,
    )

    assert result == "none"
    assert layer.slot_op_miss_cooldown_remaining == 0


def test_layer_slot_op_noop_decision_arms_short_cooldown(monkeypatch):
    assert expert_swap_module._SLOT_OP_MISS_COOLDOWN_FORWARDS == 1
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    calls = 0

    def _empty_selector(_layer, *, step=None):
        del step
        nonlocal calls
        calls += 1
        return []

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _empty_selector)
    selected = torch.tensor([[0, 0]], dtype=torch.long)

    for step in (1, 2):
        assert (
            manager.maybe_swap_layer_on_routing(
                layer_key="layers.0.mlp.experts",
                selected_experts=selected,
                hidden_size=2,
                bytes_per_element=2,
                step=step,
            )
            == "none"
        )

    assert calls == 1
    assert layer.slot_op_miss_cooldown_remaining == 0

    assert (
        manager.maybe_swap_layer_on_routing(
            layer_key="layers.0.mlp.experts",
            selected_experts=selected,
            hidden_size=2,
            bytes_per_element=2,
            step=3,
        )
        == "none"
    )
    assert calls == 2


def test_layer_slot_op_noop_decision_can_disable_cooldown(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MISS_COOLDOWN_FORWARDS", 0)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    calls = 0

    def _empty_selector(_layer, *, step=None):
        del step
        nonlocal calls
        calls += 1
        return []

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _empty_selector)
    selected = torch.tensor([[0, 0]], dtype=torch.long)

    for step in (1, 2):
        assert (
            manager.maybe_swap_layer_on_routing(
                layer_key="layers.0.mlp.experts",
                selected_experts=selected,
                hidden_size=2,
                bytes_per_element=2,
                step=step,
            )
            == "none"
        )

    assert calls == 2


def test_layer_slot_op_success_decision_can_arm_cooldown(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_SUCCESS_COOLDOWN_FORWARDS", 2)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    calls = 0

    def _cover_once(_layer, *, step=None):
        del step
        nonlocal calls
        calls += 1
        return [expert_swap_module._SlotOpCandidate("cover", 4, 2)]

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _cover_once)
    selected = torch.tensor([[3, 3]], dtype=torch.long)

    assert (
        manager.maybe_swap_layer_on_routing(
            layer_key="layers.0.mlp.experts",
            selected_experts=selected,
            hidden_size=2,
            bytes_per_element=2,
            step=1,
        )
        != "none"
    )
    assert calls == 1
    assert layer.slot_op_miss_cooldown_remaining == 2

    for step, expected_remaining in ((2, 1), (3, 0)):
        assert (
            manager.maybe_swap_layer_on_routing(
                layer_key="layers.0.mlp.experts",
                selected_experts=selected,
                hidden_size=2,
                bytes_per_element=2,
                step=step,
            )
            == "none"
        )
        assert layer.slot_op_miss_cooldown_remaining == expected_remaining
    assert calls == 1


def test_layer_slot_op_commit_budget_limits_layer_mode_search(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    for idx in range(2):
        module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
        manager.register_layer(f"layers.{idx}.mlp.experts", module)
    calls: list[str] = []

    def _cover_once(layer, *, step=None):
        del step
        calls.append(layer.key)
        return [expert_swap_module._SlotOpCandidate("cover", 4, 2)]

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _cover_once)
    selected = torch.tensor([[3, 3]], dtype=torch.long)

    assert (
        manager.maybe_swap_layer_on_routing(
            layer_key="layers.0.mlp.experts",
            selected_experts=selected,
            hidden_size=2,
            bytes_per_element=2,
            step=1,
        )
        != "none"
    )
    assert (
        manager.maybe_swap_layer_on_routing(
            layer_key="layers.1.mlp.experts",
            selected_experts=selected,
            hidden_size=2,
            bytes_per_element=2,
            step=1,
        )
        == "none"
    )
    assert calls == ["layers.0.mlp.experts"]


def test_step_slot_op_commit_budget_limits_selection(monkeypatch):
    monkeypatch.setattr(expert_swap_module, "_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP", 1)
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    for idx in range(2):
        module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
        manager.register_layer(f"layers.{idx}.mlp.experts", module)
        layer = manager.layers[f"layers.{idx}.mlp.experts"]
        layer.latest_selected_experts = torch.tensor([[3, 3]], dtype=torch.long)
        layer.latest_hidden_size = 2
        layer.latest_bytes_per_element = 2
    calls: list[str] = []

    def _cover_once(layer, *, step=None):
        del step
        calls.append(layer.key)
        return [expert_swap_module._SlotOpCandidate("cover", 4, 2)]

    monkeypatch.setattr(manager, "_select_layer_slot_ops", _cover_once)

    result = manager.maybe_swap(1)

    assert result.startswith("layers.0.mlp.experts:COVER")
    assert calls == ["layers.0.mlp.experts"]

    assert manager.maybe_swap(1) == "none"
    assert calls == ["layers.0.mlp.experts"]


def test_redundant_slot_padding_is_scoped_to_ep_expert_params():
    tensor_shape = torch.Size((128, 2048, 768))
    target_shape = torch.Size((9, 2048, 768))
    name = "model.layers.0.mlp.experts.down_proj"

    assert plan_allows_slot_padding("ep", name, tensor_shape, target_shape, para_size=16)
    assert loader_allows_slot_padding("ep", name, tensor_shape, target_shape, para_size=16)
    assert not plan_allows_slot_padding("tp", name, tensor_shape, target_shape, para_size=16)
    assert not loader_allows_slot_padding("tp", name, tensor_shape, target_shape, para_size=16)
    assert not plan_allows_slot_padding("ep", "model.embed_tokens.weight", torch.Size((128, 2048)), (9, 2048), 16)
    assert not loader_allows_slot_padding("ep", "model.embed_tokens.weight", torch.Size((128, 2048)), target_shape, 16)


def test_redundant_slot_padding_takes_precedence_over_generic_slice(monkeypatch):
    class _FakeParallelState:
        extra_parallel_sizes = {"ep": 16}

        @staticmethod
        def extra_parallel_enabled(_name):
            return True

        @staticmethod
        def extra_parallel_rank(_name):
            return 3

    monkeypatch.setattr("veomni.distributed.parallel_state.get_parallel_state", lambda: _FakeParallelState())
    plan = ParallelPlan({"ep": {"*.mlp.experts.gate_up_proj": Shard(0)}})
    tensor = torch.arange(128 * 2, dtype=torch.float32).view(128, 2)
    sliced = plan._slice_shard_tensor(
        tensor,
        "model.layers.0.mlp.experts.gate_up_proj",
        (16, 2),
        "ep",
    )

    assert tuple(sliced.shape) == (16, 2)
    torch.testing.assert_close(sliced[:8], tensor[24:32])
    torch.testing.assert_close(sliced[8:], torch.zeros((8, 2)))


def _slot_op_prioritize_uses_global_counts_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    expert_swap_module._MAX_SLOT_OP_CANDIDATES = 1
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=dist.group.WORLD,
        ep_size=world_size,
        ep_rank=rank,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=world_size, group_sizes=(world_size,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=rank * 2, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    layer.latest_selected_experts = torch.full((8,), 0 if rank == 0 else 3, dtype=torch.long)

    candidates = manager._enumerate_slot_ops(layer, layer.slot_to_logical)
    chosen = manager._prioritize_slot_ops(layer, layer.slot_to_logical, candidates)
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, chosen[0].format())

    assert len(set(gathered)) == 1


def test_slot_op_prioritize_uses_global_counts_for_consistent_truncation():
    torchrun(_slot_op_prioritize_uses_global_counts_worker, world_size=2, backend="gloo")


def _slot_op_skips_asymmetric_optimizer_state_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=dist.group.WORLD,
        ep_size=world_size,
        ep_rank=rank,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=world_size, group_sizes=(world_size,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=rank * 2, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    manager.bind_optimizer(optimizer)

    if rank == 1:
        for param in (module.gate_up_proj, module.down_proj):
            param.grad = torch.ones_like(param)
        optimizer.step()
        for param in (module.gate_up_proj, module.down_proj):
            param.grad = None

    entries = manager._slot_op_cover_entries(manager.layers["layers.0.mlp.experts"], src_slot=4, dst_slot=2)

    assert len(entries) == 2
    assert entries[0].tensor is module.gate_up_proj
    assert entries[1].tensor is module.down_proj


def test_slot_op_skips_asymmetric_optimizer_state_payloads():
    torchrun(_slot_op_skips_asymmetric_optimizer_state_worker, world_size=2, backend="gloo")


def _redundant_slot_cover_without_optimizer_state_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            hierarchy_group_sizes=[world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    local_start = rank * base_local_experts
    module = _FakeExperts(num_experts, local_start, slot_capacity, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    manager.bind_optimizer(optimizer)

    assert module.gate_up_proj not in optimizer.state
    assert module.down_proj not in optimizer.state
    manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )
    assert module.gate_up_proj not in optimizer.state
    assert module.down_proj not in optimizer.state


def test_redundant_slot_cover_does_not_initialize_optimizer_state():
    torchrun(_redundant_slot_cover_without_optimizer_state_worker, world_size=2, backend="gloo")


def _redundant_slot_cover_and_grad_sync_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    local_start = rank * base_local_experts
    module = _FakeExperts(num_experts, local_start, slot_capacity, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    manager.bind_optimizer(optimizer)
    for param in (module.gate_up_proj, module.down_proj):
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()
    module.reset_values(local_start)
    for param in (module.gate_up_proj, module.down_proj):
        opt_state = optimizer.state[param]
        opt_state["exp_avg"].copy_(param.detach() + 1000)
        opt_state["exp_avg_sq"].copy_(param.detach() + 2000)
        param.grad = param.detach().clone() + 3000

    committed = manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )
    assert committed == ["layers.0.mlp.experts:COVER(4->2)[1:1,0:2]"]
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.slot_to_logical is not None
    torch.testing.assert_close(layer.slot_to_logical, torch.tensor([0, 1, 3, 2, 3, -1]))

    if rank == 0:
        torch.testing.assert_close(module.gate_up_proj[:, 0, 0], torch.tensor([1.0, 2.0, 4.0]))
        torch.testing.assert_close(module.down_proj[:, 0, 0], torch.tensor([101.0, 102.0, 104.0]))
        torch.testing.assert_close(
            optimizer.state[module.gate_up_proj]["exp_avg"][:, 0, 0],
            torch.tensor([1001.0, 1002.0, 1004.0]),
        )
        torch.testing.assert_close(module.gate_up_proj.grad[:, 0, 0], torch.tensor([3001.0, 3002.0, 3004.0]))

    hidden = torch.randn(4, hidden_size, dtype=torch.double)
    selected_experts = torch.tensor([[3, 0], [0, 3], [1, 2], [2, 1]], dtype=torch.long)
    routing_weights = torch.full((4, 2), 0.5, dtype=torch.double)
    full_weight = torch.stack(
        [
            torch.full((hidden_size, hidden_size), float(expert + 1), dtype=torch.double)
            for expert in range(num_experts)
        ]
    )
    permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    assert len(tokens_per_local_expert) == slot_capacity
    expert_outputs = _apply_local_linear_experts(
        permuted_tokens,
        tokens_per_local_expert,
        module.gate_up_proj.detach().to(torch.double),
    )
    output = rank_dedup_combine(expert_outputs, ctx)
    baseline_output = _eager_linear_moe(hidden, selected_experts, routing_weights, full_weight)
    torch.testing.assert_close(output, baseline_output)

    module.gate_up_proj.grad.zero_()
    module.down_proj.grad.zero_()
    if rank == 0:
        module.gate_up_proj.grad[2].fill_(10.0)
        module.down_proj.grad[2].fill_(20.0)
    else:
        module.gate_up_proj.grad[1].fill_(2.0)
        module.down_proj.grad[1].fill_(3.0)
    original_send = dist.send
    original_recv = dist.recv
    original_batch_isend_irecv = dist.batch_isend_irecv
    original_batched_grad_sync = expert_swap_module._USE_BATCHED_REDUNDANT_GRAD_SYNC
    send_call_count = 0
    recv_call_count = 0
    batch_call_count = 0
    batch_op_counts = []

    def _count_send(*args, **kwargs):
        nonlocal send_call_count
        send_call_count += 1
        return original_send(*args, **kwargs)

    def _count_recv(*args, **kwargs):
        nonlocal recv_call_count
        recv_call_count += 1
        return original_recv(*args, **kwargs)

    def _count_batch_isend_irecv(ops):
        nonlocal batch_call_count
        batch_call_count += 1
        batch_op_counts.append(len(ops))
        return original_batch_isend_irecv(ops)

    dist.send = _count_send
    dist.recv = _count_recv
    dist.batch_isend_irecv = _count_batch_isend_irecv
    expert_swap_module._USE_BATCHED_REDUNDANT_GRAD_SYNC = True
    try:
        manager.sync_redundant_gradients()
    finally:
        dist.send = original_send
        dist.recv = original_recv
        dist.batch_isend_irecv = original_batch_isend_irecv
        expert_swap_module._USE_BATCHED_REDUNDANT_GRAD_SYNC = original_batched_grad_sync

    assert send_call_count == 0
    assert recv_call_count == 0
    assert batch_call_count == 2
    assert batch_op_counts == [1, 1]

    if rank == 0:
        torch.testing.assert_close(module.gate_up_proj.grad[2], torch.full_like(module.gate_up_proj.grad[2], 12.0))
        torch.testing.assert_close(module.down_proj.grad[2], torch.full_like(module.down_proj.grad[2], 23.0))
    else:
        torch.testing.assert_close(module.gate_up_proj.grad[1], torch.full_like(module.gate_up_proj.grad[1], 12.0))
        torch.testing.assert_close(module.down_proj.grad[1], torch.full_like(module.down_proj.grad[1], 23.0))


def test_redundant_slot_cover_preserves_semantics_and_syncs_copy_gradients():
    torchrun(_redundant_slot_cover_and_grad_sync_worker, world_size=2, backend="gloo")


def _redundant_slot_cover_backward_matches_logical_expert_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    module = _FakeExperts(
        num_experts,
        local_start=rank * base_local_experts,
        local_experts=slot_capacity,
        hidden_size=hidden_size,
    ).double()
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 4, 2)])

    hidden = torch.randn(5, hidden_size, dtype=torch.double, requires_grad=True)
    selected_experts = torch.tensor([[3, 0], [0, 3], [1, 2], [2, 1], [3, 1]], dtype=torch.long)
    routing_weights = torch.full((5, 2), 0.5, dtype=torch.double)

    permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    expert_outputs = _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, module.gate_up_proj)
    output = rank_dedup_combine(expert_outputs, ctx)
    output.square().sum().backward()
    manager.sync_redundant_gradients()

    baseline_hidden = hidden.detach().clone().requires_grad_(True)
    full_weight = torch.stack(
        [
            torch.full((hidden_size, hidden_size), float(expert + 1), dtype=torch.double)
            for expert in range(num_experts)
        ]
    ).requires_grad_(True)
    baseline_output = _eager_linear_moe(baseline_hidden, selected_experts, routing_weights, full_weight)
    baseline_output.square().sum().backward()
    dist.all_reduce(full_weight.grad, op=dist.ReduceOp.SUM)

    torch.testing.assert_close(output, baseline_output)
    torch.testing.assert_close(hidden.grad, baseline_hidden.grad)

    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.canonical_physical_slots is not None
    for logical_expert in range(num_experts):
        canonical_slot = int(layer.canonical_physical_slots[logical_expert].item())
        owner_rank, local_slot = divmod(canonical_slot, slot_capacity)
        if rank == owner_rank:
            torch.testing.assert_close(
                module.gate_up_proj.grad[local_slot],
                full_weight.grad[logical_expert],
                atol=1e-6,
                rtol=1e-6,
            )
    if rank == 0:
        torch.testing.assert_close(module.gate_up_proj.grad[2], full_weight.grad[3], atol=1e-6, rtol=1e-6)


def test_redundant_slot_cover_backward_matches_logical_expert():
    torchrun(_redundant_slot_cover_backward_matches_logical_expert_worker, world_size=2, backend="gloo")


def _redundant_slot_cover_hierarchical_backward_matches_logical_expert_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 8
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    module = _FakeExperts(
        num_experts,
        local_start=rank * base_local_experts,
        local_experts=slot_capacity,
        hidden_size=hidden_size,
    ).double()
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    manager._commit_layer_slot_ops("layers.0.mlp.experts", [expert_swap_module._SlotOpCandidate("cover", 7, 2)])

    hidden = torch.randn(6, hidden_size, dtype=torch.double, requires_grad=True)
    selected_experts = torch.tensor([[5, 0], [0, 5], [1, 6], [2, 7], [5, 1], [3, 4]], dtype=torch.long)
    routing_weights = torch.full((6, 2), 0.5, dtype=torch.double)

    permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    assert ctx.mode == "hierarchical"
    expert_outputs = _apply_local_linear_experts(permuted_tokens, tokens_per_local_expert, module.gate_up_proj)
    output = rank_dedup_combine(expert_outputs, ctx)
    output.square().sum().backward()
    manager.sync_redundant_gradients()

    baseline_hidden = hidden.detach().clone().requires_grad_(True)
    full_weight = torch.stack(
        [
            torch.full((hidden_size, hidden_size), float(expert + 1), dtype=torch.double)
            for expert in range(num_experts)
        ]
    ).requires_grad_(True)
    baseline_output = _eager_linear_moe(baseline_hidden, selected_experts, routing_weights, full_weight)
    baseline_output.square().sum().backward()
    dist.all_reduce(full_weight.grad, op=dist.ReduceOp.SUM)

    torch.testing.assert_close(output, baseline_output)
    torch.testing.assert_close(hidden.grad, baseline_hidden.grad)

    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.canonical_physical_slots is not None
    for logical_expert in range(num_experts):
        canonical_slot = int(layer.canonical_physical_slots[logical_expert].item())
        owner_rank, local_slot = divmod(canonical_slot, slot_capacity)
        if rank == owner_rank:
            torch.testing.assert_close(
                module.gate_up_proj.grad[local_slot],
                full_weight.grad[logical_expert],
                atol=1e-6,
                rtol=1e-6,
            )
    if rank == 0:
        torch.testing.assert_close(module.gate_up_proj.grad[2], full_weight.grad[5], atol=1e-6, rtol=1e-6)


def test_redundant_slot_cover_hierarchical_backward_matches_logical_expert():
    torchrun(_redundant_slot_cover_hierarchical_backward_matches_logical_expert_worker, world_size=4, backend="gloo")


def _redundant_slot_cover_optimizer_step_keeps_copies_equal_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    local_start = rank * base_local_experts
    module = _FakeExperts(num_experts, local_start, slot_capacity, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    manager.bind_optimizer(optimizer)

    committed = manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )
    assert committed == ["layers.0.mlp.experts:COVER(4->2)[1:1,0:2]"]

    module.gate_up_proj.grad = torch.zeros_like(module.gate_up_proj)
    module.down_proj.grad = torch.zeros_like(module.down_proj)
    if rank == 0:
        module.gate_up_proj.grad[2].fill_(7.0)
        module.down_proj.grad[2].fill_(11.0)
    else:
        module.gate_up_proj.grad[1].fill_(13.0)
        module.down_proj.grad[1].fill_(17.0)

    manager.sync_redundant_gradients()
    optimizer.step()

    copy_slot = 2 if rank == 0 else 1
    tensors_to_compare = (
        module.gate_up_proj.detach()[copy_slot].clone(),
        module.down_proj.detach()[copy_slot].clone(),
        optimizer.state[module.gate_up_proj]["exp_avg"][copy_slot].detach().clone(),
        optimizer.state[module.gate_up_proj]["exp_avg_sq"][copy_slot].detach().clone(),
        optimizer.state[module.down_proj]["exp_avg"][copy_slot].detach().clone(),
        optimizer.state[module.down_proj]["exp_avg_sq"][copy_slot].detach().clone(),
    )
    for local_tensor in tensors_to_compare:
        gathered = [torch.empty_like(local_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, local_tensor)
        torch.testing.assert_close(gathered[0], gathered[1])


def test_redundant_slot_cover_optimizer_step_keeps_copies_equal():
    torchrun(_redundant_slot_cover_optimizer_step_keeps_copies_equal_worker, world_size=2, backend="gloo")


def _redundant_slot_sync_materializes_missing_copy_grad_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[world_size],
            redundant_slot_increment_per_device=1,
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    base_local_experts = num_experts // world_size
    slot_capacity = base_local_experts + 1
    local_start = rank * base_local_experts
    module = _FakeExperts(num_experts, local_start, slot_capacity, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    manager._commit_layer_slot_ops(
        "layers.0.mlp.experts",
        [expert_swap_module._SlotOpCandidate("cover", 4, 2)],
    )

    if rank == 0:
        module.gate_up_proj.grad = torch.zeros_like(module.gate_up_proj)
        module.gate_up_proj.grad[2].fill_(5.0)
    else:
        module.gate_up_proj.grad = None
    module.down_proj.grad = None

    manager.sync_redundant_gradients()

    copy_slot = 2 if rank == 0 else 1
    assert module.gate_up_proj.grad is not None
    assert module.down_proj.grad is not None
    torch.testing.assert_close(
        module.gate_up_proj.grad[copy_slot], torch.full_like(module.gate_up_proj[copy_slot], 5.0)
    )
    torch.testing.assert_close(module.down_proj.grad[copy_slot], torch.zeros_like(module.down_proj[copy_slot]))


def test_redundant_slot_sync_materializes_missing_copy_grad():
    torchrun(_redundant_slot_sync_materializes_missing_copy_grad_worker, world_size=2, backend="gloo")


def test_redundant_slot_sync_zeros_only_accumulated_inactive_slot_gradients():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=2,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=1,
        redundant_slot_increment_per_device=1,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=2, group_sizes=(2,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    module = _FakeExperts(num_experts=4, local_start=0, local_experts=3, hidden_size=2)
    manager.register_layer("layers.0.mlp.experts", module)
    manager.record_local_expert_token_counts("layers.0.mlp.experts", torch.tensor([0, 1, 0]))
    manager.record_local_expert_token_counts("layers.0.mlp.experts", torch.tensor([2, 0, 0]))
    module.gate_up_proj.grad = torch.full_like(module.gate_up_proj, 3.0)
    module.down_proj.grad = torch.full_like(module.down_proj, 5.0)

    manager.sync_redundant_gradients()

    torch.testing.assert_close(module.gate_up_proj.grad[0], torch.full_like(module.gate_up_proj.grad[0], 3.0))
    torch.testing.assert_close(module.gate_up_proj.grad[1], torch.full_like(module.gate_up_proj.grad[1], 3.0))
    torch.testing.assert_close(module.gate_up_proj.grad[2], torch.zeros_like(module.gate_up_proj.grad[2]))
    torch.testing.assert_close(module.down_proj.grad[0], torch.full_like(module.down_proj.grad[0], 5.0))
    torch.testing.assert_close(module.down_proj.grad[1], torch.full_like(module.down_proj.grad[1], 5.0))
    torch.testing.assert_close(module.down_proj.grad[2], torch.zeros_like(module.down_proj.grad[2]))
    assert manager.layers["layers.0.mlp.experts"].accumulated_tokens_per_local_expert is None


def test_expert_swap_pair_list_selection_uses_disjoint_pairs():
    manager = expert_swap_module.ExpertSwapManager(
        ep_group=None,
        ep_size=1,
        ep_rank=0,
        expert_swap_interval=1,
        expert_swap_max_pairs_per_layer=2,
        redundant_slot_increment_per_device=0,
        max_slot_op_search_rounds=1,
        smooth_max_gamma=10.0,
        hierarchy=Hierarchy(ep_size=1, group_sizes=(1,), source="test"),
        perf_model=HierMoEPerfModel.default(),
    )
    layer = type("Layer", (), {"key": "layers.0.mlp.experts"})()
    cost_tensor = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    current_costs = torch.tensor([10.0])
    pair_tensor = torch.tensor([[[0, 1], [1, 2], [2, 3], [4, 5]]], dtype=torch.long)

    pair_lists = manager._select_pair_lists_from_cost_tensors([layer], cost_tensor, current_costs, pair_tensor)

    assert pair_lists["layers.0.mlp.experts"] == [(0, 1), (2, 3)]


def _expert_swap_global_selector_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 8
    hidden_size = 4
    local_experts = num_experts // world_size
    module = _FakeExperts(num_experts, rank * local_experts, local_experts, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    routing_by_rank = [
        [[0, 1], [0, 2], [0, 3], [4, 5]],
        [[6, 7], [6, 5], [6, 4], [1, 2]],
        [[2, 3], [2, 4], [7, 0], [7, 1]],
        [[4, 5], [4, 6], [3, 0], [3, 1]],
    ]
    selected = torch.tensor(routing_by_rank[rank], dtype=torch.long)
    layer.latest_selected_experts = selected
    layer.latest_hidden_size = hidden_size
    layer.latest_bytes_per_element = 2

    pairs = manager._select_global_pairs([layer])
    placement = layer.logical_to_physical
    global_selected = torch.cat([torch.tensor(local_selected, dtype=torch.long) for local_selected in routing_by_rank])
    current_cost = expert_swap_module._estimate_mapping_cost(
        global_selected,
        placement,
        num_experts,
        hidden_size,
        2,
        manager.hierarchy,
        manager.perf_model,
        manager.smooth_max_gamma,
    )
    expected_cost = float("inf")
    expected_pair = None
    all_pairs = torch.triu_indices(num_experts, num_experts, offset=1).t()
    for lhs, rhs in all_pairs.tolist():
        swapped = placement.clone()
        swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
        candidate_cost = expert_swap_module._estimate_mapping_cost(
            global_selected,
            swapped,
            num_experts,
            hidden_size,
            2,
            manager.hierarchy,
            manager.perf_model,
            manager.smooth_max_gamma,
        )
        if candidate_cost < expected_cost:
            expected_cost = candidate_cost
            expected_pair = (lhs, rhs)
    if expected_cost >= current_cost:
        expected_pair = None
    assert pairs.get(layer.key) == expected_pair


def test_expert_swap_global_selector_uses_ep_max_cost():
    torchrun(_expert_swap_global_selector_worker, world_size=4, backend="gloo")


def _expert_swap_global_3d_selector_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, 4, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 16
    hidden_size = 4
    local_experts = num_experts // world_size
    module = _FakeExperts(num_experts, rank * local_experts, local_experts, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    layer = manager.layers["layers.0.mlp.experts"]

    routing_by_rank = [
        [[12, 15], [5, 0]],
        [[3, 11], [3, 7]],
        [[9, 3]],
        [[5, 2]],
        [[4, 7]],
        [[6, 8]],
        [[8, 12], [10, 1]],
        [[6, 7], [7, 14]],
    ]
    selected = torch.tensor(routing_by_rank[rank], dtype=torch.long)
    layer.latest_selected_experts = selected
    layer.latest_hidden_size = hidden_size
    layer.latest_bytes_per_element = 2

    pairs = manager._select_global_pairs([layer])
    placement = layer.logical_to_physical
    global_selected = torch.cat([torch.tensor(local_selected, dtype=torch.long) for local_selected in routing_by_rank])
    current_cost = expert_swap_module._estimate_mapping_cost(
        global_selected,
        placement,
        num_experts,
        hidden_size,
        2,
        manager.hierarchy,
        manager.perf_model,
        manager.smooth_max_gamma,
    )
    expected_cost = float("inf")
    expected_pair = None
    all_pairs = torch.triu_indices(num_experts, num_experts, offset=1).t()
    for lhs, rhs in all_pairs.tolist():
        swapped = placement.clone()
        swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
        candidate_cost = expert_swap_module._estimate_mapping_cost(
            global_selected,
            swapped,
            num_experts,
            hidden_size,
            2,
            manager.hierarchy,
            manager.perf_model,
            manager.smooth_max_gamma,
        )
        if candidate_cost < expected_cost:
            expected_cost = candidate_cost
            expected_pair = (lhs, rhs)
    if expected_cost >= current_cost:
        expected_pair = None
    assert pairs.get(layer.key) == expected_pair


def test_expert_swap_global_3d_selector_uses_ep_max_cost():
    torchrun(_expert_swap_global_3d_selector_worker, world_size=8, backend="gloo")


def _expert_swap_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    module = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    state.expert_swap_manager.register_layer("layers.0.mlp.experts", module)
    assert state.expert_swap_manager.get_layer_key_from_params(module.gate_up_proj) == "layers.0.mlp.experts"
    assert state.expert_swap_manager.get_layer_key_from_params(module.down_proj) == "layers.0.mlp.experts"
    identity_selected = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    assert (
        state.expert_swap_manager.map_logical_to_physical("layers.0.mlp.experts", identity_selected)
        is identity_selected
    )
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    state.expert_swap_manager.bind_optimizer(optimizer)

    for param in (module.gate_up_proj, module.down_proj):
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()
    module.reset_values(local_start)
    for param in (module.gate_up_proj, module.down_proj):
        opt_state = optimizer.state[param]
        opt_state["exp_avg"].copy_(param.detach() + 1000)
        opt_state["exp_avg_sq"].copy_(param.detach() + 2000)
    module.gate_up_proj.grad = module.gate_up_proj.detach().clone() + 3000
    module.down_proj.grad = module.down_proj.detach().clone() + 4000

    hidden = torch.randn(4, hidden_size, dtype=torch.double)
    selected_experts = torch.tensor([[0, 3], [3, 0], [1, 2], [2, 1]], dtype=torch.long)
    routing_weights = torch.full((4, 2), 0.5, dtype=torch.double)
    with pytest.raises(RuntimeError, match="registered layer_key"):
        rank_dedup_dispatch(
            hidden,
            selected_experts,
            routing_weights,
            num_experts,
            dist.group.WORLD,
        )

    full_weight = torch.stack(
        [
            torch.full((hidden_size, hidden_size), float(expert + 1), dtype=torch.double)
            for expert in range(num_experts)
        ]
    )
    before_tokens, before_ctx, before_counts = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    before_expert_outputs = _apply_local_linear_experts(
        before_tokens,
        before_counts,
        module.gate_up_proj.detach().to(torch.double),
    )
    before_output = rank_dedup_combine(before_expert_outputs, before_ctx)
    baseline_output = _eager_linear_moe(hidden, selected_experts, routing_weights, full_weight)
    torch.testing.assert_close(before_output, baseline_output)

    state.expert_swap_manager.swap_layer_pair("layers.0.mlp.experts", (0, 3))
    layer = state.expert_swap_manager.layers["layers.0.mlp.experts"]
    assert layer.logical_to_physical.tolist() == [3, 1, 2, 0]
    mapped_selected = state.expert_swap_manager.map_logical_to_physical("layers.0.mlp.experts", identity_selected)
    assert mapped_selected is not identity_selected
    torch.testing.assert_close(mapped_selected, torch.tensor([[3, 1], [2, 0]], dtype=torch.long))
    assert hiermoe_has_non_identity_placement()

    expected_gate_values = {0: [4.0, 2.0], 1: [3.0, 1.0]}[rank]
    expected_down_values = {0: [104.0, 102.0], 1: [103.0, 101.0]}[rank]
    torch.testing.assert_close(module.gate_up_proj[:, 0, 0], torch.tensor(expected_gate_values))
    torch.testing.assert_close(module.down_proj[:, 0, 0], torch.tensor(expected_down_values))
    torch.testing.assert_close(
        optimizer.state[module.gate_up_proj]["exp_avg"][:, 0, 0],
        torch.tensor([value + 1000 for value in expected_gate_values]),
    )
    torch.testing.assert_close(
        optimizer.state[module.down_proj]["exp_avg_sq"][:, 0, 0],
        torch.tensor([value + 2000 for value in expected_down_values]),
    )
    torch.testing.assert_close(
        module.gate_up_proj.grad[:, 0, 0],
        torch.tensor([value + 3000 for value in expected_gate_values]),
    )
    torch.testing.assert_close(
        module.down_proj.grad[:, 0, 0],
        torch.tensor([value + 4000 for value in expected_down_values]),
    )

    after_tokens, after_ctx, after_counts = rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    after_expert_outputs = _apply_local_linear_experts(
        after_tokens,
        after_counts,
        module.gate_up_proj.detach().to(torch.double),
    )
    after_output = rank_dedup_combine(after_expert_outputs, after_ctx)
    torch.testing.assert_close(after_output, before_output)

    saved = hiermoe_state_dict()
    layer.logical_to_physical = torch.arange(num_experts, dtype=torch.long)
    layer.invalidate_cache()
    load_hiermoe_state_dict(saved)
    assert layer.logical_to_physical.tolist() == [3, 1, 2, 0]
    with pytest.raises(RuntimeError, match="unknown layer"):
        state.expert_swap_manager.load_state_dict(
            {
                "version": 1,
                "ep_size": world_size,
                "layers": {
                    "layers.9.mlp.experts": {
                        "num_experts": num_experts,
                        "logical_to_physical": list(range(num_experts)),
                    }
                },
            }
        )


def test_expert_swap_preserves_semantics_and_optimizer_state():
    torchrun(_expert_swap_worker, world_size=2, backend="gloo")


def _expert_swap_layer_immediate_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_mode="layer",
            hierarchy_group_sizes=[2, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None
    hiermoe_state_module.set_hiermoe_step(0)

    num_experts = 4
    hidden_size = 3
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    module = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    manager = state.expert_swap_manager
    manager.register_layer("layers.0.mlp.experts", module)
    manager._select_layer_pair_list = lambda _layer: [(0, 3)]
    original_batch_isend_irecv = dist.batch_isend_irecv
    p2p_call_count = 0

    def _count_batch_isend_irecv(ops):
        nonlocal p2p_call_count
        p2p_call_count += 1
        return original_batch_isend_irecv(ops)

    hidden = torch.randn(4, hidden_size, dtype=torch.double)
    selected_experts = torch.tensor([[0, 3], [3, 0], [1, 2], [2, 1]], dtype=torch.long)
    routing_weights = torch.full((4, 2), 0.5, dtype=torch.double)
    full_weight = torch.stack(
        [
            torch.full((hidden_size, hidden_size), float(expert + 1), dtype=torch.double)
            for expert in range(num_experts)
        ]
    )

    hiermoe_state_module.set_hiermoe_layer_swap_forward_enabled(False)
    rank_dedup_dispatch(
        hidden,
        selected_experts,
        routing_weights,
        num_experts,
        dist.group.WORLD,
        layer_key="layers.0.mlp.experts",
    )
    layer = manager.layers["layers.0.mlp.experts"]
    assert layer.logical_to_physical.tolist() == [0, 1, 2, 3]

    hiermoe_state_module.set_hiermoe_layer_swap_forward_enabled(True)
    dist.batch_isend_irecv = _count_batch_isend_irecv
    try:
        permuted_tokens, ctx, tokens_per_local_expert = rank_dedup_dispatch(
            hidden,
            selected_experts,
            routing_weights,
            num_experts,
            dist.group.WORLD,
            layer_key="layers.0.mlp.experts",
        )
    finally:
        dist.batch_isend_irecv = original_batch_isend_irecv
        hiermoe_state_module.set_hiermoe_layer_swap_forward_enabled(False)

    assert layer.logical_to_physical.tolist() == [3, 1, 2, 0]
    assert state.expert_swap_pair == "layers.0.mlp.experts:0<->3"
    gathered_counts = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_counts, p2p_call_count)
    assert gathered_counts == [0, 0, 0, 0]
    expert_outputs = _apply_local_linear_experts(
        permuted_tokens,
        tokens_per_local_expert,
        module.gate_up_proj.detach().to(torch.double),
    )
    output = rank_dedup_combine(expert_outputs, ctx)
    baseline_output = _eager_linear_moe(hidden, selected_experts, routing_weights, full_weight)
    torch.testing.assert_close(output, baseline_output)


def test_expert_swap_layer_mode_swaps_current_routing_before_dispatch():
    torchrun(_expert_swap_layer_immediate_worker, world_size=4, backend="gloo")


def _expert_swap_p2p_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 3
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    module0 = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    module1 = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    state.expert_swap_manager.register_layer("layers.0.mlp.experts", module0)
    state.expert_swap_manager.register_layer("layers.1.mlp.experts", module1)
    optimizer = torch.optim.AdamW(
        [module0.gate_up_proj, module0.down_proj, module1.gate_up_proj, module1.down_proj],
        lr=0.01,
    )
    state.expert_swap_manager.bind_optimizer(optimizer)
    for param in (module0.gate_up_proj, module0.down_proj, module1.gate_up_proj, module1.down_proj):
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()

    for layer in state.expert_swap_manager.layers.values():
        layer.latest_selected_experts = torch.tensor([[0, 3], [3, 0], [1, 2], [2, 1]], dtype=torch.long)
        layer.latest_hidden_size = hidden_size
        layer.latest_bytes_per_element = module0.gate_up_proj.element_size()

    original_all_gather_into_tensor = dist.all_gather_into_tensor
    original_all_reduce = dist.all_reduce
    all_gather_call_count = 0
    all_reduce_call_count = 0

    def _count_all_gather_into_tensor(*args, **kwargs):
        nonlocal all_gather_call_count
        all_gather_call_count += 1
        return original_all_gather_into_tensor(*args, **kwargs)

    def _count_all_reduce(*args, **kwargs):
        nonlocal all_reduce_call_count
        all_reduce_call_count += 1
        return original_all_reduce(*args, **kwargs)

    dist.all_gather_into_tensor = _count_all_gather_into_tensor
    dist.all_reduce = _count_all_reduce
    try:
        state.expert_swap_manager._select_global_pairs(list(state.expert_swap_manager.layers.values()))
    finally:
        dist.all_gather_into_tensor = original_all_gather_into_tensor
        dist.all_reduce = original_all_reduce
    assert all_gather_call_count == 0
    assert all_reduce_call_count >= 1

    original_all_to_all_single = dist.all_to_all_single
    original_batch_isend_irecv = dist.batch_isend_irecv
    p2p_call_count = 0

    def _fail_all_to_all_single(*args, **kwargs):
        raise AssertionError("Expert Swap must not use all_to_all_single for a two-rank exchange")

    def _count_batch_isend_irecv(ops):
        nonlocal p2p_call_count
        p2p_call_count += 1
        return original_batch_isend_irecv(ops)

    dist.all_to_all_single = _fail_all_to_all_single
    dist.batch_isend_irecv = _count_batch_isend_irecv
    state.expert_swap_manager._select_global_pairs = lambda layers: {layer.key: (0, 3) for layer in layers}
    try:
        state.expert_swap_manager.maybe_swap(1)
    finally:
        dist.all_to_all_single = original_all_to_all_single
        dist.batch_isend_irecv = original_batch_isend_irecv

    assert p2p_call_count == 1
    assert state.expert_swap_manager.layers["layers.0.mlp.experts"].logical_to_physical.tolist() == [3, 1, 2, 0]
    assert state.expert_swap_manager.layers["layers.1.mlp.experts"].logical_to_physical.tolist() == [3, 1, 2, 0]

    p2p_call_count = 0
    original_bucket_bytes = expert_swap_module._MAX_SWAP_BUCKET_BYTES
    expert_swap_module._MAX_SWAP_BUCKET_BYTES = 1
    dist.all_to_all_single = _fail_all_to_all_single
    dist.batch_isend_irecv = _count_batch_isend_irecv
    try:
        state.expert_swap_manager.maybe_swap(2)
    finally:
        dist.all_to_all_single = original_all_to_all_single
        dist.batch_isend_irecv = original_batch_isend_irecv
        expert_swap_module._MAX_SWAP_BUCKET_BYTES = original_bucket_bytes

    assert p2p_call_count > 1
    assert state.expert_swap_manager.layers["layers.0.mlp.experts"].logical_to_physical.tolist() == [0, 1, 2, 3]
    assert state.expert_swap_manager.layers["layers.1.mlp.experts"].logical_to_physical.tolist() == [0, 1, 2, 3]


def test_expert_swap_uses_p2p_not_all_to_all():
    torchrun(_expert_swap_p2p_worker, world_size=2, backend="gloo")


def _expert_swap_multi_pair_same_layer_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=2,
            hierarchy_group_sizes=[world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 2
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    module = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    state.expert_swap_manager.register_layer("layers.0.mlp.experts", module)
    optimizer = torch.optim.AdamW([module.gate_up_proj, module.down_proj], lr=0.01)
    state.expert_swap_manager.bind_optimizer(optimizer)
    for param in (module.gate_up_proj, module.down_proj):
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()
    module.reset_values(local_start)
    for param in (module.gate_up_proj, module.down_proj):
        optimizer.state[param]["exp_avg"].copy_(param.detach() + 1000)

    original_all_to_all_single = dist.all_to_all_single
    original_batch_isend_irecv = dist.batch_isend_irecv
    p2p_call_count = 0

    def _fail_all_to_all_single(*args, **kwargs):
        raise AssertionError("Expert Swap must not use all_to_all_single for expert migration")

    def _count_batch_isend_irecv(ops):
        nonlocal p2p_call_count
        p2p_call_count += 1
        return original_batch_isend_irecv(ops)

    def _select_pair_lists(layers):
        return {layers[0].key: [(0, 2), (1, 3)]}

    dist.all_to_all_single = _fail_all_to_all_single
    dist.batch_isend_irecv = _count_batch_isend_irecv
    state.expert_swap_manager._select_global_pair_lists = _select_pair_lists
    try:
        state.expert_swap_manager.maybe_swap(1)
    finally:
        dist.all_to_all_single = original_all_to_all_single
        dist.batch_isend_irecv = original_batch_isend_irecv

    assert p2p_call_count == 1
    assert state.expert_swap_manager.layers["layers.0.mlp.experts"].logical_to_physical.tolist() == [2, 3, 0, 1]
    expected_gate_values = {0: [3.0, 4.0], 1: [1.0, 2.0]}[rank]
    expected_down_values = {0: [103.0, 104.0], 1: [101.0, 102.0]}[rank]
    torch.testing.assert_close(module.gate_up_proj[:, 0, 0], torch.tensor(expected_gate_values))
    torch.testing.assert_close(module.down_proj[:, 0, 0], torch.tensor(expected_down_values))
    torch.testing.assert_close(
        optimizer.state[module.gate_up_proj]["exp_avg"][:, 0, 0],
        torch.tensor([value + 1000 for value in expected_gate_values]),
    )


def test_expert_swap_batches_multiple_pairs_in_one_p2p_wave():
    torchrun(_expert_swap_multi_pair_same_layer_worker, world_size=2, backend="gloo")


def _expert_swap_multi_peer_p2p_worker():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    configure_hiermoe(
        HierMoEConfig(
            enable=True,
            token_dedup=True,
            expert_swap=True,
            expert_swap_interval=1,
            hierarchy_group_sizes=[2, world_size],
        ),
        dist.group.WORLD,
        ep_fsdp_size=1,
    )
    state = get_hiermoe_state()
    assert state is not None and state.expert_swap_manager is not None

    num_experts = 4
    hidden_size = 2
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    module0 = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    module1 = _FakeExperts(num_experts, local_start, local_experts, hidden_size)
    state.expert_swap_manager.register_layer("layers.0.mlp.experts", module0)
    state.expert_swap_manager.register_layer("layers.1.mlp.experts", module1)
    optimizer = torch.optim.AdamW(
        [module0.gate_up_proj, module0.down_proj, module1.gate_up_proj, module1.down_proj],
        lr=0.01,
    )
    state.expert_swap_manager.bind_optimizer(optimizer)
    for param in (module0.gate_up_proj, module0.down_proj, module1.gate_up_proj, module1.down_proj):
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()

    original_all_to_all_single = dist.all_to_all_single
    original_batch_isend_irecv = dist.batch_isend_irecv
    p2p_call_count = 0

    def _fail_all_to_all_single(*args, **kwargs):
        raise AssertionError("Expert Swap must not use all_to_all_single for expert migration")

    def _count_batch_isend_irecv(ops):
        nonlocal p2p_call_count
        p2p_call_count += 1
        return original_batch_isend_irecv(ops)

    def _select_pairs(layers):
        return {
            layers[0].key: (0, 1),
            layers[1].key: (0, 2),
        }

    dist.all_to_all_single = _fail_all_to_all_single
    dist.batch_isend_irecv = _count_batch_isend_irecv
    state.expert_swap_manager._select_global_pairs = _select_pairs
    try:
        state.expert_swap_manager.maybe_swap(1)
    finally:
        dist.all_to_all_single = original_all_to_all_single
        dist.batch_isend_irecv = original_batch_isend_irecv

    gathered_counts = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_counts, p2p_call_count)
    if rank == 0:
        assert gathered_counts == [1, 1, 1, 0]
    assert state.expert_swap_manager.layers["layers.0.mlp.experts"].logical_to_physical.tolist() == [1, 0, 2, 3]
    assert state.expert_swap_manager.layers["layers.1.mlp.experts"].logical_to_physical.tolist() == [2, 1, 0, 3]


def test_expert_swap_batches_multiple_peers_in_one_p2p_wave():
    torchrun(_expert_swap_multi_peer_p2p_worker, world_size=4, backend="gloo")


def test_expert_swap_checkpoint_state_requires_active_manager_for_non_identity():
    configure_hiermoe(HierMoEConfig(enable=False), None)
    load_hiermoe_state_dict(
        {
            "version": 1,
            "ep_size": 2,
            "layers": {
                "layers.0.mlp.experts": {
                    "num_experts": 4,
                    "logical_to_physical": [0, 1, 2, 3],
                }
            },
        }
    )
    with pytest.raises(RuntimeError):
        load_hiermoe_state_dict(
            {
                "version": 1,
                "ep_size": 2,
                "layers": {
                    "layers.0.mlp.experts": {
                        "num_experts": 4,
                        "logical_to_physical": [3, 1, 2, 0],
                    }
                },
            }
        )


def test_expert_swap_trainable_only_checkpoint_rejects_non_identity_placement():
    identity_state = {
        "version": 1,
        "ep_size": 2,
        "layers": {
            "layers.0.mlp.experts": {
                "num_experts": 4,
                "logical_to_physical": [0, 1, 2, 3],
            }
        },
    }
    assert_hiermoe_trainable_only_checkpoint_safe(True, identity_state, "load")

    non_identity_state = {
        "version": 1,
        "ep_size": 2,
        "layers": {
            "layers.0.mlp.experts": {
                "num_experts": 4,
                "logical_to_physical": [3, 1, 2, 0],
            }
        },
    }
    with pytest.raises(RuntimeError, match="trainable-only"):
        assert_hiermoe_trainable_only_checkpoint_safe(True, non_identity_state, "load")


def _expert_swap_failfast_worker():
    with pytest.raises(NotImplementedError):
        configure_hiermoe(HierMoEConfig(enable=True, expert_swap=True), dist.group.WORLD, ep_fsdp_size=2)


def test_expert_swap_failfast_when_ep_fsdp_sharded():
    torchrun(_expert_swap_failfast_worker, world_size=2, backend="gloo")
