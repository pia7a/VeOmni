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

import sys

import pytest
import torch
import torch.distributed as dist

from tests.tools.launch_utils import torchrun
from veomni.arguments import HierMoEConfig, TrainingArguments, VeOmniArguments, parse_args
from veomni.distributed.moe.hiermoe import (
    assert_hiermoe_trainable_only_checkpoint_safe,
    hiermoe_has_non_identity_placement,
    hiermoe_state_dict,
    load_hiermoe_state_dict,
)
from veomni.distributed.moe.hiermoe.all_to_all import rank_dedup_combine, rank_dedup_dispatch
from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel, LinkCost
from veomni.distributed.moe.hiermoe.state import configure_hiermoe, get_hiermoe_state
from veomni.distributed.moe.hiermoe.topology import Hierarchy


def test_hiermoe_config_defaults_and_cli_override(tmp_path, monkeypatch):
    assert TrainingArguments().hiermoe.enable is False
    assert TrainingArguments().hiermoe.expert_swap is True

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
        ],
    )
    args = parse_args(VeOmniArguments)
    assert args.train.hiermoe.enable is True
    assert args.train.hiermoe.expert_swap is False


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
    torch.testing.assert_close(output, baseline_output)
    torch.testing.assert_close(hidden.grad, baseline_hidden.grad)
    torch.testing.assert_close(routing_logits.grad, baseline_logits.grad)
    torch.testing.assert_close(
        local_weight.grad,
        baseline_expert_weight.grad[local_start : local_start + local_experts],
    )
    assert ctx.dedup_ratio_dispatch > 0.0
    assert ctx.dedup_ratio_combine > 0.0


def test_rank_dedup_dispatch_combine_forward_backward():
    torchrun(_rank_dedup_worker, world_size=4, backend="gloo")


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
