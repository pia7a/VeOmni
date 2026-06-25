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
from veomni.distributed.moe.hiermoe.all_to_all import rank_dedup_combine, rank_dedup_dispatch
from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel, LinkCost
from veomni.distributed.moe.hiermoe.state import configure_hiermoe
from veomni.distributed.moe.hiermoe.topology import Hierarchy


def test_hiermoe_config_defaults_and_cli_override(tmp_path, monkeypatch):
    assert TrainingArguments().hiermoe.enable is False
    assert TrainingArguments().hiermoe.expert_swap is False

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
    torchrun(_rank_dedup_worker, world_size=4)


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


def _expert_swap_failfast_worker():
    with pytest.raises(NotImplementedError):
        configure_hiermoe(HierMoEConfig(enable=True, expert_swap=True), dist.group.WORLD)


def test_expert_swap_failfast_when_enabled():
    torchrun(_expert_swap_failfast_worker, world_size=2)
