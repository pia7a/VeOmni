# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import types

import pytest
import torch

from veomni.distributed.moe.hiermoe.perf_model import HierMoEPerfModel
from veomni.distributed.moe.hiermoe.planner import CurrentRoutePlanner
from veomni.distributed.moe.hiermoe.topology import Hierarchy
from veomni.ops.platform.npu.hiermoe_planner_ops import get_hiermoe_planner_npu_ops
from veomni.utils.import_utils import is_torch_npu_available


pytestmark = pytest.mark.skipif(not is_torch_npu_available(), reason="Ascend NPU is required")


def _extension():
    extension = get_hiermoe_planner_npu_ops()
    if extension is None:
        pytest.skip("HierMoE NPU planner operators are not built")
    return extension


def _identity_layout(ep_size: int, experts_per_rank: int, extra_slots: int):
    slots_per_rank = experts_per_rank + extra_slots
    layout = torch.full((ep_size * slots_per_rank,), -1, dtype=torch.long)
    owners = torch.empty((ep_size * experts_per_rank,), dtype=torch.long)
    for logical in range(owners.numel()):
        rank, local = divmod(logical, experts_per_rank)
        slot = rank * slots_per_rank + local
        layout[slot] = logical
        owners[logical] = slot
    return layout, owners, slots_per_rank


def test_replica_prepare_matches_packed_route_oracle():
    selected_cpu = torch.tensor(
        [
            [0, 0, 2, 4],
            [1, 3, 1, 7],
            [6, 6, 6, 5],
            [7, 0, 2, 7],
            [4, 3, 2, 1],
        ],
        dtype=torch.long,
    )
    route_indices, multiplicities, token_counts = _extension().replica_prepare(selected_cpu.npu(), 8)
    route_indices = route_indices.cpu()
    multiplicities = multiplicities.cpu()
    token_counts = token_counts.cpu()

    for expert in range(8):
        matches = selected_cpu == expert
        token_ids = matches.any(dim=1).nonzero(as_tuple=False).reshape(-1)
        expected_indices = token_ids * selected_cpu.shape[1] + matches[token_ids].long().argmax(dim=1)
        expected_multiplicities = matches[token_ids].sum(dim=1).to(torch.int32)
        count = token_ids.numel()
        assert token_counts[expert].item() == count
        assert torch.equal(route_indices[expert, :count], expected_indices.to(torch.int32))
        assert torch.equal(multiplicities[expert, :count], expected_multiplicities)


def test_fused_prepare_normalizes_noncontiguous_routes():
    selected = torch.tensor([[0, 0, 2, 4], [1, 3, 1, 7], [6, 6, 6, 5], [7, 0, 2, 7]], dtype=torch.long, device="npu")
    selected = selected.t().contiguous().t()
    assert not selected.is_contiguous()
    with pytest.raises(RuntimeError, match="selected must be contiguous"):
        _extension().replica_prepare(selected, 8)

    planner = CurrentRoutePlanner(
        hierarchy=Hierarchy(ep_size=8, group_sizes=(4, 8), source="test"),
        perf_model=HierMoEPerfModel.from_path(None),
        hidden_size=64,
        bytes_per_element=2,
        slots_per_rank=2,
        reducer=lambda value: value,
    )
    packed = planner._fused_replica_route_tables(selected, 8)
    assert packed is not None
    _route_indices, _multiplicities, token_counts = packed
    expected_counts = torch.stack([(selected == expert).any(dim=1).sum() for expert in range(8)]).to(torch.int32)
    assert torch.equal(token_counts, expected_counts)


def test_fused_prepare_falls_back_when_route_exceeds_ub_limit():
    planner = CurrentRoutePlanner(
        hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
        perf_model=HierMoEPerfModel.from_path(None),
        hidden_size=64,
        bytes_per_element=2,
        slots_per_rank=3,
        reducer=lambda value: value,
    )

    assert planner._fused_replica_route_tables(torch.zeros((16_385, 1), dtype=torch.long, device="npu"), 8) is None


def test_fused_replica_planner_matches_exact_eager_fallback():
    layout, owners, slots_per_rank = _identity_layout(4, 2, 1)
    selected = torch.tensor(
        [[0, 0, 1, 2]] * 24 + [[3, 4, 5, 6]] * 8 + [[7, 0, 2, 4]] * 8,
        dtype=torch.long,
        device="npu",
    )

    def make_planner():
        return CurrentRoutePlanner(
            hierarchy=Hierarchy(ep_size=4, group_sizes=(2, 4), source="test"),
            perf_model=HierMoEPerfModel.from_path(None),
            hidden_size=64,
            bytes_per_element=2,
            slots_per_rank=slots_per_rank,
            communication_scale=1.0,
            forward_compute_per_assignment=1.0,
            reducer=lambda value: value,
        )

    fused = make_planner()
    eager = make_planner()
    eager._fused_replica_route_tables = types.MethodType(lambda self, routes, experts: None, eager)
    eager._fused_replica_candidate_deltas = types.MethodType(lambda self, stats, experts: None, eager)
    captured_states = {"fused": [], "eager": []}
    fused_apply_calls = 0

    original_fused_apply = fused._fused_apply_replica_candidate

    def count_fused_apply(self, stats, logical_expert, destination_rank):
        nonlocal fused_apply_calls
        applied = original_fused_apply(stats, logical_expert, destination_rank)
        fused_apply_calls += int(applied)
        return applied

    fused._fused_apply_replica_candidate = types.MethodType(count_fused_apply, fused)

    def capture_apply(planner, name):
        original_apply = planner._apply_replica_candidate

        def wrapped(self, stats, candidates, best_index, logical_expert, destination_rank, destination_slot):
            original_apply(stats, candidates, best_index, logical_expert, destination_rank, destination_slot)
            torch.npu.synchronize()
            captured_states[name].append(
                tuple(
                    value.detach().cpu().clone()
                    for value in (
                        stats.route_ranks,
                        stats.minimum_scores,
                        stats.tie_count,
                        stats.tied_rank_order,
                        stats.packed_local_token_group_counts,
                    )
                )
            )

        planner._apply_replica_candidate = types.MethodType(wrapped, planner)

    capture_apply(fused, "fused")
    capture_apply(eager, "eager")
    kwargs = {
        "source_ranks": 0,
        "max_swaps": 1,
        "max_replicas": 4,
        "step": 3,
        "layer_seed": 11,
    }

    fused_plan = fused.plan(selected, layout.npu(), owners.npu(), **kwargs)
    eager_plan = eager.plan(selected, layout.npu(), owners.npu(), **kwargs)

    assert fused_plan.actions == eager_plan.actions
    assert fused_plan.final_layout == eager_plan.final_layout
    assert fused_plan.final_cost == eager_plan.final_cost
    assert fused_plan.replica_rounds > 0
    assert fused_apply_calls == fused_plan.replica_rounds
    assert len(captured_states["fused"]) == len(captured_states["eager"])
    for fused_state, eager_state in zip(captured_states["fused"], captured_states["eager"], strict=True):
        assert all(torch.equal(fused_value, eager_value) for fused_value, eager_value in zip(fused_state, eager_state))


@pytest.mark.parametrize(
    ("ep_size", "group_sizes"),
    ((16, (8, 16)), (32, (8, 32)), (64, (8, 16, 64))),
)
def test_fused_replica_apply_matches_ep_topologies(ep_size, group_sizes):
    layout, owners, slots_per_rank = _identity_layout(ep_size, 2, 1)
    source_ranks = torch.arange(2 * ep_size, dtype=torch.long, device="npu").remainder(ep_size)
    local_experts = 2 * source_ranks
    selected = torch.stack(
        (
            torch.zeros_like(local_experts),
            torch.zeros_like(local_experts),
            local_experts,
            local_experts,
            (local_experts + 1).remainder(2 * ep_size),
            (local_experts + 1).remainder(2 * ep_size),
            torch.zeros_like(local_experts),
            local_experts,
        ),
        dim=1,
    )

    def make_planner():
        return CurrentRoutePlanner(
            hierarchy=Hierarchy(ep_size=ep_size, group_sizes=group_sizes, source="test"),
            perf_model=HierMoEPerfModel.from_path(None),
            hidden_size=64,
            bytes_per_element=2,
            slots_per_rank=slots_per_rank,
            communication_scale=1.0,
            forward_compute_per_assignment=1.0,
            reducer=lambda value: value,
        )

    fused = make_planner()
    eager = make_planner()
    eager._fused_replica_route_tables = types.MethodType(lambda self, routes, experts: None, eager)
    eager._fused_replica_candidate_deltas = types.MethodType(lambda self, stats, experts: None, eager)
    kwargs = {
        "source_ranks": source_ranks,
        "max_swaps": 0,
        "max_replicas": 2,
        "step": 5,
        "layer_seed": 19,
    }

    fused_plan = fused.plan(selected, layout.npu(), owners.npu(), **kwargs)
    eager_plan = eager.plan(selected, layout.npu(), owners.npu(), **kwargs)

    assert fused_plan.actions == eager_plan.actions
    assert fused_plan.final_layout == eager_plan.final_layout
    assert fused_plan.final_cost == eager_plan.final_cost
    assert fused_plan.replica_rounds > 0
