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

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..comm import all_to_all
from .state import get_hiermoe_state


@dataclass
class RankDedupDispatchContext:
    ep_group: dist.ProcessGroup | None
    ep_size: int
    ep_rank: int
    num_local_tokens: int
    num_local_experts: int
    hidden_size: int
    unique_send_splits: list[int]
    unique_recv_splits: list[int]
    assignment_send_splits: list[int]
    assignment_recv_splits: list[int]
    local_unique_token_indices: torch.Tensor
    recv_source_token_indices: torch.Tensor
    recv_assignment_weights: torch.Tensor
    unsort_indices: torch.Tensor
    selected_dim: int
    dedup_ratio_dispatch: float
    dedup_ratio_combine: float
    mode: str = "rank"
    recv_unique_indices: torch.Tensor | None = None
    stage1_unique_send_splits: list[int] | None = None
    stage1_unique_recv_splits: list[int] | None = None
    stage2_unique_send_splits: list[int] | None = None
    stage2_unique_recv_splits: list[int] | None = None
    stage2_send_stage1_unique_indices: torch.Tensor | None = None


def _empty_2d(rows: int, cols: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.empty((rows, cols), dtype=dtype, device=device)


def _call_all_to_all(
    group: dist.ProcessGroup | None,
    tensor: torch.Tensor,
    output_splits: list[int],
    input_splits: list[int],
) -> torch.Tensor:
    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return tensor
    return all_to_all(group, tensor, output_splits, input_splits)


def _exchange_split_sizes(local_splits: list[int], group: dist.ProcessGroup | None, device: torch.device) -> list[int]:
    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return list(local_splits)

    ep_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local = torch.tensor(local_splits, dtype=torch.int64, device=device)
    gathered = torch.empty((ep_size * local.numel(),), dtype=local.dtype, device=device)
    dist.all_gather_into_tensor(gathered, local, group=group)
    gathered = gathered.view(ep_size, local.numel())
    return gathered[:, rank].to(torch.device("cpu"), non_blocking=True).tolist()


def _repeat_ranks(split_sizes: list[int], device: torch.device) -> torch.Tensor:
    pieces = [
        torch.full((int(size),), rank, dtype=torch.long, device=device)
        for rank, size in enumerate(split_sizes)
        if int(size) > 0
    ]
    if not pieces:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(pieces, dim=0)


def _build_local_payload(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
    ep_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], torch.Tensor]:
    device = hidden_states.device
    num_local_experts = num_experts // ep_size
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
        routing_weights = routing_weights.unsqueeze(-1)

    num_tokens, top_k = selected_experts.shape
    target_ranks = torch.div(selected_experts, num_local_experts, rounding_mode="floor")
    flat_ranks = target_ranks.reshape(-1).to(torch.long)
    flat_tokens = (
        torch.arange(num_tokens, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    flat_experts = selected_experts.reshape(-1).to(torch.long)
    flat_weights = routing_weights.reshape(-1)

    if flat_ranks.numel() == 0:
        send_hidden = _empty_2d(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=device)
        send_meta = _empty_2d(0, 3, dtype=torch.int32, device=device)
        send_weights = _empty_2d(0, 1, dtype=routing_weights.dtype, device=device)
        local_unique_token_indices = torch.empty((0,), dtype=torch.long, device=device)
        unique_send_splits = [0 for _ in range(ep_size)]
        assignment_send_splits = [0 for _ in range(ep_size)]
        return (
            send_hidden,
            send_meta,
            send_weights,
            local_unique_token_indices,
            unique_send_splits,
            assignment_send_splits,
            target_ranks,
        )

    sort_key = flat_ranks * num_tokens + flat_tokens
    order = torch.argsort(sort_key)
    sorted_key = sort_key.index_select(0, order)
    sorted_ranks = flat_ranks.index_select(0, order)
    sorted_tokens = flat_tokens.index_select(0, order)
    sorted_experts = flat_experts.index_select(0, order)
    sorted_weights = flat_weights.index_select(0, order)

    unique_keys, inverse = torch.unique_consecutive(sorted_key, return_inverse=True)
    unique_ranks = torch.div(unique_keys, num_tokens, rounding_mode="floor")
    unique_tokens = unique_keys.remainder(num_tokens)

    unique_send_splits_tensor = torch.bincount(unique_ranks, minlength=ep_size)
    assignment_send_splits_tensor = torch.bincount(sorted_ranks, minlength=ep_size)
    unique_offsets = torch.cumsum(
        torch.cat((torch.zeros(1, dtype=torch.long, device=device), unique_send_splits_tensor[:-1])),
        dim=0,
    )
    unique_ordinal = inverse.to(torch.long) - unique_offsets.index_select(0, sorted_ranks)
    local_expert = sorted_experts - sorted_ranks * num_local_experts

    send_hidden = hidden_states.index_select(0, unique_tokens)
    send_meta = torch.stack((unique_ordinal, local_expert, sorted_tokens), dim=1).to(torch.int32)
    send_weights = sorted_weights.unsqueeze(1)
    local_unique_token_indices = unique_tokens
    unique_send_splits = unique_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    assignment_send_splits = assignment_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    return (
        send_hidden,
        send_meta,
        send_weights,
        local_unique_token_indices,
        unique_send_splits,
        assignment_send_splits,
        target_ranks,
    )


def _split_offsets(split_sizes: list[int], device: torch.device) -> torch.Tensor:
    return torch.cumsum(
        torch.tensor([0] + split_sizes[:-1], dtype=torch.long, device=device),
        dim=0,
    )


def _select_dimension(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
) -> int:
    state = get_hiermoe_state()
    if state is None:
        return 1
    if state.perf_model.source == "default_2d":
        return min(2, state.hierarchy.selected_dim)
    return state.perf_model.select_dimension(
        selected_experts=selected_experts,
        num_experts=num_experts,
        hidden_size=hidden_size,
        bytes_per_element=bytes_per_element,
        hierarchy=state.hierarchy,
    )


def _hierarchical_intra_size(ep_size: int, selected_dim: int) -> int | None:
    state = get_hiermoe_state()
    if state is None or selected_dim < 2 or len(state.hierarchy.group_sizes) < 2:
        return None
    intra_size = int(state.hierarchy.group_sizes[0])
    if intra_size <= 1 or intra_size >= ep_size or ep_size % intra_size != 0:
        return None
    return intra_size


def _build_stage1_payload(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    intra_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    device = hidden_states.device
    num_local_experts = num_experts // ep_size
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
        routing_weights = routing_weights.unsqueeze(-1)

    num_tokens, top_k = selected_experts.shape
    target_ranks = torch.div(selected_experts, num_local_experts, rounding_mode="floor")
    target_nodes = torch.div(target_ranks, intra_size, rounding_mode="floor")
    relay_ranks = target_nodes * intra_size + (ep_rank % intra_size)
    flat_relays = relay_ranks.reshape(-1).to(torch.long)
    flat_target_local_ranks = target_ranks.remainder(intra_size).reshape(-1).to(torch.long)
    flat_tokens = (
        torch.arange(num_tokens, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    flat_experts = selected_experts.reshape(-1).to(torch.long)
    flat_weights = routing_weights.reshape(-1)

    if flat_relays.numel() == 0:
        return (
            _empty_2d(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=device),
            _empty_2d(0, 4, dtype=torch.int32, device=device),
            _empty_2d(0, 1, dtype=routing_weights.dtype, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            [0 for _ in range(ep_size)],
            [0 for _ in range(ep_size)],
        )

    sort_key = flat_relays * num_tokens + flat_tokens
    order = torch.argsort(sort_key)
    sorted_key = sort_key.index_select(0, order)
    sorted_relays = flat_relays.index_select(0, order)
    sorted_target_local_ranks = flat_target_local_ranks.index_select(0, order)
    sorted_tokens = flat_tokens.index_select(0, order)
    sorted_experts = flat_experts.index_select(0, order)
    sorted_weights = flat_weights.index_select(0, order)

    unique_keys, inverse = torch.unique_consecutive(sorted_key, return_inverse=True)
    unique_relays = torch.div(unique_keys, num_tokens, rounding_mode="floor")
    unique_tokens = unique_keys.remainder(num_tokens)
    unique_send_splits_tensor = torch.bincount(unique_relays, minlength=ep_size)
    assignment_send_splits_tensor = torch.bincount(sorted_relays, minlength=ep_size)
    unique_offsets = torch.cumsum(
        torch.cat((torch.zeros(1, dtype=torch.long, device=device), unique_send_splits_tensor[:-1])),
        dim=0,
    )
    node_unique_ordinal = inverse.to(torch.long) - unique_offsets.index_select(0, sorted_relays)
    target_ranks_sorted = torch.div(sorted_experts, num_local_experts, rounding_mode="floor")
    local_experts = sorted_experts - target_ranks_sorted * num_local_experts

    send_hidden = hidden_states.index_select(0, unique_tokens)
    send_meta = torch.stack((node_unique_ordinal, sorted_target_local_ranks, local_experts, sorted_tokens), dim=1).to(
        torch.int32
    )
    send_weights = sorted_weights.unsqueeze(1)
    unique_send_splits = unique_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    assignment_send_splits = assignment_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    return send_hidden, send_meta, send_weights, unique_tokens, unique_send_splits, assignment_send_splits


def _build_stage2_payload(
    stage1_hidden: torch.Tensor,
    stage1_meta: torch.Tensor,
    stage1_weights: torch.Tensor,
    stage1_unique_recv_splits: list[int],
    stage1_assignment_recv_splits: list[int],
    ep_size: int,
    ep_rank: int,
    intra_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    list[int],
    torch.Tensor,
]:
    device = stage1_hidden.device
    hidden_size = stage1_hidden.shape[-1]
    source_ranks = _repeat_ranks(stage1_assignment_recv_splits, device)
    if stage1_meta.numel() == 0:
        return (
            _empty_2d(0, hidden_size, dtype=stage1_hidden.dtype, device=device),
            _empty_2d(0, 4, dtype=torch.int32, device=device),
            _empty_2d(0, 1, dtype=stage1_weights.dtype, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            [0 for _ in range(ep_size)],
            [0 for _ in range(ep_size)],
            torch.empty((0,), dtype=torch.long, device=device),
        )

    stage1_offsets = _split_offsets(stage1_unique_recv_splits, device)
    stage1_unique_indices = stage1_offsets.index_select(0, source_ranks) + stage1_meta[:, 0].to(torch.long)
    current_node = ep_rank // intra_size
    target_ranks = current_node * intra_size + stage1_meta[:, 1].to(torch.long)
    key_base = max(1, int(stage1_hidden.shape[0]))
    sort_key = target_ranks * key_base + stage1_unique_indices
    order = torch.argsort(sort_key)
    sorted_key = sort_key.index_select(0, order)
    sorted_target_ranks = target_ranks.index_select(0, order)
    sorted_stage1_unique_indices = stage1_unique_indices.index_select(0, order)
    sorted_local_experts = stage1_meta[:, 2].to(torch.long).index_select(0, order)
    sorted_source_ranks = source_ranks.index_select(0, order)
    sorted_source_tokens = stage1_meta[:, 3].to(torch.long).index_select(0, order)
    sorted_weights = stage1_weights.reshape(-1).index_select(0, order)

    unique_keys, inverse = torch.unique_consecutive(sorted_key, return_inverse=True)
    unique_target_ranks = torch.div(unique_keys, key_base, rounding_mode="floor")
    unique_stage1_indices = unique_keys.remainder(key_base)
    unique_send_splits_tensor = torch.bincount(unique_target_ranks, minlength=ep_size)
    assignment_send_splits_tensor = torch.bincount(sorted_target_ranks, minlength=ep_size)
    unique_offsets = torch.cumsum(
        torch.cat((torch.zeros(1, dtype=torch.long, device=device), unique_send_splits_tensor[:-1])),
        dim=0,
    )
    rank_unique_ordinal = inverse.to(torch.long) - unique_offsets.index_select(0, sorted_target_ranks)

    send_hidden = stage1_hidden.index_select(0, unique_stage1_indices)
    send_meta = torch.stack(
        (rank_unique_ordinal, sorted_local_experts, sorted_source_ranks, sorted_source_tokens),
        dim=1,
    ).to(torch.int32)
    send_weights = sorted_weights.unsqueeze(1)
    unique_send_splits = unique_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    assignment_send_splits = assignment_send_splits_tensor.to(torch.device("cpu"), non_blocking=True).tolist()
    return (
        send_hidden,
        send_meta,
        send_weights,
        unique_stage1_indices,
        unique_send_splits,
        assignment_send_splits,
        unique_target_ranks,
    )


def _hierarchical_dedup_dispatch(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
    ep_group: dist.ProcessGroup | None,
    ep_size: int,
    ep_rank: int,
    num_local_experts: int,
    selected_dim: int,
    intra_size: int,
) -> tuple[torch.Tensor, RankDedupDispatchContext, torch.Tensor]:
    (
        stage1_send_hidden,
        stage1_send_meta,
        stage1_send_weights,
        local_unique_token_indices,
        stage1_unique_send_splits,
        stage1_assignment_send_splits,
    ) = _build_stage1_payload(hidden_states, selected_experts, routing_weights, num_experts, ep_size, ep_rank, intra_size)
    stage1_unique_recv_splits = _exchange_split_sizes(stage1_unique_send_splits, ep_group, hidden_states.device)
    stage1_assignment_recv_splits = _exchange_split_sizes(stage1_assignment_send_splits, ep_group, hidden_states.device)
    stage1_recv_hidden = _call_all_to_all(
        ep_group, stage1_send_hidden, stage1_unique_recv_splits, stage1_unique_send_splits
    )
    stage1_recv_meta = _call_all_to_all(
        ep_group, stage1_send_meta, stage1_assignment_recv_splits, stage1_assignment_send_splits
    )
    stage1_recv_weights = _call_all_to_all(
        ep_group, stage1_send_weights, stage1_assignment_recv_splits, stage1_assignment_send_splits
    )

    (
        stage2_send_hidden,
        stage2_send_meta,
        stage2_send_weights,
        stage2_send_stage1_unique_indices,
        stage2_unique_send_splits,
        stage2_assignment_send_splits,
        _stage2_target_ranks,
    ) = _build_stage2_payload(
        stage1_recv_hidden,
        stage1_recv_meta,
        stage1_recv_weights,
        stage1_unique_recv_splits,
        stage1_assignment_recv_splits,
        ep_size,
        ep_rank,
        intra_size,
    )
    stage2_unique_recv_splits = _exchange_split_sizes(stage2_unique_send_splits, ep_group, hidden_states.device)
    stage2_assignment_recv_splits = _exchange_split_sizes(stage2_assignment_send_splits, ep_group, hidden_states.device)
    recv_hidden = _call_all_to_all(ep_group, stage2_send_hidden, stage2_unique_recv_splits, stage2_unique_send_splits)
    recv_meta = _call_all_to_all(ep_group, stage2_send_meta, stage2_assignment_recv_splits, stage2_assignment_send_splits)
    recv_weights = _call_all_to_all(
        ep_group, stage2_send_weights, stage2_assignment_recv_splits, stage2_assignment_send_splits
    )

    relay_ranks = _repeat_ranks(stage2_assignment_recv_splits, hidden_states.device)
    if recv_meta.numel() == 0:
        local_expert_ids = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        assignment_tokens = _empty_2d(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device)
        source_token_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        recv_unique_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
    else:
        recv_offsets = _split_offsets(stage2_unique_recv_splits, hidden_states.device)
        recv_unique_indices = recv_offsets.index_select(0, relay_ranks) + recv_meta[:, 0].to(torch.long)
        assignment_tokens = recv_hidden.index_select(0, recv_unique_indices)
        local_expert_ids = recv_meta[:, 1].to(torch.long)
        source_token_indices = recv_meta[:, 3].to(torch.long)

    if local_expert_ids.numel() == 0:
        unsort_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        permuted_tokens = assignment_tokens
    else:
        sort_indices = torch.argsort(local_expert_ids)
        unsort_indices = torch.empty_like(sort_indices)
        unsort_indices.scatter_(0, sort_indices, torch.arange(sort_indices.numel(), device=sort_indices.device))
        permuted_tokens = assignment_tokens.index_select(0, sort_indices)

    tokens_per_local_expert = torch.bincount(local_expert_ids, minlength=num_local_experts)
    original_assignments = int(selected_experts.numel())
    dedup_tokens = int(sum(stage1_unique_send_splits))
    dedup_ratio = 1.0 - (dedup_tokens / max(1, original_assignments))
    ctx = RankDedupDispatchContext(
        ep_group=ep_group,
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_local_tokens=int(hidden_states.shape[0]),
        num_local_experts=num_local_experts,
        hidden_size=int(hidden_states.shape[-1]),
        unique_send_splits=stage1_unique_send_splits,
        unique_recv_splits=stage1_unique_recv_splits,
        assignment_send_splits=stage2_assignment_send_splits,
        assignment_recv_splits=stage2_assignment_recv_splits,
        local_unique_token_indices=local_unique_token_indices,
        recv_source_token_indices=source_token_indices,
        recv_assignment_weights=recv_weights,
        unsort_indices=unsort_indices,
        selected_dim=selected_dim,
        dedup_ratio_dispatch=dedup_ratio,
        dedup_ratio_combine=dedup_ratio,
        mode="hierarchical",
        recv_unique_indices=recv_unique_indices,
        stage1_unique_send_splits=stage1_unique_send_splits,
        stage1_unique_recv_splits=stage1_unique_recv_splits,
        stage2_unique_send_splits=stage2_unique_send_splits,
        stage2_unique_recv_splits=stage2_unique_recv_splits,
        stage2_send_stage1_unique_indices=stage2_send_stage1_unique_indices,
    )
    return permuted_tokens, ctx, tokens_per_local_expert


def rank_dedup_dispatch(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
    ep_group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, RankDedupDispatchContext, torch.Tensor]:
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
    ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
    if num_experts % ep_size != 0:
        raise ValueError(f"Number of experts ({num_experts}) must be divisible by EP size ({ep_size}).")
    num_local_experts = num_experts // ep_size
    selected_dim = _select_dimension(
        selected_experts=selected_experts,
        num_experts=num_experts,
        hidden_size=hidden_states.shape[-1],
        bytes_per_element=hidden_states.element_size(),
    )
    intra_size = _hierarchical_intra_size(ep_size, selected_dim)
    if intra_size is not None:
        return _hierarchical_dedup_dispatch(
            hidden_states=hidden_states,
            selected_experts=selected_experts,
            routing_weights=routing_weights,
            num_experts=num_experts,
            ep_group=ep_group,
            ep_size=ep_size,
            ep_rank=ep_rank,
            num_local_experts=num_local_experts,
            selected_dim=selected_dim,
            intra_size=intra_size,
        )

    (
        send_hidden,
        send_meta,
        send_weights,
        local_unique_token_indices,
        unique_send_splits,
        assignment_send_splits,
        _target_ranks,
    ) = _build_local_payload(hidden_states, selected_experts, routing_weights, num_experts, ep_size)

    unique_recv_splits = _exchange_split_sizes(unique_send_splits, ep_group, hidden_states.device)
    assignment_recv_splits = _exchange_split_sizes(assignment_send_splits, ep_group, hidden_states.device)

    recv_hidden = _call_all_to_all(ep_group, send_hidden, unique_recv_splits, unique_send_splits)
    recv_meta = _call_all_to_all(ep_group, send_meta, assignment_recv_splits, assignment_send_splits)
    recv_weights = _call_all_to_all(ep_group, send_weights, assignment_recv_splits, assignment_send_splits)

    source_ranks = _repeat_ranks(assignment_recv_splits, hidden_states.device)
    if recv_meta.numel() == 0:
        local_expert_ids = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        assignment_tokens = _empty_2d(
            0,
            hidden_states.shape[-1],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        source_token_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
    else:
        recv_offsets = torch.tensor(
            [0] + list(torch.tensor(unique_recv_splits, dtype=torch.long).cumsum(0)[:-1].tolist()),
            dtype=torch.long,
            device=hidden_states.device,
        )
        unique_indices = recv_offsets.index_select(0, source_ranks) + recv_meta[:, 0].to(torch.long)
        assignment_tokens = recv_hidden.index_select(0, unique_indices)
        local_expert_ids = recv_meta[:, 1].to(torch.long)
        source_token_indices = recv_meta[:, 2].to(torch.long)

    if local_expert_ids.numel() == 0:
        sort_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        unsort_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        permuted_tokens = assignment_tokens
    else:
        sort_indices = torch.argsort(local_expert_ids)
        unsort_indices = torch.empty_like(sort_indices)
        unsort_indices.scatter_(0, sort_indices, torch.arange(sort_indices.numel(), device=sort_indices.device))
        permuted_tokens = assignment_tokens.index_select(0, sort_indices)

    tokens_per_local_expert = torch.bincount(local_expert_ids, minlength=num_local_experts)
    original_assignments = int(selected_experts.numel())
    dedup_tokens = int(sum(unique_send_splits))
    dedup_ratio = 1.0 - (dedup_tokens / max(1, original_assignments))

    ctx = RankDedupDispatchContext(
        ep_group=ep_group,
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_local_tokens=int(hidden_states.shape[0]),
        num_local_experts=num_local_experts,
        hidden_size=int(hidden_states.shape[-1]),
        unique_send_splits=unique_send_splits,
        unique_recv_splits=unique_recv_splits,
        assignment_send_splits=assignment_send_splits,
        assignment_recv_splits=assignment_recv_splits,
        local_unique_token_indices=local_unique_token_indices,
        recv_source_token_indices=source_token_indices,
        recv_assignment_weights=recv_weights,
        unsort_indices=unsort_indices,
        selected_dim=selected_dim,
        dedup_ratio_dispatch=dedup_ratio,
        dedup_ratio_combine=dedup_ratio,
    )
    return permuted_tokens, ctx, tokens_per_local_expert


def _aggregate_weighted_outputs(
    weighted_outputs: torch.Tensor,
    source_token_indices: torch.Tensor,
    split_sizes: list[int],
) -> tuple[torch.Tensor, list[int]]:
    chunks = torch.split(weighted_outputs, split_sizes, dim=0)
    token_chunks = torch.split(source_token_indices, split_sizes, dim=0)
    output_chunks = []
    output_splits = []
    for output_chunk, token_chunk in zip(chunks, token_chunks):
        if output_chunk.numel() == 0:
            output_chunks.append(
                _empty_2d(
                    0,
                    weighted_outputs.shape[-1],
                    dtype=weighted_outputs.dtype,
                    device=weighted_outputs.device,
                )
            )
            output_splits.append(0)
            continue

        unique_tokens, inverse = torch.unique_consecutive(token_chunk, return_inverse=True)
        accum = torch.zeros(
            (unique_tokens.numel(), weighted_outputs.shape[-1]),
            dtype=torch.float32,
            device=weighted_outputs.device,
        )
        accum.scatter_add_(0, inverse.unsqueeze(1).expand(-1, weighted_outputs.shape[-1]), output_chunk.float())
        output_chunks.append(accum.to(weighted_outputs.dtype))
        output_splits.append(int(unique_tokens.numel()))

    if not output_chunks:
        return (
            _empty_2d(
                0,
                weighted_outputs.shape[-1],
                dtype=weighted_outputs.dtype,
                device=weighted_outputs.device,
            ),
            [],
        )
    return torch.cat(output_chunks, dim=0), output_splits


def _hierarchical_dedup_combine(expert_outputs: torch.Tensor, ctx: RankDedupDispatchContext) -> torch.Tensor:
    if expert_outputs.numel() == 0:
        assignment_order_outputs = expert_outputs
    else:
        assignment_order_outputs = expert_outputs.index_select(0, ctx.unsort_indices)

    weighted_outputs = assignment_order_outputs * ctx.recv_assignment_weights.to(assignment_order_outputs.dtype)
    stage2_recv_count = sum(ctx.stage2_unique_recv_splits or [])
    stage2_accum = torch.zeros(
        (stage2_recv_count, ctx.hidden_size),
        dtype=torch.float32,
        device=weighted_outputs.device,
    )
    if weighted_outputs.numel() > 0 and ctx.recv_unique_indices is not None:
        stage2_accum.scatter_add_(
            0,
            ctx.recv_unique_indices.unsqueeze(1).expand(-1, ctx.hidden_size),
            weighted_outputs.float(),
        )
    relay_partials = _call_all_to_all(
        ctx.ep_group,
        stage2_accum.to(expert_outputs.dtype),
        ctx.stage2_unique_send_splits or [],
        ctx.stage2_unique_recv_splits or [],
    )

    stage1_recv_count = sum(ctx.stage1_unique_recv_splits or [])
    stage1_accum = torch.zeros(
        (stage1_recv_count, ctx.hidden_size),
        dtype=torch.float32,
        device=relay_partials.device,
    )
    if relay_partials.numel() > 0 and ctx.stage2_send_stage1_unique_indices is not None:
        stage1_accum.scatter_add_(
            0,
            ctx.stage2_send_stage1_unique_indices.unsqueeze(1).expand(-1, ctx.hidden_size),
            relay_partials.float(),
        )

    partial_outputs = _call_all_to_all(
        ctx.ep_group,
        stage1_accum.to(expert_outputs.dtype),
        ctx.stage1_unique_send_splits or [],
        ctx.stage1_unique_recv_splits or [],
    )
    final_hidden_states = torch.zeros(
        (ctx.num_local_tokens, ctx.hidden_size),
        dtype=torch.float32,
        device=partial_outputs.device,
    )
    if partial_outputs.numel() > 0:
        final_hidden_states.scatter_add_(
            0,
            ctx.local_unique_token_indices.unsqueeze(1).expand(-1, ctx.hidden_size),
            partial_outputs.float(),
        )
    return final_hidden_states.to(partial_outputs.dtype)


def rank_dedup_combine(expert_outputs: torch.Tensor, ctx: RankDedupDispatchContext) -> torch.Tensor:
    if ctx.mode == "hierarchical":
        return _hierarchical_dedup_combine(expert_outputs, ctx)

    if expert_outputs.numel() == 0:
        assignment_order_outputs = expert_outputs
    else:
        assignment_order_outputs = expert_outputs.index_select(0, ctx.unsort_indices)

    weighted_outputs = assignment_order_outputs * ctx.recv_assignment_weights.to(assignment_order_outputs.dtype)
    combine_input, combine_input_splits = _aggregate_weighted_outputs(
        weighted_outputs,
        ctx.recv_source_token_indices,
        ctx.assignment_recv_splits,
    )
    partial_outputs = _call_all_to_all(ctx.ep_group, combine_input, ctx.unique_send_splits, combine_input_splits)

    final_hidden_states = torch.zeros(
        (ctx.num_local_tokens, ctx.hidden_size),
        dtype=torch.float32,
        device=partial_outputs.device,
    )
    if partial_outputs.numel() > 0:
        final_hidden_states.scatter_add_(
            0,
            ctx.local_unique_token_indices.unsqueeze(1).expand(-1, ctx.hidden_size),
            partial_outputs.float(),
        )
    return final_hidden_states.to(partial_outputs.dtype)
