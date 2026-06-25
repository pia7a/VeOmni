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

from ....utils.import_utils import is_torch_npu_available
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
    stage1_group: dist.ProcessGroup | None = None
    stage2_group: dist.ProcessGroup | None = None
    recv_unique_indices: torch.Tensor | None = None
    stage1_unique_send_splits: list[int] | None = None
    stage1_unique_recv_splits: list[int] | None = None
    stage2_unique_send_splits: list[int] | None = None
    stage2_unique_recv_splits: list[int] | None = None
    stage2_send_stage1_unique_indices: torch.Tensor | None = None



@dataclass(frozen=True)
class HierarchicalProcessGroups:
    stage1_group: dist.ProcessGroup | None
    stage2_group: dist.ProcessGroup | None
    stage1_ep_ranks: tuple[int, ...]
    stage2_ep_ranks: tuple[int, ...]


_HIERARCHICAL_GROUP_CACHE: dict[tuple[tuple[int, ...], int, int], HierarchicalProcessGroups] = {}


def _get_ep_global_ranks(group: dist.ProcessGroup | None, ep_size: int) -> tuple[int, ...]:
    if group is None or not dist.is_initialized():
        return tuple(range(ep_size))
    ranks = tuple(int(rank) for rank in dist.get_process_group_ranks(group))
    if len(ranks) != ep_size:
        raise RuntimeError(f"HierMoE EP group rank mismatch: expected {ep_size} ranks, got {len(ranks)}.")
    return ranks


def _new_hiermoe_group(global_ranks: tuple[int, ...]) -> dist.ProcessGroup | None:
    if len(global_ranks) <= 1:
        return None
    return dist.new_group(ranks=list(global_ranks))


def _collect_ep_global_rank_groups(ep_global_ranks: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    gathered: list[tuple[int, ...] | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, ep_global_ranks)
    return tuple(sorted({tuple(ranks) for ranks in gathered if ranks is not None}))


def _create_hierarchical_process_groups_for_ep(
    ep_global_ranks: tuple[int, ...],
    ep_size: int,
    intra_size: int,
    current_global_rank: int,
    current_ep_rank: int | None = None,
) -> None:
    if len(ep_global_ranks) != ep_size:
        raise RuntimeError(
            f"HierMoE EP group rank mismatch: expected {ep_size} ranks, got {len(ep_global_ranks)}."
        )

    num_nodes = ep_size // intra_size
    rank_is_member = current_global_rank in ep_global_ranks
    stage1_group: dist.ProcessGroup | None = None
    stage2_group: dist.ProcessGroup | None = None
    stage1_ep_ranks: tuple[int, ...] | None = None
    stage2_ep_ranks: tuple[int, ...] | None = None

    for local_offset in range(intra_size):
        ep_ranks = tuple(local_offset + node_idx * intra_size for node_idx in range(num_nodes))
        global_ranks = tuple(ep_global_ranks[rank] for rank in ep_ranks)
        group = _new_hiermoe_group(global_ranks)
        if current_global_rank in global_ranks:
            stage1_group = group
            stage1_ep_ranks = ep_ranks

    for node_idx in range(num_nodes):
        ep_ranks = tuple(node_idx * intra_size + local_offset for local_offset in range(intra_size))
        global_ranks = tuple(ep_global_ranks[rank] for rank in ep_ranks)
        group = _new_hiermoe_group(global_ranks)
        if current_global_rank in global_ranks:
            stage2_group = group
            stage2_ep_ranks = ep_ranks

    if not rank_is_member:
        return

    ep_rank = ep_global_ranks.index(current_global_rank) if current_ep_rank is None else int(current_ep_rank)
    if stage1_ep_ranks is None or stage2_ep_ranks is None:
        raise RuntimeError("HierMoE failed to assign the current rank to hierarchical process groups.")
    _HIERARCHICAL_GROUP_CACHE[(ep_global_ranks, ep_rank, intra_size)] = HierarchicalProcessGroups(
        stage1_group=stage1_group,
        stage2_group=stage2_group,
        stage1_ep_ranks=stage1_ep_ranks,
        stage2_ep_ranks=stage2_ep_ranks,
    )


def _get_hierarchical_process_groups(
    ep_group: dist.ProcessGroup | None,
    ep_size: int,
    ep_rank: int,
    intra_size: int,
) -> HierarchicalProcessGroups:
    if ep_group is None or not dist.is_initialized():
        return HierarchicalProcessGroups(None, None, tuple(range(ep_size)), tuple(range(ep_size)))

    ep_global_ranks = _get_ep_global_ranks(ep_group, ep_size)
    cache_key = (ep_global_ranks, ep_rank, intra_size)
    cached = _HIERARCHICAL_GROUP_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise RuntimeError(
        "HierMoE hierarchical process groups were not initialized before forward. "
        "Call configure_hiermoe() on all ranks before the first training step."
    )


def _select_splits(split_sizes: list[int], ranks: tuple[int, ...]) -> list[int]:
    return [int(split_sizes[rank]) for rank in ranks]


def warmup_hierarchical_process_groups(
    ep_group: dist.ProcessGroup | None,
    ep_size: int,
    intra_size: int,
) -> None:
    if ep_group is None or not dist.is_initialized() or intra_size <= 1 or intra_size >= ep_size:
        return
    if ep_size % intra_size != 0:
        raise RuntimeError(f"Invalid HierMoE 2D intra_size={intra_size} for ep_size={ep_size}.")
    ep_global_ranks = _get_ep_global_ranks(ep_group, ep_size)
    ep_rank = dist.get_rank(ep_group)
    current_global_rank = dist.get_rank()
    for global_ranks in _collect_ep_global_rank_groups(ep_global_ranks):
        current_ep_rank = ep_rank if global_ranks == ep_global_ranks else None
        _create_hierarchical_process_groups_for_ep(
            global_ranks, ep_size, intra_size, current_global_rank, current_ep_rank=current_ep_rank
        )
    _get_hierarchical_process_groups(ep_group, ep_size, ep_rank, intra_size)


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
    input_total = sum(int(size) for size in input_splits)
    output_total = sum(int(size) for size in output_splits)
    if input_total != int(tensor.shape[0]):
        rank = dist.get_rank(group)
        raise RuntimeError(
            "HierMoE all_to_all input split mismatch: "
            f"rank={rank} tensor_rows={int(tensor.shape[0])} input_total={input_total} "
            f"output_total={output_total} input_splits={input_splits} output_splits={output_splits}"
        )
    if output_total < 0:
        rank = dist.get_rank(group)
        raise RuntimeError(
            "HierMoE all_to_all output split mismatch: "
            f"rank={rank} output_total={output_total} output_splits={output_splits}"
        )
    return all_to_all(group, tensor, output_splits, input_splits)


def _split_tensor_to_list(split_sizes: torch.Tensor) -> list[int]:
    # all_to_all_single consumes Python split sizes; the CPU copy must be complete before returning.
    cpu_sizes = split_sizes.detach().to(torch.device("cpu"))
    return [int(size) for size in cpu_sizes.tolist()]


def _exchange_split_sizes(local_splits: list[int], group: dist.ProcessGroup | None, device: torch.device) -> list[int]:
    return _exchange_split_sizes_many([local_splits], group, device)[0]


def _exchange_split_sizes_many(
    local_splits_list: list[list[int]], group: dist.ProcessGroup | None, device: torch.device
) -> list[list[int]]:
    if not local_splits_list:
        return []
    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return [list(local_splits) for local_splits in local_splits_list]

    ep_size = dist.get_world_size(group)
    local = torch.tensor(local_splits_list, dtype=torch.int64, device=device).t().contiguous()
    if local.shape[0] != ep_size:
        raise RuntimeError(
            f"HierMoE split-size exchange expected {ep_size} splits per list, got shape={tuple(local.shape)}."
        )
    exchanged = torch.empty_like(local)
    dist.all_to_all_single(exchanged, local, group=group)
    return [_split_tensor_to_list(exchanged[:, split_idx]) for split_idx in range(local.shape[1])]


def _repeat_ranks(split_sizes: list[int], device: torch.device) -> torch.Tensor:
    pieces = [
        torch.full((int(size),), rank, dtype=torch.long, device=device)
        for rank, size in enumerate(split_sizes)
        if int(size) > 0
    ]
    if not pieces:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(pieces, dim=0)


def _repeat_rank_values(split_sizes: list[int], rank_values: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if len(split_sizes) != len(rank_values):
        raise RuntimeError(
            f"HierMoE split/rank mismatch: {len(split_sizes)} split sizes for {len(rank_values)} rank values."
        )
    pieces = [
        torch.full((int(size),), int(rank), dtype=torch.long, device=device)
        for size, rank in zip(split_sizes, rank_values)
        if int(size) > 0
    ]
    if not pieces:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(pieces, dim=0)


def _sort_assignments_by_local_expert(
    assignment_tokens: torch.Tensor,
    local_expert_ids: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens_per_local_expert = torch.bincount(local_expert_ids, minlength=num_local_experts)
    if local_expert_ids.numel() == 0:
        return (
            assignment_tokens,
            torch.empty((0,), dtype=torch.long, device=assignment_tokens.device),
            tokens_per_local_expert,
        )

    grouped_indices = [
        torch.nonzero(local_expert_ids == expert_id, as_tuple=False).flatten()
        for expert_id in range(num_local_experts)
    ]
    sort_indices = torch.cat(grouped_indices, dim=0)
    unsort_indices = torch.empty_like(sort_indices)
    unsort_indices.scatter_(
        0,
        sort_indices,
        torch.arange(sort_indices.numel(), dtype=torch.long, device=sort_indices.device),
    )
    return assignment_tokens.index_select(0, sort_indices), unsort_indices, tokens_per_local_expert



def _sort_key_indices(reference_tensor: torch.Tensor, sort_keys: torch.Tensor) -> torch.Tensor:
    if reference_tensor.device.type == "npu" and is_torch_npu_available():
        import torch_npu

        dummy_hidden = reference_tensor.new_empty((sort_keys.shape[0], 1))
        _, row_ids_map = torch_npu.npu_moe_token_permute(dummy_hidden, sort_keys.to(torch.int32))
        flat_positions = torch.arange(sort_keys.numel(), dtype=torch.long, device=reference_tensor.device)
        sort_indices = torch.empty_like(flat_positions)
        sort_indices.scatter_(0, row_ids_map.to(torch.long), flat_positions)
        return sort_indices

    return torch.argsort(sort_keys)


def _sort_flat_assignments_by_rank_token(
    hidden_states: torch.Tensor,
    target_ranks: torch.Tensor,
    flat_ranks: torch.Tensor,
    flat_tokens: torch.Tensor,
    key_stride: int,
) -> torch.Tensor:
    del target_ranks
    return _sort_key_indices(hidden_states, flat_ranks * key_stride + flat_tokens)

def _build_local_payload(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
    ep_size: int,
    physical_experts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], torch.Tensor]:
    device = hidden_states.device
    num_local_experts = num_experts // ep_size
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
        routing_weights = routing_weights.unsqueeze(-1)
    routed_experts = selected_experts if physical_experts is None else physical_experts
    if routed_experts.ndim == 1:
        routed_experts = routed_experts.unsqueeze(-1)

    num_tokens, top_k = routed_experts.shape
    target_ranks = torch.div(routed_experts, num_local_experts, rounding_mode="floor")
    flat_ranks = target_ranks.reshape(-1).to(torch.long)
    flat_tokens = (
        torch.arange(num_tokens, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    flat_experts = routed_experts.reshape(-1).to(torch.long)
    flat_weights = routing_weights.reshape(-1)

    assignment_send_splits_tensor = torch.bincount(flat_ranks, minlength=ep_size)
    assignment_send_splits = _split_tensor_to_list(assignment_send_splits_tensor)
    if flat_ranks.numel() == 0:
        return (
            _empty_2d(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=device),
            _empty_2d(0, 3, dtype=torch.int32, device=device),
            _empty_2d(0, 1, dtype=routing_weights.dtype, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            [0 for _ in range(ep_size)],
            assignment_send_splits,
            target_ranks,
        )

    key_stride = max(1, num_tokens)
    sort_indices = _sort_flat_assignments_by_rank_token(
        hidden_states,
        target_ranks,
        flat_ranks,
        flat_tokens,
        key_stride,
    )
    sorted_keys = (flat_ranks * key_stride + flat_tokens).index_select(0, sort_indices)
    sorted_ranks = flat_ranks.index_select(0, sort_indices)
    sorted_tokens = flat_tokens.index_select(0, sort_indices)
    sorted_experts = flat_experts.index_select(0, sort_indices)
    sorted_weights = flat_weights.index_select(0, sort_indices)

    unique_keys, unique_inverse = torch.unique_consecutive(sorted_keys, return_inverse=True)
    unique_ranks = torch.div(unique_keys, key_stride, rounding_mode="floor")
    unique_tokens = unique_keys - unique_ranks * key_stride
    unique_send_splits_tensor = torch.bincount(unique_ranks, minlength=ep_size)
    unique_send_splits = _split_tensor_to_list(unique_send_splits_tensor)

    unique_offsets = _split_offsets(unique_send_splits, device)
    unique_positions = torch.arange(unique_keys.numel(), dtype=torch.long, device=device)
    unique_ordinal_by_unique = unique_positions - unique_offsets.index_select(0, unique_ranks)
    unique_ordinal = unique_ordinal_by_unique.index_select(0, unique_inverse)
    local_expert = sorted_experts - sorted_ranks * num_local_experts

    send_hidden = hidden_states.index_select(0, unique_tokens)
    send_meta = torch.stack((unique_ordinal, local_expert, sorted_tokens), dim=1).to(torch.int32)
    send_weights = sorted_weights.unsqueeze(1)
    return (
        send_hidden,
        send_meta,
        send_weights,
        unique_tokens,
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
    group: dist.ProcessGroup | None,
) -> int:
    state = get_hiermoe_state()
    if state is None:
        return 1
    local_dim = state.perf_model.select_dimension(
        selected_experts=selected_experts,
        num_experts=num_experts,
        hidden_size=hidden_size,
        bytes_per_element=bytes_per_element,
        hierarchy=state.hierarchy,
    )
    if (
        state.hierarchy.selected_dim <= 1
        or group is None
        or not dist.is_initialized()
        or dist.get_world_size(group) == 1
    ):
        return local_dim

    dim_tensor = torch.tensor([local_dim], dtype=torch.int64, device=selected_experts.device)
    dist.all_reduce(dim_tensor, op=dist.ReduceOp.MIN, group=group)
    return int(dim_tensor.item())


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
    physical_experts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    device = hidden_states.device
    num_local_experts = num_experts // ep_size
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
        routing_weights = routing_weights.unsqueeze(-1)
    routed_experts = selected_experts if physical_experts is None else physical_experts
    if routed_experts.ndim == 1:
        routed_experts = routed_experts.unsqueeze(-1)

    num_tokens, top_k = routed_experts.shape
    target_ranks = torch.div(routed_experts, num_local_experts, rounding_mode="floor")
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
    flat_experts = routed_experts.reshape(-1).to(torch.long)
    flat_weights = routing_weights.reshape(-1)

    assignment_send_splits_tensor = torch.bincount(flat_relays, minlength=ep_size)
    assignment_send_splits = _split_tensor_to_list(assignment_send_splits_tensor)
    if flat_relays.numel() == 0:
        return (
            _empty_2d(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=device),
            _empty_2d(0, 4, dtype=torch.int32, device=device),
            _empty_2d(0, 1, dtype=routing_weights.dtype, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            [0 for _ in range(ep_size)],
            assignment_send_splits,
        )

    key_stride = max(1, num_tokens)
    sort_indices = _sort_flat_assignments_by_rank_token(
        hidden_states,
        relay_ranks,
        flat_relays,
        flat_tokens,
        key_stride,
    )
    sorted_keys = (flat_relays * key_stride + flat_tokens).index_select(0, sort_indices)
    sorted_relays = flat_relays.index_select(0, sort_indices)
    sorted_tokens = flat_tokens.index_select(0, sort_indices)
    sorted_experts = flat_experts.index_select(0, sort_indices)
    sorted_target_local_ranks = flat_target_local_ranks.index_select(0, sort_indices)
    sorted_weights = flat_weights.index_select(0, sort_indices)

    unique_keys, unique_inverse = torch.unique_consecutive(sorted_keys, return_inverse=True)
    unique_relays = torch.div(unique_keys, key_stride, rounding_mode="floor")
    unique_tokens = unique_keys - unique_relays * key_stride
    unique_send_splits_tensor = torch.bincount(unique_relays, minlength=ep_size)
    unique_send_splits = _split_tensor_to_list(unique_send_splits_tensor)

    unique_offsets = _split_offsets(unique_send_splits, device)
    unique_positions = torch.arange(unique_keys.numel(), dtype=torch.long, device=device)
    node_unique_ordinal_by_unique = unique_positions - unique_offsets.index_select(0, unique_relays)
    node_unique_ordinal = node_unique_ordinal_by_unique.index_select(0, unique_inverse)
    target_ranks_for_assignments = torch.div(sorted_experts, num_local_experts, rounding_mode="floor")
    local_experts = sorted_experts - target_ranks_for_assignments * num_local_experts

    send_hidden = hidden_states.index_select(0, unique_tokens)
    send_meta = torch.stack(
        (node_unique_ordinal, sorted_target_local_ranks, local_experts, sorted_tokens), dim=1
    ).to(torch.int32)
    send_weights = sorted_weights.unsqueeze(1)
    return send_hidden, send_meta, send_weights, unique_tokens, unique_send_splits, assignment_send_splits

def _build_stage2_payload(
    stage1_hidden: torch.Tensor,
    stage1_meta: torch.Tensor,
    stage1_weights: torch.Tensor,
    stage1_unique_recv_splits: list[int],
    stage1_assignment_recv_splits: list[int],
    stage1_source_ep_ranks: tuple[int, ...],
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
    source_group_ranks = _repeat_ranks(stage1_assignment_recv_splits, device)
    source_ep_ranks = _repeat_rank_values(stage1_assignment_recv_splits, stage1_source_ep_ranks, device)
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
    stage1_unique_indices = stage1_offsets.index_select(0, source_group_ranks) + stage1_meta[:, 0].to(torch.long)
    current_node = ep_rank // intra_size
    target_ranks = current_node * intra_size + stage1_meta[:, 1].to(torch.long)

    assignment_send_splits_tensor = torch.bincount(target_ranks, minlength=ep_size)
    assignment_send_splits = _split_tensor_to_list(assignment_send_splits_tensor)
    key_stride = max(1, int(stage1_hidden.shape[0]))
    sort_keys = target_ranks * key_stride + stage1_unique_indices
    sort_indices = _sort_key_indices(stage1_hidden, sort_keys)
    sorted_keys = sort_keys.index_select(0, sort_indices)
    sorted_target_ranks = target_ranks.index_select(0, sort_indices)
    sorted_stage1_meta = stage1_meta.index_select(0, sort_indices)
    sorted_source_ranks = source_ep_ranks.index_select(0, sort_indices)
    sorted_weights = stage1_weights.reshape(-1).index_select(0, sort_indices)

    unique_keys, unique_inverse = torch.unique_consecutive(sorted_keys, return_inverse=True)
    unique_target_ranks = torch.div(unique_keys, key_stride, rounding_mode="floor")
    unique_stage1_indices = unique_keys - unique_target_ranks * key_stride
    unique_send_splits_tensor = torch.bincount(unique_target_ranks, minlength=ep_size)
    unique_send_splits = _split_tensor_to_list(unique_send_splits_tensor)

    unique_offsets = _split_offsets(unique_send_splits, device)
    unique_positions = torch.arange(unique_keys.numel(), dtype=torch.long, device=device)
    rank_unique_ordinal_by_unique = unique_positions - unique_offsets.index_select(0, unique_target_ranks)
    rank_unique_ordinal = rank_unique_ordinal_by_unique.index_select(0, unique_inverse)

    send_hidden = stage1_hidden.index_select(0, unique_stage1_indices)
    send_meta = torch.stack(
        (
            rank_unique_ordinal,
            sorted_stage1_meta[:, 2].to(torch.long),
            sorted_source_ranks,
            sorted_stage1_meta[:, 3].to(torch.long),
        ),
        dim=1,
    ).to(torch.int32)
    send_weights = sorted_weights.unsqueeze(1)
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
    physical_experts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, RankDedupDispatchContext, torch.Tensor]:
    groups = _get_hierarchical_process_groups(ep_group, ep_size, ep_rank, intra_size)
    (
        stage1_send_hidden,
        stage1_send_meta,
        stage1_send_weights,
        local_unique_token_indices,
        stage1_unique_send_splits_full,
        stage1_assignment_send_splits_full,
    ) = _build_stage1_payload(
        hidden_states,
        selected_experts,
        routing_weights,
        num_experts,
        ep_size,
        ep_rank,
        intra_size,
        physical_experts=physical_experts,
    )
    stage1_unique_send_splits = _select_splits(stage1_unique_send_splits_full, groups.stage1_ep_ranks)
    stage1_assignment_send_splits = _select_splits(stage1_assignment_send_splits_full, groups.stage1_ep_ranks)
    stage1_unique_recv_splits, stage1_assignment_recv_splits = _exchange_split_sizes_many(
        [stage1_unique_send_splits, stage1_assignment_send_splits], groups.stage1_group, hidden_states.device
    )
    stage1_recv_hidden = _call_all_to_all(
        groups.stage1_group, stage1_send_hidden, stage1_unique_recv_splits, stage1_unique_send_splits
    )
    stage1_recv_meta = _call_all_to_all(
        groups.stage1_group, stage1_send_meta, stage1_assignment_recv_splits, stage1_assignment_send_splits
    )
    stage1_recv_weights = _call_all_to_all(
        groups.stage1_group, stage1_send_weights, stage1_assignment_recv_splits, stage1_assignment_send_splits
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
        groups.stage1_ep_ranks,
        ep_size,
        ep_rank,
        intra_size,
    )
    stage2_unique_send_splits = _select_splits(stage2_unique_send_splits, groups.stage2_ep_ranks)
    stage2_assignment_send_splits = _select_splits(stage2_assignment_send_splits, groups.stage2_ep_ranks)
    stage2_unique_recv_splits, stage2_assignment_recv_splits = _exchange_split_sizes_many(
        [stage2_unique_send_splits, stage2_assignment_send_splits], groups.stage2_group, hidden_states.device
    )
    recv_hidden = _call_all_to_all(
        groups.stage2_group, stage2_send_hidden, stage2_unique_recv_splits, stage2_unique_send_splits
    )
    recv_meta = _call_all_to_all(
        groups.stage2_group, stage2_send_meta, stage2_assignment_recv_splits, stage2_assignment_send_splits
    )
    recv_weights = _call_all_to_all(
        groups.stage2_group, stage2_send_weights, stage2_assignment_recv_splits, stage2_assignment_send_splits
    )

    relay_group_ranks = _repeat_ranks(stage2_assignment_recv_splits, hidden_states.device)
    if recv_meta.numel() == 0:
        local_expert_ids = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        assignment_tokens = _empty_2d(
            0,
            hidden_states.shape[-1],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        source_token_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
        recv_unique_indices = torch.empty((0,), dtype=torch.long, device=hidden_states.device)
    else:
        recv_offsets = _split_offsets(stage2_unique_recv_splits, hidden_states.device)
        recv_unique_indices = recv_offsets.index_select(0, relay_group_ranks) + recv_meta[:, 0].to(torch.long)
        assignment_tokens = recv_hidden.index_select(0, recv_unique_indices)
        local_expert_ids = recv_meta[:, 1].to(torch.long)
        source_token_indices = recv_meta[:, 3].to(torch.long)

    permuted_tokens, unsort_indices, tokens_per_local_expert = _sort_assignments_by_local_expert(
        assignment_tokens, local_expert_ids, num_local_experts
    )
    original_assignments = int(selected_experts.numel())
    dedup_tokens = int(sum(stage1_unique_send_splits_full))
    dedup_ratio = 1.0 - (dedup_tokens / max(1, original_assignments))
    ctx = RankDedupDispatchContext(
        ep_group=ep_group,
        stage1_group=groups.stage1_group,
        stage2_group=groups.stage2_group,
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
    layer_key: str | None = None,
) -> tuple[torch.Tensor, RankDedupDispatchContext, torch.Tensor]:
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
    ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
    if num_experts % ep_size != 0:
        raise ValueError(f"Number of experts ({num_experts}) must be divisible by EP size ({ep_size}).")
    num_local_experts = num_experts // ep_size
    state = get_hiermoe_state()
    physical_experts = selected_experts
    if state is not None and state.expert_swap and state.expert_swap_manager is not None:
        if layer_key is None:
            raise RuntimeError(
                "train.hiermoe.expert_swap=true requires fused MoE dispatch to pass a registered layer_key. "
                "Use the OpSlot MoE experts adapter or disable train.hiermoe.expert_swap for direct fused_moe_forward "
                "callers that do not expose their expert module identity."
            )
        if not state.expert_swap_manager.has_layer(layer_key):
            raise RuntimeError(
                f"train.hiermoe.expert_swap=true received unregistered MoE layer_key={layer_key!r}. "
                "Expert Swap cannot safely map logical experts to physical placement for this layer."
            )
        state.expert_swap_manager.record_routing(
            layer_key=layer_key,
            selected_experts=selected_experts,
            hidden_size=hidden_states.shape[-1],
            bytes_per_element=hidden_states.element_size(),
        )
        physical_experts = state.expert_swap_manager.map_logical_to_physical(layer_key, selected_experts)
    selected_dim = _select_dimension(
        selected_experts=physical_experts,
        num_experts=num_experts,
        hidden_size=hidden_states.shape[-1],
        bytes_per_element=hidden_states.element_size(),
        group=ep_group,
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
            physical_experts=physical_experts,
        )

    (
        send_hidden,
        send_meta,
        send_weights,
        local_unique_token_indices,
        unique_send_splits,
        assignment_send_splits,
        _target_ranks,
    ) = _build_local_payload(
        hidden_states,
        selected_experts,
        routing_weights,
        num_experts,
        ep_size,
        physical_experts=physical_experts,
    )

    unique_recv_splits, assignment_recv_splits = _exchange_split_sizes_many(
        [unique_send_splits, assignment_send_splits], ep_group, hidden_states.device
    )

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

    permuted_tokens, unsort_indices, tokens_per_local_expert = _sort_assignments_by_local_expert(
        assignment_tokens, local_expert_ids, num_local_experts
    )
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
        ctx.stage2_group,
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
        ctx.stage1_group,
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
