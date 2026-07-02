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

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
import torch.distributed as dist
from torch import nn


try:
    from torch.distributed._tensor import DTensor
except ImportError:  # pragma: no cover - older torch fallback
    DTensor = ()  # type: ignore[assignment]

from ....utils import logging
from .perf_model import HierMoEPerfModel
from .topology import Hierarchy


logger = logging.get_logger(__name__)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s.", name, raw, default)
        return default


def _env_candidate_shards(name: str) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.lower() == "auto":
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using automatic candidate sharding.", name, raw)
        return 0


_MAX_SWAP_CANDIDATES = _env_int("VEOMNI_HIERMOE_SWAP_MAX_CANDIDATES", 96)
_HOT_EXPERT_CANDIDATES = min(_MAX_SWAP_CANDIDATES, _env_int("VEOMNI_HIERMOE_SWAP_HOT_CANDIDATES", 12))
_COLD_EXPERT_CANDIDATES = min(_MAX_SWAP_CANDIDATES, _env_int("VEOMNI_HIERMOE_SWAP_COLD_CANDIDATES", 12))
_MAX_SWAP_BUCKET_BYTES = _env_int("VEOMNI_HIERMOE_SWAP_BUCKET_MIB", 1024) * 1024 * 1024
_MAX_SWAP_WAVE_BYTES = _env_int("VEOMNI_HIERMOE_SWAP_WAVE_MIB", 2048) * 1024 * 1024
_SWAP_COST_CHUNK_CANDIDATES = min(
    _MAX_SWAP_CANDIDATES,
    _env_int("VEOMNI_HIERMOE_SWAP_COST_CHUNK_CANDIDATES", _MAX_SWAP_CANDIDATES),
)


def _env_flag(name: str) -> bool:
    raw = os.environ.get(name)
    return raw is not None and raw.lower() in {"1", "true", "yes", "on", "y"}


_USE_FAST_2D_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_FAST_2D")
_USE_GLOBAL_2D_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_GLOBAL_2D")
_USE_GLOBAL_HIERARCHY_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_GLOBAL_HIERARCHY")
_USE_LOCAL_CANDIDATE_COUNTS = _env_flag("VEOMNI_HIERMOE_SWAP_LOCAL_CANDIDATES")
_SWAP_CANDIDATE_SHARDS = _env_candidate_shards("VEOMNI_HIERMOE_SWAP_CANDIDATE_SHARDS")


def _full_timing_range(section: str):
    if not _env_flag("VEOMNI_FULL_PROFILE_ENABLE"):
        return nullcontext()
    try:
        from ....utils.full_timing_profiler import get_active_full_timing_profiler

        profiler = get_active_full_timing_profiler()
    except Exception:
        profiler = None
    if profiler is None:
        return nullcontext()
    return profiler.cuda_range(section)


@dataclass
class ExpertPlacement:
    logical_to_physical: tuple[int, ...]

    @classmethod
    def identity(cls, num_experts: int) -> "ExpertPlacement":
        return cls(logical_to_physical=tuple(range(num_experts)))

    def swapped(self, lhs: int, rhs: int) -> "ExpertPlacement":
        mapping = list(self.logical_to_physical)
        mapping[lhs], mapping[rhs] = mapping[rhs], mapping[lhs]
        return ExpertPlacement(logical_to_physical=tuple(mapping))


@dataclass
class ExpertLayerState:
    key: str
    module_id: int
    num_experts: int
    num_local_experts: int
    gate_up_proj: torch.nn.Parameter
    down_proj: torch.nn.Parameter
    logical_to_physical: torch.Tensor
    latest_selected_experts: torch.Tensor | None = None
    latest_hidden_size: int = 0
    latest_bytes_per_element: int = 0
    is_identity: bool = True
    _device_mapping_cache: dict[torch.device, torch.Tensor] = field(default_factory=dict)

    def invalidate_cache(self) -> None:
        self._device_mapping_cache.clear()

    def refresh_identity(self) -> None:
        identity = torch.arange(self.num_experts, dtype=torch.long)
        self.is_identity = torch.equal(self.logical_to_physical.cpu(), identity)

    def mapping_for_device(self, device: torch.device) -> torch.Tensor:
        cached = self._device_mapping_cache.get(device)
        if cached is None:
            cached = self.logical_to_physical.to(device=device, non_blocking=True)
            self._device_mapping_cache[device] = cached
        return cached


@dataclass(frozen=True)
class _SwapTensorEntry:
    tensor: torch.Tensor
    lhs_slot: int
    rhs_slot: int


@dataclass(frozen=True)
class _LayerSwapPlan:
    layer_key: str
    logical_lhs: int
    logical_rhs: int
    lhs_rank: int
    rhs_rank: int
    entries: tuple[_SwapTensorEntry, ...]


@dataclass(frozen=True)
class _OptimizerParamBinding:
    optimizer: Any
    group: dict[str, Any]


_SwapBucketItem = tuple[torch.Tensor, int, torch.Tensor, int, int]


def _is_dtensor(tensor: torch.Tensor) -> bool:
    return bool(DTensor) and isinstance(tensor, DTensor)


def _local_tensor_view(tensor: torch.Tensor) -> torch.Tensor:
    if not _is_dtensor(tensor):
        return tensor
    local = tensor.to_local()
    if tuple(local.shape) != tuple(tensor.shape):
        raise NotImplementedError(
            "HierMoE expert swap requires complete local expert tensors. "
            f"Got DTensor global shape {tuple(tensor.shape)} and local shape {tuple(local.shape)}."
        )
    return local


def _slot_tensor(tensor: torch.Tensor, slot: int) -> torch.Tensor:
    local = _local_tensor_view(tensor)
    return local.detach()[slot : slot + 1].contiguous()


def _empty_slot_like(tensor: torch.Tensor) -> torch.Tensor:
    local = _local_tensor_view(tensor)
    return torch.empty((0, *local.shape[1:]), dtype=local.dtype, device=local.device)


def _ep_global_rank(ep_group: dist.ProcessGroup | None, ep_rank: int) -> int:
    if ep_group is None:
        return int(ep_rank)
    try:
        return int(dist.get_global_rank(ep_group, int(ep_rank)))
    except (AttributeError, RuntimeError, ValueError):
        return int(ep_rank)


def _swap_local_slot(tensor: torch.Tensor, lhs_slot: int, rhs_slot: int) -> None:
    local_tensor = _local_tensor_view(tensor)
    tmp = local_tensor.detach()[lhs_slot].clone()
    local_tensor.detach()[lhs_slot].copy_(local_tensor.detach()[rhs_slot])
    local_tensor.detach()[rhs_slot].copy_(tmp)


def _chunk_swap_bucket(bucket: list[_SwapBucketItem]) -> list[list[_SwapBucketItem]]:
    chunks: list[list[_SwapBucketItem]] = []
    current: list[_SwapBucketItem] = []
    current_nbytes = 0
    for item in bucket:
        item_nbytes = item[4]
        if current and current_nbytes + item_nbytes > _MAX_SWAP_BUCKET_BYTES:
            chunks.append(current)
            current = []
            current_nbytes = 0
        current.append(item)
        current_nbytes += item_nbytes
    if current:
        chunks.append(current)
    return chunks


def _pack_swap_chunk(chunk: list[_SwapBucketItem]) -> torch.Tensor:
    send_parts = [entry[2] for entry in chunk]
    return torch.cat(send_parts, dim=0) if len(send_parts) > 1 else send_parts[0]


def _swap_chunk_nbytes(chunk: list[_SwapBucketItem]) -> int:
    return sum(item[4] for item in chunk)


def _unpack_swap_chunk(recv_buffer: torch.Tensor, chunk: list[_SwapBucketItem]) -> None:
    offset = 0
    for local_tensor, local_slot, _send_view, numel, _nbytes in chunk:
        recv_view = recv_buffer[offset : offset + numel].view_as(local_tensor.detach()[local_slot])
        local_tensor.detach()[local_slot].copy_(recv_view)
        offset += numel


@torch.no_grad()
def _exchange_or_swap_slot_entries(
    entries: Iterable[_SwapTensorEntry],
    lhs_rank: int,
    rhs_rank: int,
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    entry_list = list(entries)
    if lhs_rank == rhs_rank:
        if ep_rank == lhs_rank:
            for entry in entry_list:
                _swap_local_slot(entry.tensor, entry.lhs_slot, entry.rhs_slot)
        return

    if ep_group is None or ep_size <= 1 or ep_rank not in (lhs_rank, rhs_rank):
        return

    peer_rank = rhs_rank if ep_rank == lhs_rank else lhs_rank
    peer_global_rank = _ep_global_rank(ep_group, peer_rank)

    buckets: dict[tuple[torch.device, torch.dtype], list[_SwapBucketItem]] = defaultdict(list)
    for entry in entry_list:
        local_slot = entry.lhs_slot if ep_rank == lhs_rank else entry.rhs_slot
        local_tensor = _local_tensor_view(entry.tensor)
        slot_view = local_tensor.detach()[local_slot]
        send_view = slot_view.contiguous().view(-1)
        numel = int(send_view.numel())
        nbytes = numel * int(send_view.element_size())
        buckets[(send_view.device, send_view.dtype)].append((local_tensor, int(local_slot), send_view, numel, nbytes))

    for bucket in buckets.values():
        for chunk in _chunk_swap_bucket(bucket):
            send_buffer = _pack_swap_chunk(chunk)
            recv_buffer = torch.empty_like(send_buffer)
            works = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, send_buffer, peer_global_rank),
                    dist.P2POp(dist.irecv, recv_buffer, peer_global_rank),
                ]
            )
            for work in works:
                work.wait()

            _unpack_swap_chunk(recv_buffer, chunk)


@torch.no_grad()
def _exchange_or_swap_grouped_slot_entries(
    grouped_entries: dict[tuple[int, int], list[_SwapTensorEntry]],
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    remote_buckets: dict[tuple[torch.device, torch.dtype], dict[int, list[_SwapBucketItem]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for (lhs_rank, rhs_rank), entry_list in sorted(grouped_entries.items()):
        if lhs_rank == rhs_rank:
            if ep_rank == lhs_rank:
                for entry in entry_list:
                    _swap_local_slot(entry.tensor, entry.lhs_slot, entry.rhs_slot)
            continue

        if ep_group is None or ep_size <= 1 or ep_rank not in (lhs_rank, rhs_rank):
            continue

        peer_rank = rhs_rank if ep_rank == lhs_rank else lhs_rank
        peer_global_rank = _ep_global_rank(ep_group, peer_rank)
        for entry in entry_list:
            local_slot = entry.lhs_slot if ep_rank == lhs_rank else entry.rhs_slot
            local_tensor = _local_tensor_view(entry.tensor)
            slot_view = local_tensor.detach()[local_slot]
            send_view = slot_view.contiguous().view(-1)
            numel = int(send_view.numel())
            nbytes = numel * int(send_view.element_size())
            remote_buckets[(send_view.device, send_view.dtype)][peer_global_rank].append(
                (local_tensor, int(local_slot), send_view, numel, nbytes)
            )

    for peer_buckets in remote_buckets.values():
        peer_chunks = [
            (peer_global_rank, _chunk_swap_bucket(bucket))
            for peer_global_rank, bucket in sorted(peer_buckets.items())
            if bucket
        ]
        chunk_indices = [0 for _ in peer_chunks]
        while any(index < len(chunks) for index, (_peer_global_rank, chunks) in zip(chunk_indices, peer_chunks)):
            ops: list[dist.P2POp] = []
            descriptors: list[tuple[torch.Tensor, torch.Tensor, list[_SwapBucketItem]]] = []
            wave_nbytes = 0
            for idx, (peer_global_rank, chunks) in enumerate(peer_chunks):
                if chunk_indices[idx] >= len(chunks):
                    continue
                chunk = chunks[chunk_indices[idx]]
                chunk_nbytes = _swap_chunk_nbytes(chunk)
                if ops and wave_nbytes + 2 * chunk_nbytes > _MAX_SWAP_WAVE_BYTES:
                    continue
                chunk_indices[idx] += 1
                wave_nbytes += 2 * chunk_nbytes
                send_buffer = _pack_swap_chunk(chunk)
                recv_buffer = torch.empty_like(send_buffer)
                ops.extend(
                    [
                        dist.P2POp(dist.isend, send_buffer, peer_global_rank),
                        dist.P2POp(dist.irecv, recv_buffer, peer_global_rank),
                    ]
                )
                descriptors.append((send_buffer, recv_buffer, chunk))

            if not ops:
                continue
            works = dist.batch_isend_irecv(ops)
            for work in works:
                work.wait()
            for _send_buffer, recv_buffer, chunk in descriptors:
                _unpack_swap_chunk(recv_buffer, chunk)


@torch.no_grad()
def _exchange_or_swap_grouped_slot_entries_collective(
    grouped_entries: dict[tuple[int, int], list[_SwapTensorEntry]],
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    remote_buckets: dict[tuple[torch.device, torch.dtype], dict[int, list[_SwapBucketItem]]] = defaultdict(
        lambda: defaultdict(list)
    )
    active_bucket_keys: set[tuple[torch.device, torch.dtype]] = set()

    for (lhs_rank, rhs_rank), entry_list in sorted(grouped_entries.items()):
        if lhs_rank == rhs_rank:
            if ep_rank == lhs_rank:
                for entry in entry_list:
                    _swap_local_slot(entry.tensor, entry.lhs_slot, entry.rhs_slot)
            continue

        for entry in entry_list:
            local_tensor = _local_tensor_view(entry.tensor)
            active_bucket_keys.add((local_tensor.device, local_tensor.dtype))

        if ep_group is None or ep_size <= 1 or ep_rank not in (lhs_rank, rhs_rank):
            continue

        peer_rank = rhs_rank if ep_rank == lhs_rank else lhs_rank
        for entry in entry_list:
            local_slot = entry.lhs_slot if ep_rank == lhs_rank else entry.rhs_slot
            local_tensor = _local_tensor_view(entry.tensor)
            slot_view = local_tensor.detach()[local_slot]
            send_view = slot_view.contiguous().view(-1)
            numel = int(send_view.numel())
            nbytes = numel * int(send_view.element_size())
            remote_buckets[(send_view.device, send_view.dtype)][peer_rank].append(
                (local_tensor, int(local_slot), send_view, numel, nbytes)
            )

    if ep_group is None or ep_size <= 1:
        return

    def _bucket_sort_key(key: tuple[torch.device, torch.dtype]) -> tuple[str, int, str]:
        device, dtype = key
        return (device.type, -1 if device.index is None else int(device.index), str(dtype))

    for device, dtype in sorted(active_bucket_keys, key=_bucket_sort_key):
        peer_buckets = remote_buckets.get((device, dtype), {})
        send_split_tensor = torch.zeros((ep_size,), dtype=torch.long, device=device)
        for peer_rank, bucket in peer_buckets.items():
            send_split_tensor[int(peer_rank)] = sum(item[3] for item in bucket)

        recv_split_tensor = torch.empty_like(send_split_tensor)
        dist.all_to_all_single(recv_split_tensor, send_split_tensor, group=ep_group)
        input_splits = [int(value) for value in send_split_tensor.detach().cpu().tolist()]
        output_splits = [int(value) for value in recv_split_tensor.detach().cpu().tolist()]

        send_buffer = torch.empty((sum(input_splits),), dtype=dtype, device=device)
        offset = 0
        for peer_rank in range(ep_size):
            bucket = peer_buckets.get(peer_rank, ())
            if not bucket:
                continue
            packed = _pack_swap_chunk(bucket)
            send_buffer[offset : offset + packed.numel()].copy_(packed)
            offset += packed.numel()

        recv_buffer = torch.empty((sum(output_splits),), dtype=dtype, device=device)
        dist.all_to_all_single(
            recv_buffer,
            send_buffer,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=ep_group,
        )

        offset = 0
        for peer_rank, split_size in enumerate(output_splits):
            if split_size <= 0:
                continue
            bucket = peer_buckets.get(peer_rank)
            if not bucket:
                raise RuntimeError(
                    f"Expert Swap collective exchange received {split_size} values from rank {peer_rank} "
                    "without a matching local swap plan."
                )
            expected = sum(item[3] for item in bucket)
            if split_size != expected:
                raise RuntimeError(
                    f"Expert Swap collective exchange split mismatch from rank {peer_rank}: "
                    f"expected {expected}, got {split_size}."
                )
            _unpack_swap_chunk(recv_buffer[offset : offset + split_size], bucket)
            offset += split_size


@torch.no_grad()
def _exchange_or_swap_slots(
    tensors: Iterable[torch.Tensor],
    lhs_rank: int,
    lhs_slot: int,
    rhs_rank: int,
    rhs_slot: int,
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    entries = tuple(_SwapTensorEntry(tensor=tensor, lhs_slot=lhs_slot, rhs_slot=rhs_slot) for tensor in tensors)
    _exchange_or_swap_slot_entries(entries, lhs_rank, rhs_rank, ep_rank, ep_size, ep_group)


@torch.no_grad()
def _exchange_or_swap_slot(
    tensor: torch.Tensor,
    lhs_rank: int,
    lhs_slot: int,
    rhs_rank: int,
    rhs_slot: int,
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    _exchange_or_swap_slots((tensor,), lhs_rank, lhs_slot, rhs_rank, rhs_slot, ep_rank, ep_size, ep_group)


def _iter_leaf_optimizers(optimizer: Any) -> Iterable[Any]:
    if optimizer is None:
        return ()
    if hasattr(optimizer, "optimizers_dict"):
        return tuple(optimizer.optimizers_dict.values())
    return (optimizer,)


def _optimizer_has_param(optimizer: Any, param: torch.nn.Parameter) -> bool:
    return any(any(group_param is param for group_param in group["params"]) for group in optimizer.param_groups)


def _param_group_for_param(optimizer: Any, param: torch.nn.Parameter) -> dict[str, Any] | None:
    for group in optimizer.param_groups:
        if any(group_param is param for group_param in group["params"]):
            return group
    return None


def _step_device(param: torch.nn.Parameter, group: dict[str, Any]) -> torch.device:
    if bool(group.get("capturable", False)) or bool(group.get("fused", False)):
        return param.device
    return torch.device("cpu")


def _ensure_optimizer_state_for_group(
    optimizer: Any, param: torch.nn.Parameter, group: dict[str, Any]
) -> dict[str, Any] | None:
    state = optimizer.state[param]
    if state:
        return state

    opt_name = type(optimizer).__name__
    if opt_name == "AdamW":
        state["step"] = torch.zeros((), dtype=torch.float32, device=_step_device(param, group))
        state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
        state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
        if bool(group.get("amsgrad", False)):
            state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
    elif opt_name == "AnyPrecisionAdamW":
        state["step"] = torch.tensor(0.0)
        state["exp_avg"] = torch.zeros_like(param, dtype=group["momentum_dtype"])
        state["exp_avg_sq"] = torch.zeros_like(param, dtype=group["variance_dtype"])
        if bool(group.get("use_kahan_summation", False)):
            state["compensation"] = torch.zeros_like(param, dtype=group["compensation_buffer_dtype"])
    elif opt_name == "DistributedMuon":
        state["momentum_buffer"] = torch.zeros_like(param, memory_format=torch.preserve_format)
    else:
        raise NotImplementedError(
            f"HierMoE expert swap does not know how to initialize optimizer state for {opt_name}."
        )
    return state


def _ensure_optimizer_state(optimizer: Any, param: torch.nn.Parameter) -> dict[str, Any] | None:
    if not _optimizer_has_param(optimizer, param):
        return None

    group = _param_group_for_param(optimizer, param)
    if group is None:
        return None

    return _ensure_optimizer_state_for_group(optimizer, param, group)


def _build_optimizer_param_bindings(optimizer: Any) -> dict[int, tuple[_OptimizerParamBinding, ...]]:
    bindings: dict[int, list[_OptimizerParamBinding]] = defaultdict(list)
    for opt in _iter_leaf_optimizers(optimizer):
        for group in opt.param_groups:
            for param in group["params"]:
                bindings[id(param)].append(_OptimizerParamBinding(opt, group))
    return {param_id: tuple(items) for param_id, items in bindings.items()}


@torch.no_grad()
def _swap_optimizer_state_slots(
    optimizer: Any,
    param: torch.nn.Parameter,
    lhs_rank: int,
    lhs_slot: int,
    rhs_rank: int,
    rhs_slot: int,
    ep_rank: int,
    ep_size: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    for opt in _iter_leaf_optimizers(optimizer):
        state = _ensure_optimizer_state(opt, param)
        if not state:
            continue
        for value in state.values():
            if not torch.is_tensor(value):
                continue
            if tuple(_local_tensor_view(value).shape) != tuple(_local_tensor_view(param).shape):
                continue
            _exchange_or_swap_slot(value, lhs_rank, lhs_slot, rhs_rank, rhs_slot, ep_rank, ep_size, ep_group)


def _optimizer_state_slot_tensors(optimizer: Any, param: torch.nn.Parameter) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for opt in _iter_leaf_optimizers(optimizer):
        state = _ensure_optimizer_state(opt, param)
        if not state:
            continue
        for value in state.values():
            if not torch.is_tensor(value):
                continue
            if tuple(_local_tensor_view(value).shape) != tuple(_local_tensor_view(param).shape):
                continue
            tensors.append(value)
    return tensors


def _optimizer_state_slot_tensors_from_bindings(
    bindings: Iterable[_OptimizerParamBinding], param: torch.nn.Parameter
) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for binding in bindings:
        state = _ensure_optimizer_state_for_group(binding.optimizer, param, binding.group)
        if not state:
            continue
        for value in state.values():
            if not torch.is_tensor(value):
                continue
            if tuple(_local_tensor_view(value).shape) != tuple(_local_tensor_view(param).shape):
                continue
            tensors.append(value)
    return tensors


def _smooth_cost(per_dim_costs: list[float], gamma: float) -> float:
    if not per_dim_costs:
        return float("inf")
    cost_tensor = torch.tensor(per_dim_costs, dtype=torch.float64)
    return float(torch.logsumexp(cost_tensor * gamma, dim=0).item() / gamma)


def _smooth_cost_tensor(per_dim_costs: torch.Tensor, gamma: float) -> torch.Tensor:
    if per_dim_costs.numel() == 0:
        return torch.full((0,), float("inf"), dtype=torch.float32, device=per_dim_costs.device)
    return torch.logsumexp(per_dim_costs * float(gamma), dim=-1) / float(gamma)


def _as_batched_experts(selected_experts: torch.Tensor) -> torch.Tensor:
    selected_experts = selected_experts.to(torch.long)
    if selected_experts.ndim == 1:
        return selected_experts.view(1, -1, 1)
    if selected_experts.ndim == 2:
        return selected_experts.unsqueeze(0)
    return selected_experts


def _duplicate_free_counts_by_rank_batched(
    physical_experts: torch.Tensor,
    num_experts: int,
    ep_size: int,
) -> torch.Tensor:
    num_local_experts = max(1, num_experts // ep_size)
    return _duplicate_free_counts_by_expert_group_batched(physical_experts, num_experts, num_local_experts)


def _duplicate_free_counts_by_expert_group_batched(
    physical_experts: torch.Tensor,
    num_experts: int,
    group_size: int,
) -> torch.Tensor:
    if num_experts % group_size != 0:
        raise ValueError(f"num_experts={num_experts} must be divisible by group_size={group_size}.")
    physical_experts = _as_batched_experts(physical_experts)
    num_groups = num_experts // group_size
    target_groups = torch.div(physical_experts, group_size, rounding_mode="floor")
    token_group_hits = torch.zeros(
        (*target_groups.shape[:-1], num_groups),
        dtype=torch.float32,
        device=physical_experts.device,
    )
    token_group_hits.scatter_(dim=-1, index=target_groups, value=1.0)
    return token_group_hits.sum(dim=-2)


def _estimate_physical_costs(
    physical_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
) -> torch.Tensor:
    physical_experts = _as_batched_experts(physical_experts)
    batch_size = physical_experts.shape[0]
    per_dim_costs: list[torch.Tensor] = []
    max_dim = max(1, int(hierarchy.selected_dim))
    for dim in range(1, max_dim + 1):
        if dim <= 1:
            counts = _duplicate_free_counts_by_rank_batched(physical_experts, num_experts, hierarchy.ep_size)
            n_a2a = float(hierarchy.ep_size * hidden_size * bytes_per_element) * counts.max(dim=1).values
            per_dim_costs.append(perf_model.a2a.alpha + n_a2a * perf_model.a2a.beta)
            continue

        group_sizes = hierarchy.group_sizes[: dim - 1]
        total = torch.zeros((batch_size,), dtype=torch.float32, device=physical_experts.device)
        previous_u = 1
        for idx, u_i in enumerate(group_sizes):
            expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // u_i))
            counts = _duplicate_free_counts_by_expert_group_batched(
                physical_experts,
                num_experts,
                expert_group_size,
            )
            n_inter = float((u_i / previous_u) * hidden_size * bytes_per_element) * counts.max(dim=1).values
            link = perf_model.inter[min(idx, len(perf_model.inter) - 1)]
            total = total + link.alpha + n_inter * link.beta
            previous_u = u_i

        intra_group_size = max(1, num_experts // hierarchy.ep_size)
        intra_counts = _duplicate_free_counts_by_expert_group_batched(physical_experts, num_experts, intra_group_size)
        n_intra = float((hierarchy.ep_size / previous_u) * hidden_size * bytes_per_element) * (
            intra_counts.max(dim=1).values
        )
        total = total + perf_model.intra.alpha + n_intra * perf_model.intra.beta
        per_dim_costs.append(total)

    return _smooth_cost_tensor(torch.stack(per_dim_costs, dim=1), gamma)


def _estimate_swap_pair_costs_fast_2d(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    logical_to_physical: torch.Tensor,
    candidate_pairs: list[tuple[int, int]] | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    max_dim = max(1, int(hierarchy.selected_dim))
    if max_dim > 2:
        return None

    selected_experts = selected_experts.to(torch.long)
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    logical_to_physical = logical_to_physical.to(device=selected_experts.device, dtype=torch.long, non_blocking=True)
    pairs = _candidate_pairs_tensor(selected_experts, num_experts, candidate_pairs)

    num_local_experts = max(1, num_experts // hierarchy.ep_size)
    rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
    token_expert_hits = _token_expert_hit_matrix(selected_experts, num_experts)
    base_rank_counts, token_rank_counts = _token_group_counts_from_hits(
        token_expert_hits,
        rank_by_logical,
        hierarchy.ep_size,
    )
    current_dim_costs: list[torch.Tensor] = [
        perf_model.a2a.alpha
        + float(hierarchy.ep_size * hidden_size * bytes_per_element) * base_rank_counts.max() * perf_model.a2a.beta
    ]

    candidate_dim_costs: list[torch.Tensor] = []
    if pairs.numel() > 0:
        candidate_rank_max = _candidate_group_max_from_token_counts(
            token_expert_hits=token_expert_hits,
            token_group_counts=token_rank_counts,
            base_group_counts=base_rank_counts,
            pairs=pairs,
            group_by_logical=rank_by_logical,
        )
        candidate_dim_costs.append(
            perf_model.a2a.alpha
            + float(hierarchy.ep_size * hidden_size * bytes_per_element) * candidate_rank_max * perf_model.a2a.beta
        )
    else:
        candidate_rank_max = torch.full((0,), float("inf"), dtype=torch.float32, device=selected_experts.device)

    if max_dim >= 2:
        if not hierarchy.group_sizes or not perf_model.inter:
            return None
        u_i = int(hierarchy.group_sizes[0])
        expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // u_i))
        if num_experts % expert_group_size != 0:
            return None
        num_groups = num_experts // expert_group_size
        group_by_logical = torch.div(logical_to_physical, expert_group_size, rounding_mode="floor")
        base_group_counts, token_group_counts = _token_group_counts_from_hits(
            token_expert_hits,
            group_by_logical,
            num_groups,
        )
        group_max = base_group_counts.max()
        link = perf_model.inter[0]
        current_dim_costs.append(
            link.alpha
            + float(u_i * hidden_size * bytes_per_element) * group_max * link.beta
            + perf_model.intra.alpha
            + float((hierarchy.ep_size / u_i) * hidden_size * bytes_per_element)
            * base_rank_counts.max()
            * perf_model.intra.beta
        )

        if pairs.numel() > 0:
            candidate_group_max = _candidate_group_max_from_token_counts(
                token_expert_hits=token_expert_hits,
                token_group_counts=token_group_counts,
                base_group_counts=base_group_counts,
                pairs=pairs,
                group_by_logical=group_by_logical,
            )
            candidate_dim_costs.append(
                link.alpha
                + float(u_i * hidden_size * bytes_per_element) * candidate_group_max * link.beta
                + perf_model.intra.alpha
                + float((hierarchy.ep_size / u_i) * hidden_size * bytes_per_element)
                * candidate_rank_max
                * perf_model.intra.beta
            )

    current_cost = _smooth_cost_tensor(torch.stack(current_dim_costs, dim=0).unsqueeze(0), gamma)[0]
    if pairs.numel() == 0:
        empty_costs = torch.full((0,), float("inf"), dtype=torch.float32, device=selected_experts.device)
        return current_cost.to(torch.float32), pairs, empty_costs

    costs = _smooth_cost_tensor(torch.stack(candidate_dim_costs, dim=1), gamma)
    return current_cost.to(torch.float32), pairs, costs.to(torch.float32)


def _estimate_best_swap_pair_row_fast_2d(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    logical_to_physical: torch.Tensor,
    candidate_pairs: list[tuple[int, int]] | torch.Tensor | None = None,
) -> torch.Tensor | None:
    result = _estimate_swap_pair_costs_fast_2d(
        selected_experts=selected_experts,
        num_experts=num_experts,
        hidden_size=hidden_size,
        bytes_per_element=bytes_per_element,
        hierarchy=hierarchy,
        perf_model=perf_model,
        gamma=gamma,
        logical_to_physical=logical_to_physical,
        candidate_pairs=candidate_pairs,
    )
    if result is None:
        return None

    current_cost, pairs, costs = result
    if pairs.numel() == 0:
        return torch.stack(
            (
                current_cost.to(torch.float32),
                selected_experts.new_tensor(-1, dtype=torch.float32),
                selected_experts.new_tensor(-1, dtype=torch.float32),
            )
        )

    best_idx = torch.argmin(costs)
    best_cost = costs.index_select(0, best_idx.view(1))[0]
    improved = best_cost < current_cost
    best_pair = pairs.index_select(0, best_idx.view(1))[0]
    no_pair = torch.full((2,), -1, dtype=torch.long, device=selected_experts.device)
    chosen_pair = torch.where(improved, best_pair, no_pair)
    chosen_cost = torch.where(improved, best_cost, current_cost)
    return torch.stack(
        (chosen_cost.to(torch.float32), chosen_pair[0].to(torch.float32), chosen_pair[1].to(torch.float32))
    )


def _selector_stats_2d(
    selected_experts: torch.Tensor,
    num_experts: int,
    group_by_logical: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = selected_experts.device
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    selected_experts = selected_experts.to(torch.long)
    if selected_experts.numel() == 0:
        return (
            torch.zeros((num_experts,), dtype=torch.float32, device=device),
            torch.zeros((num_groups,), dtype=torch.float32, device=device),
            torch.zeros((num_experts, num_groups), dtype=torch.float32, device=device),
        )

    selected_groups = group_by_logical.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)
    token_group_hits = torch.zeros(
        (selected_experts.shape[0], num_groups),
        dtype=torch.float32,
        device=device,
    )
    token_group_hits.scatter_(dim=1, index=selected_groups, value=1.0)
    base_group_counts = token_group_hits.sum(dim=0)

    flat_experts = selected_experts.reshape(-1)
    expert_counts = torch.bincount(flat_experts, minlength=num_experts).to(torch.float32)
    flat_tokens = (
        torch.arange(selected_experts.shape[0], device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand_as(selected_experts)
        .reshape(-1)
    )
    expert_group_counts = torch.zeros((num_experts, num_groups), dtype=torch.float32, device=device)
    expert_group_counts.index_add_(0, flat_experts, token_group_hits.index_select(0, flat_tokens))
    return expert_counts, base_group_counts, expert_group_counts


def _selector_group_stats(
    selected_experts: torch.Tensor,
    num_experts: int,
    group_by_logical: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = selected_experts.device
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    selected_experts = selected_experts.to(torch.long)
    if selected_experts.numel() == 0:
        return (
            torch.zeros((num_groups,), dtype=torch.float32, device=device),
            torch.zeros((num_experts, num_groups), dtype=torch.float32, device=device),
        )

    selected_groups = group_by_logical.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)
    token_group_hits = torch.zeros(
        (selected_experts.shape[0], num_groups),
        dtype=torch.float32,
        device=device,
    )
    token_group_hits.scatter_(dim=1, index=selected_groups, value=1.0)
    base_group_counts = token_group_hits.sum(dim=0)

    flat_experts = selected_experts.reshape(-1)
    flat_tokens = (
        torch.arange(selected_experts.shape[0], device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand_as(selected_experts)
        .reshape(-1)
    )
    expert_group_counts = torch.zeros((num_experts, num_groups), dtype=torch.float32, device=device)
    expert_group_counts.index_add_(0, flat_experts, token_group_hits.index_select(0, flat_tokens))
    return base_group_counts, expert_group_counts


def _token_expert_hit_matrix(selected_experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    selected_experts = selected_experts.to(torch.long)
    hits = torch.zeros((selected_experts.shape[0], num_experts), dtype=torch.bool, device=selected_experts.device)
    if selected_experts.numel() > 0:
        hits.scatter_(dim=1, index=selected_experts, value=True)
    return hits


def _token_group_counts_from_hits(
    token_expert_hits: torch.Tensor,
    group_by_logical: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    group_index = group_by_logical.view(1, -1).expand(token_expert_hits.shape[0], -1)
    token_group_counts = torch.zeros(
        (token_expert_hits.shape[0], num_groups),
        dtype=torch.float32,
        device=token_expert_hits.device,
    )
    token_group_counts.scatter_add_(1, group_index, token_expert_hits.to(torch.float32))
    base_group_counts = (token_group_counts > 0).sum(dim=0).to(torch.float32)
    return base_group_counts, token_group_counts


def _candidate_group_max_from_token_counts(
    *,
    token_expert_hits: torch.Tensor,
    token_group_counts: torch.Tensor,
    base_group_counts: torch.Tensor,
    pairs: torch.Tensor,
    group_by_logical: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.full((0,), float("inf"), dtype=torch.float32, device=base_group_counts.device)

    results: list[torch.Tensor] = []
    for start in range(0, pairs.shape[0], chunk_size):
        chunk = pairs[start : start + chunk_size]
        lhs = chunk[:, 0]
        rhs = chunk[:, 1]
        lhs_group = group_by_logical.index_select(0, lhs)
        rhs_group = group_by_logical.index_select(0, rhs)
        same_group = lhs_group == rhs_group

        has_lhs = token_expert_hits.index_select(1, lhs).transpose(0, 1).to(torch.float32)
        has_rhs = token_expert_hits.index_select(1, rhs).transpose(0, 1).to(torch.float32)
        lhs_group_counts = token_group_counts.index_select(1, lhs_group).transpose(0, 1)
        rhs_group_counts = token_group_counts.index_select(1, rhs_group).transpose(0, 1)

        before_lhs = lhs_group_counts > 0
        before_rhs = rhs_group_counts > 0
        after_lhs = (lhs_group_counts - has_lhs + has_rhs) > 0
        after_rhs = (rhs_group_counts - has_rhs + has_lhs) > 0
        delta_lhs_group = after_lhs.sum(dim=1).to(torch.float32) - before_lhs.sum(dim=1).to(torch.float32)
        delta_rhs_group = after_rhs.sum(dim=1).to(torch.float32) - before_rhs.sum(dim=1).to(torch.float32)
        delta_lhs_group = torch.where(same_group, torch.zeros_like(delta_lhs_group), delta_lhs_group)
        delta_rhs_group = torch.where(same_group, torch.zeros_like(delta_rhs_group), delta_rhs_group)

        group_counts = base_group_counts.unsqueeze(0).expand(chunk.shape[0], -1).clone()
        group_counts.scatter_add_(1, lhs_group.unsqueeze(1), delta_lhs_group.unsqueeze(1))
        group_counts.scatter_add_(1, rhs_group.unsqueeze(1), delta_rhs_group.unsqueeze(1))
        results.append(group_counts.max(dim=1).values)

    return torch.cat(results, dim=0)


def _hierarchy_level_group_shapes(hierarchy: Hierarchy, num_experts: int) -> list[tuple[int, int]]:
    levels: list[tuple[int, int]] = []
    max_dim = max(1, int(hierarchy.selected_dim))
    for u_i in hierarchy.group_sizes[: max(0, max_dim - 1)]:
        expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // int(u_i)))
        if num_experts % expert_group_size != 0:
            return []
        levels.append((int(u_i), int(num_experts // expert_group_size)))
    return levels


def _candidate_group_max_from_global_stats(
    *,
    expert_counts: torch.Tensor,
    base_group_counts: torch.Tensor,
    expert_group_counts: torch.Tensor,
    pair_counts: torch.Tensor,
    pairs: torch.Tensor,
    group_by_logical: torch.Tensor,
) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.full((0,), float("inf"), dtype=torch.float32, device=expert_counts.device)

    lhs = pairs[:, 0]
    rhs = pairs[:, 1]
    lhs_group = group_by_logical.index_select(0, lhs)
    rhs_group = group_by_logical.index_select(0, rhs)
    same_group = lhs_group == rhs_group
    lhs_count = expert_counts.index_select(0, lhs)
    rhs_count = expert_counts.index_select(0, rhs)
    rhs_hits_lhs_group = expert_group_counts[rhs, lhs_group]
    lhs_hits_rhs_group = expert_group_counts[lhs, rhs_group]
    delta_lhs_group = rhs_count - rhs_hits_lhs_group - lhs_count + pair_counts
    delta_rhs_group = lhs_count - lhs_hits_rhs_group - rhs_count + pair_counts
    delta_lhs_group = torch.where(same_group, torch.zeros_like(delta_lhs_group), delta_lhs_group)
    delta_rhs_group = torch.where(same_group, torch.zeros_like(delta_rhs_group), delta_rhs_group)

    group_counts = base_group_counts.unsqueeze(0).expand(pairs.shape[0], -1).clone()
    group_counts.scatter_add_(1, lhs_group.unsqueeze(1), delta_lhs_group.unsqueeze(1))
    group_counts.scatter_add_(1, rhs_group.unsqueeze(1), delta_rhs_group.unsqueeze(1))
    return group_counts.max(dim=1).values


def _costs_from_global_hierarchy_stats(
    *,
    expert_counts: torch.Tensor,
    base_rank_counts: torch.Tensor,
    expert_rank_counts: torch.Tensor,
    level_base_group_counts: list[torch.Tensor],
    level_expert_group_counts: list[torch.Tensor],
    pair_counts: torch.Tensor,
    pairs: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    logical_to_physical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_local_experts = max(1, num_experts // hierarchy.ep_size)
    rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
    current_dim_costs: list[torch.Tensor] = [
        perf_model.a2a.alpha
        + float(hierarchy.ep_size * hidden_size * bytes_per_element) * base_rank_counts.max() * perf_model.a2a.beta
    ]

    candidate_dim_costs: list[torch.Tensor] = []
    if pairs.numel() > 0:
        candidate_rank_max = _candidate_group_max_from_global_stats(
            expert_counts=expert_counts,
            base_group_counts=base_rank_counts,
            expert_group_counts=expert_rank_counts,
            pair_counts=pair_counts,
            pairs=pairs,
            group_by_logical=rank_by_logical,
        )
        candidate_dim_costs.append(
            perf_model.a2a.alpha
            + float(hierarchy.ep_size * hidden_size * bytes_per_element) * candidate_rank_max * perf_model.a2a.beta
        )
    else:
        candidate_rank_max = torch.full((0,), float("inf"), dtype=torch.float32, device=expert_counts.device)

    level_shapes = _hierarchy_level_group_shapes(hierarchy, num_experts)
    level_group_by_logical: list[torch.Tensor] = []
    for u_i, _num_groups in level_shapes:
        expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // u_i))
        level_group_by_logical.append(torch.div(logical_to_physical, expert_group_size, rounding_mode="floor"))

    max_dim = max(1, int(hierarchy.selected_dim))
    for dim in range(2, max_dim + 1):
        if len(level_shapes) < dim - 1 or not perf_model.inter:
            break
        current_total = torch.zeros((), dtype=torch.float32, device=expert_counts.device)
        candidate_total = (
            torch.zeros((pairs.shape[0],), dtype=torch.float32, device=expert_counts.device)
            if pairs.numel() > 0
            else None
        )
        previous_u = 1
        for level_idx, (u_i, _num_groups) in enumerate(level_shapes[: dim - 1]):
            base_group_counts = level_base_group_counts[level_idx]
            link = perf_model.inter[min(level_idx, len(perf_model.inter) - 1)]
            scale = float((u_i / previous_u) * hidden_size * bytes_per_element)
            current_total = current_total + link.alpha + scale * base_group_counts.max() * link.beta
            if candidate_total is not None:
                candidate_max = _candidate_group_max_from_global_stats(
                    expert_counts=expert_counts,
                    base_group_counts=base_group_counts,
                    expert_group_counts=level_expert_group_counts[level_idx],
                    pair_counts=pair_counts,
                    pairs=pairs,
                    group_by_logical=level_group_by_logical[level_idx],
                )
                candidate_total = candidate_total + link.alpha + scale * candidate_max * link.beta
            previous_u = u_i

        scale = float((hierarchy.ep_size / previous_u) * hidden_size * bytes_per_element)
        current_total = current_total + perf_model.intra.alpha + scale * base_rank_counts.max() * perf_model.intra.beta
        current_dim_costs.append(current_total)
        if candidate_total is not None:
            candidate_total = (
                candidate_total + perf_model.intra.alpha + scale * candidate_rank_max * perf_model.intra.beta
            )
            candidate_dim_costs.append(candidate_total)

    current_cost = _smooth_cost_tensor(torch.stack(current_dim_costs, dim=0).unsqueeze(0), gamma)[0]
    if pairs.numel() == 0:
        return current_cost.to(torch.float32), torch.full(
            (0,), float("inf"), dtype=torch.float32, device=expert_counts.device
        )

    costs = _smooth_cost_tensor(torch.stack(candidate_dim_costs, dim=1), gamma)
    return current_cost.to(torch.float32), costs.to(torch.float32)


def _candidate_pair_token_counts(
    selected_experts: torch.Tensor,
    pairs: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=selected_experts.device)
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    if selected_experts.numel() == 0:
        return torch.zeros((pairs.shape[0],), dtype=torch.float32, device=pairs.device)

    selected_experts = selected_experts.to(device=pairs.device, dtype=torch.long, non_blocking=True)
    lhs = pairs[:, 0].view(-1, 1, 1)
    rhs = pairs[:, 1].view(-1, 1, 1)
    expanded = selected_experts.unsqueeze(0)
    has_lhs = (expanded == lhs).any(dim=-1)
    has_rhs = (expanded == rhs).any(dim=-1)
    return (has_lhs & has_rhs).sum(dim=1).to(torch.float32)


def _all_candidate_pair_token_counts(
    selected_experts: torch.Tensor,
    pairs: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=pairs.device)
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    if selected_experts.numel() == 0:
        return torch.zeros((pairs.shape[0],), dtype=torch.float32, device=pairs.device)

    hits = torch.zeros(
        (selected_experts.shape[0], num_experts),
        dtype=torch.float32,
        device=selected_experts.device,
    )
    hits.scatter_(dim=1, index=selected_experts.to(torch.long), value=1.0)
    pair_matrix = hits.transpose(0, 1).matmul(hits)
    return pair_matrix[pairs[:, 0], pairs[:, 1]].to(torch.float32)


def _costs_from_global_2d_stats(
    *,
    expert_counts: torch.Tensor,
    base_group_counts: torch.Tensor,
    expert_group_counts: torch.Tensor,
    base_rank_counts: torch.Tensor,
    expert_rank_counts: torch.Tensor,
    pair_counts: torch.Tensor,
    pairs: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    logical_to_physical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_local_experts = max(1, num_experts // hierarchy.ep_size)
    rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
    current_dim_costs: list[torch.Tensor] = [
        perf_model.a2a.alpha
        + float(hierarchy.ep_size * hidden_size * bytes_per_element) * base_rank_counts.max() * perf_model.a2a.beta
    ]

    candidate_dim_costs: list[torch.Tensor] = []
    lhs = pairs[:, 0]
    rhs = pairs[:, 1]
    if pairs.numel() > 0:
        candidate_rank_max = _candidate_group_max_from_global_stats(
            expert_counts=expert_counts,
            base_group_counts=base_rank_counts,
            expert_group_counts=expert_rank_counts,
            pair_counts=pair_counts,
            pairs=pairs,
            group_by_logical=rank_by_logical,
        )
        candidate_dim_costs.append(
            perf_model.a2a.alpha
            + float(hierarchy.ep_size * hidden_size * bytes_per_element) * candidate_rank_max * perf_model.a2a.beta
        )
    else:
        candidate_rank_max = torch.full((0,), float("inf"), dtype=torch.float32, device=expert_counts.device)

    if max(1, int(hierarchy.selected_dim)) >= 2:
        u_i = int(hierarchy.group_sizes[0])
        link = perf_model.inter[0]
        group_max = base_group_counts.max()
        current_dim_costs.append(
            link.alpha
            + float(u_i * hidden_size * bytes_per_element) * group_max * link.beta
            + perf_model.intra.alpha
            + float((hierarchy.ep_size / u_i) * hidden_size * bytes_per_element)
            * base_rank_counts.max()
            * perf_model.intra.beta
        )
        if pairs.numel() > 0:
            expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // u_i))
            group_by_logical = torch.div(logical_to_physical, expert_group_size, rounding_mode="floor")
            lhs_group = group_by_logical.index_select(0, lhs)
            rhs_group = group_by_logical.index_select(0, rhs)
            same_group = lhs_group == rhs_group
            lhs_count = expert_counts.index_select(0, lhs)
            rhs_count = expert_counts.index_select(0, rhs)
            rhs_hits_lhs_group = expert_group_counts[rhs, lhs_group]
            lhs_hits_rhs_group = expert_group_counts[lhs, rhs_group]
            delta_lhs_group = rhs_count - rhs_hits_lhs_group - lhs_count + pair_counts
            delta_rhs_group = lhs_count - lhs_hits_rhs_group - rhs_count + pair_counts
            delta_lhs_group = torch.where(same_group, torch.zeros_like(delta_lhs_group), delta_lhs_group)
            delta_rhs_group = torch.where(same_group, torch.zeros_like(delta_rhs_group), delta_rhs_group)

            group_counts = base_group_counts.unsqueeze(0).expand(pairs.shape[0], -1).clone()
            group_counts.scatter_add_(1, lhs_group.unsqueeze(1), delta_lhs_group.unsqueeze(1))
            group_counts.scatter_add_(1, rhs_group.unsqueeze(1), delta_rhs_group.unsqueeze(1))
            candidate_group_max = group_counts.max(dim=1).values
            candidate_dim_costs.append(
                link.alpha
                + float(u_i * hidden_size * bytes_per_element) * candidate_group_max * link.beta
                + perf_model.intra.alpha
                + float((hierarchy.ep_size / u_i) * hidden_size * bytes_per_element)
                * candidate_rank_max
                * perf_model.intra.beta
            )

    current_cost = _smooth_cost_tensor(torch.stack(current_dim_costs, dim=0).unsqueeze(0), gamma)[0]
    if pairs.numel() == 0:
        return current_cost.to(torch.float32), torch.full(
            (0,),
            float("inf"),
            dtype=torch.float32,
            device=expert_counts.device,
        )

    costs = _smooth_cost_tensor(torch.stack(candidate_dim_costs, dim=1), gamma)
    return current_cost.to(torch.float32), costs.to(torch.float32)


def _estimate_mapping_cost(
    selected_experts: torch.Tensor,
    logical_to_physical: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
) -> float:
    mapping = logical_to_physical.to(device=selected_experts.device, non_blocking=True)
    physical_experts = mapping.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)
    per_dim = [
        perf_model.estimate_hierarchical_time(
            physical_experts,
            num_experts,
            hidden_size,
            bytes_per_element,
            hierarchy,
            dim,
        )
        for dim in range(1, hierarchy.selected_dim + 1)
    ]
    return _smooth_cost(per_dim, gamma)


def _all_candidate_pairs(num_experts: int, device: torch.device) -> torch.Tensor:
    pairs = torch.triu_indices(num_experts, num_experts, offset=1).t().contiguous()
    return pairs.to(device=device, non_blocking=True)


def _candidate_pairs_from_counts(counts: torch.Tensor, num_experts: int) -> torch.Tensor | None:
    if num_experts <= 64:
        return None

    hot = torch.topk(counts, k=min(_HOT_EXPERT_CANDIDATES, num_experts), largest=True).indices
    cold = torch.topk(counts, k=min(_COLD_EXPERT_CANDIDATES, num_experts), largest=False).indices
    lhs = hot.repeat_interleave(cold.numel())
    rhs = cold.repeat(hot.numel())
    keep = lhs != rhs
    lhs = lhs[keep]
    rhs = rhs[keep]
    pairs = torch.stack((torch.minimum(lhs, rhs), torch.maximum(lhs, rhs)), dim=1)
    return pairs[:_MAX_SWAP_CANDIDATES].contiguous()


def _candidate_pairs(selected_experts: torch.Tensor, num_experts: int) -> torch.Tensor | None:
    counts = torch.bincount(selected_experts.reshape(-1).to(torch.long), minlength=num_experts)
    return _candidate_pairs_from_counts(counts, num_experts)


def _shard_candidate_pairs(
    candidate_pairs: torch.Tensor | None,
    *,
    shard_idx: int,
    num_shards: int,
) -> torch.Tensor | None:
    if candidate_pairs is None or num_shards <= 1:
        return candidate_pairs
    return candidate_pairs[int(shard_idx) :: int(num_shards)].contiguous()


def _resolve_candidate_shards(ep_size: int, num_experts: int) -> int:
    if num_experts <= 64:
        return 1
    if _SWAP_CANDIDATE_SHARDS > 0:
        return min(_SWAP_CANDIDATE_SHARDS, max(1, ep_size), max(1, _MAX_SWAP_CANDIDATES))
    return min(max(1, ep_size), max(1, _MAX_SWAP_CANDIDATES))


def _candidate_pairs_tensor(
    selected_experts: torch.Tensor,
    num_experts: int,
    candidate_pairs: list[tuple[int, int]] | torch.Tensor | None,
) -> torch.Tensor:
    if candidate_pairs is None:
        pairs = _candidate_pairs(selected_experts, num_experts)
        if pairs is None:
            return _all_candidate_pairs(num_experts, selected_experts.device)
        return pairs.to(device=selected_experts.device, dtype=torch.long, non_blocking=True)
    if torch.is_tensor(candidate_pairs):
        return candidate_pairs.to(device=selected_experts.device, dtype=torch.long, non_blocking=True)
    return torch.tensor(candidate_pairs, dtype=torch.long, device=selected_experts.device)


def _estimate_best_swap_pair_row(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    logical_to_physical: torch.Tensor,
    candidate_pairs: list[tuple[int, int]] | torch.Tensor | None = None,
) -> torch.Tensor:
    selected_experts = selected_experts.to(torch.long)
    if selected_experts.ndim == 1:
        selected_experts = selected_experts.unsqueeze(-1)
    logical_to_physical = logical_to_physical.to(device=selected_experts.device, dtype=torch.long, non_blocking=True)
    if _USE_FAST_2D_SELECTOR:
        fast_row = _estimate_best_swap_pair_row_fast_2d(
            selected_experts=selected_experts,
            num_experts=num_experts,
            hidden_size=hidden_size,
            bytes_per_element=bytes_per_element,
            hierarchy=hierarchy,
            perf_model=perf_model,
            gamma=gamma,
            logical_to_physical=logical_to_physical,
            candidate_pairs=candidate_pairs,
        )
        if fast_row is not None:
            return fast_row

    base_physical = logical_to_physical.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)
    current_cost = _estimate_physical_costs(
        base_physical,
        num_experts,
        hidden_size,
        bytes_per_element,
        hierarchy,
        perf_model,
        gamma,
    )[0]

    pairs = _candidate_pairs_tensor(selected_experts, num_experts, candidate_pairs)
    if pairs.numel() == 0:
        return torch.stack(
            (
                current_cost.to(torch.float32),
                selected_experts.new_tensor(-1, dtype=torch.float32),
                selected_experts.new_tensor(-1, dtype=torch.float32),
            )
        )

    cost_chunks = []
    pair_chunks = []
    selected_for_compare = selected_experts.unsqueeze(0)
    base_physical = base_physical.unsqueeze(0)
    for chunk in pairs.split(_SWAP_COST_CHUNK_CANDIDATES, dim=0):
        lhs = chunk[:, 0]
        rhs = chunk[:, 1]
        lhs_physical = logical_to_physical.index_select(0, lhs).view(-1, 1, 1)
        rhs_physical = logical_to_physical.index_select(0, rhs).view(-1, 1, 1)
        lhs_logical = lhs.view(-1, 1, 1)
        rhs_logical = rhs.view(-1, 1, 1)
        physical = torch.where(
            selected_for_compare == lhs_logical,
            rhs_physical,
            torch.where(selected_for_compare == rhs_logical, lhs_physical, base_physical),
        )
        cost_chunks.append(
            _estimate_physical_costs(
                physical,
                num_experts,
                hidden_size,
                bytes_per_element,
                hierarchy,
                perf_model,
                gamma,
            )
        )
        pair_chunks.append(chunk)

    costs = torch.cat(cost_chunks, dim=0)
    all_pairs = torch.cat(pair_chunks, dim=0)
    best_idx = torch.argmin(costs)
    best_cost = costs.index_select(0, best_idx.view(1))[0]
    improved = best_cost < current_cost
    best_pair = all_pairs.index_select(0, best_idx.view(1))[0]
    no_pair = torch.full((2,), -1, dtype=torch.long, device=selected_experts.device)
    chosen_pair = torch.where(improved, best_pair, no_pair)
    chosen_cost = torch.where(improved, best_cost, current_cost)
    return torch.stack(
        (chosen_cost.to(torch.float32), chosen_pair[0].to(torch.float32), chosen_pair[1].to(torch.float32))
    )


def estimate_best_swap_pair(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float = 10.0,
    placement: ExpertPlacement | torch.Tensor | None = None,
    candidate_pairs: list[tuple[int, int]] | torch.Tensor | None = None,
) -> tuple[tuple[int, int] | None, float]:
    """Estimate the best logical expert pair without mutating placement state."""

    if num_experts < 2:
        return None, float("inf")

    if placement is None:
        logical_to_physical = torch.arange(num_experts, dtype=torch.long)
    elif isinstance(placement, ExpertPlacement):
        logical_to_physical = torch.tensor(placement.logical_to_physical, dtype=torch.long)
    else:
        logical_to_physical = placement.detach().to(torch.long)

    row = (
        _estimate_best_swap_pair_row(
            selected_experts=selected_experts,
            num_experts=num_experts,
            hidden_size=hidden_size,
            bytes_per_element=bytes_per_element,
            hierarchy=hierarchy,
            perf_model=perf_model,
            gamma=gamma,
            logical_to_physical=logical_to_physical,
            candidate_pairs=candidate_pairs,
        )
        .detach()
        .to(torch.device("cpu"))
    )
    lhs = int(row[1].item())
    rhs = int(row[2].item())
    if lhs < 0 or rhs < 0:
        return None, float(row[0].item())
    return (lhs, rhs), float(row[0].item())


class ExpertSwapManager:
    def __init__(
        self,
        *,
        ep_group: dist.ProcessGroup | None,
        ep_size: int,
        ep_rank: int,
        expert_swap_interval: int,
        expert_swap_max_pairs_per_layer: int,
        smooth_max_gamma: float,
        hierarchy: Hierarchy,
        perf_model: HierMoEPerfModel,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.expert_swap_interval = int(expert_swap_interval)
        self.expert_swap_max_pairs_per_layer = int(expert_swap_max_pairs_per_layer)
        self.smooth_max_gamma = float(smooth_max_gamma)
        self.hierarchy = hierarchy
        self.perf_model = perf_model
        self.layers: dict[str, ExpertLayerState] = {}
        self.module_id_to_key: dict[int, str] = {}
        self.param_id_to_key: dict[int, str] = {}
        self.optimizer: Any = None
        self._optimizer_param_bindings: dict[int, tuple[_OptimizerParamBinding, ...]] = {}
        self.latest_pair: str = "none"
        self._pending_state: dict[str, Any] | None = None

    def bind_optimizer(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        self._optimizer_param_bindings = _build_optimizer_param_bindings(optimizer)

    def register_model(self, model: nn.Module) -> None:
        for key, module in model.named_modules():
            if self._is_expert_module(module):
                self.register_layer(key, module)
        if self._pending_state is not None:
            self.load_state_dict(self._pending_state)
            self._pending_state = None

    def _is_expert_module(self, module: nn.Module) -> bool:
        return (
            hasattr(module, "num_experts")
            and hasattr(module, "gate_up_proj")
            and hasattr(module, "down_proj")
            and isinstance(module.gate_up_proj, torch.Tensor)
            and isinstance(module.down_proj, torch.Tensor)
        )

    def register_layer(self, key: str, module: nn.Module) -> None:
        gate_up_proj = module.gate_up_proj
        down_proj = module.down_proj
        local_gate_up_proj = _local_tensor_view(gate_up_proj)
        _local_tensor_view(down_proj)

        num_experts = int(module.num_experts)
        num_local_experts = int(local_gate_up_proj.shape[0])
        if num_local_experts * self.ep_size != num_experts:
            raise ValueError(
                f"HierMoE layer {key} has {num_local_experts=} and {num_experts=} with ep_size={self.ep_size}."
            )
        layer = self.layers.get(key)
        mapping = (
            torch.arange(num_experts, dtype=torch.long)
            if layer is None
            else layer.logical_to_physical.detach().cpu().clone()
        )
        is_identity = torch.equal(mapping, torch.arange(num_experts, dtype=torch.long))
        self.layers[key] = ExpertLayerState(
            key=key,
            module_id=id(module),
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            logical_to_physical=mapping,
            is_identity=bool(is_identity),
        )
        self.module_id_to_key[id(module)] = key
        self.param_id_to_key[id(gate_up_proj)] = key
        self.param_id_to_key[id(down_proj)] = key

    def get_layer_key(self, module: nn.Module) -> str | None:
        return self.module_id_to_key.get(id(module))

    def get_layer_key_from_params(self, *params: torch.Tensor | None) -> str | None:
        for param in params:
            if param is None:
                continue
            key = self.param_id_to_key.get(id(param))
            if key is not None:
                return key
        return None

    def has_layer(self, layer_key: str) -> bool:
        return layer_key in self.layers

    def map_logical_to_physical(self, layer_key: str, selected_experts: torch.Tensor) -> torch.Tensor:
        layer = self.layers.get(layer_key)
        if layer is None:
            return selected_experts
        if layer.is_identity:
            return selected_experts
        mapping = layer.mapping_for_device(selected_experts.device)
        return mapping.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)

    def record_routing(
        self,
        *,
        layer_key: str,
        selected_experts: torch.Tensor,
        hidden_size: int,
        bytes_per_element: int,
    ) -> None:
        layer = self.layers.get(layer_key)
        if layer is None:
            return
        layer.latest_selected_experts = selected_experts.detach()
        layer.latest_hidden_size = int(hidden_size)
        layer.latest_bytes_per_element = int(bytes_per_element)

    @torch.no_grad()
    def maybe_swap(self, step: int) -> str:
        if self.expert_swap_interval <= 0 or int(step) % self.expert_swap_interval != 0:
            return self.latest_pair
        plans: list[_LayerSwapPlan] = []
        layer_keys = sorted(self.layers)
        with _full_timing_range("hiermoe_expert_swap_select"):
            global_pair_lists = self._select_global_pair_lists([self.layers[layer_key] for layer_key in layer_keys])
        with _full_timing_range("hiermoe_expert_swap_plan"):
            for layer_key in layer_keys:
                pair_list = global_pair_lists.get(layer_key, ())
                if not pair_list:
                    continue
                for pair in pair_list:
                    plan = self._build_layer_swap_plan(layer_key, pair)
                    if plan is None:
                        continue
                    plans.append(plan)

        with _full_timing_range("hiermoe_expert_swap_exchange"):
            self._execute_swap_plans(plans)
        pairs = []
        with _full_timing_range("hiermoe_expert_swap_apply"):
            for plan in plans:
                layer = self.layers[plan.layer_key]
                lhs, rhs = plan.logical_lhs, plan.logical_rhs
                layer.logical_to_physical[lhs], layer.logical_to_physical[rhs] = (
                    layer.logical_to_physical[rhs].clone(),
                    layer.logical_to_physical[lhs].clone(),
                )
                layer.refresh_identity()
                layer.invalidate_cache()
                pairs.append(f"{plan.layer_key}:{lhs}<->{rhs}")
        self.latest_pair = ",".join(pairs) if pairs else "none"
        return self.latest_pair

    def _local_pair_candidate(
        self,
        layer: ExpertLayerState,
        candidate_pairs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            device = _local_tensor_view(layer.gate_up_proj).device
            return torch.tensor([float("inf"), -1.0, -1.0], dtype=torch.float32, device=device)
        else:
            candidates = _candidate_pairs(selected, layer.num_experts) if candidate_pairs is None else candidate_pairs
            logical_to_physical = layer.mapping_for_device(selected.device)
            return _estimate_best_swap_pair_row(
                selected_experts=selected,
                num_experts=layer.num_experts,
                hidden_size=layer.latest_hidden_size,
                bytes_per_element=layer.latest_bytes_per_element,
                hierarchy=self.hierarchy,
                perf_model=self.perf_model,
                gamma=self.smooth_max_gamma,
                logical_to_physical=logical_to_physical,
                candidate_pairs=candidates,
            )

    def _candidate_pairs_by_layer(
        self,
        layers: list[ExpertLayerState],
        *,
        shard: bool = True,
    ) -> list[torch.Tensor | None]:
        candidate_pairs: list[torch.Tensor | None] = [None for _ in layers]
        layers_by_expert_count: dict[int, list[tuple[int, ExpertLayerState]]] = defaultdict(list)
        for idx, layer in enumerate(layers):
            if _resolve_candidate_shards(self.ep_size, layer.num_experts) <= 1:
                continue
            selected = layer.latest_selected_experts
            if selected is None or selected.numel() == 0:
                continue
            layers_by_expert_count[layer.num_experts].append((idx, layer))

        for num_experts, indexed_layers in layers_by_expert_count.items():
            num_shards = _resolve_candidate_shards(self.ep_size, num_experts)
            shard_idx = self.ep_rank % num_shards
            counts_rows: list[torch.Tensor] = []
            for _idx, layer in indexed_layers:
                assert layer.latest_selected_experts is not None
                counts_rows.append(
                    torch.bincount(
                        layer.latest_selected_experts.reshape(-1).to(torch.long),
                        minlength=num_experts,
                    ).to(torch.float32)
                )
            counts = torch.stack(counts_rows, dim=0)
            if not _USE_LOCAL_CANDIDATE_COUNTS and self.ep_group is not None and self.ep_size > 1:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=self.ep_group)
            for row_idx, (layer_idx, _layer) in enumerate(indexed_layers):
                pairs = _candidate_pairs_from_counts(counts[row_idx], num_experts)
                candidate_pairs[layer_idx] = (
                    _shard_candidate_pairs(
                        pairs,
                        shard_idx=shard_idx,
                        num_shards=num_shards,
                    )
                    if shard
                    else pairs
                )
        return candidate_pairs

    def _first_pair_by_layer(
        self, pair_lists: dict[str, list[tuple[int, int]]] | None
    ) -> dict[str, tuple[int, int]] | None:
        if pair_lists is None:
            return None
        return {layer_key: pairs[0] for layer_key, pairs in pair_lists.items() if pairs}

    def _select_pair_lists_from_cost_tensors(
        self,
        layers: list[ExpertLayerState],
        cost_tensor: torch.Tensor,
        current_costs: torch.Tensor,
        pair_tensor: torch.Tensor,
    ) -> dict[str, list[tuple[int, int]]]:
        max_pairs = max(1, int(self.expert_swap_max_pairs_per_layer))
        pair_lists: dict[str, list[tuple[int, int]]] = {}

        if max_pairs == 1:
            with _full_timing_range("hiermoe_expert_swap_select_global"):
                best_costs, best_indices = torch.min(cost_tensor, dim=1)
                improved = best_costs < current_costs
                chosen_pairs = pair_tensor[torch.arange(len(layers), device=cost_tensor.device), best_indices]
                chosen_pairs = torch.where(
                    improved.unsqueeze(1),
                    chosen_pairs,
                    torch.full_like(chosen_pairs, -1),
                )

            with _full_timing_range("hiermoe_expert_swap_select_finalize"):
                chosen_cpu = chosen_pairs.detach().to(torch.device("cpu"))
                for layer, row in zip(layers, chosen_cpu, strict=True):
                    lhs = int(row[0].item())
                    rhs = int(row[1].item())
                    if lhs >= 0 and rhs >= 0:
                        pair_lists[layer.key] = [(lhs, rhs)]
            return pair_lists

        with _full_timing_range("hiermoe_expert_swap_select_global"):
            candidate_orders = torch.argsort(cost_tensor, dim=1)

        with _full_timing_range("hiermoe_expert_swap_select_finalize"):
            orders_cpu = candidate_orders.detach().to(torch.device("cpu"))
            costs_cpu = cost_tensor.detach().to(torch.device("cpu"))
            current_cpu = current_costs.detach().to(torch.device("cpu"))
            pairs_cpu = pair_tensor.detach().to(torch.device("cpu"))
            for layer_idx, layer in enumerate(layers):
                chosen: list[tuple[int, int]] = []
                used_logical: set[int] = set()
                current_cost = float(current_cpu[layer_idx].item())
                for candidate_idx in orders_cpu[layer_idx].tolist():
                    cost = float(costs_cpu[layer_idx, candidate_idx].item())
                    if cost >= current_cost:
                        break
                    lhs = int(pairs_cpu[layer_idx, candidate_idx, 0].item())
                    rhs = int(pairs_cpu[layer_idx, candidate_idx, 1].item())
                    if lhs < 0 or rhs < 0 or lhs in used_logical or rhs in used_logical:
                        continue
                    chosen.append((lhs, rhs))
                    used_logical.update((lhs, rhs))
                    if len(chosen) >= max_pairs:
                        break
                if chosen:
                    pair_lists[layer.key] = chosen
        return pair_lists

    def _select_global_pair_lists_fast_2d(
        self, layers: list[ExpertLayerState]
    ) -> dict[str, list[tuple[int, int]]] | None:
        if not _USE_GLOBAL_2D_SELECTOR or max(1, int(self.hierarchy.selected_dim)) > 2:
            return None

        with _full_timing_range("hiermoe_expert_swap_select_local"):
            layer_stats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            num_group_rows: list[int] = []
            stat_groups: dict[tuple[int, int, torch.device], list[int]] = defaultdict(list)
            for layer in layers:
                selected = layer.latest_selected_experts
                layer_device = (
                    selected.device
                    if selected is not None and selected.numel() > 0
                    else _local_tensor_view(layer.gate_up_proj).device
                )
                logical_to_physical = layer.mapping_for_device(layer_device)
                u_i = int(self.hierarchy.group_sizes[0])
                expert_group_size = max(1, layer.num_experts // max(1, self.hierarchy.ep_size // u_i))
                if layer.num_experts % expert_group_size != 0:
                    return None
                group_by_logical = torch.div(logical_to_physical, expert_group_size, rounding_mode="floor")
                num_groups = layer.num_experts // expert_group_size
                if selected is None or selected.numel() == 0:
                    selected = torch.empty((0, 1), dtype=torch.long, device=layer_device)
                expert_counts, base_group_counts, expert_group_counts = _selector_stats_2d(
                    selected,
                    layer.num_experts,
                    group_by_logical,
                    num_groups,
                )
                num_local_experts = max(1, layer.num_experts // self.hierarchy.ep_size)
                rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
                base_rank_counts, expert_rank_counts = _selector_group_stats(
                    selected,
                    layer.num_experts,
                    rank_by_logical,
                    self.hierarchy.ep_size,
                )
                flat_stats = torch.cat(
                    (
                        expert_counts.reshape(-1),
                        base_group_counts.reshape(-1),
                        expert_group_counts.reshape(-1),
                        base_rank_counts.reshape(-1),
                        expert_rank_counts.reshape(-1),
                    ),
                    dim=0,
                )
                layer_stats.append((flat_stats, logical_to_physical, group_by_logical, selected))
                num_group_rows.append(num_groups)
                stat_groups[(layer.num_experts, num_groups, flat_stats.device)].append(len(layer_stats) - 1)

        if not layer_stats:
            return {}

        with _full_timing_range("hiermoe_expert_swap_select_candidates"):
            global_stats: list[torch.Tensor] = [stats[0] for stats in layer_stats]
            for (_num_experts, _num_groups, _device), indices in stat_groups.items():
                stacked = torch.stack([layer_stats[idx][0] for idx in indices], dim=0)
                if self.ep_group is not None and self.ep_size > 1:
                    dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.ep_group)
                for row, layer_idx in zip(stacked, indices, strict=True):
                    global_stats[layer_idx] = row

            pair_rows: list[torch.Tensor] = []
            max_candidates = 0
            for layer, global_flat in zip(layers, global_stats, strict=True):
                expert_counts = global_flat[: layer.num_experts]
                pairs = _candidate_pairs_from_counts(expert_counts, layer.num_experts)
                if pairs is None:
                    pairs = _all_candidate_pairs(layer.num_experts, global_flat.device)
                else:
                    pairs = pairs.to(device=global_flat.device, dtype=torch.long, non_blocking=True)
                pair_rows.append(pairs)
                max_candidates = max(max_candidates, int(pairs.shape[0]))

        if max_candidates == 0:
            return {}

        with _full_timing_range("hiermoe_expert_swap_select_local"):
            pair_count_rows: list[torch.Tensor] = []
            for pairs, (_flat_stats, _logical_to_physical, _group_by_logical, selected), layer in zip(
                pair_rows,
                layer_stats,
                layers,
                strict=True,
            ):
                pair_count_rows.append(_candidate_pair_token_counts(selected, pairs, layer.num_experts))

            pair_count_groups: dict[torch.device, list[int]] = defaultdict(list)
            for idx, row in enumerate(pair_count_rows):
                pair_count_groups[row.device].append(idx)
            global_pair_counts = pair_count_rows
            for _device, indices in pair_count_groups.items():
                stacked = torch.zeros((len(indices), max_candidates), dtype=torch.float32, device=_device)
                for row_idx, layer_idx in enumerate(indices):
                    row = pair_count_rows[layer_idx]
                    if row.numel() > 0:
                        stacked[row_idx, : row.numel()] = row
                if self.ep_group is not None and self.ep_size > 1:
                    dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.ep_group)
                for row_idx, layer_idx in enumerate(indices):
                    global_pair_counts[layer_idx] = stacked[row_idx, : pair_count_rows[layer_idx].numel()]

            cost_rows: list[torch.Tensor] = []
            current_cost_rows: list[torch.Tensor] = []
            for layer_idx, layer in enumerate(layers):
                global_flat = global_stats[layer_idx]
                num_experts = layer.num_experts
                num_groups = num_group_rows[layer_idx]
                base_offset = num_experts
                expert_group_offset = base_offset + num_groups
                rank_offset = expert_group_offset + num_experts * num_groups
                expert_rank_offset = rank_offset + self.hierarchy.ep_size
                expert_counts = global_flat[:num_experts]
                base_group_counts = global_flat[base_offset:expert_group_offset]
                expert_group_counts = global_flat[expert_group_offset:rank_offset].view(num_experts, num_groups)
                base_rank_counts = global_flat[rank_offset:expert_rank_offset]
                expert_rank_counts = global_flat[expert_rank_offset:].view(num_experts, self.hierarchy.ep_size)
                current_cost, costs = _costs_from_global_2d_stats(
                    expert_counts=expert_counts,
                    base_group_counts=base_group_counts,
                    expert_group_counts=expert_group_counts,
                    base_rank_counts=base_rank_counts,
                    expert_rank_counts=expert_rank_counts,
                    pair_counts=global_pair_counts[layer_idx],
                    pairs=pair_rows[layer_idx],
                    num_experts=num_experts,
                    hidden_size=layer.latest_hidden_size,
                    bytes_per_element=layer.latest_bytes_per_element,
                    hierarchy=self.hierarchy,
                    perf_model=self.perf_model,
                    gamma=self.smooth_max_gamma,
                    logical_to_physical=layer_stats[layer_idx][1],
                )
                current_cost_rows.append(current_cost)
                cost_rows.append(costs)

        device = cost_rows[0].device
        cost_tensor = torch.full((len(layers), max_candidates), float("inf"), dtype=torch.float32, device=device)
        current_costs = torch.zeros((len(layers),), dtype=torch.float32, device=device)
        pair_tensor = torch.full((len(layers), max_candidates, 2), -1, dtype=torch.long, device=device)
        for idx, (current_cost, costs, pairs) in enumerate(zip(current_cost_rows, cost_rows, pair_rows, strict=True)):
            num_candidates = int(pairs.shape[0])
            current_costs[idx] = current_cost.to(device=device, dtype=torch.float32, non_blocking=True)
            if num_candidates == 0:
                continue
            cost_tensor[idx, :num_candidates] = costs.to(device=device, dtype=torch.float32, non_blocking=True)
            pair_tensor[idx, :num_candidates] = pairs.to(device=device, dtype=torch.long, non_blocking=True)

        return self._select_pair_lists_from_cost_tensors(layers, cost_tensor, current_costs, pair_tensor)

    def _select_single_layer_pair_list_fast_2d(self, layer: ExpertLayerState) -> list[tuple[int, int]] | None:
        if not _USE_GLOBAL_2D_SELECTOR or max(1, int(self.hierarchy.selected_dim)) > 2:
            return None
        if layer.num_experts > 64:
            return None
        if not self.hierarchy.group_sizes or not self.perf_model.inter:
            return None

        selected = layer.latest_selected_experts
        layer_device = (
            selected.device
            if selected is not None and selected.numel() > 0
            else _local_tensor_view(layer.gate_up_proj).device
        )
        if selected is None or selected.numel() == 0:
            selected = torch.empty((0, 1), dtype=torch.long, device=layer_device)
        selected = selected.to(device=layer_device, dtype=torch.long, non_blocking=True)
        logical_to_physical = layer.mapping_for_device(layer_device)

        u_i = int(self.hierarchy.group_sizes[0])
        expert_group_size = max(1, layer.num_experts // max(1, self.hierarchy.ep_size // u_i))
        if layer.num_experts % expert_group_size != 0:
            return None
        group_by_logical = torch.div(logical_to_physical, expert_group_size, rounding_mode="floor")
        num_groups = layer.num_experts // expert_group_size
        expert_counts, base_group_counts, expert_group_counts = _selector_stats_2d(
            selected,
            layer.num_experts,
            group_by_logical,
            num_groups,
        )
        num_local_experts = max(1, layer.num_experts // self.hierarchy.ep_size)
        rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
        base_rank_counts, expert_rank_counts = _selector_group_stats(
            selected,
            layer.num_experts,
            rank_by_logical,
            self.hierarchy.ep_size,
        )
        pairs = _all_candidate_pairs(layer.num_experts, layer_device)
        if pairs.numel() == 0:
            return []

        # For <=64 experts, candidates are all logical pairs and do not depend on
        # global hot/cold counts. Fuse selector stats and pair co-occurrence into
        # one small all-reduce to keep per-layer immediate swap latency bounded.
        pair_counts = _all_candidate_pair_token_counts(selected, pairs, layer.num_experts)
        flat_stats = torch.cat(
            (
                expert_counts.reshape(-1),
                base_group_counts.reshape(-1),
                expert_group_counts.reshape(-1),
                base_rank_counts.reshape(-1),
                expert_rank_counts.reshape(-1),
                pair_counts.reshape(-1),
            ),
            dim=0,
        )
        if self.ep_group is not None and self.ep_size > 1:
            dist.all_reduce(flat_stats, op=dist.ReduceOp.SUM, group=self.ep_group)

        base_offset = layer.num_experts
        expert_group_offset = base_offset + num_groups
        rank_offset = expert_group_offset + layer.num_experts * num_groups
        expert_rank_offset = rank_offset + self.hierarchy.ep_size
        pair_offset = expert_rank_offset + layer.num_experts * self.hierarchy.ep_size
        global_expert_counts = flat_stats[: layer.num_experts]
        global_base_group_counts = flat_stats[base_offset:expert_group_offset]
        global_expert_group_counts = flat_stats[expert_group_offset:rank_offset].view(layer.num_experts, num_groups)
        global_base_rank_counts = flat_stats[rank_offset:expert_rank_offset]
        global_expert_rank_counts = flat_stats[expert_rank_offset:pair_offset].view(
            layer.num_experts,
            self.hierarchy.ep_size,
        )
        global_pair_counts = flat_stats[pair_offset:]
        current_cost, costs = _costs_from_global_2d_stats(
            expert_counts=global_expert_counts,
            base_group_counts=global_base_group_counts,
            expert_group_counts=global_expert_group_counts,
            base_rank_counts=global_base_rank_counts,
            expert_rank_counts=global_expert_rank_counts,
            pair_counts=global_pair_counts,
            pairs=pairs,
            num_experts=layer.num_experts,
            hidden_size=layer.latest_hidden_size,
            bytes_per_element=layer.latest_bytes_per_element,
            hierarchy=self.hierarchy,
            perf_model=self.perf_model,
            gamma=self.smooth_max_gamma,
            logical_to_physical=logical_to_physical,
        )
        pair_lists = self._select_pair_lists_from_cost_tensors(
            [layer],
            costs.unsqueeze(0),
            current_cost.reshape(1),
            pairs.unsqueeze(0),
        )
        return pair_lists.get(layer.key, [])

    def _select_global_pairs_fast_2d(self, layers: list[ExpertLayerState]) -> dict[str, tuple[int, int]] | None:
        return self._first_pair_by_layer(self._select_global_pair_lists_fast_2d(layers))

    def _select_global_pair_lists_fast_hierarchy(
        self, layers: list[ExpertLayerState]
    ) -> dict[str, list[tuple[int, int]]] | None:
        if not _USE_GLOBAL_HIERARCHY_SELECTOR or max(1, int(self.hierarchy.selected_dim)) <= 2:
            return None
        max_dim = max(1, int(self.hierarchy.selected_dim))
        if len(self.hierarchy.group_sizes) < max_dim - 1 or not self.perf_model.inter:
            return None

        with _full_timing_range("hiermoe_expert_swap_select_local"):
            layer_stats: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]] = []
            level_group_rows: list[list[int]] = []
            stat_groups: dict[tuple[int, tuple[int, ...], torch.device], list[int]] = defaultdict(list)
            for layer in layers:
                selected = layer.latest_selected_experts
                layer_device = (
                    selected.device
                    if selected is not None and selected.numel() > 0
                    else _local_tensor_view(layer.gate_up_proj).device
                )
                logical_to_physical = layer.mapping_for_device(layer_device)
                level_shapes = _hierarchy_level_group_shapes(self.hierarchy, layer.num_experts)
                if len(level_shapes) < max_dim - 1:
                    return None
                if selected is None or selected.numel() == 0:
                    selected = torch.empty((0, 1), dtype=torch.long, device=layer_device)
                selected = selected.to(torch.long)
                expert_counts = torch.bincount(selected.reshape(-1), minlength=layer.num_experts).to(torch.float32)
                flat_parts: list[torch.Tensor] = [expert_counts.reshape(-1)]
                num_local_experts = max(1, layer.num_experts // self.hierarchy.ep_size)
                rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
                base_rank_counts, expert_rank_counts = _selector_group_stats(
                    selected,
                    layer.num_experts,
                    rank_by_logical,
                    self.hierarchy.ep_size,
                )
                group_by_levels: list[torch.Tensor] = []
                num_group_rows: list[int] = []
                for u_i, num_groups in level_shapes[: max_dim - 1]:
                    expert_group_size = max(1, layer.num_experts // max(1, self.hierarchy.ep_size // u_i))
                    group_by_logical = torch.div(logical_to_physical, expert_group_size, rounding_mode="floor")
                    base_group_counts, expert_group_counts = _selector_group_stats(
                        selected,
                        layer.num_experts,
                        group_by_logical,
                        num_groups,
                    )
                    flat_parts.extend((base_group_counts.reshape(-1), expert_group_counts.reshape(-1)))
                    group_by_levels.append(group_by_logical)
                    num_group_rows.append(num_groups)
                flat_parts.extend((base_rank_counts.reshape(-1), expert_rank_counts.reshape(-1)))
                flat_stats = torch.cat(flat_parts, dim=0)
                layer_stats.append((flat_stats, logical_to_physical, group_by_levels, selected))
                level_group_rows.append(num_group_rows)
                stat_groups[(layer.num_experts, tuple(num_group_rows), flat_stats.device)].append(len(layer_stats) - 1)

        if not layer_stats:
            return {}

        with _full_timing_range("hiermoe_expert_swap_select_candidates"):
            global_stats: list[torch.Tensor] = [stats[0] for stats in layer_stats]
            for (_num_experts, _num_group_rows, _device), indices in stat_groups.items():
                stacked = torch.stack([layer_stats[idx][0] for idx in indices], dim=0)
                if self.ep_group is not None and self.ep_size > 1:
                    dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.ep_group)
                for row, layer_idx in zip(stacked, indices, strict=True):
                    global_stats[layer_idx] = row

            pair_rows: list[torch.Tensor] = []
            max_candidates = 0
            for layer, global_flat in zip(layers, global_stats, strict=True):
                expert_counts = global_flat[: layer.num_experts]
                pairs = _candidate_pairs_from_counts(expert_counts, layer.num_experts)
                if pairs is None:
                    pairs = _all_candidate_pairs(layer.num_experts, global_flat.device)
                else:
                    pairs = pairs.to(device=global_flat.device, dtype=torch.long, non_blocking=True)
                pair_rows.append(pairs)
                max_candidates = max(max_candidates, int(pairs.shape[0]))

        if max_candidates == 0:
            return {}

        with _full_timing_range("hiermoe_expert_swap_select_local"):
            pair_count_rows: list[torch.Tensor] = []
            for pairs, (_flat_stats, _logical_to_physical, _group_by_levels, selected), layer in zip(
                pair_rows,
                layer_stats,
                layers,
                strict=True,
            ):
                pair_count_rows.append(_candidate_pair_token_counts(selected, pairs, layer.num_experts))

            pair_count_groups: dict[torch.device, list[int]] = defaultdict(list)
            for idx, row in enumerate(pair_count_rows):
                pair_count_groups[row.device].append(idx)
            global_pair_counts = pair_count_rows
            for _device, indices in pair_count_groups.items():
                stacked = torch.zeros((len(indices), max_candidates), dtype=torch.float32, device=_device)
                for row_idx, layer_idx in enumerate(indices):
                    row = pair_count_rows[layer_idx]
                    if row.numel() > 0:
                        stacked[row_idx, : row.numel()] = row
                if self.ep_group is not None and self.ep_size > 1:
                    dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.ep_group)
                for row_idx, layer_idx in enumerate(indices):
                    global_pair_counts[layer_idx] = stacked[row_idx, : pair_count_rows[layer_idx].numel()]

            cost_rows: list[torch.Tensor] = []
            current_cost_rows: list[torch.Tensor] = []
            for layer_idx, layer in enumerate(layers):
                global_flat = global_stats[layer_idx]
                num_experts = layer.num_experts
                expert_counts = global_flat[:num_experts]
                offset = num_experts
                level_base_group_counts: list[torch.Tensor] = []
                level_expert_group_counts: list[torch.Tensor] = []
                for num_groups in level_group_rows[layer_idx]:
                    level_base_group_counts.append(global_flat[offset : offset + num_groups])
                    offset += num_groups
                    group_count = num_experts * num_groups
                    level_expert_group_counts.append(
                        global_flat[offset : offset + group_count].view(num_experts, num_groups)
                    )
                    offset += group_count
                base_rank_counts = global_flat[offset : offset + self.hierarchy.ep_size]
                offset += self.hierarchy.ep_size
                rank_count = num_experts * self.hierarchy.ep_size
                expert_rank_counts = global_flat[offset : offset + rank_count].view(
                    num_experts, self.hierarchy.ep_size
                )
                current_cost, costs = _costs_from_global_hierarchy_stats(
                    expert_counts=expert_counts,
                    base_rank_counts=base_rank_counts,
                    expert_rank_counts=expert_rank_counts,
                    level_base_group_counts=level_base_group_counts,
                    level_expert_group_counts=level_expert_group_counts,
                    pair_counts=global_pair_counts[layer_idx],
                    pairs=pair_rows[layer_idx],
                    num_experts=num_experts,
                    hidden_size=layer.latest_hidden_size,
                    bytes_per_element=layer.latest_bytes_per_element,
                    hierarchy=self.hierarchy,
                    perf_model=self.perf_model,
                    gamma=self.smooth_max_gamma,
                    logical_to_physical=layer_stats[layer_idx][1],
                )
                current_cost_rows.append(current_cost)
                cost_rows.append(costs)

        device = cost_rows[0].device
        cost_tensor = torch.full((len(layers), max_candidates), float("inf"), dtype=torch.float32, device=device)
        current_costs = torch.zeros((len(layers),), dtype=torch.float32, device=device)
        pair_tensor = torch.full((len(layers), max_candidates, 2), -1, dtype=torch.long, device=device)
        for idx, (current_cost, costs, pairs) in enumerate(zip(current_cost_rows, cost_rows, pair_rows, strict=True)):
            num_candidates = int(pairs.shape[0])
            current_costs[idx] = current_cost.to(device=device, dtype=torch.float32, non_blocking=True)
            if num_candidates == 0:
                continue
            cost_tensor[idx, :num_candidates] = costs.to(device=device, dtype=torch.float32, non_blocking=True)
            pair_tensor[idx, :num_candidates] = pairs.to(device=device, dtype=torch.long, non_blocking=True)

        return self._select_pair_lists_from_cost_tensors(layers, cost_tensor, current_costs, pair_tensor)

    def _select_global_pairs_fast_hierarchy(self, layers: list[ExpertLayerState]) -> dict[str, tuple[int, int]] | None:
        return self._first_pair_by_layer(self._select_global_pair_lists_fast_hierarchy(layers))

    def _select_global_pair_lists(self, layers: list[ExpertLayerState]) -> dict[str, list[tuple[int, int]]]:
        if max(1, int(self.expert_swap_max_pairs_per_layer)) == 1:
            return {layer_key: [pair] for layer_key, pair in self._select_global_pairs(layers).items()}
        if not layers:
            return {}
        fast_pair_lists = self._select_global_pair_lists_fast_2d(layers)
        if fast_pair_lists is not None:
            return fast_pair_lists
        fast_pair_lists = self._select_global_pair_lists_fast_hierarchy(layers)
        if fast_pair_lists is not None:
            return fast_pair_lists
        return {layer_key: [pair] for layer_key, pair in self._select_global_pairs(layers).items()}

    def _select_global_pairs(self, layers: list[ExpertLayerState]) -> dict[str, tuple[int, int]]:
        if not layers:
            return {}
        fast_pairs = self._select_global_pairs_fast_2d(layers)
        if fast_pairs is not None:
            return fast_pairs
        fast_pairs = self._select_global_pairs_fast_hierarchy(layers)
        if fast_pairs is not None:
            return fast_pairs
        with _full_timing_range("hiermoe_expert_swap_select_candidates"):
            candidate_pairs = self._candidate_pairs_by_layer(layers)
        with _full_timing_range("hiermoe_expert_swap_select_local"):
            local_rows = [
                self._local_pair_candidate(layer, layer_candidate_pairs)
                for layer, layer_candidate_pairs in zip(layers, candidate_pairs, strict=True)
            ]
        device = local_rows[0].device
        local = torch.stack([row.to(device=device) for row in local_rows], dim=0)
        with _full_timing_range("hiermoe_expert_swap_select_global"):
            if self.ep_group is None or self.ep_size <= 1:
                chosen = local
            else:
                gathered_flat = torch.empty((self.ep_size * len(layers), 3), dtype=local.dtype, device=local.device)
                dist.all_gather_into_tensor(gathered_flat, local, group=self.ep_group)
                gathered = gathered_flat.view(self.ep_size, len(layers), 3)
                best_ranks = torch.argmin(gathered[:, :, 0], dim=0)
                chosen = gathered[best_ranks, torch.arange(len(layers), device=local.device)]

        pairs: dict[str, tuple[int, int]] = {}
        with _full_timing_range("hiermoe_expert_swap_select_finalize"):
            chosen_cpu = chosen.detach().to(torch.device("cpu"))
            for layer, row in zip(layers, chosen_cpu, strict=True):
                lhs = int(row[1].item())
                rhs = int(row[2].item())
                if lhs >= 0 and rhs >= 0:
                    pairs[layer.key] = (lhs, rhs)
        return pairs

    def _select_global_pair(self, layer: ExpertLayerState) -> tuple[int, int] | None:
        return self._select_global_pairs([layer]).get(layer.key)

    def _select_layer_pair_list(self, layer: ExpertLayerState) -> list[tuple[int, int]]:
        fast_pairs = self._select_single_layer_pair_list_fast_2d(layer)
        if fast_pairs is not None:
            return fast_pairs
        pair_lists = self._select_global_pair_lists([layer])
        return pair_lists.get(layer.key, [])

    @torch.no_grad()
    def maybe_swap_layer_on_routing(
        self,
        *,
        layer_key: str,
        selected_experts: torch.Tensor,
        hidden_size: int,
        bytes_per_element: int,
        step: int,
    ) -> str:
        self.record_routing(
            layer_key=layer_key,
            selected_experts=selected_experts,
            hidden_size=hidden_size,
            bytes_per_element=bytes_per_element,
        )
        if self.expert_swap_interval <= 0 or int(step) % self.expert_swap_interval != 0:
            return self.latest_pair

        layer = self.layers.get(layer_key)
        if layer is None:
            return self.latest_pair

        with _full_timing_range("hiermoe_layer_expert_swap_select"):
            pair_list = self._select_layer_pair_list(layer)
        plans: list[_LayerSwapPlan] = []
        with _full_timing_range("hiermoe_layer_expert_swap_plan"):
            for pair in pair_list:
                plan = self._build_layer_swap_plan(layer_key, pair)
                if plan is not None:
                    plans.append(plan)

        with _full_timing_range("hiermoe_layer_expert_swap_exchange"):
            self._execute_swap_plans(plans, force_collective=True)

        pairs = []
        with _full_timing_range("hiermoe_layer_expert_swap_apply"):
            for plan in plans:
                layer = self.layers[plan.layer_key]
                lhs, rhs = plan.logical_lhs, plan.logical_rhs
                layer.logical_to_physical[lhs], layer.logical_to_physical[rhs] = (
                    layer.logical_to_physical[rhs].clone(),
                    layer.logical_to_physical[lhs].clone(),
                )
                layer.refresh_identity()
                layer.invalidate_cache()
                pairs.append(f"{plan.layer_key}:{lhs}<->{rhs}")
        self.latest_pair = ",".join(pairs) if pairs else "none"
        return self.latest_pair

    def _build_layer_swap_plan(self, layer_key: str, pair: tuple[int, int]) -> _LayerSwapPlan | None:
        layer = self.layers[layer_key]
        lhs, rhs = pair
        physical_lhs = int(layer.logical_to_physical[lhs].item())
        physical_rhs = int(layer.logical_to_physical[rhs].item())
        if physical_lhs == physical_rhs:
            return None

        lhs_rank, lhs_slot = divmod(physical_lhs, layer.num_local_experts)
        rhs_rank, rhs_slot = divmod(physical_rhs, layer.num_local_experts)
        entries: list[_SwapTensorEntry] = []
        for param in (layer.gate_up_proj, layer.down_proj):
            entries.append(_SwapTensorEntry(param, lhs_slot=lhs_slot, rhs_slot=rhs_slot))
            grad = getattr(param, "grad", None)
            if torch.is_tensor(grad) and tuple(_local_tensor_view(grad).shape) == tuple(
                _local_tensor_view(param).shape
            ):
                entries.append(_SwapTensorEntry(grad, lhs_slot=lhs_slot, rhs_slot=rhs_slot))
            optimizer_state_tensors = _optimizer_state_slot_tensors_from_bindings(
                self._optimizer_param_bindings.get(id(param), ()), param
            )
            if not optimizer_state_tensors:
                optimizer_state_tensors = _optimizer_state_slot_tensors(self.optimizer, param)
            entries.extend(
                _SwapTensorEntry(tensor, lhs_slot=lhs_slot, rhs_slot=rhs_slot) for tensor in optimizer_state_tensors
            )
        return _LayerSwapPlan(
            layer_key=layer_key,
            logical_lhs=int(lhs),
            logical_rhs=int(rhs),
            lhs_rank=int(lhs_rank),
            rhs_rank=int(rhs_rank),
            entries=tuple(entries),
        )

    @torch.no_grad()
    def _execute_swap_plans(self, plans: Iterable[_LayerSwapPlan], *, force_collective: bool = False) -> None:
        grouped: dict[tuple[int, int], list[_SwapTensorEntry]] = defaultdict(list)
        for plan in plans:
            lhs_rank = min(plan.lhs_rank, plan.rhs_rank)
            rhs_rank = max(plan.lhs_rank, plan.rhs_rank)
            if plan.lhs_rank == lhs_rank:
                grouped[(lhs_rank, rhs_rank)].extend(plan.entries)
            else:
                grouped[(lhs_rank, rhs_rank)].extend(
                    _SwapTensorEntry(entry.tensor, lhs_slot=entry.rhs_slot, rhs_slot=entry.lhs_slot)
                    for entry in plan.entries
                )

        if force_collective:
            _exchange_or_swap_grouped_slot_entries_collective(grouped, self.ep_rank, self.ep_size, self.ep_group)
        else:
            _exchange_or_swap_grouped_slot_entries(grouped, self.ep_rank, self.ep_size, self.ep_group)

    @torch.no_grad()
    def swap_layer_pair(self, layer_key: str, pair: tuple[int, int]) -> None:
        plan = self._build_layer_swap_plan(layer_key, pair)
        if plan is None:
            return
        self._execute_swap_plans((plan,))
        layer = self.layers[layer_key]
        lhs, rhs = plan.logical_lhs, plan.logical_rhs
        layer.logical_to_physical[lhs], layer.logical_to_physical[rhs] = (
            layer.logical_to_physical[rhs].clone(),
            layer.logical_to_physical[lhs].clone(),
        )
        layer.refresh_identity()
        layer.invalidate_cache()

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "ep_size": self.ep_size,
            "layers": {
                key: {
                    "num_experts": layer.num_experts,
                    "logical_to_physical": layer.logical_to_physical.tolist(),
                }
                for key, layer in sorted(self.layers.items())
            },
        }

    def has_non_identity_placement(self) -> bool:
        if self._pending_state:
            for payload in self._pending_state.get("layers", {}).values():
                mapping = payload.get("logical_to_physical", [])
                if list(mapping) != list(range(len(mapping))):
                    return True
        for layer in self.layers.values():
            identity = torch.arange(layer.num_experts, dtype=torch.long)
            if not torch.equal(layer.logical_to_physical.cpu(), identity):
                return True
        return False

    def load_state_dict(self, state_dict: dict[str, Any] | None) -> None:
        if not state_dict:
            return
        if int(state_dict.get("ep_size", self.ep_size)) != self.ep_size:
            raise ValueError(
                f"HierMoE checkpoint placement was saved with ep_size={state_dict.get('ep_size')}, "
                f"but the current run uses ep_size={self.ep_size}."
            )
        if not self.layers:
            self._pending_state = state_dict
            return
        for key, payload in state_dict.get("layers", {}).items():
            layer = self.layers.get(key)
            if layer is None:
                raise RuntimeError(
                    f"Checkpoint contains HierMoE placement for unknown layer {key!r}. "
                    "Loading without that placement would change logical expert semantics."
                )
            mapping = torch.tensor(payload["logical_to_physical"], dtype=torch.long)
            if mapping.numel() != layer.num_experts:
                raise ValueError(
                    f"HierMoE checkpoint placement for {key} has {mapping.numel()} entries, "
                    f"expected {layer.num_experts}."
                )
            if sorted(mapping.tolist()) != list(range(layer.num_experts)):
                raise ValueError(f"HierMoE checkpoint placement for {key} is not a valid permutation.")
            layer.logical_to_physical = mapping
            layer.refresh_identity()
            layer.invalidate_cache()
