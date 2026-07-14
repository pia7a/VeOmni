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

import math
import os
import time
import zlib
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
from ....utils.accelerator_timing import AcceleratorEvent, record_accelerator_event
from ....utils.device import get_device_type
from .perf_model import HierMoEPerfModel
from .planner import CurrentRoutePlanner, PlacementPlan, assign_tokens_to_copies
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


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, float(raw))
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
_USE_BATCHED_REDUNDANT_GRAD_SYNC = _env_flag("VEOMNI_HIERMOE_REDUNDANT_GRAD_SYNC_BATCH_P2P")
_DEBUG_REDUNDANT_COPY_STATS = _env_flag("VEOMNI_HIERMOE_DEBUG_REDUNDANT_COPY_STATS")
_DEBUG_REDUNDANT_COPY_STATS_MAX_LAYERS = _env_int("VEOMNI_HIERMOE_DEBUG_REDUNDANT_COPY_STATS_MAX_LAYERS", 2)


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


def _initial_slot_to_logical(
    num_experts: int,
    base_num_local_experts: int,
    slot_capacity_per_rank: int,
    ep_size: int,
) -> torch.Tensor:
    layout = torch.full((int(ep_size) * int(slot_capacity_per_rank),), -1, dtype=torch.long)
    for logical_expert in range(int(num_experts)):
        rank, local_slot = divmod(logical_expert, int(base_num_local_experts))
        layout[int(rank) * int(slot_capacity_per_rank) + int(local_slot)] = int(logical_expert)
    return layout


def _canonical_physical_slots(
    num_experts: int,
    base_num_local_experts: int,
    slot_capacity_per_rank: int,
) -> torch.Tensor:
    canonical = torch.empty((int(num_experts),), dtype=torch.long)
    for logical_expert in range(int(num_experts)):
        rank, local_slot = divmod(logical_expert, int(base_num_local_experts))
        canonical[logical_expert] = int(rank) * int(slot_capacity_per_rank) + int(local_slot)
    return canonical


@dataclass(frozen=True)
class _PendingLayerTiming:
    step: int
    selected_experts: torch.Tensor
    slot_to_logical: torch.Tensor
    dispatch_start: AcceleratorEvent
    dispatch_end: AcceleratorEvent
    compute_start: AcceleratorEvent
    compute_end: AcceleratorEvent
    combine_start: AcceleratorEvent
    combine_end: AcceleratorEvent


@dataclass(frozen=True)
class _PlannerCalibration:
    source_step: int
    communication_scale: float
    forward_compute_per_assignment: float


@dataclass
class ExpertLayerState:
    key: str
    module_id: int
    num_experts: int
    base_num_local_experts: int
    num_local_experts: int
    gate_up_proj: torch.nn.Parameter
    down_proj: torch.nn.Parameter
    logical_to_physical: torch.Tensor
    slot_to_logical: torch.Tensor | None = None
    canonical_physical_slots: torch.Tensor | None = None
    latest_selected_experts: torch.Tensor | None = None
    latest_route_step: int = -1
    last_planned_step: int = -1
    accumulated_tokens_per_local_expert: torch.Tensor | None = None
    latest_hidden_size: int = 0
    latest_bytes_per_element: int = 0
    is_identity: bool = True
    _device_mapping_cache: dict[torch.device, torch.Tensor] = field(default_factory=dict)
    _device_slot_layout_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _device_redundant_groups_cache: dict[torch.device, tuple[tuple[int, torch.Tensor], ...]] = field(
        default_factory=dict
    )
    _redundant_copy_groups_cache: tuple[tuple[int, tuple[int, ...]], ...] | None = None
    pending_timing: _PendingLayerTiming | None = None
    planner_calibration: _PlannerCalibration | None = None
    last_plan: PlacementPlan | None = None

    def invalidate_cache(self) -> None:
        self._device_mapping_cache.clear()
        self._device_slot_layout_cache.clear()
        self._device_redundant_groups_cache.clear()
        self._redundant_copy_groups_cache = None

    def refresh_identity(self) -> None:
        if self.slot_to_logical is not None:
            expected = _initial_slot_to_logical(
                self.num_experts,
                self.base_num_local_experts,
                self.num_local_experts,
                self.num_experts // self.base_num_local_experts,
            )
            self.is_identity = torch.equal(self.slot_to_logical.cpu(), expected)
        else:
            identity = torch.arange(self.num_experts, dtype=torch.long)
            self.is_identity = torch.equal(self.logical_to_physical.cpu(), identity)

    def mapping_for_device(self, device: torch.device) -> torch.Tensor:
        cached = self._device_mapping_cache.get(device)
        if cached is None:
            cached = self.logical_to_physical.to(device=device, non_blocking=True)
            self._device_mapping_cache[device] = cached
        return cached

    @property
    def slot_layout_enabled(self) -> bool:
        return self.slot_to_logical is not None

    @property
    def num_physical_slots(self) -> int:
        return self.num_local_experts * (self.num_experts // self.base_num_local_experts)

    def copy_slots_for_device(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._device_slot_layout_cache.get(device)
        if cached is not None:
            return cached
        if self.slot_to_logical is None:
            mapping = self.mapping_for_device(device)
            copy_slots = mapping.view(self.num_experts, 1)
            copy_mask = torch.ones_like(copy_slots, dtype=torch.bool)
            cached = (copy_slots, copy_mask)
            self._device_slot_layout_cache[device] = cached
            return cached

        slot_to_logical_cpu = self.slot_to_logical.detach().cpu()
        counts = torch.bincount(slot_to_logical_cpu[slot_to_logical_cpu >= 0], minlength=self.num_experts)
        max_copies = max(1, int(counts.max().item()))
        copy_slots_cpu = torch.full((self.num_experts, max_copies), -1, dtype=torch.long)
        copy_mask_cpu = torch.zeros((self.num_experts, max_copies), dtype=torch.bool)
        offsets = torch.zeros((self.num_experts,), dtype=torch.long)
        for physical_slot, logical_expert in enumerate(slot_to_logical_cpu.tolist()):
            if logical_expert < 0:
                continue
            offset = int(offsets[logical_expert].item())
            copy_slots_cpu[logical_expert, offset] = int(physical_slot)
            copy_mask_cpu[logical_expert, offset] = True
            offsets[logical_expert] += 1
        cached = (
            copy_slots_cpu.to(device=device, non_blocking=True),
            copy_mask_cpu.to(device=device, non_blocking=True),
        )
        self._device_slot_layout_cache[device] = cached
        return cached

    def redundant_copy_groups(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        cached = self._redundant_copy_groups_cache
        if cached is not None:
            return cached
        if self.slot_to_logical is None:
            self._redundant_copy_groups_cache = ()
            return ()

        layout = self.slot_to_logical.detach().cpu()
        active = layout[layout >= 0]
        if active.numel() == 0:
            self._redundant_copy_groups_cache = ()
            return ()

        counts = torch.bincount(active, minlength=self.num_experts)
        groups: list[tuple[int, tuple[int, ...]]] = []
        for logical_expert in torch.nonzero(counts > 1, as_tuple=False).flatten().tolist():
            slots = torch.nonzero(layout == int(logical_expert), as_tuple=False).flatten().tolist()
            groups.append((int(logical_expert), tuple(int(slot) for slot in slots)))
        self._redundant_copy_groups_cache = tuple(groups)
        return self._redundant_copy_groups_cache

    def redundant_copy_groups_for_device(self, device: torch.device) -> tuple[tuple[int, torch.Tensor], ...]:
        cached = self._device_redundant_groups_cache.get(device)
        if cached is not None:
            return cached
        cached = tuple(
            (
                int(logical_expert),
                torch.tensor(slots, dtype=torch.long, device=device),
            )
            for logical_expert, slots in self.redundant_copy_groups()
        )
        self._device_redundant_groups_cache[device] = cached
        return cached


@dataclass(frozen=True)
class _SwapTensorEntry:
    tensor: torch.Tensor
    lhs_slot: int
    rhs_slot: int


@dataclass(frozen=True)
class _CoverTensorEntry:
    tensor: torch.Tensor
    src_slot: int
    dst_slot: int


@dataclass(frozen=True)
class _SlotOpCandidate:
    kind: str
    src_slot: int
    dst_slot: int

    def format(self) -> str:
        arrow = "<->" if self.kind == "swap" else "->"
        return f"{self.kind.upper()}({self.src_slot}{arrow}{self.dst_slot})"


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


@dataclass(frozen=True)
class _RedundantGradBucketItem:
    local_grad: torch.Tensor
    local_slots: tuple[int, ...]
    shape: torch.Size
    numel: int


@dataclass
class _RedundantGradBucket:
    owner_rank: int
    copy_ranks: tuple[int, ...]
    items: tuple[_RedundantGradBucketItem, ...]
    send_buffer: torch.Tensor
    accum_buffer: torch.Tensor | None = None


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


def _copy_tensor_attrs(src: torch.Tensor, dst: torch.Tensor, attrs: tuple[str, ...]) -> None:
    for attr in attrs:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


def _expanded_local_parameter(param: torch.nn.Parameter, target_slots: int) -> torch.nn.Parameter:
    local = _local_tensor_view(param)
    if int(local.shape[0]) == int(target_slots):
        return param
    if int(local.shape[0]) > int(target_slots):
        raise ValueError(f"Cannot shrink HierMoE expert parameter from {tuple(local.shape)} to {target_slots} slots.")

    expanded = torch.empty(
        (int(target_slots), *tuple(local.shape[1:])),
        dtype=local.dtype,
        device=local.device,
    )
    if local.device.type != "meta":
        expanded[: local.shape[0]].copy_(local.detach())
        expanded[local.shape[0] :].zero_()
    new_param = torch.nn.Parameter(expanded, requires_grad=param.requires_grad)
    _copy_tensor_attrs(param, new_param, ("spec_info",))
    return new_param


def expand_redundant_expert_slots(model: nn.Module, *, ep_size: int, redundant_slot_increment_per_device: int) -> int:
    """Reserve empty local expert slots after EP slicing and before FSDP wrapping."""

    increment = max(0, int(redundant_slot_increment_per_device))
    if increment == 0 or int(ep_size) <= 1:
        return 0

    expanded_layers = 0
    for _key, module in model.named_modules():
        if not (
            hasattr(module, "num_experts")
            and hasattr(module, "gate_up_proj")
            and hasattr(module, "down_proj")
            and isinstance(module.gate_up_proj, torch.Tensor)
            and isinstance(module.down_proj, torch.Tensor)
        ):
            continue
        num_experts = int(module.num_experts)
        if num_experts % int(ep_size) != 0:
            raise ValueError(
                f"HierMoE redundant slots require num_experts={num_experts} divisible by ep_size={ep_size}."
            )
        base_slots = num_experts // int(ep_size)
        target_slots = base_slots + increment
        gate_local = _local_tensor_view(module.gate_up_proj)
        down_local = _local_tensor_view(module.down_proj)
        if int(gate_local.shape[0]) == target_slots and int(down_local.shape[0]) == target_slots:
            continue
        if int(gate_local.shape[0]) != base_slots or int(down_local.shape[0]) != base_slots:
            raise ValueError(
                "HierMoE redundant slot expansion must run immediately after EP slicing. "
                f"Expected {base_slots} local experts, got gate_up_proj={tuple(gate_local.shape)} "
                f"down_proj={tuple(down_local.shape)}."
            )
        module.gate_up_proj = _expanded_local_parameter(module.gate_up_proj, target_slots)
        module.down_proj = _expanded_local_parameter(module.down_proj, target_slots)
        expanded_layers += 1
    return expanded_layers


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


def _copy_local_slot(tensor: torch.Tensor, src_slot: int, dst_slot: int) -> None:
    local_tensor = _local_tensor_view(tensor)
    local_tensor.detach()[dst_slot].copy_(local_tensor.detach()[src_slot])


def _zero_local_slot(tensor: torch.Tensor, slot: int) -> None:
    local_tensor = _local_tensor_view(tensor)
    local_tensor.detach()[slot].zero_()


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
def _cover_slot_entries(
    entries: Iterable[_CoverTensorEntry],
    src_rank: int,
    dst_rank: int,
    ep_rank: int,
    ep_group: dist.ProcessGroup | None,
) -> None:
    entry_list = list(entries)
    if not entry_list:
        return
    if src_rank == dst_rank:
        if ep_rank == src_rank:
            for entry in entry_list:
                _copy_local_slot(entry.tensor, entry.src_slot, entry.dst_slot)
        return
    if ep_group is None or ep_rank not in (src_rank, dst_rank):
        return

    peer_global_rank = _ep_global_rank(ep_group, dst_rank if ep_rank == src_rank else src_rank)
    buckets: dict[tuple[torch.device, torch.dtype], list[tuple[torch.Tensor, int, torch.Tensor, int]]] = defaultdict(
        list
    )
    for entry in entry_list:
        local_tensor = _local_tensor_view(entry.tensor)
        if ep_rank == src_rank:
            view = local_tensor.detach()[entry.src_slot].contiguous().view(-1)
            buckets[(view.device, view.dtype)].append((local_tensor, -1, view, int(view.numel())))
        else:
            view = local_tensor.detach()[entry.dst_slot].view(-1)
            buckets[(view.device, view.dtype)].append((local_tensor, int(entry.dst_slot), view, int(view.numel())))

    for bucket in buckets.values():
        if ep_rank == src_rank:
            send_buffer = torch.cat([item[2] for item in bucket], dim=0) if len(bucket) > 1 else bucket[0][2]
            dist.send(send_buffer, dst=peer_global_rank)
        else:
            total_numel = sum(item[3] for item in bucket)
            recv_buffer = torch.empty((total_numel,), dtype=bucket[0][2].dtype, device=bucket[0][2].device)
            dist.recv(recv_buffer, src=peer_global_rank)
            offset = 0
            for _local_tensor, _dst_slot, view, numel in bucket:
                view.copy_(recv_buffer[offset : offset + numel].view_as(view))
                offset += numel


@torch.no_grad()
def _zero_slot_entries(entries: Iterable[_CoverTensorEntry], dst_rank: int, ep_rank: int) -> None:
    if ep_rank != dst_rank:
        return
    for entry in entries:
        _zero_local_slot(entry.tensor, entry.dst_slot)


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


def _existing_optimizer_state(optimizer: Any, param: torch.nn.Parameter) -> dict[str, Any] | None:
    state = getattr(optimizer, "state", None)
    if state is None:
        return None
    existing = state.get(param)
    return existing if existing else None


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
        state = _existing_optimizer_state(opt, param)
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
        state = _existing_optimizer_state(opt, param)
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
        state = _existing_optimizer_state(binding.optimizer, param)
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
        redundant_slot_increment_per_device: int,
        max_replica_rounds: int,
        smooth_max_gamma: float,
        hierarchy: Hierarchy,
        perf_model: HierMoEPerfModel,
        expert_swap_mode: str = "step",
        activation_checkpointing_enabled: bool = False,
        gradient_bytes_per_element: int = 4,
        configured_max_replica_rounds: int | None = None,
        replica_slot_capacity: int | None = None,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.expert_swap_interval = int(expert_swap_interval)
        self.expert_swap_max_pairs_per_layer = max(0, int(expert_swap_max_pairs_per_layer))
        self.redundant_slot_increment_per_device = max(0, int(redundant_slot_increment_per_device))
        self.max_replica_rounds = max(0, int(max_replica_rounds))
        self.configured_max_replica_rounds = (
            None if configured_max_replica_rounds is None else max(0, int(configured_max_replica_rounds))
        )
        self.replica_slot_capacity = (
            self.redundant_slot_increment_per_device * self.ep_size
            if replica_slot_capacity is None
            else max(0, int(replica_slot_capacity))
        )
        self.smooth_max_gamma = float(smooth_max_gamma)
        self.hierarchy = hierarchy
        self.perf_model = perf_model
        self.expert_swap_mode = str(expert_swap_mode)
        self.activation_checkpointing_enabled = bool(activation_checkpointing_enabled)
        self.gradient_bytes_per_element = max(1, int(gradient_bytes_per_element))
        self.layers: dict[str, ExpertLayerState] = {}
        self.module_id_to_key: dict[int, str] = {}
        self.param_id_to_key: dict[int, str] = {}
        self.optimizer: Any = None
        self._optimizer_param_bindings: dict[int, tuple[_OptimizerParamBinding, ...]] = {}
        self.latest_pair: str = "none"
        self._pending_state: dict[str, Any] | None = None
        self._placement_metrics: dict[str, float | int | str] = {}
        self._metrics_step = -1

    def placement_planning_enabled(self) -> bool:
        return self.expert_swap_max_pairs_per_layer > 0 or self.redundant_slot_increment_per_device > 0

    def placement_metrics(self) -> dict[str, float | int | str]:
        return dict(self._placement_metrics)

    def _begin_metrics_step(self, step: int) -> None:
        if self._metrics_step == int(step):
            return
        self._metrics_step = int(step)
        self._placement_metrics = {
            "hiermoe/placement_replica_rounds_configured": (
                "auto" if self.configured_max_replica_rounds is None else self.configured_max_replica_rounds
            ),
            "hiermoe/placement_replica_slot_capacity": self.replica_slot_capacity,
            "hiermoe/placement_replica_rounds_effective": self.max_replica_rounds,
        }

    def _accumulate_metric(self, key: str, value: float | int | str) -> None:
        if isinstance(value, str):
            self._placement_metrics[key] = value
        elif isinstance(value, int):
            self._placement_metrics[key] = int(self._placement_metrics.get(key, 0)) + value
        else:
            self._placement_metrics[key] = float(self._placement_metrics.get(key, 0.0)) + float(value)

    def bind_optimizer(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        self._optimizer_param_bindings = _build_optimizer_param_bindings(optimizer)

    def _debug_should_log_copy_stats(self, layer_key: str) -> bool:
        if not _DEBUG_REDUNDANT_COPY_STATS:
            return False
        layer_keys = sorted(key for key, layer in self.layers.items() if layer.slot_layout_enabled)
        return layer_key in set(layer_keys[:_DEBUG_REDUNDANT_COPY_STATS_MAX_LAYERS])

    @staticmethod
    def _debug_slot_stats(tensor: torch.Tensor, local_slot: int) -> torch.Tensor:
        local = _local_tensor_view(tensor).detach()
        values = local[int(local_slot)].to(dtype=torch.float32)
        if values.numel() == 0:
            zero = torch.zeros((), dtype=torch.float32, device=values.device)
            return torch.stack((zero, zero, zero, zero))
        return torch.stack((values.sum(), values.square().sum(), values.abs().max(), values.mean()))

    def _debug_global_slot_stats(self, tensor: torch.Tensor, layer: ExpertLayerState, slot: int) -> torch.Tensor:
        local = _local_tensor_view(tensor)
        stats = torch.zeros((4,), dtype=torch.float32, device=local.device)
        slot_rank, local_slot = divmod(int(slot), layer.num_local_experts)
        if self.ep_rank == slot_rank:
            stats = self._debug_slot_stats(tensor, local_slot)
        if self.ep_group is not None and self.ep_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self.ep_group)
        return stats

    def _debug_copy_group_stat_delta(
        self,
        tensor: torch.Tensor,
        layer: ExpertLayerState,
        slots: tuple[int, ...],
    ) -> float:
        ref_stats: torch.Tensor | None = None
        max_delta = 0.0
        for slot in slots:
            stats = self._debug_global_slot_stats(tensor, layer, int(slot))
            if ref_stats is None:
                ref_stats = stats
                continue
            delta = float((stats - ref_stats).abs().max().detach().cpu().item())
            max_delta = max(max_delta, delta)
        return max_delta

    def _debug_global_accumulated_counts(self, layer: ExpertLayerState) -> torch.Tensor:
        local_device = _local_tensor_view(layer.gate_up_proj).device
        counts = layer.accumulated_tokens_per_local_expert
        if counts is None or counts.ndim != 1 or int(counts.numel()) != int(layer.num_local_experts):
            local_counts = torch.zeros((layer.num_local_experts,), dtype=torch.float32, device=local_device)
        else:
            local_counts = counts.detach().to(device=local_device, dtype=torch.float32)
        if self.ep_group is None or self.ep_size <= 1:
            return local_counts.detach().cpu()
        gathered = torch.empty(
            (self.ep_size * layer.num_local_experts,),
            dtype=torch.float32,
            device=local_device,
        )
        dist.all_gather_into_tensor(gathered, local_counts.contiguous(), group=self.ep_group)
        return gathered.detach().cpu()

    def _debug_log_redundant_copy_stats(
        self,
        phase: str,
        *,
        layer_key: str | None = None,
        layer: ExpertLayerState | None = None,
        include_grads: bool = False,
    ) -> None:
        if not _DEBUG_REDUNDANT_COPY_STATS:
            return
        if layer_key is not None and layer is not None:
            items = [(layer_key, layer)] if self._debug_should_log_copy_stats(layer_key) else []
        else:
            items = [
                (key, candidate)
                for key, candidate in sorted(self.layers.items())
                if self._debug_should_log_copy_stats(key)
            ]

        for key, candidate in items:
            groups = candidate.redundant_copy_groups()
            if not groups:
                continue
            param_delta = 0.0
            grad_delta = 0.0
            grad_groups = 0
            global_counts = self._debug_global_accumulated_counts(candidate) if include_grads else None
            worst_grad_logical = -1
            worst_grad_slots: tuple[int, ...] = ()
            worst_grad_counts: tuple[float, ...] = ()
            for _logical_expert, slots in groups:
                for _param_name, param in (
                    ("gate_up_proj", candidate.gate_up_proj),
                    ("down_proj", candidate.down_proj),
                ):
                    param_delta = max(param_delta, self._debug_copy_group_stat_delta(param, candidate, slots))
                    grad = getattr(param, "grad", None)
                    if not include_grads or not torch.is_tensor(grad):
                        continue
                    if tuple(_local_tensor_view(grad).shape) != tuple(_local_tensor_view(param).shape):
                        continue
                    group_grad_delta = self._debug_copy_group_stat_delta(grad, candidate, slots)
                    grad_delta = max(grad_delta, group_grad_delta)
                    grad_groups += 1
                    if group_grad_delta >= grad_delta and global_counts is not None:
                        worst_grad_logical = int(_logical_expert)
                        worst_grad_slots = tuple(int(slot) for slot in slots)
                        worst_grad_counts = tuple(float(global_counts[int(slot)].item()) for slot in slots)
            if self.ep_rank == 0:
                logger.warning(
                    "HierMoE redundant copy stats phase=%s layer=%s groups=%s "
                    "param_stat_delta=%.6g grad_stat_delta=%.6g grad_groups=%s "
                    "worst_grad_logical=%s worst_grad_slots=%s worst_grad_counts=%s",
                    phase,
                    key,
                    len(groups),
                    param_delta,
                    grad_delta,
                    grad_groups,
                    worst_grad_logical,
                    worst_grad_slots,
                    worst_grad_counts,
                )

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
        if num_experts % self.ep_size != 0:
            raise ValueError(
                f"HierMoE layer {key} has {num_local_experts=} and {num_experts=} with ep_size={self.ep_size}."
            )
        base_num_local_experts = num_experts // self.ep_size
        if num_local_experts not in {
            base_num_local_experts,
            base_num_local_experts + self.redundant_slot_increment_per_device,
        }:
            raise ValueError(
                f"HierMoE layer {key} has {num_local_experts=} and {num_experts=} with ep_size={self.ep_size}."
            )
        slot_layout_enabled = (
            self.redundant_slot_increment_per_device > 0 and num_local_experts > base_num_local_experts
        )
        canonical_slots = (
            _canonical_physical_slots(num_experts, base_num_local_experts, num_local_experts)
            if slot_layout_enabled
            else None
        )
        layer = self.layers.get(key)
        if slot_layout_enabled:
            mapping = canonical_slots.clone() if layer is None else layer.logical_to_physical.detach().cpu().clone()
            slot_to_logical = (
                _initial_slot_to_logical(num_experts, base_num_local_experts, num_local_experts, self.ep_size)
                if layer is None or layer.slot_to_logical is None
                else layer.slot_to_logical.detach().cpu().clone()
            )
            is_identity = torch.equal(
                slot_to_logical,
                _initial_slot_to_logical(num_experts, base_num_local_experts, num_local_experts, self.ep_size),
            )
        else:
            mapping = (
                torch.arange(num_experts, dtype=torch.long)
                if layer is None
                else layer.logical_to_physical.detach().cpu().clone()
            )
            slot_to_logical = None
            is_identity = torch.equal(mapping, torch.arange(num_experts, dtype=torch.long))
        self.layers[key] = ExpertLayerState(
            key=key,
            module_id=id(module),
            num_experts=num_experts,
            base_num_local_experts=base_num_local_experts,
            num_local_experts=num_local_experts,
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            logical_to_physical=mapping,
            slot_to_logical=slot_to_logical,
            canonical_physical_slots=canonical_slots,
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

    @staticmethod
    def _uses_compact_identity_dispatch(layer: ExpertLayerState) -> bool:
        return layer.slot_layout_enabled and layer.is_identity and not layer.redundant_copy_groups()

    def map_logical_to_physical(self, layer_key: str, selected_experts: torch.Tensor) -> torch.Tensor:
        layer = self.layers.get(layer_key)
        if layer is None:
            return selected_experts
        if layer.slot_layout_enabled:
            if self._uses_compact_identity_dispatch(layer):
                return selected_experts
            return self._map_logical_to_slot(layer, selected_experts)
        if layer.is_identity:
            return selected_experts
        mapping = layer.mapping_for_device(selected_experts.device)
        return mapping.index_select(0, selected_experts.reshape(-1)).view_as(selected_experts)

    def num_physical_slots(self, layer_key: str, fallback_num_experts: int) -> int:
        layer = self.layers.get(layer_key)
        if layer is None or not layer.slot_layout_enabled:
            return int(fallback_num_experts)
        if self._uses_compact_identity_dispatch(layer):
            return int(fallback_num_experts)
        return int(layer.num_physical_slots)

    def _map_logical_to_slot(self, layer: ExpertLayerState, selected_experts: torch.Tensor) -> torch.Tensor:
        original_ndim = selected_experts.ndim
        selected = selected_experts.to(torch.long)
        if selected.ndim == 1:
            selected = selected.unsqueeze(-1)

        mapping = layer.mapping_for_device(selected.device)
        chosen = mapping.index_select(0, selected.reshape(-1)).view_as(selected)
        redundant_groups = layer.redundant_copy_groups_for_device(selected.device)
        if not redundant_groups:
            return chosen.squeeze(-1) if original_ndim == 1 else chosen

        return self._map_logical_to_slot_dedup_aware(layer, selected, chosen, redundant_groups, original_ndim)

    def _map_logical_to_slot_dedup_aware(
        self,
        layer: ExpertLayerState,
        selected: torch.Tensor,
        chosen: torch.Tensor,
        redundant_groups: tuple[tuple[int, torch.Tensor], ...],
        original_ndim: int,
    ) -> torch.Tensor:
        del chosen, redundant_groups
        if layer.slot_to_logical is None:
            raise RuntimeError(f"HierMoE layer {layer.key} has no physical slot layout.")
        copy_slots, copy_mask = layer.copy_slots_for_device(selected.device)
        physical = assign_tokens_to_copies(
            selected,
            layer.slot_to_logical,
            slots_per_rank=layer.num_local_experts,
            source_ranks=self.ep_rank,
            hierarchy_group_sizes=self.hierarchy.group_sizes,
            owner_slots=layer.logical_to_physical,
            step=max(0, int(layer.latest_route_step)),
            layer_seed=zlib.crc32(layer.key.encode("utf-8")),
            copy_slots=copy_slots,
            copy_mask=copy_mask,
            validate_copy_table=False,
        )
        return physical.squeeze(-1) if original_ndim == 1 else physical

    def record_routing(
        self,
        *,
        layer_key: str,
        selected_experts: torch.Tensor,
        hidden_size: int,
        bytes_per_element: int,
        step: int | None = None,
    ) -> None:
        layer = self.layers.get(layer_key)
        if layer is None:
            return
        layer.latest_selected_experts = selected_experts.detach()
        if step is not None:
            layer.latest_route_step = int(step)
        layer.latest_hidden_size = int(hidden_size)
        layer.latest_bytes_per_element = int(bytes_per_element)

    def mark_route_step(self, layer_key: str, step: int) -> None:
        layer = self.layers.get(layer_key)
        if layer is not None:
            layer.latest_route_step = int(step)

    @staticmethod
    def _timing_event() -> AcceleratorEvent:
        event = record_accelerator_event()
        if event is not None:
            return event
        return AcceleratorEvent(device_type=get_device_type(), event=None, wall_time=time.perf_counter())

    def placement_timing_event(self) -> AcceleratorEvent:
        return self._timing_event()

    def record_dispatch_statistics(self, **_kwargs: Any) -> None:
        # The planner derives exact duplicate-free statistics from the raw
        # token-top-k routes. Runtime split summaries are intentionally unused.
        return

    def record_layer_timing(
        self,
        *,
        layer_key: str,
        step: int,
        selected_experts: torch.Tensor,
        tokens_per_local_expert: torch.Tensor,
        dispatch_start: AcceleratorEvent,
        dispatch_end: AcceleratorEvent,
        compute_start: AcceleratorEvent,
        compute_end: AcceleratorEvent,
        combine_start: AcceleratorEvent,
        combine_end: AcceleratorEvent,
        selected_dim: int | None = None,
    ) -> None:
        del selected_dim, tokens_per_local_expert
        layer = self.layers.get(layer_key)
        if layer is None or not self.placement_planning_enabled():
            return
        if layer.slot_to_logical is None:
            layout = torch.full((layer.num_experts,), -1, dtype=torch.long)
            logical = torch.arange(layer.num_experts, dtype=torch.long)
            layout.scatter_(0, layer.logical_to_physical.to(torch.long), logical)
        else:
            layout = layer.slot_to_logical.detach().cpu().clone()
        layer.pending_timing = _PendingLayerTiming(
            step=int(step),
            selected_experts=selected_experts.detach(),
            slot_to_logical=layout,
            dispatch_start=dispatch_start,
            dispatch_end=dispatch_end,
            compute_start=compute_start,
            compute_end=compute_end,
            combine_start=combine_start,
            combine_end=combine_end,
        )

    def record_local_expert_token_counts(self, layer_key: str, tokens_per_local_expert: torch.Tensor) -> None:
        layer = self.layers.get(layer_key)
        if layer is None or not layer.slot_layout_enabled:
            return
        counts = tokens_per_local_expert.detach()
        if counts.ndim != 1 or int(counts.numel()) != int(layer.num_local_experts):
            return
        if layer.accumulated_tokens_per_local_expert is None:
            layer.accumulated_tokens_per_local_expert = counts.clone()
        else:
            if tuple(layer.accumulated_tokens_per_local_expert.shape) != tuple(counts.shape):
                layer.accumulated_tokens_per_local_expert = counts.clone()
            else:
                layer.accumulated_tokens_per_local_expert = layer.accumulated_tokens_per_local_expert.to(
                    device=counts.device, dtype=counts.dtype
                )
                layer.accumulated_tokens_per_local_expert.add_(counts)

    @staticmethod
    def _zero_grad_slots(param: torch.nn.Parameter, zero_slots: torch.Tensor) -> None:
        grad = getattr(param, "grad", None)
        if not torch.is_tensor(grad):
            return
        local_grad = _local_tensor_view(grad)
        if tuple(local_grad.shape) != tuple(_local_tensor_view(param).shape):
            return
        local_zero_slots = zero_slots.to(device=local_grad.device, dtype=torch.bool)
        slot_mask_shape = (int(local_zero_slots.numel()),) + (1,) * (local_grad.ndim - 1)
        local_grad.detach().masked_fill_(local_zero_slots.view(slot_mask_shape), 0)

    @staticmethod
    def _local_grad_for_redundant_sync(param: torch.nn.Parameter) -> torch.Tensor | None:
        grad = getattr(param, "grad", None)
        if not torch.is_tensor(grad):
            # Copy ranks must all participate in redundant-gradient sync. A missing
            # grad is an explicit zero contribution, not a reason to skip P2P.
            param.grad = torch.zeros_like(param)
            grad = param.grad
        local_grad = _local_tensor_view(grad)
        if tuple(local_grad.shape) != tuple(_local_tensor_view(param).shape):
            return None
        return local_grad

    @torch.no_grad()
    def _zero_inactive_slot_grads(self) -> None:
        for layer in self.layers.values():
            counts = layer.accumulated_tokens_per_local_expert
            if counts is None or not layer.slot_layout_enabled:
                continue
            if counts.ndim != 1 or int(counts.numel()) != int(layer.num_local_experts):
                layer.accumulated_tokens_per_local_expert = None
                continue
            zero_slots = counts <= 0
            # NPU grouped-matmul backward may leave undefined weight gradients
            # for zero-token groups. Those slots are mathematically inactive.
            self._zero_grad_slots(layer.gate_up_proj, zero_slots)
            self._zero_grad_slots(layer.down_proj, zero_slots)

    def _clear_accumulated_token_counts(self) -> None:
        for layer in self.layers.values():
            layer.accumulated_tokens_per_local_expert = None

    def _slot_layout_is_device_unique(self, layer: ExpertLayerState, slot_to_logical: torch.Tensor) -> bool:
        for rank in range(self.ep_size):
            seen: set[int] = set()
            start = rank * layer.num_local_experts
            for slot in range(start, start + layer.num_local_experts):
                logical = int(slot_to_logical[slot].item())
                if logical < 0:
                    continue
                if logical in seen:
                    return False
                seen.add(logical)
        return True

    def _optimizer_state_slot_tensors_for_slot_op(self, param: torch.nn.Parameter) -> list[torch.Tensor]:
        tensors = _optimizer_state_slot_tensors_from_bindings(self._optimizer_param_bindings.get(id(param), ()), param)
        if not tensors:
            tensors = _optimizer_state_slot_tensors(self.optimizer, param)
        if self.ep_group is None or self.ep_size <= 1:
            return tensors

        count = len(tensors)
        bounds = torch.tensor((count, -count), dtype=torch.long, device=_local_tensor_view(param).device)
        dist.all_reduce(bounds, op=dist.ReduceOp.MIN, group=self.ep_group)
        min_count = int(bounds[0].detach().cpu().item())
        max_count = -int(bounds[1].detach().cpu().item())
        return tensors if min_count == max_count == count else []

    def _apply_slot_op_to_layout(self, slot_to_logical: torch.Tensor, op: _SlotOpCandidate) -> torch.Tensor:
        updated = slot_to_logical.clone()
        if op.kind == "swap":
            updated[op.src_slot], updated[op.dst_slot] = updated[op.dst_slot].clone(), updated[op.src_slot].clone()
        elif op.kind == "cover":
            updated[op.dst_slot] = updated[op.src_slot].clone()
        else:
            raise ValueError(f"Unknown HierMoE slot op kind: {op.kind}")
        return updated

    def _slot_op_cover_entries(self, layer: ExpertLayerState, src_slot: int, dst_slot: int) -> list[_CoverTensorEntry]:
        src_local = int(src_slot) % layer.num_local_experts
        dst_local = int(dst_slot) % layer.num_local_experts
        entries: list[_CoverTensorEntry] = []
        for param in (layer.gate_up_proj, layer.down_proj):
            entries.append(_CoverTensorEntry(param, src_slot=src_local, dst_slot=dst_local))
            grad = getattr(param, "grad", None)
            if torch.is_tensor(grad) and tuple(_local_tensor_view(grad).shape) == tuple(
                _local_tensor_view(param).shape
            ):
                entries.append(_CoverTensorEntry(grad, src_slot=src_local, dst_slot=dst_local))
            optimizer_state_tensors = self._optimizer_state_slot_tensors_for_slot_op(param)
            entries.extend(
                _CoverTensorEntry(tensor, src_slot=src_local, dst_slot=dst_local) for tensor in optimizer_state_tensors
            )
        return entries

    def _slot_op_swap_plan(self, layer_key: str, op: _SlotOpCandidate) -> _LayerSwapPlan:
        layer = self.layers[layer_key]
        lhs_rank, lhs_slot = divmod(int(op.src_slot), layer.num_local_experts)
        rhs_rank, rhs_slot = divmod(int(op.dst_slot), layer.num_local_experts)
        entries: list[_SwapTensorEntry] = []
        for param in (layer.gate_up_proj, layer.down_proj):
            entries.append(_SwapTensorEntry(param, lhs_slot=lhs_slot, rhs_slot=rhs_slot))
            grad = getattr(param, "grad", None)
            if torch.is_tensor(grad) and tuple(_local_tensor_view(grad).shape) == tuple(
                _local_tensor_view(param).shape
            ):
                entries.append(_SwapTensorEntry(grad, lhs_slot=lhs_slot, rhs_slot=rhs_slot))
            optimizer_state_tensors = self._optimizer_state_slot_tensors_for_slot_op(param)
            entries.extend(
                _SwapTensorEntry(tensor, lhs_slot=lhs_slot, rhs_slot=rhs_slot) for tensor in optimizer_state_tensors
            )
        return _LayerSwapPlan(
            layer_key=layer_key,
            logical_lhs=int(op.src_slot),
            logical_rhs=int(op.dst_slot),
            lhs_rank=int(lhs_rank),
            rhs_rank=int(rhs_rank),
            entries=tuple(entries),
        )

    def _refresh_layer_mapping_from_slots(self, layer: ExpertLayerState) -> None:
        if layer.slot_to_logical is None:
            return
        mapping = torch.empty((layer.num_experts,), dtype=torch.long)
        for logical_expert in range(layer.num_experts):
            slots = torch.nonzero(layer.slot_to_logical == logical_expert, as_tuple=False).flatten()
            if slots.numel() == 0:
                raise RuntimeError(f"HierMoE slot layout lost all copies of logical expert {logical_expert}.")
            canonical = layer.canonical_physical_slots
            if canonical is not None and int(canonical[logical_expert].item()) in set(slots.tolist()):
                mapping[logical_expert] = int(canonical[logical_expert].item())
            else:
                mapping[logical_expert] = int(slots[0].item())
        layer.logical_to_physical = mapping
        layer.refresh_identity()
        layer.invalidate_cache()

    @staticmethod
    def _layer_has_accumulated_grad(layer: ExpertLayerState) -> bool:
        for param in (layer.gate_up_proj, layer.down_proj):
            grad = getattr(param, "grad", None)
            if torch.is_tensor(grad) and tuple(_local_tensor_view(grad).shape) == tuple(
                _local_tensor_view(param).shape
            ):
                return True
        return False

    @torch.no_grad()
    def _commit_layer_slot_ops(
        self,
        layer_key: str,
        ops: Iterable[_SlotOpCandidate],
        *,
        force_collective: bool = False,
    ) -> list[str]:
        layer = self.layers[layer_key]
        if layer.slot_to_logical is None:
            return []
        committed: list[str] = []
        for op in ops:
            src_rank, src_local = divmod(int(op.src_slot), layer.num_local_experts)
            dst_rank, dst_local = divmod(int(op.dst_slot), layer.num_local_experts)
            if op.kind == "swap":
                self._execute_swap_plans((self._slot_op_swap_plan(layer_key, op),), force_collective=force_collective)
            elif op.kind == "cover":
                entries = self._slot_op_cover_entries(layer, op.src_slot, op.dst_slot)
                if int(layer.slot_to_logical[op.src_slot].item()) < 0:
                    _zero_slot_entries(entries, dst_rank, self.ep_rank)
                else:
                    _cover_slot_entries(entries, src_rank, dst_rank, self.ep_rank, self.ep_group)
            else:
                raise ValueError(f"Unknown HierMoE slot op kind: {op.kind}")
            layer.slot_to_logical = self._apply_slot_op_to_layout(layer.slot_to_logical, op)
            self._refresh_layer_mapping_from_slots(layer)
            committed.append(f"{layer_key}:{op.format()}[{src_rank}:{src_local},{dst_rank}:{dst_local}]")
        return committed

    @torch.no_grad()
    def _redundant_grad_buckets_for_group(
        self,
        params: Iterable[torch.nn.Parameter],
        layer: ExpertLayerState,
        slots: list[int],
    ) -> list[_RedundantGradBucket]:
        owner_rank = min(int(slot) // layer.num_local_experts for slot in slots)
        local_slots = [
            int(slot) % layer.num_local_experts
            for slot in slots
            if int(slot) // layer.num_local_experts == self.ep_rank
        ]
        if not local_slots:
            return []

        buckets: dict[
            tuple[torch.device, torch.dtype],
            list[tuple[torch.Tensor, tuple[int, ...], torch.Size, int, torch.Tensor]],
        ] = defaultdict(list)
        for param in params:
            local_grad = self._local_grad_for_redundant_sync(param)
            if local_grad is None:
                continue
            local_sum = local_grad.detach()[local_slots[0]].clone()
            for local_slot in local_slots[1:]:
                local_sum.add_(local_grad.detach()[local_slot])
            flat_sum = local_sum.contiguous().view(-1)
            buckets[(flat_sum.device, flat_sum.dtype)].append(
                (local_grad, tuple(local_slots), local_sum.shape, int(flat_sum.numel()), flat_sum)
            )
        if not buckets:
            return []

        copy_ranks = tuple(sorted({int(slot) // layer.num_local_experts for slot in slots}))
        grad_buckets: list[_RedundantGradBucket] = []
        for bucket in buckets.values():
            send_buffer = torch.cat([item[4] for item in bucket], dim=0) if len(bucket) > 1 else bucket[0][4]
            items = tuple(
                _RedundantGradBucketItem(
                    local_grad=item[0],
                    local_slots=item[1],
                    shape=item[2],
                    numel=item[3],
                )
                for item in bucket
            )
            grad_buckets.append(
                _RedundantGradBucket(
                    owner_rank=owner_rank,
                    copy_ranks=copy_ranks,
                    items=items,
                    send_buffer=send_buffer,
                )
            )
        return grad_buckets

    @staticmethod
    def _unpack_redundant_grad_bucket(buffer: torch.Tensor, bucket: _RedundantGradBucket) -> None:
        offset = 0
        for item in bucket.items:
            synced = buffer[offset : offset + item.numel].view(item.shape)
            for local_slot in item.local_slots:
                item.local_grad.detach()[local_slot].copy_(synced)
            offset += item.numel

    def _sync_redundant_grad_bucket_wave(self, buckets: list[_RedundantGradBucket]) -> None:
        if not buckets:
            return
        if self.ep_group is None or self.ep_size <= 1:
            for bucket in buckets:
                self._unpack_redundant_grad_bucket(bucket.send_buffer, bucket)
            return

        for bucket in buckets:
            if self.ep_rank not in bucket.copy_ranks:
                continue
            if self.ep_rank == bucket.owner_rank:
                accum_buffer = bucket.send_buffer.clone()
                for src_rank in bucket.copy_ranks:
                    if src_rank == bucket.owner_rank:
                        continue
                    recv_buffer = torch.empty_like(bucket.send_buffer)
                    works = dist.batch_isend_irecv(
                        [dist.P2POp(dist.irecv, recv_buffer, _ep_global_rank(self.ep_group, src_rank))]
                    )
                    for work in works:
                        work.wait()
                    accum_buffer.add_(recv_buffer)
                bucket.accum_buffer = accum_buffer
            else:
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(
                            dist.isend,
                            bucket.send_buffer,
                            _ep_global_rank(self.ep_group, bucket.owner_rank),
                        )
                    ]
                )
                for work in works:
                    work.wait()

            if self.ep_rank == bucket.owner_rank:
                if bucket.accum_buffer is None:
                    raise RuntimeError("HierMoE redundant gradient sync owner has no accumulated buffer.")
                scatter_ops: list[dist.P2POp] = []
                for dst_rank in bucket.copy_ranks:
                    if dst_rank == bucket.owner_rank:
                        continue
                    scatter_ops.append(
                        dist.P2POp(dist.isend, bucket.accum_buffer, _ep_global_rank(self.ep_group, dst_rank))
                    )
                if scatter_ops:
                    works = dist.batch_isend_irecv(scatter_ops)
                    for work in works:
                        work.wait()
                self._unpack_redundant_grad_bucket(bucket.accum_buffer, bucket)
            else:
                recv_buffer = torch.empty_like(bucket.send_buffer)
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(
                            dist.irecv,
                            recv_buffer,
                            _ep_global_rank(self.ep_group, bucket.owner_rank),
                        )
                    ]
                )
                for work in works:
                    work.wait()
                self._unpack_redundant_grad_bucket(recv_buffer, bucket)

    @torch.no_grad()
    def _sync_redundant_grads_for_params_blocking(
        self,
        params: Iterable[torch.nn.Parameter],
        layer: ExpertLayerState,
        slots: list[int],
    ) -> None:
        owner_rank = min(int(slot) // layer.num_local_experts for slot in slots)
        local_slots = [
            int(slot) % layer.num_local_experts
            for slot in slots
            if int(slot) // layer.num_local_experts == self.ep_rank
        ]
        if not local_slots:
            return

        buckets: dict[
            tuple[torch.device, torch.dtype],
            list[tuple[torch.Tensor, tuple[int, ...], torch.Size, int, torch.Tensor]],
        ] = defaultdict(list)
        for param in params:
            local_grad = self._local_grad_for_redundant_sync(param)
            if local_grad is None:
                continue
            local_sum = local_grad.detach()[local_slots[0]].clone()
            for local_slot in local_slots[1:]:
                local_sum.add_(local_grad.detach()[local_slot])
            flat_sum = local_sum.contiguous().view(-1)
            buckets[(flat_sum.device, flat_sum.dtype)].append(
                (local_grad, tuple(local_slots), local_sum.shape, int(flat_sum.numel()), flat_sum)
            )
        if not buckets:
            return

        def _unpack_synced(
            buffer: torch.Tensor,
            bucket: list[tuple[torch.Tensor, tuple[int, ...], torch.Size, int, torch.Tensor]],
        ) -> None:
            offset = 0
            for local_grad, bucket_local_slots, shape, numel, _flat_sum in bucket:
                synced = buffer[offset : offset + numel].view(shape)
                for local_slot in bucket_local_slots:
                    local_grad.detach()[local_slot].copy_(synced)
                offset += numel

        if self.ep_group is None or self.ep_size <= 1:
            for bucket in buckets.values():
                send_buffer = torch.cat([item[4] for item in bucket], dim=0) if len(bucket) > 1 else bucket[0][4]
                _unpack_synced(send_buffer, bucket)
            return

        copy_ranks = sorted({int(slot) // layer.num_local_experts for slot in slots})
        owner_global_rank = _ep_global_rank(self.ep_group, owner_rank)
        for bucket in buckets.values():
            send_buffer = torch.cat([item[4] for item in bucket], dim=0) if len(bucket) > 1 else bucket[0][4]
            if self.ep_rank == owner_rank:
                accum = send_buffer.clone()
                for src_rank in copy_ranks:
                    if src_rank == owner_rank:
                        continue
                    recv_buffer = torch.empty_like(accum)
                    dist.recv(recv_buffer, src=_ep_global_rank(self.ep_group, src_rank))
                    accum.add_(recv_buffer)
                for dst_rank in copy_ranks:
                    if dst_rank == owner_rank:
                        continue
                    dist.send(accum, dst=_ep_global_rank(self.ep_group, dst_rank))
                _unpack_synced(accum, bucket)
            else:
                dist.send(send_buffer, dst=owner_global_rank)
                synced = torch.empty_like(send_buffer)
                dist.recv(synced, src=owner_global_rank)
                _unpack_synced(synced, bucket)

    @torch.no_grad()
    def sync_redundant_gradients(self) -> None:
        with _full_timing_range("hiermoe_redundant_grad_sync"):
            self._zero_inactive_slot_grads()
            self._debug_log_redundant_copy_stats("before_grad_sync", include_grads=True)
            for layer in self.layers.values():
                if layer.slot_to_logical is None:
                    continue
                for _logical_expert, slots in layer.redundant_copy_groups():
                    if _USE_BATCHED_REDUNDANT_GRAD_SYNC:
                        buckets = self._redundant_grad_buckets_for_group(
                            (layer.gate_up_proj, layer.down_proj), layer, list(slots)
                        )
                        self._sync_redundant_grad_bucket_wave(buckets)
                    else:
                        self._sync_redundant_grads_for_params_blocking(
                            (layer.gate_up_proj, layer.down_proj), layer, list(slots)
                        )
            self._debug_log_redundant_copy_stats("after_grad_sync", include_grads=True)
            self._clear_accumulated_token_counts()

    def redundant_grad_norm_masks(self) -> dict[int, torch.Tensor]:
        masks: dict[int, torch.Tensor] = {}
        for layer in self.layers.values():
            if not layer.slot_layout_enabled or not layer.redundant_copy_groups():
                continue
            mask = torch.zeros((layer.num_local_experts,), dtype=torch.bool)
            for physical_slot in layer.logical_to_physical.tolist():
                rank, local_slot = divmod(int(physical_slot), layer.num_local_experts)
                if rank == self.ep_rank:
                    mask[local_slot] = True
            for param in (layer.gate_up_proj, layer.down_proj):
                masks[id(param)] = mask
        return masks

    def _planner_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ep_group is not None and self.ep_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.ep_group)
        return tensor

    def _planner_for_layer(
        self,
        layer: ExpertLayerState,
        *,
        communication_scale: float,
        forward_compute_per_assignment: float,
    ) -> CurrentRoutePlanner:
        return CurrentRoutePlanner(
            hierarchy=self.hierarchy,
            perf_model=self.perf_model,
            hidden_size=layer.latest_hidden_size,
            bytes_per_element=layer.latest_bytes_per_element,
            slots_per_rank=layer.num_local_experts,
            communication_scale=communication_scale,
            forward_compute_per_assignment=forward_compute_per_assignment,
            reducer=self._planner_reduce_sum,
            candidate_chunk_size=_SWAP_COST_CHUNK_CANDIDATES,
        )

    @staticmethod
    def _events_ready(timing: _PendingLayerTiming) -> bool:
        for accelerator_event in (
            timing.dispatch_end,
            timing.compute_end,
            timing.combine_end,
        ):
            event = accelerator_event.event
            query = getattr(event, "query", None)
            if callable(query):
                try:
                    if not query():
                        return False
                except Exception:
                    return False
        return True

    @torch.no_grad()
    def prepare_calibrations(self, step: int) -> None:
        started = time.perf_counter()
        updated = 0
        for layer_key in sorted(self.layers):
            layer = self.layers[layer_key]
            timing = layer.pending_timing
            if timing is None or timing.step > int(step) or not self._events_ready(timing):
                continue
            selected = timing.selected_experts
            planner = self._planner_for_layer(
                layer,
                communication_scale=1.0,
                forward_compute_per_assignment=1.0,
            )
            copy_slots, _copy_mask = layer.copy_slots_for_device(selected.device)
            reference = planner.score_layout(
                selected,
                timing.slot_to_logical,
                source_ranks=self.ep_rank,
                owner_slots=layer.logical_to_physical,
                step=timing.step,
                layer_seed=zlib.crc32(layer.key.encode("utf-8")),
                max_copies=int(copy_slots.shape[1]),
            )
            values = torch.tensor(
                [
                    timing.dispatch_start.elapsed_time(timing.dispatch_end)
                    + timing.combine_start.elapsed_time(timing.combine_end),
                    timing.compute_start.elapsed_time(timing.compute_end),
                ],
                dtype=torch.float32,
                device=selected.device,
            )
            if self.ep_group is not None and self.ep_size > 1:
                dist.all_reduce(values, op=dist.ReduceOp.MAX, group=self.ep_group)
            communication_units = reference.communication_model_units
            peak_assignments = reference.compute / 3.0
            forward_communication_ms = float(values[0].item())
            forward_compute_ms = float(values[1].item())
            if communication_units <= 0.0 or peak_assignments <= 0.0:
                continue
            communication_scale = (2.0 * forward_communication_ms) / communication_units
            compute_scale = forward_compute_ms / peak_assignments
            if not math.isfinite(communication_scale) or not math.isfinite(compute_scale):
                continue
            layer.planner_calibration = _PlannerCalibration(
                source_step=timing.step,
                communication_scale=communication_scale,
                forward_compute_per_assignment=compute_scale,
            )
            layer.pending_timing = None
            updated += 1
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._accumulate_metric("hiermoe/placement_calibration_ms", elapsed_ms)
        self._accumulate_metric("hiermoe/placement_calibrated_layers", updated)

    def _record_plan_metrics(self, plan: PlacementPlan) -> None:
        values: dict[str, float | int] = {
            "hiermoe/placement_planning_ms": plan.planning_ms,
            "hiermoe/placement_route_stats_ms": plan.route_stats_ms,
            "hiermoe/placement_swap_ms": plan.swap_ms,
            "hiermoe/placement_replica_ms": plan.replica_ms,
            "hiermoe/placement_swap_score_ms": plan.swap_score_ms,
            "hiermoe/placement_swap_update_ms": plan.swap_update_ms,
            "hiermoe/placement_swap_collective_ms": plan.swap_collective_ms,
            "hiermoe/placement_replica_score_ms": plan.replica_score_ms,
            "hiermoe/placement_replica_update_ms": plan.replica_update_ms,
            "hiermoe/placement_replica_collective_ms": plan.replica_collective_ms,
            "hiermoe/placement_decision_sync_ms": plan.decision_sync_ms,
            "hiermoe/placement_finalization_ms": plan.finalization_ms,
            "hiermoe/placement_swap_count": plan.swap_rounds,
            "hiermoe/placement_replica_count": plan.replica_rounds,
            "hiermoe/placement_predicted_communication_ms": plan.final_cost.communication,
            "hiermoe/placement_predicted_compute_ms": plan.final_cost.compute,
            "hiermoe/placement_predicted_total_ms": plan.final_cost.total,
            "hiermoe/placement_baseline_total_ms": plan.baseline_cost.total,
        }
        for key, value in values.items():
            self._accumulate_metric(key, value)

    @torch.no_grad()
    def _execute_placement_plan(self, layer: ExpertLayerState, plan: PlacementPlan) -> list[str]:
        if not plan.actions and tuple(int(value) for value in self._layer_layout(layer).tolist()) == plan.final_layout:
            return []
        working = self._layer_layout(layer)
        committed: list[str] = []
        swap_plans: list[_LayerSwapPlan] = []
        for action in plan.swaps:
            op = _SlotOpCandidate("swap", action.src_slot, action.dst_slot)
            swap_plans.append(self._slot_op_swap_plan(layer.key, op))
            working = self._apply_slot_op_to_layout(working, op)
            committed.append(f"{layer.key}:{action.format()}")
        if swap_plans:
            self._execute_swap_plans(swap_plans)

        final_layout = torch.tensor(plan.final_layout, dtype=torch.long)
        for dst_slot in range(int(final_layout.numel())):
            desired = int(final_layout[dst_slot].item())
            current = int(working[dst_slot].item())
            if desired == current:
                continue
            dst_rank = dst_slot // layer.num_local_experts
            if desired < 0:
                entries = self._slot_op_cover_entries(layer, dst_slot, dst_slot)
                _zero_slot_entries(entries, dst_rank, self.ep_rank)
                working[dst_slot] = -1
                continue
            sources = torch.nonzero(working == desired, as_tuple=False).flatten()
            if sources.numel() == 0:
                raise RuntimeError(f"HierMoE placement plan lost the source copy of logical expert {desired}.")
            src_slot = int(sources[0].item())
            src_rank = src_slot // layer.num_local_experts
            entries = self._slot_op_cover_entries(layer, src_slot, dst_slot)
            _cover_slot_entries(entries, src_rank, dst_rank, self.ep_rank, self.ep_group)
            working[dst_slot] = desired
            committed.append(f"{layer.key}:replica({desired}->{dst_slot})")

        if tuple(int(value) for value in working.tolist()) != plan.final_layout:
            raise RuntimeError(f"HierMoE executor diverged from the planner for layer {layer.key}.")
        if layer.slot_layout_enabled:
            layer.slot_to_logical = working
            self._refresh_layer_mapping_from_slots(layer)
        else:
            mapping = torch.empty((layer.num_experts,), dtype=torch.long)
            for physical_slot, logical in enumerate(working.tolist()):
                mapping[int(logical)] = int(physical_slot)
            layer.logical_to_physical = mapping
            layer.refresh_identity()
            layer.invalidate_cache()
        return committed

    @staticmethod
    def _layer_layout(layer: ExpertLayerState) -> torch.Tensor:
        if layer.slot_to_logical is not None:
            return layer.slot_to_logical.detach().cpu().clone()
        layout = torch.full((layer.num_experts,), -1, dtype=torch.long)
        logical = torch.arange(layer.num_experts, dtype=torch.long)
        layout.scatter_(0, layer.logical_to_physical.to(torch.long), logical)
        return layout

    def _verify_plan_consistency(self, layer: ExpertLayerState, plan: PlacementPlan) -> None:
        if self.ep_group is None or self.ep_size <= 1:
            return
        digest = zlib.crc32(repr((plan.actions, plan.final_layout)).encode("utf-8"))
        device = _local_tensor_view(layer.gate_up_proj).device
        local_digest = torch.tensor([digest], dtype=torch.int64, device=device)
        gathered_digests = torch.empty((self.ep_size,), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(gathered_digests, local_digest, group=self.ep_group)
        if bool((gathered_digests != gathered_digests[0]).any().item()):
            raise RuntimeError(f"HierMoE planner produced inconsistent plans for layer {layer.key}.")

    @torch.no_grad()
    def _plan_current_layer(self, layer: ExpertLayerState, step: int) -> list[str]:
        calibration = layer.planner_calibration
        selected = layer.latest_selected_experts
        if calibration is None or selected is None or selected.numel() == 0:
            return []
        planner = self._planner_for_layer(
            layer,
            communication_scale=calibration.communication_scale,
            forward_compute_per_assignment=calibration.forward_compute_per_assignment,
        )
        with _full_timing_range("hiermoe_placement_planning"):
            plan = planner.plan(
                selected,
                self._layer_layout(layer),
                layer.logical_to_physical,
                source_ranks=self.ep_rank,
                max_swaps=self.expert_swap_max_pairs_per_layer,
                max_replicas=self.max_replica_rounds if layer.slot_layout_enabled else 0,
                step=step,
                layer_seed=zlib.crc32(layer.key.encode("utf-8")),
            )
            self._verify_plan_consistency(layer, plan)
            layer.last_plan = plan
            self._record_plan_metrics(plan)
        with _full_timing_range("hiermoe_placement_transfer"):
            return self._execute_placement_plan(layer, plan)

    @torch.no_grad()
    def maybe_swap(self, step: int) -> str:
        self._begin_metrics_step(step)
        self.prepare_calibrations(step)
        if int(step) <= 0 or self.expert_swap_interval <= 0 or int(step) % self.expert_swap_interval != 0:
            self.latest_pair = "none"
            return self.latest_pair
        committed: list[str] = []
        with _full_timing_range("hiermoe_current_route_plan"):
            for layer_key in sorted(self.layers):
                committed.extend(self._plan_current_layer(self.layers[layer_key], int(step)))
        self.latest_pair = ",".join(committed) if committed else "none"
        return self.latest_pair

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
            step=step,
        )
        self._begin_metrics_step(step)
        if int(step) <= 0 or self.expert_swap_interval <= 0 or int(step) % self.expert_swap_interval != 0:
            self.latest_pair = "none"
            return self.latest_pair

        layer = self.layers.get(layer_key)
        if layer is None:
            return self.latest_pair
        if layer.last_planned_step == int(step):
            return self.latest_pair
        layer.last_planned_step = int(step)
        if self._layer_has_accumulated_grad(layer):
            self.latest_pair = "none"
            return self.latest_pair
        with _full_timing_range("hiermoe_current_route_layer_plan"):
            committed = self._plan_current_layer(layer, int(step))
        self.latest_pair = ",".join(committed) if committed else "none"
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
            optimizer_state_tensors = self._optimizer_state_slot_tensors_for_slot_op(param)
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
            "version": 2,
            "ep_size": self.ep_size,
            "layers": {
                key: (
                    {
                        "num_experts": layer.num_experts,
                        "base_num_local_experts": layer.base_num_local_experts,
                        "num_local_experts": layer.num_local_experts,
                        "logical_to_physical": layer.logical_to_physical.tolist(),
                        "slot_to_logical": layer.slot_to_logical.tolist(),
                    }
                    if layer.slot_to_logical is not None
                    else {
                        "num_experts": layer.num_experts,
                        "logical_to_physical": layer.logical_to_physical.tolist(),
                    }
                )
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
            if layer.slot_to_logical is not None:
                expected = _initial_slot_to_logical(
                    layer.num_experts,
                    layer.base_num_local_experts,
                    layer.num_local_experts,
                    self.ep_size,
                )
                if not torch.equal(layer.slot_to_logical.cpu(), expected):
                    return True
                continue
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
            if payload.get("slot_to_logical") is not None:
                slot_to_logical = torch.tensor(payload["slot_to_logical"], dtype=torch.long)
                if layer.slot_to_logical is None:
                    raise RuntimeError(
                        f"Checkpoint contains HierMoE slot layout for {key}, but current layer has no redundant slots."
                    )
                if slot_to_logical.numel() != layer.num_physical_slots:
                    raise ValueError(
                        f"HierMoE checkpoint slot layout for {key} has {slot_to_logical.numel()} slots, "
                        f"expected {layer.num_physical_slots}."
                    )
                active = slot_to_logical[slot_to_logical >= 0]
                counts = (
                    torch.bincount(active, minlength=layer.num_experts)
                    if active.numel()
                    else torch.zeros((layer.num_experts,), dtype=torch.long)
                )
                if torch.any(counts <= 0):
                    raise ValueError(f"HierMoE checkpoint slot layout for {key} drops at least one logical expert.")
                if not self._slot_layout_is_device_unique(layer, slot_to_logical):
                    raise ValueError(f"HierMoE checkpoint slot layout for {key} duplicates an expert on one device.")
                layer.slot_to_logical = slot_to_logical
                self._refresh_layer_mapping_from_slots(layer)
                continue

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
