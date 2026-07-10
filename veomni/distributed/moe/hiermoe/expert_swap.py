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
_MAX_SLOT_OP_CANDIDATES = _env_int("VEOMNI_HIERMOE_SLOT_OP_MAX_CANDIDATES", 512)
_SLOT_OP_REPLACE_PENALTY = float(os.environ.get("VEOMNI_HIERMOE_SLOT_OP_REPLACE_PENALTY", "0.25"))
_SLOT_OP_MIN_ROUTE_SCORE = _env_float("VEOMNI_HIERMOE_SLOT_OP_MIN_ROUTE_SCORE", 0.0)
_SLOT_OP_MIN_ROUTE_SCORE_FACTOR = _env_float("VEOMNI_HIERMOE_SLOT_OP_MIN_ROUTE_SCORE_FACTOR", 16.0)
_RELIBRA_SLOT_OP_MIN_ROUTE_SCORE_FACTOR = _env_float(
    "VEOMNI_HIERMOE_RELIBRA_SLOT_OP_MIN_ROUTE_SCORE_FACTOR",
    16.0,
)
_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR = _env_float("VEOMNI_HIERMOE_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR", 1.25)
_SLOT_OP_MISS_COOLDOWN_FORWARDS = _env_int("VEOMNI_HIERMOE_SLOT_OP_MISS_COOLDOWN_FORWARDS", 1, minimum=0)
_SLOT_OP_SUCCESS_COOLDOWN_FORWARDS = _env_int("VEOMNI_HIERMOE_SLOT_OP_SUCCESS_COOLDOWN_FORWARDS", 0, minimum=0)
_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP = _env_int("VEOMNI_HIERMOE_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP", -1, minimum=-1)
_SLOT_OP_MIN_GLOBAL_GAIN = _env_float("VEOMNI_HIERMOE_SLOT_OP_MIN_GLOBAL_GAIN", 0.0)
_SLOT_OP_MIN_GLOBAL_GAIN_RATIO = _env_float("VEOMNI_HIERMOE_SLOT_OP_MIN_GLOBAL_GAIN_RATIO", 0.0)


def _env_flag(name: str) -> bool:
    raw = os.environ.get(name)
    return raw is not None and raw.lower() in {"1", "true", "yes", "on", "y"}


_USE_FAST_2D_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_FAST_2D")
_USE_GLOBAL_2D_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_GLOBAL_2D")
_USE_GLOBAL_HIERARCHY_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SWAP_DISABLE_GLOBAL_HIERARCHY")
_USE_LOCAL_CANDIDATE_COUNTS = _env_flag("VEOMNI_HIERMOE_SWAP_LOCAL_CANDIDATES")
_SWAP_CANDIDATE_SHARDS = _env_candidate_shards("VEOMNI_HIERMOE_SWAP_CANDIDATE_SHARDS")
_USE_FAST_SLOT_OP_SELECTOR = not _env_flag("VEOMNI_HIERMOE_SLOT_OP_DISABLE_FAST")
_VERIFY_FAST_SLOT_OP_SELECTOR = _env_flag("VEOMNI_HIERMOE_SLOT_OP_FAST_VERIFY")
_USE_REDUNDANT_SLOT_RETARGET = not _env_flag("VEOMNI_HIERMOE_SLOT_OP_DISABLE_RETARGET")
_USE_RELIBRA_GLOBAL_SLOT_SELECTOR = _env_flag("VEOMNI_HIERMOE_SLOT_OP_RELIBRA_GLOBAL")
_USE_DUPFREE_SLOT_OP_SELECTOR = _env_flag("VEOMNI_HIERMOE_SLOT_OP_DUPFREE_SELECTOR")
_DUPFREE_SLOT_OP_MAX_CANDIDATES = _env_int(
    "VEOMNI_HIERMOE_SLOT_OP_DUPFREE_MAX_CANDIDATES",
    16,
    minimum=1,
)
_SLOT_OP_PROBE_BEST_GAIN = _env_flag("VEOMNI_HIERMOE_SLOT_OP_PROBE_BEST_GAIN")
_SLOT_OP_PROBE_MAX_CANDIDATES = _env_int("VEOMNI_HIERMOE_SLOT_OP_PROBE_MAX_CANDIDATES", 32, minimum=1)
_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP = _env_int(
    "VEOMNI_HIERMOE_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP",
    4,
    minimum=-1,
)
_SLOT_OP_PROBE_MAX_ROUNDS = _env_int("VEOMNI_HIERMOE_SLOT_OP_PROBE_MAX_ROUNDS", 1, minimum=1)
_SLOT_OP_PROBE_MAX_COPY_GROUPS = _env_int(
    "VEOMNI_HIERMOE_SLOT_OP_PROBE_MAX_COPY_GROUPS",
    -2,
    minimum=-2,
)
_USE_DEDUP_AWARE_TOKEN_SPLITTING = not _env_flag("VEOMNI_HIERMOE_TOKEN_SPLIT_DISABLE_DEDUP_AWARE")
_TOKEN_SPLIT_LOAD_RELAX_COMM = _env_flag("VEOMNI_HIERMOE_TOKEN_SPLIT_LOAD_RELAX_COMM")
_TOKEN_SPLIT_LOAD_SCALE = _env_float("VEOMNI_HIERMOE_TOKEN_SPLIT_LOAD_SCALE", 1.0)
_TOKEN_SPLIT_LOAD_MAX_BIAS = _env_float("VEOMNI_HIERMOE_TOKEN_SPLIT_LOAD_MAX_BIAS", 1.0)
_RECORD_REPLICA_ASSIGNMENT_METRICS = _env_flag("VEOMNI_HIERMOE_RECORD_REPLICA_ASSIGNMENT_METRICS")
_USE_BATCHED_REDUNDANT_GRAD_SYNC = _env_flag("VEOMNI_HIERMOE_REDUNDANT_GRAD_SYNC_BATCH_P2P")
_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER = _env_int(
    "VEOMNI_HIERMOE_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER",
    1,
    minimum=-1,
)
_REDUNDANT_COPY_GROUP_RAMP_INTERVAL_STEPS = _env_int(
    "VEOMNI_HIERMOE_REDUNDANT_COPY_GROUP_RAMP_INTERVAL_STEPS",
    0,
    minimum=0,
)
_REDUNDANT_COPY_GROUP_RAMP_START_STEP = _env_int(
    "VEOMNI_HIERMOE_REDUNDANT_COPY_GROUP_RAMP_START_STEP",
    0,
    minimum=0,
)
_DEBUG_REDUNDANT_COPY_STATS = _env_flag("VEOMNI_HIERMOE_DEBUG_REDUNDANT_COPY_STATS")
_DEBUG_REDUNDANT_COPY_STATS_MAX_LAYERS = _env_int("VEOMNI_HIERMOE_DEBUG_REDUNDANT_COPY_STATS_MAX_LAYERS", 2)


def _slot_op_retarget_enabled() -> bool:
    return _USE_REDUNDANT_SLOT_RETARGET and int(_MAX_REDUNDANT_COPY_GROUPS_PER_LAYER) != 0


def _slot_op_min_route_score_factor(*, relibra_duplicate_free: bool) -> float:
    factor = float(_SLOT_OP_MIN_ROUTE_SCORE_FACTOR)
    if relibra_duplicate_free:
        factor = min(factor, float(_RELIBRA_SLOT_OP_MIN_ROUTE_SCORE_FACTOR))
    return factor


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
    relibra_planned_selected_experts: torch.Tensor | None = None
    relibra_planned_hidden_size: int = 0
    relibra_planned_bytes_per_element: int = 0
    relibra_planned_step: int = -1
    accumulated_tokens_per_local_expert: torch.Tensor | None = None
    latest_hidden_size: int = 0
    latest_bytes_per_element: int = 0
    is_identity: bool = True
    _device_mapping_cache: dict[torch.device, torch.Tensor] = field(default_factory=dict)
    _device_canonical_slots_cache: dict[torch.device, torch.Tensor] = field(default_factory=dict)
    _device_slot_layout_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _device_redundant_groups_cache: dict[torch.device, tuple[tuple[int, torch.Tensor], ...]] = field(
        default_factory=dict
    )
    _redundant_copy_groups_cache: tuple[tuple[int, tuple[int, ...]], ...] | None = None
    _local_slot_cover_static_cache: dict[
        tuple[int, bool, bool],
        tuple[int, int, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = field(default_factory=dict)
    _device_local_slot_cover_static_cache: dict[
        tuple[torch.device, int, bool, bool],
        tuple[int, int, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = field(default_factory=dict)
    slot_op_miss_cooldown_remaining: int = 0

    def invalidate_cache(self) -> None:
        self._device_mapping_cache.clear()
        self._device_canonical_slots_cache.clear()
        self._device_slot_layout_cache.clear()
        self._device_redundant_groups_cache.clear()
        self._redundant_copy_groups_cache = None
        self._local_slot_cover_static_cache.clear()
        self._device_local_slot_cover_static_cache.clear()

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

    def canonical_slots_for_device(self, device: torch.device) -> torch.Tensor | None:
        if self.canonical_physical_slots is None:
            return None
        cached = self._device_canonical_slots_cache.get(device)
        if cached is None:
            cached = self.canonical_physical_slots.to(device=device, non_blocking=True)
            self._device_canonical_slots_cache[device] = cached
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


@dataclass(frozen=True)
class _DuplicateFreeCostEstimate:
    communication: torch.Tensor
    compute: torch.Tensor
    reconfiguration: torch.Tensor
    total: torch.Tensor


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


def _cost_vector(
    value: float | torch.Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.to(device=device, dtype=dtype).expand(batch_size)
        if int(value.numel()) != int(batch_size):
            raise ValueError(f"Expected scalar or {batch_size} cost entries, got shape {tuple(value.shape)}.")
        return value.reshape(batch_size).to(device=device, dtype=dtype)
    return torch.full((batch_size,), float(value), dtype=dtype, device=device)


def _assignment_counts_by_rank_batched(
    physical_experts: torch.Tensor,
    num_experts: int,
    ep_size: int,
) -> torch.Tensor:
    physical_experts = _as_batched_experts(physical_experts)
    num_experts = int(num_experts)
    ep_size = int(ep_size)
    if ep_size <= 0:
        raise ValueError("Expert-parallel size must be positive.")
    if num_experts % ep_size != 0:
        raise ValueError("Physical expert count must be divisible by expert-parallel size.")
    batch_size = int(physical_experts.shape[0])
    num_local_experts = max(1, num_experts // ep_size)
    ranks = torch.div(physical_experts.to(torch.long), num_local_experts, rounding_mode="floor")
    rank_counts = torch.zeros((batch_size, ep_size), dtype=torch.float32, device=physical_experts.device)
    if ranks.numel() == 0:
        return rank_counts
    flat_ranks = ranks.reshape(batch_size, -1)
    if torch.any((flat_ranks < 0) | (flat_ranks >= int(ep_size))):
        raise ValueError("Physical expert assignment references an invalid expert-parallel rank.")
    rank_counts.scatter_add_(1, flat_ranks, torch.ones_like(flat_ranks, dtype=torch.float32))
    return rank_counts


def _estimate_duplicate_free_cost(
    physical_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float,
    *,
    compute_cost_per_token: float | torch.Tensor = 0.0,
    reconfiguration_overhead: float | torch.Tensor = 0.0,
) -> _DuplicateFreeCostEstimate:
    physical_experts = _as_batched_experts(physical_experts)
    rank_counts = _assignment_counts_by_rank_batched(physical_experts, num_experts, hierarchy.ep_size)
    communication = _estimate_physical_costs(
        physical_experts,
        num_experts,
        hidden_size,
        bytes_per_element,
        hierarchy,
        perf_model,
        gamma,
    ).to(torch.float32)
    batch_size = int(communication.numel())
    compute = rank_counts.max(dim=1).values * _cost_vector(
        compute_cost_per_token,
        batch_size,
        device=communication.device,
    )
    reconfiguration = _cost_vector(
        reconfiguration_overhead,
        batch_size,
        device=communication.device,
    )
    total = communication + compute + reconfiguration
    return _DuplicateFreeCostEstimate(
        communication=communication,
        compute=compute,
        reconfiguration=reconfiguration,
        total=total,
    )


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


def _candidate_group_counts_from_token_counts(
    *,
    token_expert_hits: torch.Tensor,
    token_group_counts: torch.Tensor,
    base_group_counts: torch.Tensor,
    pairs: torch.Tensor,
    group_by_logical: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.empty((0, base_group_counts.numel()), dtype=torch.float32, device=base_group_counts.device)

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
        results.append(group_counts)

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
    candidate_rank_counts: torch.Tensor | None = None,
    candidate_level_group_counts: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_local_experts = max(1, num_experts // hierarchy.ep_size)
    rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
    current_dim_costs: list[torch.Tensor] = [
        perf_model.a2a.alpha
        + float(hierarchy.ep_size * hidden_size * bytes_per_element) * base_rank_counts.max() * perf_model.a2a.beta
    ]

    candidate_dim_costs: list[torch.Tensor] = []
    if pairs.numel() > 0 and candidate_rank_counts is not None:
        candidate_rank_max = candidate_rank_counts.max(dim=1).values
        candidate_dim_costs.append(
            perf_model.a2a.alpha
            + float(hierarchy.ep_size * hidden_size * bytes_per_element) * candidate_rank_max * perf_model.a2a.beta
        )
    elif pairs.numel() > 0:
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
                if candidate_level_group_counts is not None and level_idx < len(candidate_level_group_counts):
                    candidate_max = candidate_level_group_counts[level_idx].max(dim=1).values
                else:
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
        max_slot_op_search_rounds: int,
        smooth_max_gamma: float,
        hierarchy: Hierarchy,
        perf_model: HierMoEPerfModel,
        relibra_compute_cost_per_token: float = 0.0,
        max_redundant_copy_groups_per_layer: int | None = None,
        redundant_copy_group_ramp_interval_steps: int | None = None,
        redundant_copy_group_ramp_start_step: int | None = None,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.expert_swap_interval = int(expert_swap_interval)
        self.expert_swap_max_pairs_per_layer = int(expert_swap_max_pairs_per_layer)
        self.redundant_slot_increment_per_device = max(0, int(redundant_slot_increment_per_device))
        self.max_slot_op_search_rounds = max(1, int(max_slot_op_search_rounds))
        self.smooth_max_gamma = float(smooth_max_gamma)
        self.hierarchy = hierarchy
        self.perf_model = perf_model
        self.relibra_compute_cost_per_token = max(0.0, float(relibra_compute_cost_per_token))
        copy_group_cap = _MAX_REDUNDANT_COPY_GROUPS_PER_LAYER
        if max_redundant_copy_groups_per_layer is not None:
            copy_group_cap = int(max_redundant_copy_groups_per_layer)
        ramp_interval = _REDUNDANT_COPY_GROUP_RAMP_INTERVAL_STEPS
        if redundant_copy_group_ramp_interval_steps is not None:
            ramp_interval = int(redundant_copy_group_ramp_interval_steps)
        ramp_start = _REDUNDANT_COPY_GROUP_RAMP_START_STEP
        if redundant_copy_group_ramp_start_step is not None:
            ramp_start = int(redundant_copy_group_ramp_start_step)
        self.max_redundant_copy_groups_per_layer = max(-1, int(copy_group_cap))
        self.redundant_copy_group_ramp_interval_steps = max(0, int(ramp_interval))
        self.redundant_copy_group_ramp_start_step = max(0, int(ramp_start))
        self.layers: dict[str, ExpertLayerState] = {}
        self.module_id_to_key: dict[int, str] = {}
        self.router_id_to_key: dict[int, str] = {}
        self.param_id_to_key: dict[int, str] = {}
        self.optimizer: Any = None
        self._optimizer_param_bindings: dict[int, tuple[_OptimizerParamBinding, ...]] = {}
        self.latest_pair: str = "none"
        self._slot_op_commit_budget_step: int = -1
        self._slot_op_commit_budget_used: int = 0
        self._slot_op_probe_budget_step: int = -1
        self._slot_op_probe_budget_used: int = 0
        self._slot_op_global_gain_checks: int = 0
        self._slot_op_global_gain_accepts: int = 0
        self._slot_op_global_gain_rejects: int = 0
        self._slot_op_global_gain_sum: float = 0.0
        self._slot_op_global_gain_accept_sum: float = 0.0
        self._slot_op_global_gain_reject_sum: float = 0.0
        self._slot_op_global_gain_max: float = 0.0
        self._slot_op_probe_layers: int = 0
        self._slot_op_probe_candidate_count: int = 0
        self._slot_op_probe_total_candidate_count: int = 0
        self._slot_op_probe_round_count: int = 0
        self._slot_op_probe_selected_ops: int = 0
        self._slot_op_probe_positive_layers: int = 0
        self._slot_op_probe_best_gain_sum: float = 0.0
        self._slot_op_probe_best_gain_max: float = 0.0
        self._slot_op_probe_best_comm_gain_sum: float = 0.0
        self._slot_op_probe_best_comm_gain_max: float = 0.0
        self._slot_op_probe_current_comm_cost_sum: float = 0.0
        self._slot_op_dupfree_layers: int = 0
        self._slot_op_dupfree_round_count: int = 0
        self._slot_op_dupfree_layers_with_accept: int = 0
        self._slot_op_dupfree_candidate_count: int = 0
        self._slot_op_dupfree_total_candidate_count: int = 0
        self._slot_op_dupfree_accepts: int = 0
        self._slot_op_dupfree_rejects: int = 0
        self._slot_op_dupfree_best_gain_sum: float = 0.0
        self._slot_op_dupfree_best_gain_max: float = 0.0
        self._slot_op_dupfree_current_cost_sum: float = 0.0
        self._slot_op_committed_layers: int = 0
        self._slot_op_committed_ops: int = 0
        self._slot_op_committed_covers: int = 0
        self._slot_op_committed_swaps: int = 0
        self._slot_op_committed_retargets: int = 0
        self._expert_swap_committed_layers: int = 0
        self._expert_swap_committed_pairs: int = 0
        self._replica_assignment_calls: int = 0
        self._replica_assignment_tensors: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
        self._suppress_replica_assignment_metrics: int = 0
        self._pending_state: dict[str, Any] | None = None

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
        modules = dict(model.named_modules())
        self.router_id_to_key.clear()
        for key, module in model.named_modules():
            if self._is_expert_module(module):
                self.register_layer(key, module)
        for parent in modules.values():
            self._register_router_for_parent(parent)
        if self._pending_state is not None:
            self.load_state_dict(self._pending_state)
            self._pending_state = None

    def _register_router_for_parent(self, parent: nn.Module) -> None:
        experts = getattr(parent, "experts", None)
        if experts is None:
            return
        layer_key = self.get_layer_key(experts)
        if layer_key is None:
            return
        for router_attr in ("gate", "router"):
            router = getattr(parent, router_attr, None)
            if isinstance(router, nn.Module):
                self.router_id_to_key[id(router)] = layer_key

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
        module_id = id(module)
        return self.module_id_to_key.get(module_id) or self.router_id_to_key.get(module_id)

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

    @staticmethod
    def _count_true(mask: torch.Tensor) -> torch.Tensor:
        return torch.count_nonzero(mask).to(dtype=torch.float32)

    def _append_replica_assignment_metric(self, key: str, value: torch.Tensor) -> None:
        self._replica_assignment_tensors[key].append(value.detach())

    def _record_replica_assignment_metrics(
        self,
        layer: ExpertLayerState,
        selected: torch.Tensor,
        chosen: torch.Tensor,
        redundant_groups: tuple[tuple[int, torch.Tensor], ...],
    ) -> None:
        if not _RECORD_REPLICA_ASSIGNMENT_METRICS or self._suppress_replica_assignment_metrics > 0:
            return
        canonical = layer.canonical_slots_for_device(selected.device)
        if canonical is None:
            return

        eligible = torch.zeros_like(selected, dtype=torch.bool)
        for logical_expert, _slots in redundant_groups:
            eligible = eligible | (selected == int(logical_expert))

        canonical_chosen = canonical.index_select(0, selected.reshape(-1)).view_as(selected)
        chosen_ranks = torch.div(chosen, layer.num_local_experts, rounding_mode="floor")
        canonical_ranks = torch.div(canonical_chosen, layer.num_local_experts, rounding_mode="floor")
        chosen_local = chosen_ranks == int(self.ep_rank)
        canonical_local = canonical_ranks == int(self.ep_rank)

        chosen_rank_diff = chosen_ranks != int(self.ep_rank)
        canonical_rank_diff = canonical_ranks != int(self.ep_rank)
        chosen_score = chosen_rank_diff.to(torch.float32)
        canonical_score = canonical_rank_diff.to(torch.float32)
        for group_size in self.hierarchy.group_sizes:
            group_size = max(1, int(group_size))
            local_group = int(self.ep_rank) // group_size
            chosen_group_diff = torch.div(chosen_ranks, group_size, rounding_mode="floor") != local_group
            canonical_group_diff = torch.div(canonical_ranks, group_size, rounding_mode="floor") != local_group
            chosen_score = chosen_score + (chosen_rank_diff & chosen_group_diff).to(torch.float32)
            canonical_score = canonical_score + (canonical_rank_diff & canonical_group_diff).to(torch.float32)

        locality_gain = (canonical_score - chosen_score) * eligible.to(torch.float32)
        self._replica_assignment_calls += 1
        self._append_replica_assignment_metric(
            "replica_assignment_eligible_assignments",
            self._count_true(eligible),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_copy_assignments",
            self._count_true(eligible & (chosen != canonical_chosen)),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_rank_changes",
            self._count_true(eligible & (chosen_ranks != canonical_ranks)),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_local_assignments",
            self._count_true(eligible & chosen_local),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_canonical_local_assignments",
            self._count_true(eligible & canonical_local),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_local_gain_assignments",
            self._count_true(eligible & chosen_local & ~canonical_local),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_local_loss_assignments",
            self._count_true(eligible & ~chosen_local & canonical_local),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_locality_improved_assignments",
            self._count_true(locality_gain > 1.0e-6),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_locality_worsened_assignments",
            self._count_true(locality_gain < -1.0e-6),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_locality_gain_sum",
            locality_gain.clamp_min(0.0).sum(),
        )
        self._append_replica_assignment_metric(
            "replica_assignment_locality_loss_sum",
            locality_gain.neg().clamp_min(0.0).sum(),
        )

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

        if not _USE_DEDUP_AWARE_TOKEN_SPLITTING:
            return self._map_logical_to_slot_legacy(layer, selected, chosen, redundant_groups, original_ndim)
        return self._map_logical_to_slot_dedup_aware(layer, selected, chosen, redundant_groups, original_ndim)

    def _map_logical_to_slot_legacy(
        self,
        layer: ExpertLayerState,
        selected: torch.Tensor,
        chosen: torch.Tensor,
        redundant_groups: tuple[tuple[int, torch.Tensor], ...],
        original_ndim: int,
    ) -> torch.Tensor:
        num_tokens, top_k = selected.shape
        for top_idx in range(top_k):
            selected_top = selected[:, top_idx]
            prev_ranks = None
            if top_idx > 0:
                prev = chosen[:, :top_idx]
                prev_ranks = torch.div(prev, layer.num_local_experts, rounding_mode="floor")

            for logical_expert, slots in redundant_groups:
                slot_count = int(slots.numel())
                if slot_count <= 1:
                    continue
                ranks = torch.div(slots, layer.num_local_experts, rounding_mode="floor")
                needs_choice = selected_top == int(logical_expert)
                score = (ranks.view(1, slot_count) != self.ep_rank).to(torch.float32) * 0.25
                score = score.expand(num_tokens, slot_count)

                if prev_ranks is not None:
                    candidate_ranks = ranks.view(1, slot_count)
                    rank_seen = (prev_ranks.unsqueeze(-1) == candidate_ranks.unsqueeze(1)).any(dim=1)
                    score = score + (~rank_seen).to(torch.float32)
                    for level, group_size in enumerate(self.hierarchy.group_sizes, start=1):
                        group_size = max(1, int(group_size))
                        groups = torch.div(candidate_ranks, group_size, rounding_mode="floor")
                        prev_groups = torch.div(prev_ranks, group_size, rounding_mode="floor")
                        group_seen = (prev_groups.unsqueeze(-1) == groups.unsqueeze(1)).any(dim=1)
                        score = score + (~group_seen).to(torch.float32) * (1.0 / float(level + 1))

                best = torch.argmin(score, dim=1)
                replacement = slots.index_select(0, best)
                chosen[:, top_idx] = torch.where(needs_choice, replacement, chosen[:, top_idx])

        self._record_replica_assignment_metrics(layer, selected, chosen, redundant_groups)
        return chosen.squeeze(-1) if original_ndim == 1 else chosen

    def _token_split_locality_score(self, ranks: torch.Tensor, num_tokens: int) -> torch.Tensor:
        rank_diff = ranks != int(self.ep_rank)
        score = rank_diff.to(torch.float32)
        for group_size in self.hierarchy.group_sizes:
            group_size = max(1, int(group_size))
            local_group = int(self.ep_rank) // group_size
            group_diff = torch.div(ranks, group_size, rounding_mode="floor") != local_group
            score = score + (rank_diff & group_diff).to(torch.float32)
        return score.view(1, int(ranks.numel())).expand(int(num_tokens), int(ranks.numel())).clone()

    def _token_split_rank_load_penalty(
        self,
        layer: ExpertLayerState,
        chosen: torch.Tensor,
        ranks: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor | None:
        load_weight = min(
            float(_TOKEN_SPLIT_LOAD_MAX_BIAS),
            float(self.relibra_compute_cost_per_token) * float(_TOKEN_SPLIT_LOAD_SCALE),
        )
        if load_weight <= 0.0 or int(self.ep_size) <= 0:
            return None

        assigned_ranks = torch.div(chosen.reshape(-1), layer.num_local_experts, rounding_mode="floor").to(torch.long)
        valid_ranks = assigned_ranks.masked_select((assigned_ranks >= 0) & (assigned_ranks < int(self.ep_size)))
        rank_load = torch.bincount(valid_ranks, minlength=int(self.ep_size)).to(dtype=torch.float32)
        del num_tokens
        mean_rank_load = rank_load.mean().clamp_min(1.0)
        rank_pressure = (rank_load / mean_rank_load).sub_(1.0).clamp_(min=0.0, max=1.0)
        candidate_ranks = ranks.to(dtype=torch.long).clamp(min=0, max=max(0, int(self.ep_size) - 1))
        penalty = rank_pressure.index_select(0, candidate_ranks).view(1, int(ranks.numel()))
        return penalty * float(load_weight)

    def _map_logical_to_slot_dedup_aware(
        self,
        layer: ExpertLayerState,
        selected: torch.Tensor,
        chosen: torch.Tensor,
        redundant_groups: tuple[tuple[int, torch.Tensor], ...],
        original_ndim: int,
    ) -> torch.Tensor:
        num_tokens, top_k = selected.shape

        for top_idx in range(top_k):
            selected_top = selected[:, top_idx]
            prev_ranks = None
            if top_idx > 0:
                prev = chosen[:, :top_idx]
                prev_ranks = torch.div(prev, layer.num_local_experts, rounding_mode="floor")

            for logical_expert, slots in redundant_groups:
                slot_count = int(slots.numel())
                if slot_count <= 1:
                    continue

                ranks = torch.div(slots, layer.num_local_experts, rounding_mode="floor")
                score = self._token_split_locality_score(ranks, num_tokens)
                if prev_ranks is not None:
                    candidate_ranks = ranks.view(1, slot_count)
                    rank_seen = (prev_ranks.unsqueeze(-1) == candidate_ranks.unsqueeze(1)).any(dim=1)
                    score = score + (~rank_seen).to(torch.float32)
                    for level, group_size in enumerate(self.hierarchy.group_sizes, start=1):
                        group_size = max(1, int(group_size))
                        groups = torch.div(candidate_ranks, group_size, rounding_mode="floor")
                        prev_groups = torch.div(prev_ranks, group_size, rounding_mode="floor")
                        group_seen = (prev_groups.unsqueeze(-1) == groups.unsqueeze(1)).any(dim=1)
                        score = score + (~group_seen).to(torch.float32) * (1.0 / float(level + 1))

                needs_choice = selected_top == int(logical_expert)
                match_ord = needs_choice.to(torch.long).cumsum(dim=0).sub_(1).clamp_(min=0).view(num_tokens, 1)
                slot_ord = torch.arange(slot_count, device=selected.device, dtype=torch.long).view(1, slot_count)
                tie_break = torch.remainder(match_ord + slot_ord, slot_count).to(torch.float32) * 1.0e-4
                load_penalty = self._token_split_rank_load_penalty(layer, chosen, ranks, num_tokens)
                record_load_metrics = (
                    load_penalty is not None
                    and _RECORD_REPLICA_ASSIGNMENT_METRICS
                    and self._suppress_replica_assignment_metrics <= 0
                )
                score_before_load = score.clone() if record_load_metrics else None
                if load_penalty is not None:
                    if _TOKEN_SPLIT_LOAD_RELAX_COMM:
                        score = score + load_penalty.expand_as(score)
                    else:
                        min_score = torch.min(score, dim=1, keepdim=True).values
                        best_mask = score <= (min_score + 1.0e-6)
                        score = torch.where(
                            best_mask,
                            score + load_penalty.expand_as(score),
                            score + torch.full_like(score, 1.0e6),
                        )

                best = torch.argmin(score + tie_break, dim=1)
                if score_before_load is not None:
                    baseline_best = torch.argmin(score_before_load + tie_break, dim=1)
                    baseline_value = score_before_load.gather(1, baseline_best.view(num_tokens, 1)).squeeze(1)
                    chosen_value = score_before_load.gather(1, best.view(num_tokens, 1)).squeeze(1)
                    locality_excess = (chosen_value - baseline_value).clamp_min(0.0) * needs_choice.to(torch.float32)
                    self._append_replica_assignment_metric(
                        "replica_assignment_load_penalty_eligible_assignments",
                        self._count_true(needs_choice),
                    )
                    self._append_replica_assignment_metric(
                        "replica_assignment_load_penalty_changed_assignments",
                        self._count_true(needs_choice & (best != baseline_best)),
                    )
                    self._append_replica_assignment_metric(
                        "replica_assignment_load_penalty_nonmin_locality_assignments",
                        self._count_true(needs_choice & (locality_excess > 1.0e-6)),
                    )
                    self._append_replica_assignment_metric(
                        "replica_assignment_load_penalty_locality_excess_sum",
                        locality_excess.sum(),
                    )
                replacement = slots.index_select(0, best)
                chosen[:, top_idx] = torch.where(needs_choice, replacement, chosen[:, top_idx])

        self._record_replica_assignment_metrics(layer, selected, chosen, redundant_groups)
        return chosen.squeeze(-1) if original_ndim == 1 else chosen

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

    def stage_relibra_layer_routing(
        self,
        *,
        layer_key: str,
        selected_experts: torch.Tensor,
        hidden_size: int,
        bytes_per_element: int,
        step: int,
    ) -> bool:
        layer = self.layers.get(layer_key)
        if layer is None:
            return False
        layer.relibra_planned_selected_experts = selected_experts.detach().clone()
        layer.relibra_planned_hidden_size = int(hidden_size)
        layer.relibra_planned_bytes_per_element = int(bytes_per_element)
        layer.relibra_planned_step = int(step)
        return True

    @staticmethod
    def _clear_relibra_layer_routing(layer: ExpertLayerState) -> None:
        layer.relibra_planned_selected_experts = None
        layer.relibra_planned_hidden_size = 0
        layer.relibra_planned_bytes_per_element = 0
        layer.relibra_planned_step = -1

    def _consume_relibra_layer_routing(
        self,
        layer: ExpertLayerState,
        *,
        selected_experts: torch.Tensor,
        hidden_size: int,
        bytes_per_element: int,
        step: int,
    ) -> tuple[torch.Tensor, int, int] | None:
        planned = layer.relibra_planned_selected_experts
        if planned is None:
            return None
        planned_hidden_size = int(layer.relibra_planned_hidden_size)
        planned_bytes_per_element = int(layer.relibra_planned_bytes_per_element)
        planned_step = int(layer.relibra_planned_step)
        self._clear_relibra_layer_routing(layer)
        if tuple(planned.shape) != tuple(selected_experts.shape):
            return None
        if planned_hidden_size != int(hidden_size) or planned_bytes_per_element != int(bytes_per_element):
            return None
        if planned_step >= 0 and planned_step != int(step):
            return None
        planned = planned.to(device=selected_experts.device, dtype=torch.long, non_blocking=True)
        return planned, planned_hidden_size, planned_bytes_per_element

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

    def _map_logical_to_slot_with_layout(
        self,
        layer: ExpertLayerState,
        selected_experts: torch.Tensor,
        slot_to_logical: torch.Tensor,
    ) -> torch.Tensor:
        original_layout = layer.slot_to_logical
        original_mapping = layer.logical_to_physical
        original_cooldown = layer.slot_op_miss_cooldown_remaining
        self._suppress_replica_assignment_metrics += 1
        try:
            layer.slot_to_logical = slot_to_logical
            self._refresh_layer_mapping_from_slots(layer)
            return self._map_logical_to_slot(layer, selected_experts)
        finally:
            self._suppress_replica_assignment_metrics = max(0, self._suppress_replica_assignment_metrics - 1)
            layer.slot_to_logical = original_layout
            layer.logical_to_physical = original_mapping
            layer.slot_op_miss_cooldown_remaining = original_cooldown
            layer.refresh_identity()
            layer.invalidate_cache()

    def _slot_layout_cost_estimate(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> _DuplicateFreeCostEstimate:
        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            device = _local_tensor_view(layer.gate_up_proj).device
            zero = torch.zeros((1,), dtype=torch.float32, device=device)
            return _DuplicateFreeCostEstimate(
                communication=zero,
                compute=zero,
                reconfiguration=zero,
                total=zero,
            )
        physical = self._map_logical_to_slot_with_layout(
            layer,
            selected.to(torch.long),
            slot_to_logical.detach().cpu(),
        )
        estimate = _estimate_duplicate_free_cost(
            physical,
            layer.num_physical_slots,
            layer.latest_hidden_size,
            layer.latest_bytes_per_element,
            self.hierarchy,
            self.perf_model,
            self.smooth_max_gamma,
            compute_cost_per_token=self.relibra_compute_cost_per_token,
        )
        if reduce and self.ep_group is not None and self.ep_size > 1:
            if self.relibra_compute_cost_per_token == 0.0:
                cost = estimate.total[0].to(dtype=torch.float32)
                dist.all_reduce(cost, op=dist.ReduceOp.SUM, group=self.ep_group)
                zero = torch.zeros((1,), dtype=torch.float32, device=cost.device)
                estimate = _DuplicateFreeCostEstimate(
                    communication=cost.view(1),
                    compute=zero,
                    reconfiguration=zero,
                    total=cost.view(1),
                )
            else:
                rank_counts = _assignment_counts_by_rank_batched(physical, layer.num_physical_slots, self.ep_size)
                dist.all_reduce(rank_counts, op=dist.ReduceOp.SUM, group=self.ep_group)
                compute = rank_counts.max(dim=1).values * _cost_vector(
                    self.relibra_compute_cost_per_token,
                    int(rank_counts.shape[0]),
                    device=rank_counts.device,
                )
                components = torch.stack((estimate.communication[0], estimate.reconfiguration[0])).to(
                    dtype=torch.float32
                )
                dist.all_reduce(components, op=dist.ReduceOp.SUM, group=self.ep_group)
                communication = components[0:1]
                reconfiguration = components[1:2]
                estimate = _DuplicateFreeCostEstimate(
                    communication=communication,
                    compute=compute,
                    reconfiguration=reconfiguration,
                    total=communication + compute + reconfiguration,
                )
        return estimate

    def _slot_layout_cost(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        return self._slot_layout_cost_estimate(layer, slot_to_logical, reduce=reduce).total[0]

    def _slot_layout_costs(
        self,
        layer: ExpertLayerState,
        slot_to_logical_layouts: Iterable[torch.Tensor],
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        layouts = list(slot_to_logical_layouts)
        device = _local_tensor_view(layer.gate_up_proj).device
        if not layouts:
            return torch.empty((0,), dtype=torch.float32, device=device)

        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            return torch.zeros((len(layouts),), dtype=torch.float32, device=device)

        physical_rows: list[torch.Tensor] = []
        for layout in layouts:
            physical = self._map_logical_to_slot_with_layout(
                layer,
                selected.to(torch.long),
                layout.detach().cpu(),
            )
            if physical.ndim == 1:
                physical = physical.unsqueeze(-1)
            physical_rows.append(physical)

        physical_batch = torch.stack(physical_rows, dim=0)
        estimate = _estimate_duplicate_free_cost(
            physical_batch,
            layer.num_physical_slots,
            layer.latest_hidden_size,
            layer.latest_bytes_per_element,
            self.hierarchy,
            self.perf_model,
            self.smooth_max_gamma,
            compute_cost_per_token=self.relibra_compute_cost_per_token,
        )
        if not reduce or self.ep_group is None or self.ep_size <= 1:
            return estimate.total.to(torch.float32)

        if self.relibra_compute_cost_per_token == 0.0:
            total = estimate.total.to(dtype=torch.float32)
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.ep_group)
            return total

        rank_counts = _assignment_counts_by_rank_batched(physical_batch, layer.num_physical_slots, self.ep_size)
        dist.all_reduce(rank_counts, op=dist.ReduceOp.SUM, group=self.ep_group)
        compute = rank_counts.max(dim=1).values * _cost_vector(
            self.relibra_compute_cost_per_token,
            int(rank_counts.shape[0]),
            device=rank_counts.device,
        )
        components = torch.stack((estimate.communication, estimate.reconfiguration), dim=0).to(dtype=torch.float32)
        dist.all_reduce(components, op=dist.ReduceOp.SUM, group=self.ep_group)
        return components[0] + compute + components[1]

    def _slot_device_has_logical(
        self,
        slot_to_logical: torch.Tensor,
        *,
        layer: ExpertLayerState,
        device_rank: int,
        logical_expert: int,
        exclude_slot: int | None = None,
    ) -> bool:
        start = int(device_rank) * layer.num_local_experts
        end = start + layer.num_local_experts
        for slot in range(start, end):
            if exclude_slot is not None and slot == exclude_slot:
                continue
            if int(slot_to_logical[slot].item()) == int(logical_expert):
                return True
        return False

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

    def _is_canonical_slot(self, layer: ExpertLayerState, logical_expert: int, physical_slot: int) -> bool:
        canonical = layer.canonical_physical_slots
        return canonical is not None and int(canonical[int(logical_expert)].item()) == int(physical_slot)

    def _is_legal_cover(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        src_slot: int,
        dst_slot: int,
        copy_counts: torch.Tensor,
    ) -> bool:
        if src_slot == dst_slot:
            return False
        src_logical = int(slot_to_logical[src_slot].item())
        dst_logical = int(slot_to_logical[dst_slot].item())
        if src_logical == dst_logical:
            return False

        dst_rank = int(dst_slot) // layer.num_local_experts
        if src_logical >= 0:
            if self._slot_device_has_logical(
                slot_to_logical,
                layer=layer,
                device_rank=dst_rank,
                logical_expert=src_logical,
                exclude_slot=dst_slot,
            ):
                return False
            if dst_logical >= 0:
                if self._is_canonical_slot(layer, dst_logical, dst_slot):
                    return False
                if int(copy_counts[dst_logical].item()) <= 1:
                    return False
            return True

        if dst_logical < 0:
            return False
        if self._is_canonical_slot(layer, dst_logical, dst_slot):
            return False
        return int(copy_counts[dst_logical].item()) > 1

    def _enumerate_slot_ops(self, layer: ExpertLayerState, slot_to_logical: torch.Tensor) -> list[_SlotOpCandidate]:
        ops: list[_SlotOpCandidate] = []
        num_slots = int(slot_to_logical.numel())
        active = slot_to_logical[slot_to_logical >= 0]
        copy_counts = (
            torch.bincount(active, minlength=layer.num_experts)
            if active.numel()
            else torch.zeros((layer.num_experts,), dtype=torch.long)
        )

        for lhs in range(num_slots):
            for rhs in range(lhs + 1, num_slots):
                lhs_logical = int(slot_to_logical[lhs].item())
                rhs_logical = int(slot_to_logical[rhs].item())
                if lhs_logical == rhs_logical:
                    continue
                swapped = slot_to_logical.clone()
                swapped[lhs], swapped[rhs] = swapped[rhs].clone(), swapped[lhs].clone()
                if self._slot_layout_is_device_unique(layer, swapped):
                    ops.append(_SlotOpCandidate("swap", lhs, rhs))

        for src in range(num_slots):
            for dst in range(num_slots):
                if self._is_legal_cover(layer, slot_to_logical, src, dst, copy_counts):
                    ops.append(_SlotOpCandidate("cover", src, dst))
        return ops

    def _prioritize_slot_ops(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        ops: list[_SlotOpCandidate],
    ) -> list[_SlotOpCandidate]:
        max_candidates = max(1, int(_MAX_SLOT_OP_CANDIDATES))
        if len(ops) <= max_candidates:
            return ops
        selected = layer.latest_selected_experts
        count_device = selected.device if selected is not None else _local_tensor_view(layer.gate_up_proj).device
        route_counts = torch.zeros((layer.num_experts,), dtype=torch.float32, device=count_device)
        if selected is not None and selected.numel() > 0:
            route_counts += torch.bincount(
                selected.reshape(-1).to(torch.long),
                minlength=layer.num_experts,
            ).to(dtype=torch.float32, device=count_device)
        if self.ep_group is not None and self.ep_size > 1:
            dist.all_reduce(route_counts, op=dist.ReduceOp.SUM, group=self.ep_group)
        route_counts = route_counts.detach().to(torch.device("cpu"))
        if not bool((route_counts > 0).any().item()):
            return ops[:max_candidates]
        layout = slot_to_logical.detach().cpu()
        scored: list[tuple[float, int]] = []
        for idx, op in enumerate(ops):
            src_logical = int(layout[op.src_slot].item())
            dst_logical = int(layout[op.dst_slot].item())
            src_score = float(route_counts[src_logical].item()) if src_logical >= 0 else 0.0
            dst_score = float(route_counts[dst_logical].item()) if dst_logical >= 0 else 0.0
            score = src_score + 0.25 * dst_score
            if op.kind == "cover" and src_logical >= 0 and dst_logical < 0:
                score += src_score
            elif op.kind == "swap" and (src_logical < 0 or dst_logical < 0):
                score += 0.5 * max(src_score, dst_score)
            scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [ops[idx] for _score, idx in scored[:max_candidates]]

    def _slot_route_counts_by_ep_rank(self, layer: ExpertLayerState) -> torch.Tensor:
        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            return torch.zeros((self.ep_size, layer.num_experts), dtype=torch.float32)

        local_counts = torch.bincount(
            selected.reshape(-1).to(torch.long),
            minlength=layer.num_experts,
        ).to(dtype=torch.float32)
        if self.ep_group is None or self.ep_size <= 1:
            counts = torch.zeros((self.ep_size, layer.num_experts), dtype=torch.float32, device=local_counts.device)
            counts[min(max(int(self.ep_rank), 0), int(self.ep_size) - 1)] = local_counts
            return counts.detach().cpu()

        gathered = torch.empty((self.ep_size * layer.num_experts,), dtype=torch.float32, device=local_counts.device)
        dist.all_gather_into_tensor(gathered, local_counts.contiguous(), group=self.ep_group)
        return gathered.view(self.ep_size, layer.num_experts).detach().cpu()

    def _slot_distance_weight(self, lhs_rank: int, rhs_rank: int) -> float:
        if int(lhs_rank) == int(rhs_rank):
            return 0.0
        weight = 1.0
        for group_size in self.hierarchy.group_sizes:
            group_size = max(1, int(group_size))
            if int(lhs_rank) // group_size != int(rhs_rank) // group_size:
                weight += 1.0
        return weight

    def _slot_copy_slots(self, slot_to_logical: torch.Tensor, logical_expert: int) -> list[int]:
        return [
            int(slot)
            for slot in torch.nonzero(slot_to_logical == int(logical_expert), as_tuple=False).flatten().tolist()
        ]

    def _slot_source_for_logical(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        logical_expert: int,
    ) -> int | None:
        slots = self._slot_copy_slots(slot_to_logical, logical_expert)
        if not slots:
            return None
        canonical = layer.canonical_physical_slots
        if canonical is not None:
            canonical_slot = int(canonical[int(logical_expert)].item())
            if canonical_slot in slots:
                return canonical_slot
        return slots[0]

    def _slot_nearest_copy_distance(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        dst_rank: int,
        logical_expert: int,
        exclude_slot: int | None = None,
    ) -> float:
        distances = []
        for slot in self._slot_copy_slots(slot_to_logical, logical_expert):
            if exclude_slot is not None and int(slot) == int(exclude_slot):
                continue
            src_rank = int(slot) // layer.num_local_experts
            distances.append(self._slot_distance_weight(dst_rank, src_rank))
        return min(distances) if distances else float("inf")

    @staticmethod
    def _slot_copy_counts(layer: ExpertLayerState, slot_to_logical: torch.Tensor) -> torch.Tensor:
        active = slot_to_logical[slot_to_logical >= 0]
        if active.numel() == 0:
            return torch.zeros((layer.num_experts,), dtype=torch.long)
        return torch.bincount(active, minlength=layer.num_experts)

    def _local_retarget_slot(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        local_rank: int,
    ) -> tuple[int, int, float]:
        layout = slot_to_logical.detach().cpu()
        copy_counts = self._slot_copy_counts(layer, layout)
        local_start = int(local_rank) * layer.num_local_experts
        local_end = min(local_start + layer.num_local_experts, int(layout.numel()))
        for slot in range(local_start, local_end):
            logical_expert = int(layout[slot].item())
            if logical_expert < 0:
                continue
            if self._is_canonical_slot(layer, logical_expert, slot):
                continue
            if int(copy_counts[logical_expert].item()) <= 1:
                continue
            replacement_distance = self._slot_nearest_copy_distance(
                layer,
                layout,
                dst_rank=int(local_rank),
                logical_expert=logical_expert,
                exclude_slot=slot,
            )
            if not (replacement_distance < float("inf")):
                continue
            return slot, logical_expert, float(replacement_distance)
        return -1, -1, 0.0

    def _select_fast_slot_cover_candidate(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        route_counts_by_rank: torch.Tensor,
        *,
        allow_new_copy: bool = True,
        allow_retarget: bool = False,
    ) -> _SlotOpCandidate | None:
        layout = slot_to_logical.detach().cpu()
        num_slots = int(layout.numel())
        if num_slots == 0 or layer.num_experts <= 0 or layer.num_local_experts <= 0:
            return None

        num_ranks = int(self.ep_size)
        slots_per_rank = int(layer.num_local_experts)
        valid_slots = torch.nonzero(layout >= 0, as_tuple=False).flatten()
        if valid_slots.numel() == 0:
            return None

        dst_slot_by_rank = torch.full((num_ranks,), -1, dtype=torch.long)
        dst_logical_by_rank = torch.full((num_ranks,), -1, dtype=torch.long)
        replacement_distance_by_rank = torch.zeros((num_ranks,), dtype=torch.float32)
        if allow_new_copy:
            empty_slots = torch.nonzero(layout < 0, as_tuple=False).flatten()
            for slot in empty_slots.tolist():
                rank = int(slot) // slots_per_rank
                if 0 <= rank < num_ranks and int(dst_slot_by_rank[rank].item()) < 0:
                    dst_slot_by_rank[rank] = int(slot)
        if allow_retarget and self._slot_op_retarget_enabled():
            for rank in range(num_ranks):
                if int(dst_slot_by_rank[rank].item()) >= 0:
                    continue
                dst_slot, dst_logical, replacement_distance = self._local_retarget_slot(
                    layer,
                    layout,
                    local_rank=rank,
                )
                if dst_slot >= 0:
                    dst_slot_by_rank[rank] = int(dst_slot)
                    dst_logical_by_rank[rank] = int(dst_logical)
                    replacement_distance_by_rank[rank] = float(replacement_distance)
        rank_has_destination = dst_slot_by_rank >= 0
        if not bool(rank_has_destination.any().item()):
            return None

        slot_ranks = torch.div(torch.arange(num_slots, dtype=torch.long), slots_per_rank, rounding_mode="floor")
        valid_ranks = slot_ranks[valid_slots]
        valid_experts = layout[valid_slots].to(dtype=torch.long)

        rank_has_expert = torch.zeros((num_ranks, layer.num_experts), dtype=torch.bool)
        in_range = (
            (valid_ranks >= 0) & (valid_ranks < num_ranks) & (valid_experts >= 0) & (valid_experts < layer.num_experts)
        )
        if not bool(in_range.any().item()):
            return None
        rank_has_expert[valid_ranks[in_range], valid_experts[in_range]] = True

        source_slots = torch.full((layer.num_experts,), -1, dtype=torch.long)
        if layer.canonical_physical_slots is not None:
            canonical = layer.canonical_physical_slots.detach().cpu().to(dtype=torch.long)
            experts = torch.arange(layer.num_experts, dtype=torch.long)
            valid_canonical = (canonical >= 0) & (canonical < num_slots)
            canonical_lookup = canonical.clamp(0, max(num_slots - 1, 0))
            canonical_matches = valid_canonical & (layout[canonical_lookup] == experts)
            source_slots[canonical_matches] = canonical[canonical_matches]
        for slot in valid_slots.tolist():
            logical = int(layout[slot].item())
            if 0 <= logical < layer.num_experts and int(source_slots[logical].item()) < 0:
                source_slots[logical] = int(slot)
        source_exists = source_slots >= 0
        if not bool(source_exists.any().item()):
            return None

        rank_distance = torch.empty((num_ranks, num_ranks), dtype=torch.float32)
        for dst_rank in range(num_ranks):
            for src_rank in range(num_ranks):
                rank_distance[dst_rank, src_rank] = float(self._slot_distance_weight(dst_rank, src_rank))

        nearest_copy_distance = torch.full((num_ranks, layer.num_experts), float("inf"), dtype=torch.float32)
        for src_rank in range(num_ranks):
            experts_on_rank = rank_has_expert[src_rank]
            if bool(experts_on_rank.any().item()):
                nearest_copy_distance[:, experts_on_rank] = torch.minimum(
                    nearest_copy_distance[:, experts_on_rank],
                    rank_distance[:, src_rank].view(num_ranks, 1),
                )

        counts = route_counts_by_rank.detach().cpu().to(dtype=torch.float32)
        if counts.ndim != 2 or int(counts.shape[1]) != int(layer.num_experts):
            return None
        if int(counts.shape[0]) != num_ranks:
            normalized_counts = torch.zeros((num_ranks, layer.num_experts), dtype=torch.float32)
            rows = min(num_ranks, int(counts.shape[0]))
            normalized_counts[:rows] = counts[:rows]
            counts = normalized_counts
        scores = counts * nearest_copy_distance
        scores = scores.masked_fill(~torch.isfinite(scores), 0.0)
        scores = scores.masked_fill(nearest_copy_distance <= 0.0, 0.0)
        scores = scores.masked_fill(counts <= 0.0, 0.0)
        scores = scores.masked_fill(~rank_has_destination.view(num_ranks, 1), 0.0)
        scores = scores.masked_fill(rank_has_expert, 0.0)
        scores = scores.masked_fill(~source_exists.view(1, layer.num_experts), 0.0)
        retarget_rows = dst_logical_by_rank >= 0
        if bool(retarget_rows.any().item()):
            replacement_floor = torch.zeros((num_ranks,), dtype=torch.float32)
            for dst_rank in torch.nonzero(retarget_rows, as_tuple=False).flatten().tolist():
                dst_logical = int(dst_logical_by_rank[dst_rank].item())
                dst_slot = int(dst_slot_by_rank[dst_rank].item())
                if dst_logical < 0 or dst_slot < 0:
                    continue
                distances_after_replace = torch.empty((num_ranks,), dtype=torch.float32)
                for source_rank in range(num_ranks):
                    distances_after_replace[source_rank] = float(
                        self._slot_nearest_copy_distance(
                            layer,
                            layout,
                            dst_rank=source_rank,
                            logical_expert=dst_logical,
                            exclude_slot=dst_slot,
                        )
                    )
                replacement_delta = distances_after_replace - nearest_copy_distance[:, dst_logical]
                replacement_delta = replacement_delta.masked_fill(~torch.isfinite(replacement_delta), 0.0)
                replacement_delta = replacement_delta.clamp_min(0.0)
                replacement_floor[dst_rank] = (counts[:, dst_logical] * replacement_delta).sum() * float(
                    _SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR
                )
            scores = torch.where(
                retarget_rows.view(num_ranks, 1) & (scores <= replacement_floor.view(num_ranks, 1)),
                torch.zeros_like(scores),
                scores,
            )

        best_score = float(scores.max().item())
        min_score = float(_SLOT_OP_MIN_ROUTE_SCORE)
        if _SLOT_OP_MIN_ROUTE_SCORE_FACTOR > 0.0 and counts.numel() > 0:
            # A redundant copy adds a real physical expert slot to the layer.
            # Skip barely-positive routing gains unless the demand stands out
            # from this layer's average rank/expert demand.
            min_score = max(min_score, float(_SLOT_OP_MIN_ROUTE_SCORE_FACTOR) * float(counts.mean().item()))
        if not (best_score > 0.0) or best_score < min_score:
            return None
        flat_idx = int(torch.argmax(scores).item())
        dst_rank, logical_expert = divmod(flat_idx, layer.num_experts)
        src_slot = int(source_slots[logical_expert].item())
        dst_slot = int(dst_slot_by_rank[dst_rank].item())
        if src_slot < 0 or dst_slot < 0:
            return None
        copy_counts = self._slot_copy_counts(layer, layout)
        if not self._is_legal_cover(layer, layout, src_slot, dst_slot, copy_counts):
            return None
        return _SlotOpCandidate("cover", src_slot, dst_slot)

    def _local_slot_cover_candidate_payload(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        allow_new_copy: bool = True,
        allow_retarget: bool = False,
        use_static_cache: bool = False,
    ) -> torch.Tensor:
        selected = layer.latest_selected_experts
        payload_device = selected.device if selected is not None else _local_tensor_view(layer.gate_up_proj).device
        payload = torch.zeros((5,), dtype=torch.float32, device=payload_device)
        if selected is None or selected.numel() == 0:
            return payload

        local_counts = torch.bincount(
            selected.reshape(-1).to(torch.long),
            minlength=layer.num_experts,
        ).to(dtype=torch.float32, device=payload_device)
        payload[1] = local_counts.sum()

        local_rank = min(max(int(self.ep_rank), 0), max(int(self.ep_size) - 1, 0))
        (
            dst_slot,
            dst_logical,
            replacement_distance,
            source_slots,
            rank_has_expert,
            nearest_copy_distance,
            nearest_copy_rank,
        ) = self._local_slot_cover_static_for_device(
            layer,
            slot_to_logical,
            local_rank=local_rank,
            device=payload_device,
            allow_new_copy=allow_new_copy,
            allow_retarget=allow_retarget,
            use_cache=use_static_cache,
        )
        if dst_slot < 0:
            return payload

        counts = local_counts
        scores = counts * nearest_copy_distance
        if float(self.relibra_compute_cost_per_token) > 0.0:
            scores = self._local_slot_cover_duplicate_free_scores(
                layer,
                selected,
                nearest_copy_rank,
                local_rank=local_rank,
            )
        scores = scores.masked_fill(~torch.isfinite(scores), 0.0)
        scores = scores.masked_fill(nearest_copy_distance <= 0.0, 0.0)
        scores = scores.masked_fill(counts <= 0.0, 0.0)
        scores = scores.masked_fill(rank_has_expert, 0.0)
        scores = scores.masked_fill(source_slots < 0, 0.0)
        if dst_logical >= 0:
            replacement_floor = (
                local_counts[int(dst_logical)]
                * float(replacement_distance)
                * float(_SLOT_OP_RETARGET_REPLACE_SCORE_FACTOR)
            )
            scores = torch.where(scores > replacement_floor, scores, torch.zeros_like(scores))

        best_score, logical_expert = torch.max(scores, dim=0)
        src_slot = source_slots.index_select(0, logical_expert.view(1))[0]
        valid = (best_score > 0.0) & (src_slot >= 0)
        zero = torch.zeros((), dtype=payload.dtype, device=payload.device)
        payload[0] = torch.where(valid, best_score.to(dtype=payload.dtype), zero)
        payload[2] = torch.where(valid, src_slot.to(dtype=payload.dtype), zero)
        payload[3] = torch.where(valid, torch.full_like(zero, float(dst_slot)), zero)
        payload[4] = torch.where(valid, logical_expert.to(dtype=payload.dtype), zero)
        return payload

    def _local_slot_cover_duplicate_free_scores(
        self,
        layer: ExpertLayerState,
        selected: torch.Tensor,
        nearest_copy_rank: torch.Tensor,
        *,
        local_rank: int,
    ) -> torch.Tensor:
        if selected.ndim == 1:
            selected = selected.unsqueeze(-1)
        selected = selected.to(dtype=torch.long)
        num_tokens, top_k = selected.shape
        del num_tokens
        scores = torch.zeros((layer.num_experts,), dtype=torch.float32, device=selected.device)
        if layer.num_experts <= 0 or top_k <= 0:
            return scores

        valid = (selected >= 0) & (selected < int(layer.num_experts))
        safe_selected = selected.clamp(min=0, max=max(0, int(layer.num_experts) - 1))
        nearest_copy_rank = nearest_copy_rank.to(device=selected.device, dtype=torch.long, non_blocking=True)
        ranks = nearest_copy_rank.index_select(0, safe_selected.reshape(-1)).view_as(safe_selected)
        valid = valid & (ranks >= 0)

        safe_ranks = ranks.clamp(min=0, max=max(0, int(self.ep_size) - 1))
        valid_float = valid.to(torch.float32)
        rank_counts = torch.zeros(
            (int(selected.shape[0]), max(1, int(self.ep_size))),
            dtype=torch.float32,
            device=selected.device,
        )
        rank_counts.scatter_add_(1, safe_ranks, valid_float)
        rank_multiplicity = rank_counts.gather(1, safe_ranks)
        gain = ((safe_ranks != int(local_rank)) & (rank_multiplicity <= 1.0) & valid).to(torch.float32)

        for group_size in self.hierarchy.group_sizes:
            group_size = max(1, int(group_size))
            if group_size >= int(self.ep_size):
                continue
            num_groups = max(1, (int(self.ep_size) + group_size - 1) // group_size)
            groups = torch.div(safe_ranks, group_size, rounding_mode="floor").clamp(
                min=0,
                max=max(0, num_groups - 1),
            )
            group_counts = torch.zeros(
                (int(selected.shape[0]), num_groups),
                dtype=torch.float32,
                device=selected.device,
            )
            group_counts.scatter_add_(1, groups, valid_float)
            group_multiplicity = group_counts.gather(1, groups)
            local_group = int(local_rank) // group_size
            gain = gain + ((groups != local_group) & (group_multiplicity <= 1.0) & valid).to(torch.float32)

        scores.scatter_add_(0, safe_selected.reshape(-1), gain.reshape(-1))

        return scores

    def _local_slot_cover_static(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        local_rank: int,
        allow_new_copy: bool,
        allow_retarget: bool,
        use_cache: bool,
    ) -> tuple[int, int, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_key = (int(local_rank), bool(allow_new_copy), bool(allow_retarget))
        if use_cache:
            cached = layer._local_slot_cover_static_cache.get(cache_key)
            if cached is not None:
                return cached

        layout = slot_to_logical.detach().cpu()
        source_slots = torch.full((layer.num_experts,), -1, dtype=torch.long)
        rank_has_expert = torch.zeros((layer.num_experts,), dtype=torch.bool)
        nearest_copy_distance = torch.full((layer.num_experts,), float("inf"), dtype=torch.float32)
        nearest_copy_rank = torch.full((layer.num_experts,), -1, dtype=torch.long)
        dst_slot = -1
        dst_logical = -1
        replacement_distance = 0.0

        num_slots = int(layout.numel())
        slots_per_rank = int(layer.num_local_experts)
        if num_slots == 0 or layer.num_experts <= 0 or slots_per_rank <= 0:
            return (
                dst_slot,
                dst_logical,
                replacement_distance,
                source_slots,
                rank_has_expert,
                nearest_copy_distance,
                nearest_copy_rank,
            )

        local_start = int(local_rank) * slots_per_rank
        local_end = min(local_start + slots_per_rank, num_slots)
        if allow_new_copy and local_start < local_end:
            local_empty = torch.nonzero(layout[local_start:local_end] < 0, as_tuple=False).flatten()
            if local_empty.numel() > 0:
                dst_slot = local_start + int(local_empty[0].item())
        if dst_slot < 0 and allow_retarget and self._slot_op_retarget_enabled():
            dst_slot, dst_logical, replacement_distance = self._local_retarget_slot(
                layer,
                layout,
                local_rank=local_rank,
            )

        if layer.canonical_physical_slots is not None:
            canonical = layer.canonical_physical_slots.detach().cpu().to(dtype=torch.long)
            experts = torch.arange(layer.num_experts, dtype=torch.long)
            valid_canonical = (canonical >= 0) & (canonical < num_slots)
            canonical_lookup = canonical.clamp(0, max(num_slots - 1, 0))
            canonical_matches = valid_canonical & (layout[canonical_lookup] == experts)
            source_slots[canonical_matches] = canonical[canonical_matches]

        valid_slots = torch.nonzero(layout >= 0, as_tuple=False).flatten()
        for slot in valid_slots.tolist():
            logical = int(layout[slot].item())
            if not (0 <= logical < layer.num_experts):
                continue
            if int(source_slots[logical].item()) < 0:
                source_slots[logical] = int(slot)
            src_rank = int(slot) // slots_per_rank
            if src_rank == int(local_rank):
                rank_has_expert[logical] = True
            distance = float(self._slot_distance_weight(int(local_rank), src_rank))
            if distance < float(nearest_copy_distance[logical].item()):
                nearest_copy_distance[logical] = distance
                nearest_copy_rank[logical] = int(src_rank)

        static = (
            dst_slot,
            dst_logical,
            replacement_distance,
            source_slots,
            rank_has_expert,
            nearest_copy_distance,
            nearest_copy_rank,
        )
        if use_cache:
            layer._local_slot_cover_static_cache[cache_key] = static
        return static

    def _local_slot_cover_static_for_device(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        local_rank: int,
        device: torch.device,
        allow_new_copy: bool,
        allow_retarget: bool,
        use_cache: bool,
    ) -> tuple[int, int, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_key = (device, int(local_rank), bool(allow_new_copy), bool(allow_retarget))
        if use_cache:
            cached = layer._device_local_slot_cover_static_cache.get(cache_key)
            if cached is not None:
                return cached

        (
            dst_slot,
            dst_logical,
            replacement_distance,
            source_slots,
            rank_has_expert,
            nearest_copy_distance,
            nearest_copy_rank,
        ) = self._local_slot_cover_static(
            layer,
            slot_to_logical,
            local_rank=local_rank,
            allow_new_copy=allow_new_copy,
            allow_retarget=allow_retarget,
            use_cache=use_cache,
        )
        static = (
            dst_slot,
            dst_logical,
            replacement_distance,
            source_slots.to(device=device, non_blocking=True),
            rank_has_expert.to(device=device, non_blocking=True),
            nearest_copy_distance.to(device=device, non_blocking=True),
            nearest_copy_rank.to(device=device, non_blocking=True),
        )
        if use_cache:
            layer._device_local_slot_cover_static_cache[cache_key] = static
        return static

    def _select_fast_slot_cover_candidate_from_local_counts(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        *,
        allow_new_copy: bool = True,
        allow_retarget: bool = False,
        use_static_cache: bool = False,
    ) -> _SlotOpCandidate | None:
        payload = self._local_slot_cover_candidate_payload(
            layer,
            slot_to_logical,
            allow_new_copy=allow_new_copy,
            allow_retarget=allow_retarget,
            use_static_cache=use_static_cache,
        ).contiguous()
        if self.ep_group is not None and self.ep_size > 1:
            gathered_flat = torch.empty((self.ep_size * payload.numel(),), dtype=payload.dtype, device=payload.device)
            dist.all_gather_into_tensor(gathered_flat, payload, group=self.ep_group)
            gathered = gathered_flat.view(self.ep_size, payload.numel())
        else:
            gathered = payload.view(1, payload.numel())

        scores = gathered[:, 0]
        min_score = torch.full((), float(_SLOT_OP_MIN_ROUTE_SCORE), dtype=gathered.dtype, device=gathered.device)
        route_score_factor = _slot_op_min_route_score_factor(
            relibra_duplicate_free=float(self.relibra_compute_cost_per_token) > 0.0
        )
        if route_score_factor > 0.0 and layer.num_experts > 0:
            denom = float(max(1, int(self.ep_size) * int(layer.num_experts)))
            mean_routes = gathered[:, 1].sum() / denom
            min_score = torch.maximum(
                min_score,
                mean_routes * route_score_factor,
            )

        neg_inf = torch.full_like(scores, float("-inf"))
        valid_scores = torch.where((scores > 0.0) & (scores >= min_score), scores, neg_inf)
        best_score, best_rank = torch.max(valid_scores, dim=0)
        if not bool(torch.isfinite(best_score).detach().cpu().item()):
            return None
        row = gathered.index_select(0, best_rank.view(1))[0].detach().cpu()
        src_slot = int(row[2].item())
        dst_slot = int(row[3].item())
        if src_slot < 0 or dst_slot < 0:
            return None
        layout = slot_to_logical.detach().cpu()
        copy_counts = self._slot_copy_counts(layer, layout)
        if not self._is_legal_cover(layer, layout, src_slot, dst_slot, copy_counts):
            return None
        return _SlotOpCandidate("cover", src_slot, dst_slot)

    def _gather_route_counts_by_rank(self, layer: ExpertLayerState) -> torch.Tensor | None:
        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            return None
        local_counts = torch.bincount(
            selected.reshape(-1).to(torch.long),
            minlength=layer.num_experts,
        ).to(dtype=torch.float32, device=selected.device)
        if self.ep_group is not None and self.ep_size > 1:
            gathered_flat = torch.empty(
                (int(self.ep_size) * int(layer.num_experts),),
                dtype=local_counts.dtype,
                device=local_counts.device,
            )
            dist.all_gather_into_tensor(gathered_flat, local_counts.contiguous(), group=self.ep_group)
            return gathered_flat.view(int(self.ep_size), int(layer.num_experts))
        return local_counts.view(1, int(layer.num_experts))

    def _slot_rank_loads_from_route_counts_with_existing_copies(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        route_counts_by_rank: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        layout = slot_to_logical.detach().cpu()
        counts = route_counts_by_rank.detach().cpu().to(dtype=torch.float32)
        num_ranks = int(self.ep_size)
        num_experts = int(layer.num_experts)
        slots_per_rank = int(layer.num_local_experts)
        rank_load = torch.zeros((num_ranks,), dtype=torch.float32)
        expert_rank_load = torch.zeros((num_experts, num_ranks), dtype=torch.float32)
        serving_rank = torch.full((num_ranks, num_experts), -1, dtype=torch.long)
        serving_distance = torch.full((num_ranks, num_experts), float("inf"), dtype=torch.float32)
        if (
            layout.numel() == 0
            or counts.ndim != 2
            or int(counts.shape[0]) != num_ranks
            or int(counts.shape[1]) != num_experts
            or num_ranks <= 0
            or num_experts <= 0
            or slots_per_rank <= 0
        ):
            return rank_load, expert_rank_load, serving_rank, serving_distance

        copy_ranks_by_expert: list[list[int]] = [[] for _ in range(num_experts)]
        for slot in torch.nonzero(layout >= 0, as_tuple=False).flatten().tolist():
            logical = int(layout[slot].item())
            rank = int(slot) // slots_per_rank
            if 0 <= logical < num_experts and 0 <= rank < num_ranks and rank not in copy_ranks_by_expert[logical]:
                copy_ranks_by_expert[logical].append(rank)
        for ranks in copy_ranks_by_expert:
            ranks.sort()

        assignments: list[tuple[float, float, int, int, float, list[int]]] = []
        for source_rank in range(num_ranks):
            for logical_expert in range(num_experts):
                load = float(counts[source_rank, logical_expert].item())
                if load <= 0.0:
                    continue
                copy_ranks = copy_ranks_by_expert[logical_expert]
                if not copy_ranks:
                    continue
                distances = [(float(self._slot_distance_weight(source_rank, rank)), rank) for rank in copy_ranks]
                best_distance = min(distance for distance, _rank in distances)
                nearest_ranks = [rank for distance, rank in distances if distance == best_distance]
                assignments.append((best_distance, -load, source_rank, logical_expert, load, nearest_ranks))
        assignments.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        for best_distance, _negative_load, source_rank, logical_expert, load, nearest_ranks in assignments:
            best_rank = nearest_ranks[0]
            best_load = float(rank_load[best_rank].item())
            for rank in nearest_ranks[1:]:
                candidate_load = float(rank_load[rank].item())
                if candidate_load < best_load or (candidate_load == best_load and rank < best_rank):
                    best_rank = rank
                    best_load = candidate_load
                rank_load[best_rank] += load
                expert_rank_load[logical_expert, best_rank] += load
                serving_rank[source_rank, logical_expert] = int(best_rank)
                serving_distance[source_rank, logical_expert] = float(best_distance)
        return rank_load, expert_rank_load, serving_rank, serving_distance

    @staticmethod
    def _route_count_distance_cost(counts: torch.Tensor, serving_distance: torch.Tensor) -> float:
        finite_distance = torch.where(
            torch.isfinite(serving_distance),
            serving_distance,
            torch.zeros_like(serving_distance),
        )
        return float((counts.to(dtype=torch.float32) * finite_distance.to(dtype=torch.float32)).sum().item())

    def _select_relibra_slot_cover_candidate_from_route_counts(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        route_counts_by_rank: torch.Tensor,
        *,
        allow_new_copy: bool = True,
        allow_retarget: bool = False,
    ) -> _SlotOpCandidate | None:
        layout = slot_to_logical.detach().cpu()
        num_slots = int(layout.numel())
        num_ranks = int(self.ep_size)
        slots_per_rank = int(layer.num_local_experts)
        if (
            num_slots == 0
            or num_ranks <= 0
            or layer.num_experts <= 0
            or slots_per_rank <= 0
            or float(self.relibra_compute_cost_per_token) <= 0.0
        ):
            return None

        counts = route_counts_by_rank.detach().cpu().to(dtype=torch.float32)
        if counts.ndim != 2 or int(counts.shape[1]) != int(layer.num_experts):
            return None
        if int(counts.shape[0]) != num_ranks:
            normalized_counts = torch.zeros((num_ranks, layer.num_experts), dtype=torch.float32)
            rows = min(num_ranks, int(counts.shape[0]))
            normalized_counts[:rows] = counts[:rows]
            counts = normalized_counts

        dst_slot_by_rank = torch.full((num_ranks,), -1, dtype=torch.long)
        dst_logical_by_rank = torch.full((num_ranks,), -1, dtype=torch.long)
        if allow_new_copy:
            empty_slots = torch.nonzero(layout < 0, as_tuple=False).flatten()
            for slot in empty_slots.tolist():
                rank = int(slot) // slots_per_rank
                if 0 <= rank < num_ranks and int(dst_slot_by_rank[rank].item()) < 0:
                    dst_slot_by_rank[rank] = int(slot)
        if allow_retarget and self._slot_op_retarget_enabled():
            for rank in range(num_ranks):
                if int(dst_slot_by_rank[rank].item()) >= 0:
                    continue
                dst_slot, dst_logical, _replacement_distance = self._local_retarget_slot(
                    layer,
                    layout,
                    local_rank=rank,
                )
                if dst_slot >= 0:
                    dst_slot_by_rank[rank] = int(dst_slot)
                    dst_logical_by_rank[rank] = int(dst_logical)
        rank_has_destination = dst_slot_by_rank >= 0
        if not bool(rank_has_destination.any().item()):
            return None

        valid_slots = torch.nonzero(layout >= 0, as_tuple=False).flatten()
        if valid_slots.numel() == 0:
            return None
        slot_ranks = torch.div(torch.arange(num_slots, dtype=torch.long), slots_per_rank, rounding_mode="floor")
        valid_ranks = slot_ranks[valid_slots]
        valid_experts = layout[valid_slots].to(dtype=torch.long)
        in_range = (
            (valid_ranks >= 0) & (valid_ranks < num_ranks) & (valid_experts >= 0) & (valid_experts < layer.num_experts)
        )
        if not bool(in_range.any().item()):
            return None

        rank_has_expert = torch.zeros((num_ranks, layer.num_experts), dtype=torch.bool)
        rank_has_expert[valid_ranks[in_range], valid_experts[in_range]] = True

        source_slots = torch.full((layer.num_experts,), -1, dtype=torch.long)
        if layer.canonical_physical_slots is not None:
            canonical = layer.canonical_physical_slots.detach().cpu().to(dtype=torch.long)
            experts = torch.arange(layer.num_experts, dtype=torch.long)
            valid_canonical = (canonical >= 0) & (canonical < num_slots)
            canonical_lookup = canonical.clamp(0, max(num_slots - 1, 0))
            canonical_matches = valid_canonical & (layout[canonical_lookup] == experts)
            source_slots[canonical_matches] = canonical[canonical_matches]
        for slot in valid_slots.tolist():
            logical = int(layout[slot].item())
            if 0 <= logical < layer.num_experts and int(source_slots[logical].item()) < 0:
                source_slots[logical] = int(slot)
        source_exists = source_slots >= 0
        if not bool(source_exists.any().item()):
            return None

        expert_totals = counts.sum(dim=0)
        (
            current_rank_load,
            _,
            serving_rank_by_source,
            serving_distance_by_source,
        ) = self._slot_rank_loads_from_route_counts_with_existing_copies(layer, layout, counts)
        current_max = float(current_rank_load.max().item()) if current_rank_load.numel() > 0 else 0.0
        if current_max <= 0.0:
            return None
        current_comm_cost = self._route_count_distance_cost(counts, serving_distance_by_source)

        scores = torch.zeros((num_ranks, layer.num_experts), dtype=torch.float32)
        copy_counts = self._slot_copy_counts(layer, layout)
        for logical_expert in range(layer.num_experts):
            src_slot = int(source_slots[logical_expert].item())
            if src_slot < 0:
                continue
            if float(expert_totals[logical_expert].item()) <= 0.0:
                continue
            for dst_rank in torch.nonzero(rank_has_destination, as_tuple=False).flatten().tolist():
                dst_slot = int(dst_slot_by_rank[dst_rank].item())
                if dst_slot < 0 or bool(rank_has_expert[dst_rank, logical_expert].item()):
                    continue
                if not self._is_legal_cover(layer, layout, src_slot, dst_slot, copy_counts):
                    continue
                if int(dst_logical_by_rank[dst_rank].item()) >= 0:
                    candidate_layout = self._apply_slot_op_to_layout(
                        layout,
                        _SlotOpCandidate("cover", src_slot, dst_slot),
                    )
                    candidate_rank_load, _, _, candidate_distance = (
                        self._slot_rank_loads_from_route_counts_with_existing_copies(layer, candidate_layout, counts)
                    )
                    candidate_max = (
                        float(candidate_rank_load.max().item()) if candidate_rank_load.numel() > 0 else current_max
                    )
                    comm_gain = current_comm_cost - self._route_count_distance_cost(counts, candidate_distance)
                else:
                    candidate_rank_load = current_rank_load.clone()
                    comm_gain = 0.0
                    source_loads = counts[:, logical_expert]
                    source_order = torch.argsort(source_loads, descending=True).tolist()
                    for source_rank in source_order:
                        load = float(source_loads[source_rank].item())
                        if load <= 0.0:
                            continue
                        current_serving_rank = int(serving_rank_by_source[source_rank, logical_expert].item())
                        if current_serving_rank < 0 or current_serving_rank >= num_ranks:
                            continue
                        current_distance = float(serving_distance_by_source[source_rank, logical_expert].item())
                        if not math.isfinite(current_distance):
                            continue
                        candidate_distance = float(self._slot_distance_weight(source_rank, dst_rank))
                        should_move = candidate_distance < current_distance
                        if candidate_distance == current_distance and dst_rank != current_serving_rank:
                            should_move = float(candidate_rank_load[dst_rank].item()) < float(
                                candidate_rank_load[current_serving_rank].item()
                            )
                        if not should_move:
                            continue
                        candidate_rank_load[current_serving_rank] -= load
                        candidate_rank_load[dst_rank] += load
                        comm_gain += load * (current_distance - candidate_distance)
                    candidate_max = (
                        float(candidate_rank_load.max().item()) if candidate_rank_load.numel() > 0 else current_max
                    )
                compute_gain = current_max - candidate_max
                scores[dst_rank, logical_expert] = (
                    comm_gain
                    + compute_gain * float(self.relibra_compute_cost_per_token)
                    - float(current_rank_load[dst_rank].item()) * 1.0e-6
                )

        best_score = float(scores.max().item())
        min_score = float(_SLOT_OP_MIN_ROUTE_SCORE)
        route_score_factor = _slot_op_min_route_score_factor(relibra_duplicate_free=True)
        if route_score_factor > 0.0 and counts.numel() > 0:
            min_score = max(min_score, route_score_factor * float(counts.mean().item()))
        if not (best_score > 0.0) or best_score < min_score:
            return None

        flat_idx = int(torch.argmax(scores).item())
        dst_rank, logical_expert = divmod(flat_idx, layer.num_experts)
        src_slot = int(source_slots[logical_expert].item())
        dst_slot = int(dst_slot_by_rank[dst_rank].item())
        if src_slot < 0 or dst_slot < 0:
            return None
        return _SlotOpCandidate("cover", src_slot, dst_slot)

    @staticmethod
    def _slot_op_retargets_existing_copy(slot_to_logical: torch.Tensor, op: _SlotOpCandidate) -> bool:
        return op.kind == "cover" and int(slot_to_logical[int(op.dst_slot)].item()) >= 0

    @staticmethod
    def _slot_op_min_global_gain_threshold(current_cost: torch.Tensor) -> torch.Tensor:
        threshold = torch.zeros_like(current_cost, dtype=torch.float32)
        min_gain = float(_SLOT_OP_MIN_GLOBAL_GAIN)
        if min_gain > 0.0:
            threshold = torch.maximum(threshold, torch.full_like(threshold, min_gain))
        min_ratio = float(_SLOT_OP_MIN_GLOBAL_GAIN_RATIO)
        if min_ratio > 0.0:
            threshold = torch.maximum(threshold, current_cost.to(torch.float32).abs() * min_ratio)
        return threshold

    def _slot_op_global_gain(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        op: _SlotOpCandidate,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        costs = self._slot_layout_costs(
            layer,
            (slot_to_logical, self._apply_slot_op_to_layout(slot_to_logical, op)),
            reduce=True,
        )
        current_cost, new_cost = costs[0], costs[1]
        return current_cost - new_cost, current_cost

    def _record_slot_op_global_gain(self, gain: torch.Tensor, *, accepted: bool) -> None:
        gain_value = float(gain.detach().cpu().item())
        if self._slot_op_global_gain_checks <= 0:
            self._slot_op_global_gain_max = gain_value
        else:
            self._slot_op_global_gain_max = max(self._slot_op_global_gain_max, gain_value)
        self._slot_op_global_gain_checks += 1
        self._slot_op_global_gain_sum += gain_value
        if accepted:
            self._slot_op_global_gain_accepts += 1
            self._slot_op_global_gain_accept_sum += gain_value
        else:
            self._slot_op_global_gain_rejects += 1
            self._slot_op_global_gain_reject_sum += gain_value

    def _record_slot_op_dupfree_selection(
        self,
        *,
        candidate_count: int,
        total_candidate_count: int,
        best_gain: torch.Tensor,
        current_cost: torch.Tensor,
        accepted: bool,
        count_layer: bool,
    ) -> None:
        best_gain_value = float(best_gain.detach().cpu().item())
        current_cost_value = float(current_cost.detach().cpu().item())
        if self._slot_op_dupfree_round_count <= 0:
            self._slot_op_dupfree_best_gain_max = best_gain_value
        else:
            self._slot_op_dupfree_best_gain_max = max(self._slot_op_dupfree_best_gain_max, best_gain_value)
        if count_layer:
            self._slot_op_dupfree_layers += 1
        self._slot_op_dupfree_round_count += 1
        self._slot_op_dupfree_candidate_count += int(candidate_count)
        self._slot_op_dupfree_total_candidate_count += int(total_candidate_count)
        self._slot_op_dupfree_best_gain_sum += best_gain_value
        self._slot_op_dupfree_current_cost_sum += current_cost_value
        if accepted:
            self._slot_op_dupfree_accepts += 1
        else:
            self._slot_op_dupfree_rejects += 1

    def _record_slot_op_dupfree_layer_accept(self) -> None:
        self._slot_op_dupfree_layers_with_accept += 1

    @staticmethod
    def _replica_assignment_count_keys() -> tuple[str, ...]:
        return (
            "replica_assignment_eligible_assignments",
            "replica_assignment_copy_assignments",
            "replica_assignment_rank_changes",
            "replica_assignment_local_assignments",
            "replica_assignment_canonical_local_assignments",
            "replica_assignment_local_gain_assignments",
            "replica_assignment_local_loss_assignments",
            "replica_assignment_locality_improved_assignments",
            "replica_assignment_locality_worsened_assignments",
            "replica_assignment_load_penalty_eligible_assignments",
            "replica_assignment_load_penalty_changed_assignments",
            "replica_assignment_load_penalty_nonmin_locality_assignments",
        )

    def _consume_replica_assignment_metrics(self) -> dict[str, float | int]:
        if self._replica_assignment_calls <= 0:
            return {}
        payload: dict[str, float | int] = {"replica_assignment_calls": int(self._replica_assignment_calls)}
        count_keys = set(self._replica_assignment_count_keys())
        for key, values in self._replica_assignment_tensors.items():
            if not values:
                continue
            total = torch.stack([value.to(dtype=torch.float32) for value in values]).sum()
            total_value = float(total.detach().cpu().item())
            payload[key] = int(round(total_value)) if key in count_keys else total_value
        self._replica_assignment_calls = 0
        self._replica_assignment_tensors = defaultdict(list)
        return payload

    def consume_slot_op_metrics(self) -> dict[str, float | int]:
        if (
            self._slot_op_global_gain_checks <= 0
            and self._slot_op_probe_layers <= 0
            and self._slot_op_dupfree_layers <= 0
            and self._slot_op_committed_ops <= 0
            and self._expert_swap_committed_pairs <= 0
            and self._replica_assignment_calls <= 0
        ):
            return {}
        payload: dict[str, float | int] = self._consume_replica_assignment_metrics()
        if self._slot_op_global_gain_checks > 0:
            payload.update(
                {
                    "slot_op_global_gain_checks": int(self._slot_op_global_gain_checks),
                    "slot_op_global_gain_accepts": int(self._slot_op_global_gain_accepts),
                    "slot_op_global_gain_rejects": int(self._slot_op_global_gain_rejects),
                    "slot_op_global_gain_sum": float(self._slot_op_global_gain_sum),
                    "slot_op_global_gain_accept_sum": float(self._slot_op_global_gain_accept_sum),
                    "slot_op_global_gain_reject_sum": float(self._slot_op_global_gain_reject_sum),
                    "slot_op_global_gain_max": float(self._slot_op_global_gain_max),
                    "slot_op_min_global_gain": float(_SLOT_OP_MIN_GLOBAL_GAIN),
                    "slot_op_min_global_gain_ratio": float(_SLOT_OP_MIN_GLOBAL_GAIN_RATIO),
                }
            )
        if self._slot_op_probe_layers > 0:
            payload.update(
                {
                    "slot_op_probe_layers": int(self._slot_op_probe_layers),
                    "slot_op_probe_candidate_count": int(self._slot_op_probe_candidate_count),
                    "slot_op_probe_total_candidate_count": int(self._slot_op_probe_total_candidate_count),
                    "slot_op_probe_round_count": int(self._slot_op_probe_round_count),
                    "slot_op_probe_selected_ops": int(self._slot_op_probe_selected_ops),
                    "slot_op_probe_max_candidates": int(_SLOT_OP_PROBE_MAX_CANDIDATES),
                    "slot_op_probe_max_layers_per_step": int(_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP),
                    "slot_op_probe_max_rounds": int(_SLOT_OP_PROBE_MAX_ROUNDS),
                    "slot_op_probe_max_copy_groups": int(_SLOT_OP_PROBE_MAX_COPY_GROUPS),
                    "slot_op_probe_cost_scope": "local",
                    "slot_op_probe_positive_layers": int(self._slot_op_probe_positive_layers),
                    "slot_op_probe_best_gain_sum": float(self._slot_op_probe_best_gain_sum),
                    "slot_op_probe_best_gain_max": float(self._slot_op_probe_best_gain_max),
                    "slot_op_probe_best_comm_gain_sum": float(self._slot_op_probe_best_comm_gain_sum),
                    "slot_op_probe_best_comm_gain_max": float(self._slot_op_probe_best_comm_gain_max),
                    "slot_op_probe_current_comm_cost_sum": float(self._slot_op_probe_current_comm_cost_sum),
                }
            )
        if self._slot_op_dupfree_layers > 0:
            payload.update(
                {
                    "slot_op_dupfree_layers": int(self._slot_op_dupfree_layers),
                    "slot_op_dupfree_round_count": int(self._slot_op_dupfree_round_count),
                    "slot_op_dupfree_layers_with_accept": int(self._slot_op_dupfree_layers_with_accept),
                    "slot_op_dupfree_candidate_count": int(self._slot_op_dupfree_candidate_count),
                    "slot_op_dupfree_total_candidate_count": int(self._slot_op_dupfree_total_candidate_count),
                    "slot_op_dupfree_max_candidates": int(_DUPFREE_SLOT_OP_MAX_CANDIDATES),
                    "slot_op_dupfree_accepts": int(self._slot_op_dupfree_accepts),
                    "slot_op_dupfree_rejects": int(self._slot_op_dupfree_rejects),
                    "slot_op_dupfree_best_gain_sum": float(self._slot_op_dupfree_best_gain_sum),
                    "slot_op_dupfree_best_gain_max": float(self._slot_op_dupfree_best_gain_max),
                    "slot_op_dupfree_current_cost_sum": float(self._slot_op_dupfree_current_cost_sum),
                }
            )
        if self._slot_op_committed_ops > 0:
            payload.update(
                {
                    "slot_op_committed_layers": int(self._slot_op_committed_layers),
                    "slot_op_committed_ops": int(self._slot_op_committed_ops),
                    "slot_op_committed_covers": int(self._slot_op_committed_covers),
                    "slot_op_committed_swaps": int(self._slot_op_committed_swaps),
                    "slot_op_committed_retargets": int(self._slot_op_committed_retargets),
                }
            )
        if self._expert_swap_committed_pairs > 0:
            payload.update(
                {
                    "expert_swap_committed_layers": int(self._expert_swap_committed_layers),
                    "expert_swap_committed_pairs": int(self._expert_swap_committed_pairs),
                }
            )
        self._slot_op_global_gain_checks = 0
        self._slot_op_global_gain_accepts = 0
        self._slot_op_global_gain_rejects = 0
        self._slot_op_global_gain_sum = 0.0
        self._slot_op_global_gain_accept_sum = 0.0
        self._slot_op_global_gain_reject_sum = 0.0
        self._slot_op_global_gain_max = 0.0
        self._slot_op_probe_layers = 0
        self._slot_op_probe_candidate_count = 0
        self._slot_op_probe_total_candidate_count = 0
        self._slot_op_probe_round_count = 0
        self._slot_op_probe_selected_ops = 0
        self._slot_op_probe_positive_layers = 0
        self._slot_op_probe_best_gain_sum = 0.0
        self._slot_op_probe_best_gain_max = 0.0
        self._slot_op_probe_best_comm_gain_sum = 0.0
        self._slot_op_probe_best_comm_gain_max = 0.0
        self._slot_op_probe_current_comm_cost_sum = 0.0
        self._slot_op_dupfree_layers = 0
        self._slot_op_dupfree_round_count = 0
        self._slot_op_dupfree_layers_with_accept = 0
        self._slot_op_dupfree_candidate_count = 0
        self._slot_op_dupfree_total_candidate_count = 0
        self._slot_op_dupfree_accepts = 0
        self._slot_op_dupfree_rejects = 0
        self._slot_op_dupfree_best_gain_sum = 0.0
        self._slot_op_dupfree_best_gain_max = 0.0
        self._slot_op_dupfree_current_cost_sum = 0.0
        self._slot_op_committed_layers = 0
        self._slot_op_committed_ops = 0
        self._slot_op_committed_covers = 0
        self._slot_op_committed_swaps = 0
        self._slot_op_committed_retargets = 0
        self._expert_swap_committed_layers = 0
        self._expert_swap_committed_pairs = 0
        return payload

    def placement_metrics(self) -> dict[str, int]:
        slot_layout_layers = 0
        non_identity_layers = 0
        active_redundant_copy_groups = 0
        active_redundant_copy_slots = 0
        active_slot_count = 0
        empty_slot_count = 0
        for layer in self.layers.values():
            if layer.slot_to_logical is None:
                if not layer.is_identity:
                    non_identity_layers += 1
                continue
            slot_layout_layers += 1
            if not layer.is_identity:
                non_identity_layers += 1
            layout = layer.slot_to_logical.detach().cpu()
            active_slot_count += int((layout >= 0).sum().item())
            empty_slot_count += int((layout < 0).sum().item())
            redundant_groups = layer.redundant_copy_groups()
            active_redundant_copy_groups += len(redundant_groups)
            active_redundant_copy_slots += sum(max(0, len(slots) - 1) for _logical, slots in redundant_groups)
        return {
            "slot_op_slot_layout_layers": int(slot_layout_layers),
            "slot_op_non_identity_layers": int(non_identity_layers),
            "slot_op_active_redundant_copy_groups": int(active_redundant_copy_groups),
            "slot_op_active_redundant_copy_slots": int(active_redundant_copy_slots),
            "slot_op_active_physical_slots": int(active_slot_count),
            "slot_op_empty_physical_slots": int(empty_slot_count),
            "slot_op_max_redundant_copy_groups_per_layer": int(self.max_redundant_copy_groups_per_layer),
            "slot_op_redundant_copy_group_ramp_interval_steps": int(
                self.redundant_copy_group_ramp_interval_steps
            ),
            "slot_op_redundant_copy_group_ramp_start_step": int(self.redundant_copy_group_ramp_start_step),
        }

    def _record_expert_swap_commits(self, plans: Iterable[_LayerSwapPlan]) -> None:
        plans = tuple(plans)
        if not plans:
            return
        self._expert_swap_committed_pairs += len(plans)
        self._expert_swap_committed_layers += len({plan.layer_key for plan in plans})

    def _slot_op_has_positive_global_gain(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor,
        op: _SlotOpCandidate,
    ) -> bool:
        gain, current_cost = self._slot_op_global_gain(layer, slot_to_logical, op)
        accepted = bool((gain > self._slot_op_min_global_gain_threshold(current_cost)).detach().cpu().item())
        self._record_slot_op_global_gain(gain, accepted=accepted)
        return accepted

    def _slot_layout_communication_costs(
        self,
        layer: ExpertLayerState,
        slot_to_logical_layouts: Iterable[torch.Tensor],
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        compute_cost_per_token = self.relibra_compute_cost_per_token
        try:
            self.relibra_compute_cost_per_token = 0.0
            return self._slot_layout_costs(layer, slot_to_logical_layouts, reduce=reduce)
        finally:
            self.relibra_compute_cost_per_token = compute_cost_per_token

    def _record_slot_op_probe_best_gain(
        self,
        *,
        candidate_count: int,
        total_candidate_count: int,
        round_count: int,
        selected_ops: int,
        best_gain: torch.Tensor,
        best_comm_gain: torch.Tensor,
        current_comm_cost: torch.Tensor,
    ) -> None:
        best_gain_value = float(best_gain.detach().cpu().item())
        best_comm_gain_value = float(best_comm_gain.detach().cpu().item())
        current_comm_cost_value = float(current_comm_cost.detach().cpu().item())
        if self._slot_op_probe_layers <= 0:
            self._slot_op_probe_best_gain_max = best_gain_value
            self._slot_op_probe_best_comm_gain_max = best_comm_gain_value
        else:
            self._slot_op_probe_best_gain_max = max(self._slot_op_probe_best_gain_max, best_gain_value)
            self._slot_op_probe_best_comm_gain_max = max(
                self._slot_op_probe_best_comm_gain_max,
                best_comm_gain_value,
            )
        self._slot_op_probe_layers += 1
        self._slot_op_probe_candidate_count += int(candidate_count)
        self._slot_op_probe_total_candidate_count += int(total_candidate_count)
        self._slot_op_probe_round_count += int(round_count)
        self._slot_op_probe_selected_ops += int(selected_ops)
        self._slot_op_probe_best_gain_sum += best_gain_value
        self._slot_op_probe_best_comm_gain_sum += best_comm_gain_value
        self._slot_op_probe_current_comm_cost_sum += current_comm_cost_value
        if best_gain_value > 0.0:
            self._slot_op_probe_positive_layers += 1

    def _reset_slot_op_probe_budget_if_needed(self, step: int) -> None:
        step = int(step)
        if self._slot_op_probe_budget_step != step:
            self._slot_op_probe_budget_step = step
            self._slot_op_probe_budget_used = 0

    def _slot_op_probe_budget_exhausted(self, step: int | None) -> bool:
        if step is None:
            return False
        limit = int(_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP)
        if limit < 0:
            return False
        self._reset_slot_op_probe_budget_if_needed(step)
        return self._slot_op_probe_budget_used >= limit

    def _note_slot_op_probe_layer(self, step: int | None) -> None:
        if step is None or int(_SLOT_OP_PROBE_MAX_LAYERS_PER_STEP) < 0:
            return
        self._reset_slot_op_probe_budget_if_needed(step)
        self._slot_op_probe_budget_used += 1

    def _slot_op_probe_copy_group_budget_exhausted(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor | None = None,
        *,
        step: int | None = None,
    ) -> bool:
        probe_limit = int(_SLOT_OP_PROBE_MAX_COPY_GROUPS)
        if probe_limit == -2:
            return self._redundant_copy_group_budget_exhausted(layer, slot_to_logical, step=step)
        if probe_limit < 0:
            return False
        group_count = (
            len(layer.redundant_copy_groups())
            if slot_to_logical is None
            else self._redundant_copy_group_count_for_layout(layer, slot_to_logical)
        )
        return group_count >= probe_limit

    def _probe_best_slot_cover_gain(self, layer: ExpertLayerState, *, step: int | None = None) -> None:
        if not _SLOT_OP_PROBE_BEST_GAIN:
            return
        if self._slot_op_probe_budget_exhausted(step):
            return
        if not layer.slot_layout_enabled or layer.slot_to_logical is None:
            return
        if layer.latest_selected_experts is None or layer.latest_selected_experts.numel() == 0:
            return
        if self._slot_op_probe_copy_group_budget_exhausted(layer, step=step) and not self._slot_op_retarget_enabled():
            return

        layout = layer.slot_to_logical.detach().cpu().clone()
        initial_layout = layout.clone()
        initial_total_cost = self._slot_layout_costs(layer, [initial_layout], reduce=False)[0]
        initial_comm_cost = self._slot_layout_communication_costs(layer, [initial_layout], reduce=False)[0]
        best_gain = torch.zeros_like(initial_total_cost)
        best_comm_gain = torch.zeros_like(initial_comm_cost)
        total_candidate_count = 0
        candidate_count = 0
        round_count = 0
        selected_ops = 0

        for _round_idx in range(int(_SLOT_OP_PROBE_MAX_ROUNDS)):
            budget_exhausted = self._slot_op_probe_copy_group_budget_exhausted(layer, layout, step=step)
            if budget_exhausted and not self._slot_op_retarget_enabled():
                break

            candidates = [op for op in self._enumerate_slot_ops(layer, layout) if op.kind == "cover"]
            if budget_exhausted:
                candidates = [op for op in candidates if self._slot_op_retargets_existing_copy(layout, op)]
            if not candidates:
                break

            total_candidate_count += len(candidates)
            candidates = self._prioritize_slot_ops(layer, layout, candidates)
            candidates = candidates[: int(_SLOT_OP_PROBE_MAX_CANDIDATES)]
            candidate_count += len(candidates)
            candidate_layouts = [self._apply_slot_op_to_layout(layout, op) for op in candidates]
            total_costs = self._slot_layout_costs(layer, [layout, *candidate_layouts], reduce=False)
            comm_costs = self._slot_layout_communication_costs(layer, [layout, *candidate_layouts], reduce=False)
            gains = total_costs[0] - total_costs[1:]
            comm_gains = comm_costs[0] - comm_costs[1:]
            best_round_gain, best_idx = torch.max(gains, dim=0)
            round_count += 1
            if not bool((best_round_gain > 0.0).detach().cpu().item()):
                break
            best_gain = best_gain + best_round_gain
            best_comm_gain = best_comm_gain + comm_gains.index_select(0, best_idx.view(1))[0]
            best_op = candidates[int(best_idx.detach().cpu().item())]
            layout = self._apply_slot_op_to_layout(layout, best_op)
            selected_ops += 1

        if round_count <= 0:
            return
        self._record_slot_op_probe_best_gain(
            candidate_count=candidate_count,
            total_candidate_count=total_candidate_count,
            round_count=round_count,
            selected_ops=selected_ops,
            best_gain=best_gain,
            best_comm_gain=best_comm_gain,
            current_comm_cost=initial_comm_cost,
        )
        self._note_slot_op_probe_layer(step)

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

    @staticmethod
    def _redundant_copy_group_count_for_layout(layer: ExpertLayerState, slot_to_logical: torch.Tensor | None) -> int:
        if slot_to_logical is None:
            return 0
        layout = slot_to_logical.detach().cpu()
        active = layout[layout >= 0]
        if active.numel() == 0:
            return 0
        counts = torch.bincount(active, minlength=layer.num_experts)
        return int((counts > 1).sum().item())

    def _slot_op_retarget_enabled(self) -> bool:
        return _USE_REDUNDANT_SLOT_RETARGET and int(self.max_redundant_copy_groups_per_layer) != 0

    def _redundant_copy_group_budget(self, step: int | None = None) -> int:
        max_groups = int(self.max_redundant_copy_groups_per_layer)
        if max_groups < 0:
            return max_groups
        max_groups = max(0, max_groups)
        interval = int(self.redundant_copy_group_ramp_interval_steps)
        if interval <= 0 or step is None or max_groups <= 1:
            return max_groups
        start_step = int(self.redundant_copy_group_ramp_start_step)
        elapsed = max(0, int(step) - start_step)
        ramp_budget = 1 + elapsed // interval
        return min(max_groups, max(1, ramp_budget))

    def _redundant_copy_group_budget_exhausted(
        self,
        layer: ExpertLayerState,
        slot_to_logical: torch.Tensor | None = None,
        *,
        step: int | None = None,
    ) -> bool:
        # Keep the first redundant group stable by default; unrestricted multi-copy
        # accumulation exposed invalid NPU training gradients in large-model runs.
        budget = self._redundant_copy_group_budget(step)
        if budget < 0:
            return False
        if slot_to_logical is None:
            group_count = len(layer.redundant_copy_groups())
        else:
            group_count = self._redundant_copy_group_count_for_layout(layer, slot_to_logical)
        return group_count >= budget

    def _select_duplicate_free_slot_ops(
        self,
        layer: ExpertLayerState,
        *,
        step: int | None = None,
    ) -> list[_SlotOpCandidate] | None:
        if not _USE_DUPFREE_SLOT_OP_SELECTOR:
            return None

        committed: list[_SlotOpCandidate] = []
        layout = layer.slot_to_logical.detach().cpu().clone() if layer.slot_to_logical is not None else None
        if layout is None:
            return committed

        recorded_layer = False
        for _round_idx in range(self.max_slot_op_search_rounds):
            budget_exhausted = self._redundant_copy_group_budget_exhausted(layer, layout, step=step)
            if budget_exhausted and not self._slot_op_retarget_enabled():
                break

            candidates = self._enumerate_slot_ops(layer, layout)
            if budget_exhausted:
                candidates = [op for op in candidates if self._slot_op_retargets_existing_copy(layout, op)]
            if not candidates:
                break

            total_candidate_count = len(candidates)
            candidates = self._prioritize_slot_ops(layer, layout, candidates)
            candidates = candidates[: int(_DUPFREE_SLOT_OP_MAX_CANDIDATES)]
            candidate_layouts = [self._apply_slot_op_to_layout(layout, op) for op in candidates]
            with _full_timing_range("hiermoe_slot_op_dupfree_score_candidates"):
                costs = self._slot_layout_costs(layer, [layout, *candidate_layouts], reduce=True)
            current_cost = costs[0]
            gains = current_cost - costs[1:]
            best_gain, best_idx = torch.max(gains, dim=0)
            accepted = bool((best_gain > self._slot_op_min_global_gain_threshold(current_cost)).detach().cpu().item())
            self._record_slot_op_dupfree_selection(
                candidate_count=len(candidates),
                total_candidate_count=total_candidate_count,
                best_gain=best_gain,
                current_cost=current_cost,
                accepted=accepted,
                count_layer=not recorded_layer,
            )
            recorded_layer = True
            self._record_slot_op_global_gain(best_gain, accepted=accepted)
            if not accepted:
                break

            best_op = candidates[int(best_idx.detach().cpu().item())]
            committed.append(best_op)
            layout = self._apply_slot_op_to_layout(layout, best_op)
            if self._redundant_copy_group_budget_exhausted(layer, layout, step=step):
                break

        if committed:
            self._record_slot_op_dupfree_layer_accept()
        return committed

    def _select_fast_slot_ops(
        self,
        layer: ExpertLayerState,
        *,
        step: int | None = None,
    ) -> list[_SlotOpCandidate] | None:
        if not _USE_FAST_SLOT_OP_SELECTOR:
            return None
        if self._redundant_copy_group_budget_exhausted(layer, step=step) and not self._slot_op_retarget_enabled():
            return []

        committed: list[_SlotOpCandidate] = []
        layout = layer.slot_to_logical.detach().cpu().clone() if layer.slot_to_logical is not None else None
        if layout is None:
            return committed

        for _round_idx in range(self.max_slot_op_search_rounds):
            budget_exhausted = self._redundant_copy_group_budget_exhausted(layer, layout, step=step)
            if budget_exhausted and not self._slot_op_retarget_enabled():
                break
            with _full_timing_range("hiermoe_slot_op_fast_counts"):
                used_relibra_selector = False
                op = None
                if _USE_RELIBRA_GLOBAL_SLOT_SELECTOR and float(self.relibra_compute_cost_per_token) > 0.0:
                    route_counts_by_rank = self._gather_route_counts_by_rank(layer)
                    if route_counts_by_rank is not None:
                        op = self._select_relibra_slot_cover_candidate_from_route_counts(
                            layer,
                            layout,
                            route_counts_by_rank,
                            allow_new_copy=not budget_exhausted,
                            allow_retarget=budget_exhausted,
                        )
                        used_relibra_selector = op is not None
                if op is None:
                    op = self._select_fast_slot_cover_candidate_from_local_counts(
                        layer,
                        layout,
                        allow_new_copy=not budget_exhausted,
                        allow_retarget=budget_exhausted,
                        use_static_cache=_round_idx == 0,
                    )
            if op is None:
                break
            retargets_existing_copy = self._slot_op_retargets_existing_copy(layout, op)
            verify_op = (
                _VERIFY_FAST_SLOT_OP_SELECTOR
                or used_relibra_selector
                or (
                    op.kind == "cover"
                    and float(self.relibra_compute_cost_per_token) > 0.0
                    and not retargets_existing_copy
                )
                or retargets_existing_copy
            )
            if verify_op:
                with _full_timing_range("hiermoe_slot_op_fast_verify"):
                    if not self._slot_op_has_positive_global_gain(layer, layout, op):
                        break
            committed.append(op)
            layout = self._apply_slot_op_to_layout(layout, op)
            if self._redundant_copy_group_budget_exhausted(layer, layout, step=step):
                break
        return committed

    def _apply_slot_op_to_layout(self, slot_to_logical: torch.Tensor, op: _SlotOpCandidate) -> torch.Tensor:
        updated = slot_to_logical.clone()
        if op.kind == "swap":
            updated[op.src_slot], updated[op.dst_slot] = updated[op.dst_slot].clone(), updated[op.src_slot].clone()
        elif op.kind == "cover":
            updated[op.dst_slot] = updated[op.src_slot].clone()
        else:
            raise ValueError(f"Unknown HierMoE slot op kind: {op.kind}")
        return updated

    def _select_layer_slot_ops(self, layer: ExpertLayerState, *, step: int | None = None) -> list[_SlotOpCandidate]:
        if not layer.slot_layout_enabled or layer.slot_to_logical is None:
            return []
        if layer.latest_selected_experts is None or layer.latest_selected_experts.numel() == 0:
            return []
        self._probe_best_slot_cover_gain(layer, step=step)
        if self._redundant_copy_group_budget_exhausted(layer, step=step) and not self._slot_op_retarget_enabled():
            return []

        duplicate_free_ops = self._select_duplicate_free_slot_ops(layer, step=step)
        if duplicate_free_ops is not None:
            return duplicate_free_ops

        fast_ops = self._select_fast_slot_ops(layer, step=step)
        if fast_ops is not None:
            return fast_ops
        if self._redundant_copy_group_budget_exhausted(layer, step=step):
            # Retargeting saturated layouts is intentionally fast-selector-only;
            # the exhaustive slot search is too expensive for this online path.
            return []

        committed: list[_SlotOpCandidate] = []
        layout = layer.slot_to_logical.detach().cpu().clone()
        for _round_idx in range(self.max_slot_op_search_rounds):
            if self._redundant_copy_group_budget_exhausted(layer, layout, step=step):
                break
            candidates = self._enumerate_slot_ops(layer, layout)
            if not candidates:
                break
            candidates = self._prioritize_slot_ops(layer, layout, candidates)
            with _full_timing_range("hiermoe_slot_op_score_candidates"):
                candidate_layouts = [self._apply_slot_op_to_layout(layout, op) for op in candidates]
                all_costs = self._slot_layout_costs(layer, [layout, *candidate_layouts], reduce=True)
                current_cost = all_costs[0]
                costs = all_costs[1:]
            best_cost, best_idx = torch.min(costs, dim=0)
            if not bool((best_cost < current_cost).detach().cpu().item()):
                break
            best_op = candidates[int(best_idx.detach().cpu().item())]
            committed.append(best_op)
            layout = self._apply_slot_op_to_layout(layout, best_op)
        return committed

    @staticmethod
    def _consume_slot_op_miss_cooldown(layer: ExpertLayerState) -> bool:
        remaining = max(0, int(layer.slot_op_miss_cooldown_remaining))
        if remaining <= 0:
            return False
        layer.slot_op_miss_cooldown_remaining = remaining - 1
        return True

    @staticmethod
    def _arm_slot_op_miss_cooldown(layer: ExpertLayerState) -> None:
        layer.slot_op_miss_cooldown_remaining = max(0, int(_SLOT_OP_MISS_COOLDOWN_FORWARDS))

    @staticmethod
    def _arm_slot_op_success_cooldown(layer: ExpertLayerState) -> None:
        layer.slot_op_miss_cooldown_remaining = max(0, int(_SLOT_OP_SUCCESS_COOLDOWN_FORWARDS))

    def _reset_slot_op_commit_budget_if_needed(self, step: int) -> None:
        step = int(step)
        if self._slot_op_commit_budget_step != step:
            self._slot_op_commit_budget_step = step
            self._slot_op_commit_budget_used = 0

    def _slot_op_commit_budget_exhausted(self, step: int) -> bool:
        limit = int(_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP)
        if limit < 0:
            return False
        self._reset_slot_op_commit_budget_if_needed(step)
        return self._slot_op_commit_budget_used >= limit

    def _note_slot_op_layer_commit(self, step: int) -> None:
        if int(_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP) < 0:
            return
        self._reset_slot_op_commit_budget_if_needed(step)
        self._slot_op_commit_budget_used += 1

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
        layer.slot_op_miss_cooldown_remaining = 0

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
        committed_covers = 0
        committed_swaps = 0
        committed_retargets = 0
        for op in ops:
            src_rank, src_local = divmod(int(op.src_slot), layer.num_local_experts)
            dst_rank, dst_local = divmod(int(op.dst_slot), layer.num_local_experts)
            if op.kind == "swap":
                self._execute_swap_plans((self._slot_op_swap_plan(layer_key, op),), force_collective=force_collective)
                committed_swaps += 1
            elif op.kind == "cover":
                if self._slot_op_retargets_existing_copy(layer.slot_to_logical, op):
                    committed_retargets += 1
                entries = self._slot_op_cover_entries(layer, op.src_slot, op.dst_slot)
                if int(layer.slot_to_logical[op.src_slot].item()) < 0:
                    _zero_slot_entries(entries, dst_rank, self.ep_rank)
                else:
                    _cover_slot_entries(entries, src_rank, dst_rank, self.ep_rank, self.ep_group)
                committed_covers += 1
            else:
                raise ValueError(f"Unknown HierMoE slot op kind: {op.kind}")
            layer.slot_to_logical = self._apply_slot_op_to_layout(layer.slot_to_logical, op)
            self._refresh_layer_mapping_from_slots(layer)
            committed.append(f"{layer_key}:{op.format()}[{src_rank}:{src_local},{dst_rank}:{dst_local}]")
        if committed:
            self._slot_op_committed_layers += 1
            self._slot_op_committed_ops += len(committed)
            self._slot_op_committed_covers += committed_covers
            self._slot_op_committed_swaps += committed_swaps
            self._slot_op_committed_retargets += committed_retargets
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

    @torch.no_grad()
    def maybe_swap(self, step: int) -> str:
        if self.expert_swap_interval <= 0 or int(step) % self.expert_swap_interval != 0:
            return self.latest_pair
        plans: list[_LayerSwapPlan] = []
        layer_keys = sorted(self.layers)
        slot_pairs: list[str] = []
        slot_layer_keys = [layer_key for layer_key in layer_keys if self.layers[layer_key].slot_layout_enabled]
        with _full_timing_range("hiermoe_slot_op_select"):
            slot_ops_by_layer: dict[str, list[_SlotOpCandidate]] = {}
            proposed_slot_op_layers = 0
            max_slot_op_layers = int(_SLOT_OP_MAX_LAYER_COMMITS_PER_STEP)
            for layer_key in slot_layer_keys:
                if self._slot_op_commit_budget_exhausted(step):
                    break
                if (
                    max_slot_op_layers >= 0
                    and self._slot_op_commit_budget_used + proposed_slot_op_layers >= max_slot_op_layers
                ):
                    break
                ops = self._select_layer_slot_ops(self.layers[layer_key], step=step)
                slot_ops_by_layer[layer_key] = ops
                if ops:
                    proposed_slot_op_layers += 1
        with _full_timing_range("hiermoe_slot_op_commit"):
            for layer_key in slot_layer_keys:
                committed = self._commit_layer_slot_ops(layer_key, slot_ops_by_layer.get(layer_key, ()))
                if committed:
                    self._note_slot_op_layer_commit(step)
                    slot_pairs.extend(committed)
        pair_layer_keys = [layer_key for layer_key in layer_keys if not self.layers[layer_key].slot_layout_enabled]
        with _full_timing_range("hiermoe_expert_swap_select"):
            global_pair_lists = self._select_global_pair_lists(
                [self.layers[layer_key] for layer_key in pair_layer_keys]
            )
        with _full_timing_range("hiermoe_expert_swap_plan"):
            for layer_key in pair_layer_keys:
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
        self._record_expert_swap_commits(plans)
        all_pairs = slot_pairs + pairs
        self.latest_pair = ",".join(all_pairs) if all_pairs else "none"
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
            candidate_group_rows: list[torch.Tensor] = []
            candidate_group_stat_groups: dict[tuple[int, torch.device], list[int]] = defaultdict(list)
            for layer_idx, (pairs, (_flat_stats, logical_to_physical, group_by_levels, selected), layer) in enumerate(
                zip(
                    pair_rows,
                    layer_stats,
                    layers,
                    strict=True,
                )
            ):
                token_expert_hits = _token_expert_hit_matrix(selected, layer.num_experts)
                num_local_experts = max(1, layer.num_experts // self.hierarchy.ep_size)
                rank_by_logical = torch.div(logical_to_physical, num_local_experts, rounding_mode="floor")
                base_rank_counts, token_rank_counts = _token_group_counts_from_hits(
                    token_expert_hits,
                    rank_by_logical,
                    self.hierarchy.ep_size,
                )
                candidate_rank_counts = _candidate_group_counts_from_token_counts(
                    token_expert_hits=token_expert_hits,
                    token_group_counts=token_rank_counts,
                    base_group_counts=base_rank_counts,
                    pairs=pairs,
                    group_by_logical=rank_by_logical,
                )
                flat_candidate_parts: list[torch.Tensor] = [candidate_rank_counts.reshape(-1)]
                for group_by_logical, num_groups in zip(
                    group_by_levels,
                    level_group_rows[layer_idx],
                    strict=True,
                ):
                    base_group_counts, token_group_counts = _token_group_counts_from_hits(
                        token_expert_hits,
                        group_by_logical,
                        num_groups,
                    )
                    candidate_group_counts = _candidate_group_counts_from_token_counts(
                        token_expert_hits=token_expert_hits,
                        token_group_counts=token_group_counts,
                        base_group_counts=base_group_counts,
                        pairs=pairs,
                        group_by_logical=group_by_logical,
                    )
                    flat_candidate_parts.append(candidate_group_counts.reshape(-1))
                candidate_flat = torch.cat(flat_candidate_parts, dim=0)
                candidate_group_rows.append(candidate_flat)
                candidate_group_stat_groups[(int(candidate_flat.numel()), candidate_flat.device)].append(layer_idx)

            global_candidate_group_rows = candidate_group_rows
            for (flat_width, _device), indices in candidate_group_stat_groups.items():
                if flat_width == 0:
                    continue
                stacked = torch.stack([candidate_group_rows[idx] for idx in indices], dim=0)
                if self.ep_group is not None and self.ep_size > 1:
                    dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.ep_group)
                for row, layer_idx in zip(stacked, indices, strict=True):
                    global_candidate_group_rows[layer_idx] = row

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

                num_candidates = int(pair_rows[layer_idx].shape[0])
                candidate_flat = global_candidate_group_rows[layer_idx]
                candidate_offset = 0
                candidate_rank_width = num_candidates * self.hierarchy.ep_size
                candidate_rank_counts = candidate_flat[
                    candidate_offset : candidate_offset + candidate_rank_width
                ].view(
                    num_candidates,
                    self.hierarchy.ep_size,
                )
                candidate_offset += candidate_rank_width
                candidate_level_group_counts: list[torch.Tensor] = []
                for num_groups in level_group_rows[layer_idx]:
                    candidate_width = num_candidates * num_groups
                    candidate_level_group_counts.append(
                        candidate_flat[candidate_offset : candidate_offset + candidate_width].view(
                            num_candidates,
                            num_groups,
                        )
                    )
                    candidate_offset += candidate_width

                current_cost, costs = _costs_from_global_hierarchy_stats(
                    expert_counts=expert_counts,
                    base_rank_counts=base_rank_counts,
                    expert_rank_counts=expert_rank_counts,
                    level_base_group_counts=level_base_group_counts,
                    level_expert_group_counts=level_expert_group_counts,
                    pair_counts=expert_counts.new_zeros((num_candidates,)),
                    pairs=pair_rows[layer_idx],
                    num_experts=num_experts,
                    hidden_size=layer.latest_hidden_size,
                    bytes_per_element=layer.latest_bytes_per_element,
                    hierarchy=self.hierarchy,
                    perf_model=self.perf_model,
                    gamma=self.smooth_max_gamma,
                    logical_to_physical=layer_stats[layer_idx][1],
                    candidate_rank_counts=candidate_rank_counts,
                    candidate_level_group_counts=candidate_level_group_counts,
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
            layer = self.layers.get(layer_key)
            if layer is not None:
                self._clear_relibra_layer_routing(layer)
            return self.latest_pair

        layer = self.layers.get(layer_key)
        if layer is None:
            return self.latest_pair

        if layer.slot_layout_enabled:
            actual_selected = layer.latest_selected_experts
            actual_hidden_size = layer.latest_hidden_size
            actual_bytes_per_element = layer.latest_bytes_per_element
            planned_routing = self._consume_relibra_layer_routing(
                layer,
                selected_experts=selected_experts,
                hidden_size=hidden_size,
                bytes_per_element=bytes_per_element,
                step=step,
            )
            if planned_routing is not None:
                planned_selected, planned_hidden_size, planned_bytes_per_element = planned_routing
                layer.latest_selected_experts = planned_selected.detach()
                layer.latest_hidden_size = int(planned_hidden_size)
                layer.latest_bytes_per_element = int(planned_bytes_per_element)
            try:
                self._debug_log_redundant_copy_stats(
                    f"pre_layer_forward_step_{int(step)}",
                    layer_key=layer_key,
                    layer=layer,
                )
                if self._layer_has_accumulated_grad(layer):
                    # COVER changes the set of physical copies for a logical expert. During
                    # gradient accumulation, mutating that layout would either duplicate or
                    # drop gradients from earlier micro-batches in the same optimizer step.
                    self.latest_pair = "none"
                    return self.latest_pair
                budget_exhausted = self._redundant_copy_group_budget_exhausted(layer, step=step)
                if (budget_exhausted and not self._slot_op_retarget_enabled()) or self._consume_slot_op_miss_cooldown(
                    layer
                ):
                    self.latest_pair = "none"
                    return self.latest_pair
                if self._slot_op_commit_budget_exhausted(step):
                    self.latest_pair = "none"
                    return self.latest_pair
                with _full_timing_range("hiermoe_layer_slot_op_select"):
                    slot_ops = self._select_layer_slot_ops(layer, step=step)
                with _full_timing_range("hiermoe_layer_slot_op_commit"):
                    committed = self._commit_layer_slot_ops(layer_key, slot_ops, force_collective=True)
                if not committed:
                    self._arm_slot_op_miss_cooldown(layer)
                else:
                    self._note_slot_op_layer_commit(step)
                    self._arm_slot_op_success_cooldown(layer)
                self.latest_pair = ",".join(committed) if committed else "none"
            finally:
                if planned_routing is not None:
                    layer.latest_selected_experts = actual_selected
                    layer.latest_hidden_size = actual_hidden_size
                    layer.latest_bytes_per_element = actual_bytes_per_element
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
        self._record_expert_swap_commits(plans)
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
                if "logical_to_physical" in payload:
                    saved_mapping = torch.tensor(payload["logical_to_physical"], dtype=torch.long)
                    if saved_mapping.numel() != layer.num_experts:
                        raise ValueError(
                            f"HierMoE checkpoint placement for {key} has {saved_mapping.numel()} entries, "
                            f"expected {layer.num_experts}."
                        )
                    if torch.any((saved_mapping < 0) | (saved_mapping >= layer.num_physical_slots)):
                        raise ValueError(f"HierMoE checkpoint placement for {key} references an invalid slot.")
                    lookup = slot_to_logical.index_select(0, saved_mapping)
                    if not torch.equal(lookup, torch.arange(layer.num_experts, dtype=torch.long)):
                        raise ValueError(f"HierMoE checkpoint placement for {key} does not match its slot layout.")
                    layer.canonical_physical_slots = saved_mapping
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
