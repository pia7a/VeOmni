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

_MAX_SWAP_CANDIDATES = 96
_HOT_EXPERT_CANDIDATES = 12
_COLD_EXPERT_CANDIDATES = 12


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
    _device_mapping_cache: dict[torch.device, torch.Tensor] = field(default_factory=dict)

    def invalidate_cache(self) -> None:
        self._device_mapping_cache.clear()

    def mapping_for_device(self, device: torch.device) -> torch.Tensor:
        cached = self._device_mapping_cache.get(device)
        if cached is None:
            cached = self.logical_to_physical.to(device=device, non_blocking=True)
            self._device_mapping_cache[device] = cached
        return cached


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
    local_tensor = _local_tensor_view(tensor)

    if lhs_rank == rhs_rank:
        if ep_rank == lhs_rank:
            tmp = local_tensor.detach()[lhs_slot].clone()
            local_tensor.detach()[lhs_slot].copy_(local_tensor.detach()[rhs_slot])
            local_tensor.detach()[rhs_slot].copy_(tmp)
        return

    send = _empty_slot_like(tensor)
    input_splits = [0 for _ in range(ep_size)]
    output_splits = [0 for _ in range(ep_size)]
    dst_slot = -1

    if ep_rank == lhs_rank:
        send = _slot_tensor(tensor, lhs_slot)
        input_splits[rhs_rank] = 1
        output_splits[rhs_rank] = 1
        dst_slot = lhs_slot
    elif ep_rank == rhs_rank:
        send = _slot_tensor(tensor, rhs_slot)
        input_splits[lhs_rank] = 1
        output_splits[lhs_rank] = 1
        dst_slot = rhs_slot

    if ep_group is None or ep_size <= 1:
        return

    recv = torch.empty(
        (sum(output_splits), *local_tensor.shape[1:]),
        dtype=local_tensor.dtype,
        device=local_tensor.device,
    )
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=ep_group,
    )
    if dst_slot >= 0 and recv.numel() > 0:
        local_tensor.detach()[dst_slot].copy_(recv[0])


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


def _ensure_optimizer_state(optimizer: Any, param: torch.nn.Parameter) -> dict[str, Any] | None:
    if not _optimizer_has_param(optimizer, param):
        return None

    group = _param_group_for_param(optimizer, param)
    if group is None:
        return None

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


def _smooth_cost(per_dim_costs: list[float], gamma: float) -> float:
    if not per_dim_costs:
        return float("inf")
    cost_tensor = torch.tensor(per_dim_costs, dtype=torch.float64)
    return float(torch.logsumexp(cost_tensor * gamma, dim=0).item() / gamma)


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


def _candidate_pairs(selected_experts: torch.Tensor, num_experts: int) -> list[tuple[int, int]] | None:
    if num_experts <= 64:
        return None

    counts = torch.bincount(selected_experts.reshape(-1), minlength=num_experts).to(torch.device("cpu"))
    hot = torch.topk(counts, k=min(_HOT_EXPERT_CANDIDATES, num_experts), largest=True).indices.tolist()
    cold = torch.topk(counts, k=min(_COLD_EXPERT_CANDIDATES, num_experts), largest=False).indices.tolist()
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for lhs in hot:
        for rhs in cold:
            if lhs == rhs:
                continue
            pair = (min(int(lhs), int(rhs)), max(int(lhs), int(rhs)))
            if pair in seen:
                continue
            seen.add(pair)
            pairs.append(pair)
            if len(pairs) >= _MAX_SWAP_CANDIDATES:
                return pairs
    return pairs


def estimate_best_swap_pair(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float = 10.0,
    placement: ExpertPlacement | torch.Tensor | None = None,
    candidate_pairs: list[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int] | None, float]:
    """Estimate the best logical expert pair without mutating placement state."""

    if num_experts < 2:
        return None, float("inf")

    if placement is None:
        logical_to_physical = torch.arange(num_experts, dtype=torch.long)
    elif isinstance(placement, ExpertPlacement):
        logical_to_physical = torch.tensor(placement.logical_to_physical, dtype=torch.long)
    else:
        logical_to_physical = placement.detach().to(torch.device("cpu"), non_blocking=True).to(torch.long)

    current_cost = _estimate_mapping_cost(
        selected_experts,
        logical_to_physical,
        num_experts,
        hidden_size,
        bytes_per_element,
        hierarchy,
        perf_model,
        gamma,
    )
    best_pair: tuple[int, int] | None = None
    best_cost = current_cost
    pairs = candidate_pairs
    if pairs is None:
        pairs = [(lhs, rhs) for lhs in range(num_experts) for rhs in range(lhs + 1, num_experts)]

    for lhs, rhs in pairs:
        swapped_mapping = logical_to_physical.clone()
        swapped_mapping[lhs], swapped_mapping[rhs] = swapped_mapping[rhs].clone(), swapped_mapping[lhs].clone()
        cost = _estimate_mapping_cost(
            selected_experts,
            swapped_mapping,
            num_experts,
            hidden_size,
            bytes_per_element,
            hierarchy,
            perf_model,
            gamma,
        )
        if cost < best_cost:
            best_cost = cost
            best_pair = (int(lhs), int(rhs))

    return best_pair, best_cost


class ExpertSwapManager:
    def __init__(
        self,
        *,
        ep_group: dist.ProcessGroup | None,
        ep_size: int,
        ep_rank: int,
        expert_swap_interval: int,
        smooth_max_gamma: float,
        hierarchy: Hierarchy,
        perf_model: HierMoEPerfModel,
    ) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.expert_swap_interval = int(expert_swap_interval)
        self.smooth_max_gamma = float(smooth_max_gamma)
        self.hierarchy = hierarchy
        self.perf_model = perf_model
        self.layers: dict[str, ExpertLayerState] = {}
        self.module_id_to_key: dict[int, str] = {}
        self.param_id_to_key: dict[int, str] = {}
        self.optimizer: Any = None
        self.latest_pair: str = "none"
        self._pending_state: dict[str, Any] | None = None

    def bind_optimizer(self, optimizer: Any) -> None:
        self.optimizer = optimizer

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
            and isinstance(getattr(module, "gate_up_proj"), torch.Tensor)
            and isinstance(getattr(module, "down_proj"), torch.Tensor)
        )

    def register_layer(self, key: str, module: nn.Module) -> None:
        gate_up_proj = getattr(module, "gate_up_proj")
        down_proj = getattr(module, "down_proj")
        local_gate_up_proj = _local_tensor_view(gate_up_proj)
        _local_tensor_view(down_proj)

        num_experts = int(getattr(module, "num_experts"))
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
        self.layers[key] = ExpertLayerState(
            key=key,
            module_id=id(module),
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            logical_to_physical=mapping,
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
        pairs: list[str] = []
        for layer_key in sorted(self.layers):
            pair = self._select_global_pair(self.layers[layer_key])
            if pair is None:
                continue
            self.swap_layer_pair(layer_key, pair)
            pairs.append(f"{layer_key}:{pair[0]}<->{pair[1]}")
        self.latest_pair = ",".join(pairs) if pairs else "none"
        return self.latest_pair

    def _select_global_pair(self, layer: ExpertLayerState) -> tuple[int, int] | None:
        selected = layer.latest_selected_experts
        if selected is None or selected.numel() == 0:
            local = torch.tensor([float("inf"), -1.0, -1.0], dtype=torch.float64)
        else:
            candidates = _candidate_pairs(selected, layer.num_experts)
            pair, cost = estimate_best_swap_pair(
                selected_experts=selected,
                num_experts=layer.num_experts,
                hidden_size=layer.latest_hidden_size,
                bytes_per_element=layer.latest_bytes_per_element,
                hierarchy=self.hierarchy,
                perf_model=self.perf_model,
                gamma=self.smooth_max_gamma,
                placement=layer.logical_to_physical,
                candidate_pairs=candidates,
            )
            if pair is None:
                local = torch.tensor([float("inf"), -1.0, -1.0], dtype=torch.float64, device=selected.device)
            else:
                local = torch.tensor(
                    [float(cost), float(pair[0]), float(pair[1])],
                    dtype=torch.float64,
                    device=selected.device,
                )

        if self.ep_group is None or self.ep_size <= 1:
            chosen = local
        else:
            if local.device.type == "cpu":
                device = _local_tensor_view(layer.gate_up_proj).device
                local = local.to(device=device)
            gathered = torch.empty((self.ep_size, 3), dtype=torch.float64, device=local.device)
            dist.all_gather_into_tensor(gathered, local, group=self.ep_group)
            best_rank = int(torch.argmin(gathered[:, 0]).item())
            chosen = gathered[best_rank]

        lhs = int(chosen[1].item())
        rhs = int(chosen[2].item())
        if lhs < 0 or rhs < 0:
            return None
        return lhs, rhs

    @torch.no_grad()
    def swap_layer_pair(self, layer_key: str, pair: tuple[int, int]) -> None:
        layer = self.layers[layer_key]
        lhs, rhs = pair
        physical_lhs = int(layer.logical_to_physical[lhs].item())
        physical_rhs = int(layer.logical_to_physical[rhs].item())
        if physical_lhs == physical_rhs:
            return

        lhs_rank, lhs_slot = divmod(physical_lhs, layer.num_local_experts)
        rhs_rank, rhs_slot = divmod(physical_rhs, layer.num_local_experts)
        for param in (layer.gate_up_proj, layer.down_proj):
            _exchange_or_swap_slot(
                param,
                lhs_rank,
                lhs_slot,
                rhs_rank,
                rhs_slot,
                self.ep_rank,
                self.ep_size,
                self.ep_group,
            )
            _swap_optimizer_state_slots(
                self.optimizer,
                param,
                lhs_rank,
                lhs_slot,
                rhs_rank,
                rhs_slot,
                self.ep_rank,
                self.ep_size,
                self.ep_group,
            )

        layer.logical_to_physical[lhs], layer.logical_to_physical[rhs] = (
            layer.logical_to_physical[rhs].clone(),
            layer.logical_to_physical[lhs].clone(),
        )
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
            layer.invalidate_cache()
