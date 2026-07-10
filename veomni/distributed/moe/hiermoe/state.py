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
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.distributed as dist

from ....utils import logging
from .expert_swap import ExpertSwapManager, expand_redundant_expert_slots
from .metrics import peek_hiermoe_metrics, record_hiermoe_metrics
from .perf_model import HierMoEPerfModel
from .topology import Hierarchy, infer_hierarchy


logger = logging.get_logger(__name__)


@dataclass
class HierMoEState:
    enable: bool
    token_dedup: bool
    expert_swap: bool
    expert_swap_interval: int
    expert_swap_max_pairs_per_layer: int
    redundant_slot_increment_per_device: int
    max_slot_op_search_rounds: int
    expert_swap_mode: str
    debug_validate: bool
    current_step: int
    log_interval: int
    hierarchy: Hierarchy
    perf_model: HierMoEPerfModel
    active: bool
    expert_swap_manager: ExpertSwapManager | None = None
    expert_swap_pair: str = "not_implemented"
    layer_swap_forward_enabled: bool = False
    relibra_compute_cost_per_token: float = 0.0
    max_redundant_copy_groups_per_layer: int | None = None
    redundant_copy_group_ramp_interval_steps: int | None = None
    redundant_copy_group_ramp_start_step: int | None = None


_STATE: HierMoEState | None = None


def configure_hiermoe(
    config: Any,
    ep_group: dist.ProcessGroup | None,
    ep_fsdp_size: int = 1,
) -> HierMoEState:
    global _STATE

    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
    ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
    hierarchy = infer_hierarchy(
        ep_size=ep_size,
        topology=str(config.topology),
        hierarchy_group_sizes=tuple(config.hierarchy_group_sizes),
    )
    perf_model = HierMoEPerfModel.from_path(config.perf_model_path)
    active = bool(config.enable and config.token_dedup and ep_size > 1)

    if config.enable and ep_size <= 1:
        logger.warning_rank0("HierMoE is enabled but EP size is <= 1; falling back to the original MoE path.")

    if config.enable and config.fit_perf_model_on_startup:
        raise NotImplementedError(
            "train.hiermoe.fit_perf_model_on_startup=true is reserved for startup alpha/beta fitting, "
            "which is not implemented. Provide train.hiermoe.perf_model_path or use the default model."
        )

    if active and config.expert_swap and int(ep_fsdp_size) != 1:
        raise NotImplementedError(
            "train.hiermoe.expert_swap=true currently requires ep_fsdp_size=1 so each EP rank owns complete "
            f"local experts; got ep_fsdp_size={ep_fsdp_size}. Set --train.hiermoe.expert_swap false or use "
            "DP_SHARD_SIZE == EP_SIZE for the current implementation."
        )

    expert_swap_manager = None
    if active and config.expert_swap:
        expert_swap_manager = ExpertSwapManager(
            ep_group=ep_group,
            ep_size=ep_size,
            ep_rank=ep_rank,
            expert_swap_interval=int(config.expert_swap_interval),
            expert_swap_max_pairs_per_layer=int(config.expert_swap_max_pairs_per_layer),
            redundant_slot_increment_per_device=int(config.redundant_slot_increment_per_device),
            max_slot_op_search_rounds=int(config.max_slot_op_search_rounds),
            smooth_max_gamma=float(config.smooth_max_gamma),
            relibra_compute_cost_per_token=float(config.relibra_compute_cost_per_token),
            max_redundant_copy_groups_per_layer=config.max_redundant_copy_groups_per_layer,
            redundant_copy_group_ramp_interval_steps=config.redundant_copy_group_ramp_interval_steps,
            redundant_copy_group_ramp_start_step=config.redundant_copy_group_ramp_start_step,
            hierarchy=hierarchy,
            perf_model=perf_model,
        )

    _STATE = HierMoEState(
        enable=bool(config.enable),
        token_dedup=bool(config.token_dedup),
        expert_swap=bool(config.expert_swap),
        expert_swap_interval=int(config.expert_swap_interval),
        expert_swap_max_pairs_per_layer=int(config.expert_swap_max_pairs_per_layer),
        redundant_slot_increment_per_device=max(0, int(config.redundant_slot_increment_per_device)),
        max_slot_op_search_rounds=max(1, int(config.max_slot_op_search_rounds)),
        expert_swap_mode=str(config.expert_swap_mode),
        debug_validate=bool(config.debug_validate),
        current_step=0,
        log_interval=max(1, int(config.log_interval)),
        hierarchy=hierarchy,
        perf_model=perf_model,
        active=active,
        expert_swap_manager=expert_swap_manager,
        relibra_compute_cost_per_token=max(0.0, float(config.relibra_compute_cost_per_token)),
        max_redundant_copy_groups_per_layer=config.max_redundant_copy_groups_per_layer,
        redundant_copy_group_ramp_interval_steps=config.redundant_copy_group_ramp_interval_steps,
        redundant_copy_group_ramp_start_step=config.redundant_copy_group_ramp_start_step,
    )
    if config.enable:
        logger.info_rank0(
            "HierMoE configured: active=%s ep_size=%s hierarchy=%s perf_model_source=%s expert_swap=%s "
            "expert_swap_max_pairs_per_layer=%s expert_swap_mode=%s redundant_slot_increment_per_device=%s "
            "max_slot_op_search_rounds=%s relibra_compute_cost_per_token=%s "
            "max_redundant_copy_groups_per_layer=%s redundant_copy_group_ramp_interval_steps=%s "
            "redundant_copy_group_ramp_start_step=%s",
            active,
            ep_size,
            hierarchy.group_sizes,
            perf_model.source,
            config.expert_swap,
            config.expert_swap_max_pairs_per_layer,
            config.expert_swap_mode,
            config.redundant_slot_increment_per_device,
            config.max_slot_op_search_rounds,
            config.relibra_compute_cost_per_token,
            config.max_redundant_copy_groups_per_layer,
            config.redundant_copy_group_ramp_interval_steps,
            config.redundant_copy_group_ramp_start_step,
        )
    return _STATE


def get_hiermoe_state() -> HierMoEState | None:
    return _STATE


def set_hiermoe_step(step: int) -> None:
    if _STATE is not None:
        _STATE.current_step = max(0, int(step))


def set_hiermoe_layer_swap_forward_enabled(enabled: bool) -> None:
    if _STATE is not None:
        _STATE.layer_swap_forward_enabled = bool(enabled)


def hiermoe_active() -> bool:
    state = _STATE
    return bool(state is not None and state.active and state.current_step >= 0)


def bind_hiermoe_model(model: Any) -> None:
    state = _STATE
    if state is not None and state.expert_swap_manager is not None:
        state.expert_swap_manager.register_model(model)


def maybe_expand_hiermoe_expert_slots(model: Any, ep_size: int) -> None:
    state = _STATE
    if state is None or not state.active or not state.expert_swap or state.redundant_slot_increment_per_device <= 0:
        return
    expanded = expand_redundant_expert_slots(
        model,
        ep_size=int(ep_size),
        redundant_slot_increment_per_device=state.redundant_slot_increment_per_device,
    )
    if expanded:
        logger.info_rank0(
            "HierMoE reserved %s redundant expert slot(s) per EP rank across %s layer(s).",
            state.redundant_slot_increment_per_device,
            expanded,
        )


def bind_hiermoe_optimizer(optimizer: Any) -> None:
    state = _STATE
    if state is not None and state.expert_swap_manager is not None:
        state.expert_swap_manager.bind_optimizer(optimizer)


def sync_hiermoe_redundant_gradients() -> None:
    state = _STATE
    if state is not None and state.expert_swap_manager is not None:
        state.expert_swap_manager.sync_redundant_gradients()


def get_hiermoe_expert_layer_key(module: Any) -> str | None:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return None
    return state.expert_swap_manager.get_layer_key(module)


def get_hiermoe_expert_layer_key_from_params(*params: Any) -> str | None:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return None
    return state.expert_swap_manager.get_layer_key_from_params(*params)


def stage_hiermoe_relibra_layer_routing(
    *,
    layer_key: str,
    selected_experts: Any,
    hidden_size: int,
    bytes_per_element: int,
    step: int | None = None,
) -> bool:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return False
    planned_step = state.current_step if step is None else int(step)
    return state.expert_swap_manager.stage_relibra_layer_routing(
        layer_key=layer_key,
        selected_experts=selected_experts,
        hidden_size=hidden_size,
        bytes_per_element=bytes_per_element,
        step=planned_step,
    )


def maybe_run_hiermoe_expert_swap(step: int) -> str | None:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return None
    if state.expert_swap_mode == "layer":
        _record_pending_hiermoe_manager_metrics(state)
        return state.expert_swap_pair
    state.expert_swap_pair = state.expert_swap_manager.maybe_swap(step)
    _record_pending_hiermoe_manager_metrics(state)
    return state.expert_swap_pair


def _record_pending_hiermoe_manager_metrics(state: HierMoEState) -> None:
    if state.expert_swap_manager is None:
        return
    pending = state.expert_swap_manager.consume_slot_op_metrics()
    if pending:
        record_hiermoe_metrics({"enable": True, **pending})


def maybe_log_hiermoe_metrics(step: int) -> None:
    state = _STATE
    if state is None or not state.active or int(step) % state.log_interval != 0:
        return

    _record_pending_hiermoe_manager_metrics(state)
    metrics = peek_hiermoe_metrics()
    if not metrics:
        return
    metrics["hiermoe/expert_swap_pair"] = state.expert_swap_pair
    metrics["hiermoe/metric_row_mode"] = "delta"
    if state.expert_swap_manager is not None:
        metrics.update(
            {f"hiermoe/{key}": value for key, value in state.expert_swap_manager.placement_metrics().items()}
        )
    _write_hiermoe_metrics_payload(step, metrics)

    formatted = []
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, float):
            formatted.append(f"{key}={value:.6g}")
        else:
            formatted.append(f"{key}={value}")
    logger.info_rank0("HierMoE metrics step=%s %s", step, " ".join(formatted))


def _write_hiermoe_metrics_payload(step: int, metrics: dict[str, float | int | str]) -> None:
    metrics_dir = os.environ.get("VEOMNI_HIERMOE_METRICS_DIR")
    if not metrics_dir:
        return
    try:
        rank = dist.get_rank() if dist.is_initialized() else 0
        payload: dict[str, float | int | str] = {"step": int(step), "rank": int(rank)}
        payload.update(metrics)
        output_dir = Path(metrics_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / f"hiermoe_metrics_rank{rank}.jsonl").open("a", encoding="utf-8") as writer:
            writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning_rank0(f"Failed to write HierMoE metrics payload: {exc}")


def hiermoe_state_dict() -> dict[str, Any]:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return {}
    return state.expert_swap_manager.state_dict()


def hiermoe_has_non_identity_placement() -> bool:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        return False
    return state.expert_swap_manager.has_non_identity_placement()


def _state_dict_has_non_identity_placement(state_dict: dict[str, Any] | None) -> bool:
    if not state_dict:
        return False
    for payload in state_dict.get("layers", {}).values():
        if payload.get("slot_to_logical") is not None:
            slot_to_logical = list(payload.get("slot_to_logical", []))
            num_experts = int(payload.get("num_experts", 0))
            base_num_local_experts = int(payload.get("base_num_local_experts", 0))
            num_local_experts = int(payload.get("num_local_experts", 0))
            if num_experts <= 0 or base_num_local_experts <= 0 or num_local_experts <= 0:
                return True
            expected = [-1 for _ in slot_to_logical]
            for logical in range(num_experts):
                rank, local_slot = divmod(logical, base_num_local_experts)
                physical = rank * num_local_experts + local_slot
                if physical >= len(expected):
                    return True
                expected[physical] = logical
            if slot_to_logical != expected:
                return True
            continue
        mapping = payload.get("logical_to_physical", [])
        if list(mapping) != list(range(len(mapping))):
            return True
    return False


def assert_hiermoe_trainable_only_checkpoint_safe(
    trainable_only: bool,
    state_dict: dict[str, Any] | None = None,
    action: str = "save",
) -> None:
    if not trainable_only:
        return

    has_non_identity = (
        _state_dict_has_non_identity_placement(state_dict)
        if state_dict is not None
        else hiermoe_has_non_identity_placement()
    )
    if has_non_identity:
        raise RuntimeError(
            "HierMoE Expert Swap with trainable-only checkpoints is unsafe when expert placement is non-identity. "
            f"Refusing to {action} this checkpoint because frozen base expert weights are not included, so restoring "
            "only trainable parameters would mismatch logical expert placement and physical expert weights. Use a "
            "full DCP checkpoint, disable train.hiermoe.expert_swap, or resume with code that replays placement onto "
            "the base expert weights before loading the saved placement state."
        )


def load_hiermoe_state_dict(state_dict: dict[str, Any] | None) -> None:
    state = _STATE
    if state is None or state.expert_swap_manager is None:
        if _state_dict_has_non_identity_placement(state_dict):
            raise RuntimeError(
                "Checkpoint contains non-identity HierMoE Expert Swap placement state, but "
                "train.hiermoe.expert_swap is not active. Loading it with identity expert placement would change "
                "logical expert semantics."
            )
        return
    state.expert_swap_manager.load_state_dict(state_dict)
