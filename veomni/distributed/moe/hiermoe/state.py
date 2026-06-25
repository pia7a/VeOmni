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
from typing import Any

import torch.distributed as dist

from ....utils import logging
from .perf_model import HierMoEPerfModel
from .topology import Hierarchy, infer_hierarchy


logger = logging.get_logger(__name__)


@dataclass
class HierMoEState:
    enable: bool
    token_dedup: bool
    expert_swap: bool
    expert_swap_interval: int
    debug_validate: bool
    current_step: int
    hierarchy: Hierarchy
    perf_model: HierMoEPerfModel
    active: bool
    expert_swap_pair: str = "not_implemented"


_STATE: HierMoEState | None = None


def configure_hiermoe(config: Any, ep_group: dist.ProcessGroup | None) -> HierMoEState:
    global _STATE

    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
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

    if active and config.expert_swap:
        raise NotImplementedError(
            "train.hiermoe.expert_swap=true requires safe FSDP2/optimizer-state expert migration, "
            "which is not implemented. Set --train.hiermoe.expert_swap false to run token dedup."
        )

    _STATE = HierMoEState(
        enable=bool(config.enable),
        token_dedup=bool(config.token_dedup),
        expert_swap=bool(config.expert_swap),
        expert_swap_interval=int(config.expert_swap_interval),
        debug_validate=bool(config.debug_validate),
        current_step=0,
        hierarchy=hierarchy,
        perf_model=perf_model,
        active=active,
    )
    if config.enable:
        logger.info_rank0(
            "HierMoE configured: active=%s ep_size=%s hierarchy=%s perf_model_source=%s expert_swap=%s",
            active,
            ep_size,
            hierarchy.group_sizes,
            perf_model.source,
            config.expert_swap,
        )
    return _STATE


def get_hiermoe_state() -> HierMoEState | None:
    return _STATE


def set_hiermoe_step(step: int) -> None:
    if _STATE is not None:
        _STATE.current_step = max(0, int(step))


def hiermoe_active() -> bool:
    state = _STATE
    return bool(state is not None and state.active and state.current_step >= 0)
