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

from typing import Any

import torch

from .state import get_hiermoe_expert_layer_key, stage_hiermoe_relibra_layer_routing


def _infer_router_hidden_size(module: Any) -> int | None:
    for attr in ("hidden_dim", "hidden_size"):
        value = getattr(module, attr, None)
        if value is not None:
            return int(value)
    weight = getattr(module, "weight", None)
    if torch.is_tensor(weight) and weight.ndim >= 2:
        return int(weight.shape[-1])
    return None


class HierMoERelibraReplayAdapter:
    """Router-replay manager that stages replayed routing for HierMoE layout scoring.

    Install this object with ``veomni.utils.moe_router_replay.set_active_replay``.
    If ``delegate`` is provided, it receives the router hook first and may return
    replayed indices; those returned indices are what HierMoE stages. With no
    delegate, the native top-k indices pass through unchanged and are staged.
    """

    def __init__(
        self,
        *,
        delegate: Any | None = None,
        hidden_size: int | None = None,
        bytes_per_element: int = 2,
        step_getter: Any | None = None,
    ) -> None:
        if hidden_size is not None and int(hidden_size) <= 0:
            raise ValueError("hidden_size must be positive when provided.")
        if int(bytes_per_element) <= 0:
            raise ValueError("bytes_per_element must be positive.")
        self.delegate = delegate
        self.hidden_size = None if hidden_size is None else int(hidden_size)
        self.bytes_per_element = int(bytes_per_element)
        self.step_getter = step_getter

    def on_router_forward(
        self,
        module: Any,
        routing_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        selected_experts = top_indices
        if self.delegate is not None:
            selected_experts = self.delegate.on_router_forward(module, routing_scores, top_indices)

        layer_key = get_hiermoe_expert_layer_key(module)
        if layer_key is None:
            return selected_experts

        hidden_size = self.hidden_size
        if hidden_size is None:
            hidden_size = _infer_router_hidden_size(module)
        if hidden_size is None:
            return selected_experts
        step = self.step_getter() if self.step_getter is not None else None

        stage_hiermoe_relibra_layer_routing(
            layer_key=layer_key,
            selected_experts=selected_experts,
            hidden_size=hidden_size,
            bytes_per_element=self.bytes_per_element,
            step=step,
        )
        return selected_experts
