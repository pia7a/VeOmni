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

from .perf_model import HierMoEPerfModel
from .topology import Hierarchy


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


def estimate_best_swap_pair(
    selected_experts: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    bytes_per_element: int,
    hierarchy: Hierarchy,
    perf_model: HierMoEPerfModel,
    gamma: float = 10.0,
) -> tuple[int, int] | None:
    """Estimate the best logical expert pair without mutating placement state."""

    if num_experts < 2:
        return None

    best_pair: tuple[int, int] | None = None
    best_cost = float("inf")
    for lhs in range(num_experts):
        for rhs in range(lhs + 1, num_experts):
            swapped = selected_experts.clone()
            lhs_mask = selected_experts == lhs
            rhs_mask = selected_experts == rhs
            swapped[lhs_mask] = rhs
            swapped[rhs_mask] = lhs
            per_dim = [
                perf_model.estimate_hierarchical_time(
                    swapped,
                    num_experts,
                    hidden_size,
                    bytes_per_element,
                    hierarchy,
                    dim,
                )
                for dim in range(1, hierarchy.selected_dim + 1)
            ]
            cost_tensor = torch.tensor(per_dim, dtype=torch.float64)
            smooth_cost = float(torch.logsumexp(cost_tensor * gamma, dim=0).item() / gamma)
            if smooth_cost < best_cost:
                best_cost = smooth_cost
                best_pair = (lhs, rhs)
    return best_pair
