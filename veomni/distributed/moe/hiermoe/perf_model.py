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
from dataclasses import dataclass
from pathlib import Path

import torch

from .routing import duplicate_free_counts_by_expert_group
from .topology import Hierarchy


@dataclass(frozen=True)
class LinkCost:
    alpha: float
    beta: float


@dataclass(frozen=True)
class HierMoEPerfModel:
    a2a: LinkCost
    inter: tuple[LinkCost, ...]
    intra: LinkCost
    source: str

    @classmethod
    def default(cls) -> "HierMoEPerfModel":
        return cls(
            a2a=LinkCost(alpha=1.0, beta=1.0),
            inter=(LinkCost(alpha=0.8, beta=0.75),),
            intra=LinkCost(alpha=0.2, beta=0.25),
            source="default",
        )

    @classmethod
    def from_path(cls, path: str | None) -> "HierMoEPerfModel":
        if not path:
            return cls.default()

        payload = json.loads(Path(path).read_text())
        a2a = payload.get("a2a", {})
        intra = payload.get("intra", {})
        inter_payload = payload.get("inter", [])
        inter = tuple(LinkCost(alpha=float(item["alpha"]), beta=float(item["beta"])) for item in inter_payload)
        return cls(
            a2a=LinkCost(alpha=float(a2a["alpha"]), beta=float(a2a["beta"])),
            inter=inter or (LinkCost(alpha=0.8, beta=0.75),),
            intra=LinkCost(alpha=float(intra["alpha"]), beta=float(intra["beta"])),
            source=f"file:{path}",
        )

    def estimate_baseline_time(
        self,
        selected_experts: torch.Tensor,
        num_experts: int,
        hidden_size: int,
        bytes_per_element: int,
        ep_size: int | None = None,
    ) -> float:
        ep_size = int(ep_size or num_experts)
        num_local_experts = max(1, num_experts // ep_size)
        counts = duplicate_free_counts_by_expert_group(selected_experts, num_experts, num_local_experts).float()
        n_a2a = float(ep_size * counts.max().item() * hidden_size * bytes_per_element)
        return self.a2a.alpha + n_a2a * self.a2a.beta

    def estimate_hierarchical_time(
        self,
        selected_experts: torch.Tensor,
        num_experts: int,
        hidden_size: int,
        bytes_per_element: int,
        hierarchy: Hierarchy,
        dim: int,
    ) -> float:
        if dim <= 1:
            return self.estimate_baseline_time(
                selected_experts,
                num_experts,
                hidden_size,
                bytes_per_element,
                ep_size=hierarchy.ep_size,
            )

        group_sizes = hierarchy.group_sizes[: dim - 1]
        total = 0.0
        previous_u = 1
        for idx, u_i in enumerate(group_sizes):
            expert_group_size = max(1, num_experts // max(1, hierarchy.ep_size // u_i))
            counts = duplicate_free_counts_by_expert_group(selected_experts, num_experts, expert_group_size).float()
            n_inter = float((u_i / previous_u) * counts.max().item() * hidden_size * bytes_per_element)
            link = self.inter[min(idx, len(self.inter) - 1)]
            total += link.alpha + n_inter * link.beta
            previous_u = u_i

        intra_group_size = max(1, num_experts // hierarchy.ep_size)
        intra_counts = duplicate_free_counts_by_expert_group(selected_experts, num_experts, intra_group_size).float()
        n_intra = float((hierarchy.ep_size / previous_u) * intra_counts.max().item() * hidden_size * bytes_per_element)
        total += self.intra.alpha + n_intra * self.intra.beta
        return total

    def select_dimension(
        self,
        selected_experts: torch.Tensor,
        num_experts: int,
        hidden_size: int,
        bytes_per_element: int,
        hierarchy: Hierarchy,
    ) -> int:
        max_dim = max(1, hierarchy.selected_dim)
        costs = [
            (
                dim,
                self.estimate_hierarchical_time(
                    selected_experts,
                    num_experts,
                    hidden_size,
                    bytes_per_element,
                    hierarchy,
                    dim,
                ),
            )
            for dim in range(1, max_dim + 1)
        ]
        return min(costs, key=lambda item: item[1])[0]
