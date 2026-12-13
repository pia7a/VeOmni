"""Unit tests for logical-expert gradient-norm deduplication across B=0, B=E, partial/non-uniform replicas, and migrations."""

from __future__ import annotations

import importlib
import math
import unittest
from unittest.mock import patch
import torch
from torch import nn

from veomni.distributed.moe.hiermoe.expert_swap import ExpertSwapManager, Hierarchy, HierMoEPerfModel

clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")


class _DummyMoEExperts(nn.Module):
    def __init__(self, num_experts: int, num_local_slots: int, hidden: int = 4) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.ones(num_local_slots, hidden, hidden * 2))
        self.down_proj = nn.Parameter(torch.ones(num_local_slots, hidden, hidden))


def test_grad_norm_dedup_covers_b0_be_nonuniform_and_migration() -> None:
    with patch.object(clip_mod, "get_device_type", return_value="cpu"):
        ep_size = 4
        num_experts = 8
        local_slots = 4
        slot_to_logical = torch.tensor([0, 1, -1, -1, 0, 2, 3, -1, 4, 0, 5, -1, 6, 1, 7, -1], dtype=torch.long)
        owners_initial = torch.tensor([4, 1, 5, 6, 8, 10, 12, 14], dtype=torch.long)

        logical_g_gu = [torch.full((4, 8), float(e + 1), dtype=torch.bfloat16) for e in range(num_experts)]
        logical_g_dn = [torch.full((4, 4), float(2 * e + 1), dtype=torch.bfloat16) for e in range(num_experts)]

        expected_sq = 0.0
        expected_inf = 0.0
        for e in range(num_experts):
            expected_sq += float(torch.sum(logical_g_gu[e].float() ** 2).item())
            expected_sq += float(torch.sum(logical_g_dn[e].float() ** 2).item())
            expected_inf = max(expected_inf, float(logical_g_gu[e].float().abs().max().item()))
            expected_inf = max(expected_inf, float(logical_g_dn[e].float().abs().max().item()))
        expected_l2 = math.sqrt(expected_sq)

        b0_mgr = ExpertSwapManager(
            ep_group=None,
            ep_size=ep_size,
            ep_rank=0,
            expert_swap_interval=1,
            expert_swap_max_pairs_per_layer=1,
            redundant_slot_increment_per_device=0,
            max_replica_rounds=0,
            smooth_max_gamma=10.0,
            hierarchy=Hierarchy(ep_size=ep_size, group_sizes=(2, 4), source="test"),
            perf_model=HierMoEPerfModel.default(),
        )
        b0_mod = _DummyMoEExperts(num_experts=num_experts, num_local_slots=2)
        b0_mgr.register_layer("layers.0.mlp.experts", b0_mod)
        assert b0_mgr.redundant_grad_norm_masks() == {}
        assert b0_mgr.redundant_grad_norm_device_masks() == {}

        managers = []
        rank_modules = []
        for r in range(ep_size):
            mgr = ExpertSwapManager(
                ep_group=None,
                ep_size=ep_size,
                ep_rank=r,
                expert_swap_interval=1,
                expert_swap_max_pairs_per_layer=1,
                redundant_slot_increment_per_device=2,
                max_replica_rounds=0,
                smooth_max_gamma=10.0,
                hierarchy=Hierarchy(ep_size=ep_size, group_sizes=(2, 4), source="test"),
                perf_model=HierMoEPerfModel.default(),
            )
            mod = _DummyMoEExperts(num_experts=num_experts, num_local_slots=local_slots)
            mgr.register_layer("layers.0.mlp.experts", mod)
            layer = mgr.layers["layers.0.mlp.experts"]
            layer.slot_to_logical = slot_to_logical.clone()
            mgr._refresh_layer_mapping_from_slots(layer, tuple(int(x) for x in owners_initial.tolist()))

            mod.gate_up_proj.grad = torch.zeros_like(mod.gate_up_proj)
            mod.down_proj.grad = torch.zeros_like(mod.down_proj)
            for s_local in range(local_slots):
                s_phys = r * local_slots + s_local
                le = int(slot_to_logical[s_phys].item())
                if le >= 0:
                    mod.gate_up_proj.grad[s_local].copy_(logical_g_gu[le])
                    mod.down_proj.grad[s_local].copy_(logical_g_dn[le])

            managers.append(mgr)
            rank_modules.append(mod)

        total_true_slots = 0
        global_pth_sum = 0.0
        global_inf = 0.0
        for r in range(ep_size):
            dev_masks = managers[r].redundant_grad_norm_device_masks()
            assert managers[r].redundant_grad_norm_device_masks() is dev_masks
            cpu_masks = managers[r].redundant_grad_norm_masks()
            total_true_slots += int(cpu_masks[id(rank_modules[r].gate_up_proj)].sum().item())
            params = [rank_modules[r].gate_up_proj, rank_modules[r].down_proj]
            global_pth_sum += float(clip_mod._local_pth_sum(params, 2.0, grad_row_masks=dev_masks).item())
            global_inf = max(global_inf, float(clip_mod._local_max(params, grad_row_masks=dev_masks).item()))

        assert total_true_slots == num_experts
        assert math.isclose(math.sqrt(global_pth_sum), expected_l2, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(global_inf, expected_inf, rel_tol=1e-6, abs_tol=1e-6)

        owners_migrated = torch.tensor([9, 13, 5, 6, 8, 10, 12, 14], dtype=torch.long)
        global_pth_after = 0.0
        for r in range(ep_size):
            layer = managers[r].layers["layers.0.mlp.experts"]
            old_masks = managers[r].redundant_grad_norm_device_masks()
            managers[r]._refresh_layer_mapping_from_slots(layer, tuple(int(x) for x in owners_migrated.tolist()))
            dev_masks = managers[r].redundant_grad_norm_device_masks()
            assert dev_masks is not old_masks
            params = [rank_modules[r].gate_up_proj, rank_modules[r].down_proj]
            global_pth_after += float(clip_mod._local_pth_sum(params, 2.0, grad_row_masks=dev_masks).item())

        assert math.isclose(math.sqrt(global_pth_after), expected_l2, rel_tol=1e-6, abs_tol=1e-6)

        total_norm_t = torch.tensor(expected_l2, dtype=torch.float32)
        for r in range(ep_size):
            torch.nn.utils.clip_grads_with_norm_(
                [rank_modules[r].gate_up_proj, rank_modules[r].down_proj],
                max_norm=1.0,
                total_norm=total_norm_t,
                foreach=False,
            )
        copy_r0 = rank_modules[0].gate_up_proj.grad[0]
        copy_r1 = rank_modules[1].gate_up_proj.grad[0]
        copy_r2 = rank_modules[2].gate_up_proj.grad[1]
        assert torch.equal(copy_r0, copy_r1)
        assert torch.equal(copy_r0, copy_r2)


class TestHierMoEGradNormDedup(unittest.TestCase):
    def test_all(self) -> None:
        test_grad_norm_dedup_covers_b0_be_nonuniform_and_migration()


if __name__ == "__main__":
    unittest.main()
