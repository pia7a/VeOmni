import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from placemoe import planner as placemoe_planner
from veomni.distributed.moe.hiermoe.placemoe import LayerPlan, PlaceMoETopology


class TestPlaceMoEFractionalReplicaBudget(unittest.TestCase):
    def test_fractional_active_redundant_slots_respects_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in range(3):
                sdir = root / "routes" / f"step{step:04d}"
                sdir.mkdir(parents=True, exist_ok=True)
                rows = [torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.long) for _ in range(4)]
                torch.save(
                    {
                        "format": "hiermoe-local-route-bundle-v1",
                        "ep_size": 4,
                        "layer_index": 0,
                        "call_index": 0,
                        "routes_by_rank": rows,
                    },
                    sdir / "layer00_call0_all_ranks.pt",
                )
            out_layout = root / "layout.json"
            out_report = root / "report.json"
            argv = [
                "placemoe.planner",
                "--fast-approx",
                "--route-root",
                str(root / "routes"),
                "--optimize-steps",
                "0,1",
                "--validation-steps",
                "2",
                "--layers",
                "1",
                "--expected-total-layers",
                "1",
                "--workers",
                "1",
                "--candidate-workers",
                "1",
                "--ep-size",
                "4",
                "--ranks-per-node",
                "2",
                "--hierarchy-group-sizes",
                "2,4",
                "--num-experts",
                "8",
                "--primary-slots-per-rank",
                "2",
                "--slots-per-rank",
                "4",
                "--active-redundant-slots",
                "2",
                "--comparison-layout",
                "none",
                "--output-layout",
                str(out_layout),
                "--output-report",
                str(out_report),
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                placemoe_planner.main()

            payload = json.loads(out_layout.read_text(encoding="utf-8"))
            l_entry = next(iter(payload["layers"].values()))
            plan = LayerPlan(
                slot_to_logical=l_entry["slot_to_logical"],
                owner_slots=l_entry["owner_slots"],
                source_logical_to_physical=l_entry["source_logical_to_physical"],
            )
            topo = PlaceMoETopology(ep_size=4, ranks_per_node=2, num_experts=8, slots_per_rank=4)
            plan.validate(topo, additional_copies=2)


if __name__ == "__main__":
    unittest.main()
