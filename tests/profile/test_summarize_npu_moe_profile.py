import importlib.util
import json
from pathlib import Path


def _load_summarizer_module():
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "profile" / "scripts" / "summarize_npu_moe_profile.py"
    spec = importlib.util.spec_from_file_location("summarize_npu_moe_profile", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as writer:
        for row in rows:
            writer.write(json.dumps(row) + "\n")


def test_npu_moe_summarizer_normalizes_baseline_hiermoe_sections(tmp_path):
    module = _load_summarizer_module()
    run_dir = tmp_path / "run"
    _write_jsonl(
        run_dir / "full_timing" / "step_timing_rank0.jsonl",
        [
            {
                "record_type": "step",
                "section": "train_step_total",
                "step": 3,
                "rank": 0,
                "cuda_ms": 100.0,
                "wall_ms": 101.0,
            },
            {
                "record_type": "step",
                "section": "hiermoe_expert_swap",
                "step": 3,
                "rank": 0,
                "cuda_ms": 7.0,
                "wall_ms": 8.0,
            },
        ],
    )
    _write_jsonl(
        run_dir / "moe_timing" / "moe_timing_rank0.jsonl",
        [
            {
                "step": 3,
                "rank": 0,
                "span_layers_by_phase": [
                    {
                        "phase": "forward",
                        "direction": "forward",
                        "component": "all_to_all",
                        "section": "pre_all_to_all",
                        "layer": 0,
                        "cuda_ms_sum": 11.0,
                        "calls": 1,
                        "tokens": 16,
                        "token_expert_assignments": 32,
                    },
                    {
                        "phase": "forward",
                        "direction": "forward",
                        "component": "all_to_all",
                        "section": "hiermoe_post_all_to_all",
                        "layer": 0,
                        "cuda_ms_sum": 13.0,
                        "calls": 1,
                        "tokens": 16,
                        "token_expert_assignments": 32,
                    },
                    {
                        "phase": "forward",
                        "direction": "forward",
                        "component": "expert_compute",
                        "section": "hiermoe_expert_compute",
                        "layer": 0,
                        "cuda_ms_sum": 17.0,
                        "calls": 1,
                        "tokens": 16,
                        "token_expert_assignments": 32,
                    },
                ],
            }
        ],
    )

    profile = module.load_profile(run_dir)
    rows = {(row["backend_path"], row["logical_section"]): row for row in profile["logical_section"]}

    assert rows[("baseline", "dispatch")]["cuda_ms_sum"] == 11.0
    assert rows[("hiermoe", "combine")]["cuda_ms_sum"] == 13.0
    assert rows[("hiermoe", "expert_compute")]["cuda_ms_sum"] == 17.0
    assert rows[("hiermoe", "expert_swap")]["cuda_ms_sum"] == 7.0
