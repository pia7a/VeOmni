#!/usr/bin/env python3
"""Benchmark expert-only grouped GEMM throughput for LAER-MoE validation.

The benchmark times the expert MLP forward path:

  grouped GEMM H -> 2I, SwiGLU, grouped GEMM I -> H

The reported TFLOPS uses V_comp = 6 * hidden_size * intermediate_size per
routed token, matching the LAER-MoE Sec. 3.2 expert-computation model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def maybe_init_dist(backend: str | None) -> bool:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False
    import torch.distributed as dist

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return True


def init_device() -> tuple[str, torch.device]:
    local_rank = env_int("LOCAL_RANK", 0)
    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass

    if hasattr(torch, "npu"):
        is_available = getattr(torch.npu, "is_available", None)
        if callable(is_available) and is_available():
            torch.npu.set_device(local_rank)
            return "npu", torch.device(f"npu:{local_rank}")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return "cuda", torch.device(f"cuda:{local_rank}")
    return "cpu", torch.device("cpu")


def auto_backend(device_type: str) -> str:
    if device_type == "npu":
        return "hccl"
    if device_type == "cuda":
        return "nccl"
    return "gloo"


def sync_device(device_type: str) -> None:
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()
    elif device_type == "cuda":
        torch.cuda.synchronize()


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def load_model_dims(model_config: Path | None) -> dict[str, int]:
    if model_config is None:
        return {}
    data = json.loads(model_config.read_text(encoding="utf-8-sig"))
    candidates = [data]
    for key in ("text_config", "llm_config", "model_config"):
        value = data.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    dims: dict[str, int] = {}
    for item in candidates:
        for src, dst in (
            ("hidden_size", "hidden_size"),
            ("intermediate_size", "intermediate_size"),
            ("moe_intermediate_size", "intermediate_size"),
            ("num_experts", "num_experts"),
        ):
            if dst not in dims and item.get(src) is not None:
                dims[dst] = int(item[src])
    return dims


def build_token_counts(args: argparse.Namespace) -> list[int]:
    if args.tokens_per_expert_csv:
        values = [int(value.strip()) for value in args.tokens_per_expert_csv.split(",") if value.strip()]
        if len(values) != args.num_local_experts:
            raise SystemExit(
                f"--tokens-per-expert-csv length {len(values)} != num_local_experts {args.num_local_experts}"
            )
        return values
    if args.total_routed_tokens:
        base = args.total_routed_tokens // args.num_local_experts
        rem = args.total_routed_tokens % args.num_local_experts
        return [base + (1 if idx < rem else 0) for idx in range(args.num_local_experts)]
    return [args.tokens_per_expert for _ in range(args.num_local_experts)]


def swiglu(x: torch.Tensor, device_type: str) -> torch.Tensor:
    if device_type == "npu":
        try:
            import torch_npu

            return torch_npu.npu_swiglu(x, dim=-1)
        except Exception:
            pass
    left, right = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(left) * right


def npu_grouped_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    group_list: torch.Tensor,
    device_type: str,
) -> torch.Tensor:
    if device_type == "npu":
        try:
            import torch_npu

            hidden = torch_npu.npu_grouped_matmul(
                [x], [w1], bias=None, group_list=group_list, split_item=2, group_type=0, group_list_type=1
            )[0]
            hidden = swiglu(hidden, device_type)
            return torch_npu.npu_grouped_matmul(
                [hidden], [w2], bias=None, group_list=group_list, split_item=2, group_type=0, group_list_type=1
            )[0]
        except Exception:
            pass

    outputs: list[torch.Tensor] = []
    start = 0
    counts = [int(value) for value in group_list.detach().cpu().tolist()]
    for expert_id, count in enumerate(counts):
        stop = start + count
        if count > 0:
            hidden = x[start:stop].matmul(w1[expert_id])
            outputs.append(swiglu(hidden, device_type).matmul(w2[expert_id]))
        start = stop
    if not outputs:
        return torch.empty((0, w2.shape[-1]), dtype=x.dtype, device=x.device)
    return torch.cat(outputs, dim=0)


def run_benchmark(args: argparse.Namespace, device_type: str, device: torch.device) -> dict[str, float]:
    dtype = dtype_from_name(args.dtype)
    counts = build_token_counts(args)
    total_tokens = sum(counts)
    if total_tokens <= 0:
        raise SystemExit("Total routed tokens must be positive.")

    x = torch.randn(total_tokens, args.hidden_size, dtype=dtype, device=device)
    w1 = torch.randn(args.num_local_experts, args.hidden_size, 2 * args.intermediate_size, dtype=dtype, device=device)
    w2 = torch.randn(args.num_local_experts, args.intermediate_size, args.hidden_size, dtype=dtype, device=device)
    group_list = torch.tensor(counts, dtype=torch.int64, device=device)

    for _ in range(args.warmup):
        y = npu_grouped_mlp(x, w1, w2, group_list, device_type)
    sync_device(device_type)

    start = time.perf_counter()
    for _ in range(args.iters):
        y = npu_grouped_mlp(x, w1, w2, group_list, device_type)
    sync_device(device_type)
    elapsed_s = (time.perf_counter() - start) / max(1, args.iters)

    # Keep the result live until timing is complete.
    if y.numel() == 0:
        raise SystemExit("Grouped GEMM returned an empty tensor unexpectedly.")

    flops = 6.0 * total_tokens * args.hidden_size * args.intermediate_size
    return {
        "latency_ms": elapsed_s * 1000.0,
        "expert_tflops": flops / elapsed_s / 1e12 if elapsed_s > 0 else 0.0,
        "total_routed_tokens": float(total_tokens),
        "max_tokens_per_expert": float(max(counts)),
        "mean_tokens_per_expert": float(statistics.fmean(counts)),
        "min_tokens_per_expert": float(min(counts)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--num-experts", type=int)
    parser.add_argument("--ep-size", type=int, default=32)
    parser.add_argument("--num-local-experts", type=int)
    parser.add_argument("--tokens-per-expert", type=int, default=256)
    parser.add_argument("--tokens-per-expert-csv")
    parser.add_argument("--total-routed-tokens", type=int)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output-json", type=Path, default=Path("expert_grouped_gemm_benchmark_summary.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dims = load_model_dims(args.model_config)
    args.hidden_size = args.hidden_size or dims.get("hidden_size")
    args.intermediate_size = args.intermediate_size or dims.get("intermediate_size")
    args.num_experts = args.num_experts or dims.get("num_experts")
    if not args.hidden_size or not args.intermediate_size:
        raise SystemExit("hidden_size and intermediate_size are required; pass them or --model-config.")
    if args.num_local_experts is None:
        if not args.num_experts:
            raise SystemExit("num_local_experts is required unless --num-experts or --model-config provides num_experts.")
        if args.num_experts % args.ep_size != 0:
            raise SystemExit(f"num_experts={args.num_experts} must be divisible by ep_size={args.ep_size}.")
        args.num_local_experts = args.num_experts // args.ep_size

    device_type, device = init_device()
    backend = auto_backend(device_type) if args.backend == "auto" else args.backend
    dist_enabled = maybe_init_dist(backend)
    rank = env_int("RANK", 0)
    world_size = env_int("WORLD_SIZE", 1)

    result = run_benchmark(args, device_type, device)
    result_tensor = torch.tensor(
        [1.0, result["latency_ms"], result["expert_tflops"]],
        dtype=torch.float64,
        device=device,
    )

    gathered = None
    if dist_enabled:
        import torch.distributed as dist

        gathered = [torch.empty_like(result_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, result_tensor)
    else:
        gathered = [result_tensor]

    if rank == 0:
        per_rank = []
        for item_rank, item in enumerate(gathered):
            values = item.detach().cpu().tolist()
            if values[0] > 0:
                per_rank.append(
                    {
                        "rank": item_rank,
                        "latency_ms": float(values[1]),
                        "expert_tflops": float(values[2]),
                    }
                )
        tflops = [row["expert_tflops"] for row in per_rank]
        latencies = [row["latency_ms"] for row in per_rank]
        payload: dict[str, Any] = {
            "benchmark": "expert_grouped_gemm",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "backend": backend if dist_enabled else None,
            "device_type": device_type,
            "world_size": world_size,
            "dtype": args.dtype,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_experts": args.num_experts,
            "ep_size": args.ep_size,
            "num_local_experts": args.num_local_experts,
            "tokens_per_expert": build_token_counts(args),
            "warmup": args.warmup,
            "iters": args.iters,
            "latency_ms_mean": statistics.fmean(latencies),
            "latency_ms_max": max(latencies),
            "expert_tflops": statistics.fmean(tflops),
            "effective_expert_TFLOPS": statistics.fmean(tflops),
            "expert_tflops_min": min(tflops),
            "expert_tflops_max": max(tflops),
            "per_rank": per_rank,
            "rank0_result": result,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")
        print(f"effective_expert_TFLOPS={payload['effective_expert_TFLOPS']:.3f}")

    if dist_enabled:
        import torch.distributed as dist

        dist.destroy_process_group()


if __name__ == "__main__":
    main()
