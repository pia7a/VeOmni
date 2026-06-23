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
            ("moe_intermediate_size", "intermediate_size"),
            ("intermediate_size", "intermediate_size"),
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


def balanced_token_counts(total_tokens: int, num_local_experts: int) -> list[int]:
    base = total_tokens // num_local_experts
    rem = total_tokens % num_local_experts
    return [base + (1 if idx < rem else 0) for idx in range(num_local_experts)]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] * (high - pos) + ordered[high] * (pos - low))


def summarize_latencies(latencies_ms: list[float], measure_last_n: int) -> dict[str, Any]:
    selected = latencies_ms[-measure_last_n:] if measure_last_n > 0 else latencies_ms
    if not selected:
        selected = latencies_ms
    return {
        "latencies_ms": latencies_ms,
        "selected_latencies_ms": selected,
        "measured_iters": len(latencies_ms),
        "measured_iters_used": len(selected),
        "latency_ms_mean": statistics.fmean(selected) if selected else 0.0,
        "latency_ms_median": statistics.median(selected) if selected else 0.0,
        "latency_ms_p90": percentile(selected, 0.90),
        "latency_ms_max": max(selected) if selected else 0.0,
    }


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


def run_benchmark(
    args: argparse.Namespace,
    device_type: str,
    device: torch.device,
    *,
    counts: list[int] | None = None,
) -> dict[str, Any]:
    dtype = dtype_from_name(args.dtype)
    counts = counts or build_token_counts(args)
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

    latencies_ms: list[float] = []
    for _ in range(args.iters):
        sync_device(device_type)
        start = time.perf_counter()
        y = npu_grouped_mlp(x, w1, w2, group_list, device_type)
        sync_device(device_type)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    sync_device(device_type)

    # Keep the result live until timing is complete.
    if y.numel() == 0:
        raise SystemExit("Grouped GEMM returned an empty tensor unexpectedly.")

    flops = 6.0 * total_tokens * args.hidden_size * args.intermediate_size
    stats = summarize_latencies(latencies_ms, args.measure_last_n)
    elapsed_s = float(stats["latency_ms_mean"]) / 1000.0
    return {
        **stats,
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
    parser.add_argument(
        "--measure-last-n",
        type=int,
        default=0,
        help="Use only the last N measured iterations for summary statistics. 0 uses all measured iterations.",
    )
    parser.add_argument(
        "--sweep-total-routed-tokens-csv",
        help="Comma-separated total local routed-token counts. Each case is balanced across local experts.",
    )
    parser.add_argument("--plot-png", type=Path)
    parser.add_argument("--output-json", type=Path, default=Path("expert_grouped_gemm_benchmark_summary.json"))
    return parser.parse_args()


def render_plot(path: Path, points: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot: matplotlib unavailable ({exc})")
        return
    if not points:
        return

    xs = [float(point["total_routed_tokens"]) for point in points]
    ys = [float(point["latency_ms_mean"]) for point in points]
    tflops = [float(point["expert_tflops"]) for point in points]

    fig, ax1 = plt.subplots(figsize=(8, 4.8), dpi=160)
    ax1.plot(xs, ys, marker="o", label="expert latency")
    ax1.set_xlabel("local routed tokens")
    ax1.set_ylabel("latency ms")
    ax1.grid(True, alpha=0.25)
    if len(xs) >= 2:
        slope, intercept = linear_fit(xs, ys)
        fit = [slope * x + intercept for x in xs]
        ax1.plot(xs, fit, linestyle="--", label=f"linear fit: {slope:.4g} ms/token")
    ax2 = ax1.twinx()
    ax2.plot(xs, tflops, color="tab:green", marker="s", alpha=0.7, label="effective TFLOPS")
    ax2.set_ylabel("effective TFLOPS")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return 0.0, ys[0] if ys else 0.0
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 0.0, mean_y
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denom
    return float(slope), float(mean_y - slope * mean_x)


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

    if args.sweep_total_routed_tokens_csv:
        cases = [
            (f"tokens_{value}", balanced_token_counts(int(value), args.num_local_experts))
            for value in args.sweep_total_routed_tokens_csv.split(",")
            if value.strip()
        ]
    else:
        cases = [("single", build_token_counts(args))]

    case_payloads: list[dict[str, Any]] = []
    for case_name, counts in cases:
        result = run_benchmark(args, device_type, device, counts=counts)
        result_tensor = torch.tensor(
            [1.0, result["latency_ms_mean"], result["expert_tflops"]],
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
            case_payload = {
                "case": case_name,
                "total_routed_tokens": result["total_routed_tokens"],
                "tokens_per_expert": counts,
                "latency_ms_mean": statistics.fmean(latencies),
                "latency_ms_max": max(latencies),
                "expert_tflops": statistics.fmean(tflops),
                "effective_expert_TFLOPS": statistics.fmean(tflops),
                "expert_tflops_min": min(tflops),
                "expert_tflops_max": max(tflops),
                "per_rank": per_rank,
                "rank0_result": result,
            }
            case_payloads.append(case_payload)
            print(
                f"{case_name}: tokens={int(result['total_routed_tokens'])} "
                f"latency_ms={case_payload['latency_ms_mean']:.4f} "
                f"effective_expert_TFLOPS={case_payload['effective_expert_TFLOPS']:.3f}"
            )

    if rank == 0:
        best_case = max(case_payloads, key=lambda row: float(row["total_routed_tokens"])) if case_payloads else {}
        tflops = [row["expert_tflops"] for row in case_payloads]
        latencies = [row["latency_ms_mean"] for row in case_payloads]
        xs = [float(row["total_routed_tokens"]) for row in case_payloads]
        ys = [float(row["latency_ms_mean"]) for row in case_payloads]
        slope, intercept = linear_fit(xs, ys)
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
            "tokens_per_expert": best_case.get("tokens_per_expert", build_token_counts(args)),
            "warmup": args.warmup,
            "iters": args.iters,
            "measure_last_n": args.measure_last_n,
            "latency_ms_mean": statistics.fmean(latencies) if latencies else 0.0,
            "latency_ms_max": max(latencies) if latencies else 0.0,
            "expert_tflops": statistics.fmean(tflops) if tflops else 0.0,
            "effective_expert_TFLOPS": statistics.fmean(tflops) if tflops else 0.0,
            "expert_tflops_min": min(tflops) if tflops else 0.0,
            "expert_tflops_max": max(tflops) if tflops else 0.0,
            "expert_latency_curve": case_payloads,
            "expert_latency_linear_fit": {
                "x": "total_routed_tokens",
                "y": "latency_ms_mean",
                "slope_ms_per_token": slope,
                "intercept_ms": intercept,
            },
            "per_rank": best_case.get("per_rank", []),
            "rank0_result": best_case.get("rank0_result", {}),
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")
        print(f"effective_expert_TFLOPS={payload['effective_expert_TFLOPS']:.3f}")
        if args.plot_png:
            render_plot(args.plot_png, case_payloads)
            print(f"Wrote {args.plot_png}")

    if dist_enabled:
        import torch.distributed as dist

        dist.destroy_process_group()


if __name__ == "__main__":
    main()
