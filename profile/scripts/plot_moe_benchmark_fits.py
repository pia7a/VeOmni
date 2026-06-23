#!/usr/bin/env python3
"""Plot MoE expert and pair all-to-all benchmark fit curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    if len(xs) != len(ys) or not xs:
        return 0.0, 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0:
        return 0.0, y_mean
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / denom
    intercept = y_mean - slope * x_mean
    return slope, intercept


def _interpolate(points: list[tuple[float, float]], x: float) -> float:
    if not points or x <= 0:
        return 0.0
    points = sorted(points)
    if len(points) == 1:
        return points[0][1]
    if x <= points[0][0]:
        (x0, y0), (x1, y1) = points[0], points[1]
        return _linear_interpolate(x, x0, y0, x1, y1)
    if x >= points[-1][0]:
        (x0, y0), (x1, y1) = points[-2], points[-1]
        return _linear_interpolate(x, x0, y0, x1, y1)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return _linear_interpolate(x, x0, y0, x1, y1)
    return points[-1][1]


def _linear_interpolate(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def _plot_expert_curve(plt: Any, expert_json: Path, output_dir: Path) -> Path:
    data = json.loads(expert_json.read_text(encoding="utf-8"))
    curve = data.get("expert_latency_curve") or []
    if not curve:
        raise ValueError(f"{expert_json} has no expert_latency_curve")

    xs = [float(row["total_routed_tokens"]) for row in curve]
    latency_ms = [float(row["latency_ms_mean"]) for row in curve]
    tflops = [float(row.get("effective_expert_TFLOPS") or row.get("expert_tflops")) for row in curve]
    points = sorted(zip(xs, tflops, strict=True))
    dense_xs = [
        math.exp(math.log(points[0][0]) + i * (math.log(points[-1][0]) - math.log(points[0][0])) / 199.0)
        for i in range(200)
    ]
    dense_tflops = [_interpolate(points, x) for x in dense_xs]

    rows = []
    for tokens, measured_latency, measured_tflops in zip(xs, latency_ms, tflops, strict=True):
        rows.append(
            {
                "total_routed_tokens": tokens,
                "tokens_per_expert_mean": tokens / 4.0,
                "latency_ms_mean": measured_latency,
                "effective_TFLOPS_measured": measured_tflops,
                "effective_TFLOPS_interpolated": _interpolate(points, tokens),
                "model": "piecewise_linear_interpolation_of_effective_TFLOPS",
            }
        )

    _write_csv(output_dir / "expert_effective_tflops_fit.csv", rows)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(dense_xs, dense_tflops, "-", label="Interpolated effective TFLOPS", color="#f97316")
    ax.plot(xs, tflops, "o", label="Measured benchmark points", color="#2563eb")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Total routed tokens")
    ax.set_ylabel("Effective TFLOPS")
    ax.set_title("Expert compute benchmark interpolation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.04,
        "prediction: T = FLOPs(tokens) / interp(TFLOPS_eff, tokens)",
        transform=ax.transAxes,
        fontsize=9,
        color="#374151",
    )
    fig.tight_layout()
    out = output_dir / "expert_effective_tflops_fit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def _pair_row(curve: dict[str, Any], src: int, dst: int) -> dict[str, float]:
    for row in curve.get("pair_records") or []:
        if int(row.get("src", -1)) == src and int(row.get("dst", -1)) == dst:
            return {
                "latency_ms": float(row["latency_ms"]),
                "bandwidth_GBps": float(row["bandwidth_GBps"]),
            }
    latency_matrix = curve.get("latency_matrix_ms") or []
    bandwidth_matrix = curve.get("bandwidth_matrix_GBps") or []
    return {
        "latency_ms": float(latency_matrix[src][dst]),
        "bandwidth_GBps": float(bandwidth_matrix[src][dst]),
    }


def _plot_pair_a2a_curve(plt: Any, pair_json: Path, output_dir: Path, src: int, dst: int) -> Path:
    data = json.loads(pair_json.read_text(encoding="utf-8"))
    curves = sorted(data.get("pair_bandwidth_curves") or [], key=lambda row: float(row["bytes_per_peer"]))
    if not curves:
        raise ValueError(f"{pair_json} has no pair_bandwidth_curves")

    rows = []
    for curve in curves:
        bytes_per_peer = float(curve["bytes_per_peer"])
        pair = _pair_row(curve, src, dst)
        rows.append(
            {
                "src": src,
                "dst": dst,
                "bytes_per_peer": bytes_per_peer,
                "mib_per_peer": bytes_per_peer / (1024.0 * 1024.0),
                "latency_ms": pair["latency_ms"],
                "bandwidth_GBps": pair["bandwidth_GBps"],
            }
        )

    xs = [row["bytes_per_peer"] for row in rows]
    x_mib = [row["mib_per_peer"] for row in rows]
    latency_ms = [row["latency_ms"] for row in rows]
    slope, intercept = _linear_fit(xs, latency_ms)
    for row in rows:
        row["latency_ms_linear_fit"] = slope * row["bytes_per_peer"] + intercept
        row["fit_slope_ms_per_byte"] = slope
        row["fit_intercept_ms"] = intercept

    _write_csv(output_dir / f"all_to_all_pair_rank{src}_to_rank{dst}_fit.csv", rows)

    fit_latency = [row["latency_ms_linear_fit"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(x_mib, latency_ms, "o-", label=f"Measured rank {src}->{dst}", color="#0f766e")
    ax.plot(x_mib, fit_latency, "--", label="Linear latency fit", color="#f97316")
    ax.set_xlabel("Bytes per peer (MiB)")
    ax.set_ylabel("Pair latency (ms)")
    ax.set_title(f"All-to-all pair benchmark fit: rank {src} -> rank {dst}")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.04,
        f"latency fit: {slope:.3e} ms/byte + {intercept:.3f} ms",
        transform=ax.transAxes,
        fontsize=9,
        color="#374151",
    )
    fig.tight_layout()
    out = output_dir / f"all_to_all_pair_rank{src}_to_rank{dst}_fit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-json", type=Path, required=True)
    parser.add_argument("--pair-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair-src", type=int, default=0)
    parser.add_argument("--pair-dst", type=int, default=8)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expert_png = _plot_expert_curve(plt, args.expert_json, args.output_dir)
    pair_png = _plot_pair_a2a_curve(plt, args.pair_json, args.output_dir, args.pair_src, args.pair_dst)
    print(f"Wrote {expert_png}")
    print(f"Wrote {pair_png}")


if __name__ == "__main__":
    main()
