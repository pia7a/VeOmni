#!/usr/bin/env python3
"""Parse VeOmni tqdm logs and plot training loss over steps."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any


TQDM_PATTERN = re.compile(
    r"Epoch\s+\d+/\d+:\s+\d+%.*?\|\s*(?P<progress>\d+)/(?:\s*)?(?P<total>\d+)\s+"
    r"\[.*?total_loss:\s*(?P<total_loss>[-+0-9.eE]+),\s*"
    r"foundation_loss:\s*(?P<foundation_loss>[-+0-9.eE]+),\s*"
    r"grad_norm:\s*(?P<grad_norm>[-+0-9.eE]+),\s*"
    r"lr:\s*(?P<lr>[-+0-9.eE]+)\]"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, required=True, help="Rank log file containing tqdm training progress.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for parsed loss CSV.")
    parser.add_argument("--figure-dir", type=Path, required=True, help="Directory for loss figure.")
    parser.add_argument("--run-name", default=None, help="Run name used in the plot title.")
    parser.add_argument("--csv-name", default="training_loss_curve.csv")
    parser.add_argument("--figure-name", default="training_loss_curve.png")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def as_float(value: str) -> float:
    return float(value)


def parse_loss_records(log_file: Path) -> list[dict[str, Any]]:
    text = log_file.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    rows: list[dict[str, Any]] = []
    last_progress = -1
    for line in text.splitlines():
        match = TQDM_PATTERN.search(line)
        if not match:
            continue
        progress = int(match.group("progress"))
        total_steps = int(match.group("total"))
        # tqdm prints a pre-update record at the previous progress value and
        # then a post-update record at the completed step. Keep only increases.
        if progress <= last_progress or progress <= 0:
            continue
        last_progress = progress
        rows.append(
            {
                "step": progress,
                "total_steps": total_steps,
                "total_loss": as_float(match.group("total_loss")),
                "foundation_loss": as_float(match.group("foundation_loss")),
                "grad_norm": as_float(match.group("grad_norm")),
                "lr": as_float(match.group("lr")),
            }
        )
    if not rows:
        raise ValueError(f"No tqdm loss records found in {log_file}")
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.DictWriter(
            writer_file,
            fieldnames=["step", "total_steps", "total_loss", "foundation_loss", "grad_norm", "lr"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_loss(rows: list[dict[str, Any]], figure_path: Path, run_name: str | None, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [int(row["step"]) for row in rows]
    losses = [float(row["total_loss"]) for row in rows]
    foundation_losses = [float(row["foundation_loss"]) for row in rows]
    show_foundation = any(abs(a - b) > 1e-9 for a, b in zip(losses, foundation_losses, strict=True))

    fig, axis = plt.subplots(figsize=(9.0, 5.0))
    axis.plot(steps, losses, color="#2563eb", marker="o", markersize=2.8, linewidth=1.9, label="total loss")
    if show_foundation:
        axis.plot(
            steps,
            foundation_losses,
            color="#f97316",
            linewidth=1.3,
            alpha=0.85,
            label="foundation loss",
        )
        axis.legend(frameon=True, loc="upper right")

    title_run = run_name or figure_path.parent.name
    axis.set_title(f"Qwen3-VL 30B pretraining loss ({title_run})")
    axis.set_xlabel("Step")
    axis.set_ylabel("Training loss")
    axis.grid(alpha=0.3)

    axis.text(
        0.98,
        0.95,
        f"start {losses[0]:.4g}\nend {losses[-1]:.4g}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(figure_path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = parse_loss_records(args.log_file)
    csv_path = args.output_dir / args.csv_name
    figure_path = args.figure_dir / args.figure_name
    write_csv(rows, csv_path)
    plot_loss(rows, figure_path, args.run_name, args.dpi)
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote figure: {figure_path}")
    print(f"Parsed {len(rows)} steps: start={rows[0]['total_loss']:.6g}, end={rows[-1]['total_loss']:.6g}")


if __name__ == "__main__":
    main()
