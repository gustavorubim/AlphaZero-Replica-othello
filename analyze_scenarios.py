"""
Aggregate and compare scenario results.

Reads TensorBoard event logs from outputs/<scenario_id>/logs and produces:
- summary.csv with the latest scalar values per metric
- comparison plots (PNG) for key metrics
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

try:
    from tensorboard.backend.event_processing import event_accumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


METRICS = [
    "train/loss_total",
    "train/loss_policy",
    "train/loss_value",
    "selfplay/win_rate",
    "selfplay/draw_rate",
    "selfplay/loss_rate",
    "selfplay/games_per_sec",
    "selfplay/avg_game_length",
    "system/iteration_time_sec",
    "system/training_time_sec",
]


def load_scalars(log_dir: Path) -> Dict[str, float]:
    """Load the latest scalar values from a TensorBoard log directory."""
    if not TENSORBOARD_AVAILABLE:
        return {}
    event_files = list(log_dir.glob("**/events.*"))
    if not event_files:
        return {}
    # Pick the latest event file
    event_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    ea = event_accumulator.EventAccumulator(str(event_files[0]), size_guidance={"scalars": 0})
    ea.Reload()
    values = {}
    for tag in METRICS:
        if tag in ea.Tags().get("scalars", []):
            scalars = ea.Scalars(tag)
            if scalars:
                values[tag] = scalars[-1].value
    return values


def load_series(log_dir: Path) -> Dict[str, List[Tuple[int, float]]]:
    """Load full scalar series (step, value) for selected metrics."""
    series: Dict[str, List[Tuple[int, float]]] = {}
    if not TENSORBOARD_AVAILABLE:
        return series
    event_files = list(log_dir.glob("**/events.*"))
    if not event_files:
        return series
    event_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    ea = event_accumulator.EventAccumulator(str(event_files[0]), size_guidance={"scalars": 0})
    ea.Reload()
    for tag in METRICS:
        if tag in ea.Tags().get("scalars", []):
            scalars = ea.Scalars(tag)
            if scalars:
                series[tag] = [(s.step, s.value) for s in scalars]
    return series


def collect_results(outputs_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for scenario_dir in sorted(outputs_dir.glob("scenario_*")):
        log_dir = scenario_dir / "logs"
        metrics = load_scalars(log_dir)
        row: Dict[str, str] = {"scenario_id": scenario_dir.name}
        for m in METRICS:
            row[m] = metrics.get(m, "")
        rows.append(row)
    return rows


def write_summary(rows: List[Dict[str, str]], out_csv: Path):
    if not rows:
        print("No scenarios found; summary not written.")
        return
    fieldnames = ["scenario_id"] + METRICS
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote summary to {out_csv}")


def plot_metric(rows: List[Dict[str, str]], metric: str, out_path: Path):
    filtered = [(r["scenario_id"], r.get(metric)) for r in rows if r.get(metric) != ""]
    if not filtered:
        print(f"No data for {metric}, skipping plot.")
        return
    labels, values = zip(*filtered)
    plt.figure(figsize=(max(6, len(labels) * 0.5), 4))
    plt.bar(labels, values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(metric)
    plt.title(f"{metric} (latest)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"Saved plot: {out_path}")


def plot_timeseries(series: Dict[str, Dict[str, List[Tuple[int, float]]]], metric: str, out_path: Path):
    """Plot per-scenario time series for a given metric."""
    plt.figure(figsize=(8, 5))
    has_data = False
    for scenario_id, data in series.items():
        if metric not in data:
            continue
        steps, values = zip(*data[metric])
        plt.plot(steps, values, label=scenario_id)
        has_data = True

    if not has_data:
        print(f"No time series data for {metric}, skipping plot.")
        plt.close()
        return

    plt.xlabel("step")
    plt.ylabel(metric)
    plt.title(f"{metric} over time")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"Saved time series plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze scenario results from TensorBoard logs.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Root outputs directory")
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis"), help="Where to save summaries/plots")
    args = parser.parse_args()

    if not TENSORBOARD_AVAILABLE:
        print("tensorboard is not installed; install with `pip install tensorboard` to enable analysis.", file=sys.stderr)
        sys.exit(1)

    rows = collect_results(args.outputs_dir)
    args.analysis_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = args.analysis_dir / "summary.csv"
    write_summary(rows, summary_csv)

    # Plot a few key metrics
    for metric in ["train/loss_total", "selfplay/win_rate", "selfplay/games_per_sec"]:
        plot_metric(rows, metric, args.analysis_dir / f"{metric.replace('/', '_')}.png")

    # Time series plots
    series_by_scenario: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for scenario_dir in sorted(args.outputs_dir.glob("scenario_*")):
        log_dir = scenario_dir / "logs"
        series_by_scenario[scenario_dir.name] = load_series(log_dir)

    timeseries_dir = args.analysis_dir / "timeseries"
    for metric in ["train/loss_total", "train/loss_policy", "train/loss_value", "selfplay/win_rate"]:
        plot_timeseries(series_by_scenario, metric, timeseries_dir / f"{metric.replace('/', '_')}.png")


if __name__ == "__main__":
    main()
