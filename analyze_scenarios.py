"""
Aggregate and compare scenario results.

Reads TensorBoard event logs from outputs/<scenario_id>/logs and produces:
- summary.csv with the latest scalar values per metric
- comparison plots (PNG) for key metrics
- time series plots for all scalar tags found
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set

import matplotlib.pyplot as plt
import numpy as np

try:
    from tensorboard.backend.event_processing import event_accumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


def load_event_accumulator(log_dir: Path):
    event_files = list(log_dir.glob("**/events.*"))
    if not event_files:
        return None
    event_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    ea = event_accumulator.EventAccumulator(str(event_files[0]), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def discover_tags(outputs_dir: Path) -> Set[str]:
    tags: Set[str] = set()
    for scenario_dir in sorted(outputs_dir.glob("scenario_*")):
        log_dir = scenario_dir / "logs"
        ea = load_event_accumulator(log_dir)
        if ea is None:
            continue
        tags.update(ea.Tags().get("scalars", []))
    return tags


def load_scalars(log_dir: Path, tags: List[str]) -> Dict[str, float]:
    """Load the latest scalar values from a TensorBoard log directory."""
    if not TENSORBOARD_AVAILABLE:
        return {}
    ea = load_event_accumulator(log_dir)
    if ea is None:
        return {}
    values = {}
    available = set(ea.Tags().get("scalars", []))
    for tag in tags:
        if tag in available:
            scalars = ea.Scalars(tag)
            if scalars:
                values[tag] = scalars[-1].value
    return values


def load_series(log_dir: Path, tags: List[str]) -> Dict[str, List[Tuple[int, float]]]:
    """Load full scalar series (step, value) for provided metrics."""
    series: Dict[str, List[Tuple[int, float]]] = {}
    if not TENSORBOARD_AVAILABLE:
        return series
    ea = load_event_accumulator(log_dir)
    if ea is None:
        return series
    available = set(ea.Tags().get("scalars", []))
    for tag in tags:
        if tag in available:
            scalars = ea.Scalars(tag)
            if scalars:
                series[tag] = [(s.step, s.value) for s in scalars]
    return series


def collect_results(outputs_dir: Path, tags: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for scenario_dir in sorted(outputs_dir.glob("scenario_*")):
        log_dir = scenario_dir / "logs"
        metrics = load_scalars(log_dir, tags)
        row: Dict[str, str] = {"scenario_id": scenario_dir.name}
        for m in tags:
            row[m] = metrics.get(m, "")
        rows.append(row)
    return rows


def write_summary(rows: List[Dict[str, str]], tags: List[str], out_csv: Path):
    if not rows:
        print("No scenarios found; summary not written.")
        return
    fieldnames = ["scenario_id"] + tags
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote summary to {out_csv}")


def plot_metric(rows: List[Dict[str, str]], metric: str, out_path: Path):
    filtered = [(r["scenario_id"], r.get(metric)) for r in rows if r.get(metric) not in ("", None)]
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
    parser.add_argument("--reward-tag", type=str, default="reward", help="Name of reward metric to highlight if present")
    parser.add_argument("--tournament-dir", type=Path, default=Path("analysis/tournament"), help="Path to tournament outputs (for calibration/entropy plots)")
    args = parser.parse_args()

    if not TENSORBOARD_AVAILABLE:
        print("tensorboard is not installed; install with `pip install tensorboard` to enable analysis.", file=sys.stderr)
        sys.exit(1)

    all_tags = sorted(discover_tags(args.outputs_dir))
    if not all_tags:
        print("No TensorBoard logs found; nothing to analyze.")
        return

    rows = collect_results(args.outputs_dir, all_tags)
    args.analysis_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = args.analysis_dir / "summary.csv"
    write_summary(rows, all_tags, summary_csv)

    # Highlighted metrics (only plot if present)
    highlight_metrics = [
        "train/loss_total",
        "selfplay/win_rate",
        "selfplay/games_per_sec",
    ]
    if args.reward_tag in all_tags:
        highlight_metrics.append(args.reward_tag)

    for metric in highlight_metrics:
        if metric in all_tags:
            plot_metric(rows, metric, args.analysis_dir / f"{metric.replace('/', '_')}.png")

    # Time series plots for all tags
    series_by_scenario: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for scenario_dir in sorted(args.outputs_dir.glob("scenario_*")):
        log_dir = scenario_dir / "logs"
        series_by_scenario[scenario_dir.name] = load_series(log_dir, all_tags)

    timeseries_dir = args.analysis_dir / "timeseries"
    for metric in all_tags:
        plot_timeseries(series_by_scenario, metric, timeseries_dir / f"{metric.replace('/', '_')}.png")

    # Tournament extras (calibration, entropy-by-ply, Elo bar)
    if args.tournament_dir.exists():
        leaderboard_path = args.tournament_dir / "elo_leaderboard.csv"
        game_results_path = args.tournament_dir / "game_results.csv"
        entropy_path = args.tournament_dir / "entropy_by_ply.csv"

        if leaderboard_path.exists():
            with leaderboard_path.open("r") as f:
                reader = list(csv.reader(f))
            if len(reader) > 1:
                labels = [r[0] for r in reader[1:]]
                values = [float(r[1]) for r in reader[1:]]
                plt.figure(figsize=(max(6, len(labels) * 0.5), 4))
                plt.bar(labels, values)
                plt.xticks(rotation=45, ha="right")
                plt.ylabel("Elo")
                plt.title("Tournament Elo")
                plt.tight_layout()
                plt.savefig(args.analysis_dir / "tournament_elo.png")
                plt.close()

        if game_results_path.exists():
            preds = []
            outcomes = []
            with game_results_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("pred_win_prob_starter") in ("", None):
                        continue
                    pred = float(row["pred_win_prob_starter"])
                    outcome = float(row["outcome_for_a"])
                    # If starter is b, flip sign to get outcome for starter
                    outcome_for_starter = outcome if row["starter"] == row["a"] else -outcome
                    # Map outcome {-1,0,1} to win probability (1,0.5,0)
                    outcome_prob = 1.0 if outcome_for_starter > 0 else 0.5 if outcome_for_starter == 0 else 0.0
                    preds.append(pred)
                    outcomes.append(outcome_prob)
            if preds:
                preds = np.array(preds)
                outcomes = np.array(outcomes)
                bins = np.linspace(0, 1, 11)
                digitized = np.digitize(preds, bins) - 1
                bin_centers = (bins[:-1] + bins[1:]) / 2
                empirical = []
                centers = []
                for b in range(len(bin_centers)):
                    mask = digitized == b
                    if mask.sum() == 0:
                        continue
                    centers.append(bin_centers[b])
                    empirical.append(outcomes[mask].mean())
                plt.figure(figsize=(5, 5))
                plt.plot([0, 1], [0, 1], "k--", label="ideal")
                plt.plot(centers, empirical, "o-", label="empirical")
                plt.xlabel("Predicted win prob (starter)")
                plt.ylabel("Empirical win rate")
                plt.title("Calibration")
                plt.legend()
                plt.tight_layout()
                plt.savefig(args.analysis_dir / "calibration.png")
                plt.close()

        if entropy_path.exists():
            plies = []
            ent = []
            with entropy_path.open("r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("avg_entropy") == "":
                        continue
                    plies.append(int(row["ply"]))
                    ent.append(float(row["avg_entropy"]))
            if plies:
                plt.figure(figsize=(7, 4))
                plt.plot(plies, ent, "o-")
                plt.xlabel("Ply")
                plt.ylabel("Avg entropy")
                plt.title("Policy entropy by ply (tournament)")
                plt.tight_layout()
                plt.savefig(args.analysis_dir / "entropy_by_ply.png")
                plt.close()


if __name__ == "__main__":
    main()
