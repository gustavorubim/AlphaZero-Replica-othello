"""
Run a batch of training scenarios defined in a CSV file.

Each row in the CSV corresponds to CLI arguments for fullpipe.py.
Outputs (checkpoints, logs) are stored under outputs/<scenario_id>/.
"""

import argparse
import csv
import subprocess
import sys
import shutil
from pathlib import Path
from typing import Optional


def build_command(row, output_dir, repo_root):
    """Map a CSV row to a list of CLI args for fullpipe.py."""
    fullpipe_path = repo_root / "fullpipe.py"
    cmd = [
        sys.executable,
        str(fullpipe_path),
        "--game",
        row["game"],
        "--arch",
        row["arch"],
        "--num-iterations",
        str(row["num_iterations"]),
        "--num-selfplay-iterations",
        str(row["num_selfplay_iterations"]),
        "--num-parallel-games",
        str(row["num_parallel_games"]),
        "--batch-size",
        str(row["batch_size"]),
        "--num-searches",
        str(row["num_searches"]),
        "--num-res-blocks",
        str(row["num_res_blocks"]),
        "--num-hidden",
        str(row["num_hidden_channels"]),
        "--learning-rate",
        str(row["learning_rate"]),
        "--weight-decay",
        str(row["weight_decay"]),
        "--memory-size",
        str(row["memory_size"]),
        "--data-loader-workers",
        str(row["data_loader_workers"]),
        "--log-dir",
        "logs",
    ]

    # Transformer-specific
    if row["arch"] == "transformer":
        cmd += [
            "--num-transformer-layers",
            str(row["num_transformer_layers"]),
            "--num-attention-heads",
            str(row["num_attention_heads"]),
        ]

    # Toggles
    if str(row["use_amp"]).lower() in ("1", "true", "yes"):
        cmd.append("--use-amp")
    if str(row["use_compile"]).lower() in ("1", "true", "yes"):
        cmd.append("--use-compile")
    if str(row.get("cudnn_benchmark", "")).lower() in ("1", "true", "yes"):
        cmd.append("--cudnn-benchmark")
    if row.get("mcts_backend"):
        cmd += ["--mcts-backend", str(row["mcts_backend"])]
    if row.get("numba_threads") not in (None, "", "0", 0):
        cmd += ["--numba-threads", str(row["numba_threads"])]
    if str(row["mcts_async"]).lower() in ("1", "true", "yes"):
        cmd.append("--mcts-async")
    if row.get("mcts_max_batch_size"):
        cmd += ["--mcts-max-batch-size", str(row["mcts_max_batch_size"])]
    if int(row.get("arena_games", 0)) > 0:
        cmd += [
            "--arena-games",
            str(row["arena_games"]),
        ]
    if row.get("early_stop_metric"):
        cmd += ["--early-stop-metric", str(row["early_stop_metric"])]
    if row.get("early_stop_patience") not in (None, "", "0", 0):
        cmd += ["--early-stop-patience", str(row["early_stop_patience"])]
    if row.get("early_stop_min_delta") not in (None, ""):
        cmd += ["--early-stop-min-delta", str(row["early_stop_min_delta"])]
    if row.get("early_stop_after") not in (None, "", "0", 0):
        cmd += ["--early-stop-after", str(row["early_stop_after"])]

    return cmd


def run_scenarios(
    csv_path: Path,
    limit: Optional[int] = None,
    start_at: int = 0,
    *,
    run_all: bool = False,
):
    with csv_path.open("r", newline="") as f:
        reader = list(csv.DictReader(f))

    if start_at:
        reader = reader[start_at:]
    if limit:
        reader = reader[:limit]

    repo_root = Path(__file__).parent.resolve()
    outputs_root = repo_root / "outputs"
    outputs_root.mkdir(exist_ok=True)

    for idx, row in enumerate(reader, start=1 + start_at):
        scenario_id = row.get("scenario_id") or f"scenario_{idx}"
        output_dir = outputs_root / scenario_id
        if not run_all and output_dir.exists():
            print(f"[{idx}] Skipping {scenario_id}: folder already exists at {output_dir}")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)

        # Ensure config.json is available in the working directory
        src_config = repo_root / "config.json"
        dst_config = output_dir / "config.json"
        if src_config.exists():
            shutil.copy(src_config, dst_config)

        cmd = build_command(row, output_dir, repo_root)
        print(f"[{idx}] Running {scenario_id}: {' '.join(cmd)}")

        # Run training in the scenario output dir so checkpoints stay isolated
        subprocess.run(cmd, cwd=output_dir, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Run multiple training scenarios from CSV.")
    parser.add_argument("--csv", type=Path, default=Path("scenarios.csv"), help="Path to scenarios CSV")
    parser.add_argument("--limit", type=int, help="Max scenarios to run")
    parser.add_argument("--start-at", type=int, default=0, help="Skip the first N scenarios")
    parser.add_argument("--run-all", action="store_true", help="Run scenarios even if outputs already exist")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_scenarios(
        args.csv,
        limit=args.limit,
        start_at=args.start_at,
        run_all=args.run_all,
    )
