"""
Hyperparameter tuning script for AlphaZero training.

Uses tiny networks to quickly find optimal hyperparameters for ResNet and Transformer
architectures, then outputs recommended settings.

Usage:
    python tune_hyperparams.py --game connect_four
    python tune_hyperparams.py --game othello --trials 20
"""

import argparse
import csv
import itertools
import subprocess
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


# Tiny network configurations for fast iteration
TINY_CONFIGS = {
    "resnet": {
        "arch": "resnet",
        "num_res_blocks": 2,
        "num_hidden_channels": 32,
        "num_transformer_layers": 0,
        "num_attention_heads": 0,
    },
    "transformer": {
        "arch": "transformer",
        "num_transformer_layers": 2,
        "num_attention_heads": 2,
        "num_hidden_channels": 32,
        "num_res_blocks": 0,
    },
}

# Hyperparameter search space
SEARCH_SPACE = {
    "learning_rate": [0.0001, 0.0003, 0.001, 0.003, 0.01],
    "weight_decay": [0.0001, 0.001, 0.01],
}

# Short training settings for fast feedback
FAST_TRAINING = {
    "num_iterations": 10,  # More iterations for better signal
    "num_selfplay_iterations": 256,
    "num_parallel_games": 64,
    "num_searches": 32,
    "batch_size": 256,
    "use_amp": True,
    "mcts_backend": "numba",
    "arena_games": 0,
    "memory_size": 100000,
}


def run_trial(
    game: str,
    arch: str,
    learning_rate: float,
    weight_decay: float,
    output_dir: Path,
    trial_id: str,
    device: str = "cuda",
    script_dir: Path = None,
) -> dict[str, Any]:
    """Run a single training trial and return metrics."""

    trial_dir = output_dir / trial_id
    trial_dir.mkdir(parents=True, exist_ok=True)

    if script_dir is None:
        script_dir = Path(__file__).parent

    # Build command
    config = {**TINY_CONFIGS[arch], **FAST_TRAINING}

    cmd = [
        sys.executable, str(script_dir / "fullpipe.py"),
        "--game", game,
        "--device", device,
        "--arch", config["arch"],
        "--num-res-blocks", str(config["num_res_blocks"]),
        "--num-hidden", str(config["num_hidden_channels"]),
        "--num-transformer-layers", str(config["num_transformer_layers"]),
        "--num-attention-heads", str(config["num_attention_heads"]),
        "--num-iterations", str(config["num_iterations"]),
        "--num-selfplay-iterations", str(config["num_selfplay_iterations"]),
        "--num-parallel-games", str(config["num_parallel_games"]),
        "--num-searches", str(config["num_searches"]),
        "--batch-size", str(config["batch_size"]),
        "--memory-size", str(config["memory_size"]),
        "--arena-games", str(config["arena_games"]),
        "--learning-rate", str(learning_rate),
        "--weight-decay", str(weight_decay),
        "--mcts-backend", config["mcts_backend"],
    ]

    if config["use_amp"]:
        cmd.append("--use-amp")

    print(f"\n{'='*60}")
    print(f"Trial: {trial_id}")
    print(f"Arch: {arch}, LR: {learning_rate}, WD: {weight_decay}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        # Run in trial_dir so checkpoints are saved there
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=trial_dir,
            timeout=1800,  # 30 min timeout per trial
        )

        elapsed = time.time() - start_time

        # Parse final loss from output (check both stdout and stderr since logging may go to either)
        combined_output = result.stdout + "\n" + result.stderr
        final_loss = parse_final_loss(combined_output)

        # Save output for debugging
        with (trial_dir / "stdout.log").open("w") as f:
            f.write(result.stdout)
        with (trial_dir / "stderr.log").open("w") as f:
            f.write(result.stderr)

        return {
            "trial_id": trial_id,
            "arch": arch,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "final_loss": final_loss,
            "elapsed_seconds": elapsed,
            "success": result.returncode == 0,
            "error": result.stderr if result.returncode != 0 else None,
        }

    except subprocess.TimeoutExpired:
        return {
            "trial_id": trial_id,
            "arch": arch,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "final_loss": float("inf"),
            "elapsed_seconds": 1800,
            "success": False,
            "error": "Timeout",
        }
    except Exception as e:
        return {
            "trial_id": trial_id,
            "arch": arch,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "final_loss": float("inf"),
            "elapsed_seconds": time.time() - start_time,
            "success": False,
            "error": str(e),
        }


def parse_final_loss(output: str) -> float:
    """Extract final training loss from output (stdout+stderr).

    Log format: [INFO]   Final loss: X.XXXX (policy=..., value=...)
    """
    import re

    final_loss = float("inf")

    for line in output.split("\n"):
        # Match "Final loss: X.XXXX" format from fullpipe.py
        # The log has leading spaces and [INFO] prefix
        match = re.search(r"Final loss:\s*([0-9.]+)", line)
        if match:
            try:
                loss = float(match.group(1))
                final_loss = loss  # Keep updating to get the last iteration's loss
            except ValueError:
                pass

    return final_loss


def grid_search(
    game: str,
    archs: list[str],
    output_dir: Path,
    device: str,
    script_dir: Path = None,
) -> list[dict]:
    """Run grid search over hyperparameter space."""

    if script_dir is None:
        script_dir = Path(__file__).parent

    results = []
    trial_num = 0
    total_trials = len(archs) * len(SEARCH_SPACE["learning_rate"]) * len(SEARCH_SPACE["weight_decay"])

    for arch in archs:
        for lr, wd in itertools.product(
            SEARCH_SPACE["learning_rate"],
            SEARCH_SPACE["weight_decay"],
        ):
            trial_num += 1
            trial_id = f"{arch}_lr{lr}_wd{wd}"
            print(f"\n[{trial_num}/{total_trials}] Starting trial: {trial_id}")

            result = run_trial(
                game=game,
                arch=arch,
                learning_rate=lr,
                weight_decay=wd,
                output_dir=output_dir,
                trial_id=trial_id,
                device=device,
                script_dir=script_dir,
            )
            results.append(result)

            # Save intermediate results
            save_results(results, output_dir / "tuning_results.csv")

            if result["success"]:
                print(f"  -> Loss: {result['final_loss']:.4f} ({result['elapsed_seconds']:.1f}s)")
            else:
                print(f"  -> FAILED: {result['error']}")

    return results


def save_results(results: list[dict], output_path: Path):
    """Save results to CSV."""
    if not results:
        return

    fieldnames = list(results[0].keys())

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def analyze_results(results: list[dict]) -> dict[str, dict]:
    """Find best hyperparameters for each architecture."""

    best_by_arch = {}

    for arch in ["resnet", "transformer"]:
        arch_results = [r for r in results if r["arch"] == arch and r["success"]]

        if not arch_results:
            best_by_arch[arch] = {"error": "No successful trials"}
            continue

        # Sort by final loss (lower is better)
        arch_results.sort(key=lambda x: x["final_loss"])
        best = arch_results[0]

        best_by_arch[arch] = {
            "learning_rate": best["learning_rate"],
            "weight_decay": best["weight_decay"],
            "final_loss": best["final_loss"],
            "trial_id": best["trial_id"],
        }

    return best_by_arch


def print_recommendations(best_by_arch: dict[str, dict], game: str):
    """Print recommended hyperparameters."""

    print("\n" + "="*60)
    print(f"HYPERPARAMETER TUNING RESULTS - {game.upper()}")
    print("="*60)

    for arch, best in best_by_arch.items():
        print(f"\n{arch.upper()}:")
        if "error" in best:
            print(f"  Error: {best['error']}")
        else:
            print(f"  Best learning_rate: {best['learning_rate']}")
            print(f"  Best weight_decay:  {best['weight_decay']}")
            print(f"  Final loss:         {best['final_loss']:.4f}")

    print("\n" + "-"*60)
    print("Recommended generate_scenarios.py updates:")
    print("-"*60)

    for arch, best in best_by_arch.items():
        if "error" not in best:
            print(f"""
# {arch.upper()} recommended settings:
"{arch}_learning_rate": {best['learning_rate']},
"{arch}_weight_decay": {best['weight_decay']},
""")


def main():
    parser = argparse.ArgumentParser(
        description="Tune hyperparameters for AlphaZero training"
    )
    parser.add_argument(
        "--game",
        type=str,
        default="connect_four",
        choices=["connect_four", "othello", "tic_tac_toe"],
        help="Game to tune for",
    )
    parser.add_argument(
        "--archs",
        type=str,
        nargs="+",
        default=["resnet", "transformer"],
        choices=["resnet", "transformer"],
        help="Architectures to tune",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tuning_outputs"),
        help="Directory for trial outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Device to train on",
    )
    parser.add_argument(
        "--lr-values",
        type=float,
        nargs="+",
        default=None,
        help="Custom learning rate values to search",
    )
    parser.add_argument(
        "--wd-values",
        type=float,
        nargs="+",
        default=None,
        help="Custom weight decay values to search",
    )

    args = parser.parse_args()

    # Override search space if custom values provided
    if args.lr_values:
        SEARCH_SPACE["learning_rate"] = args.lr_values
    if args.wd_values:
        SEARCH_SPACE["weight_decay"] = args.wd_values

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir / f"{args.game}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Tuning hyperparameters for {args.game}")
    print(f"Architectures: {args.archs}")
    print(f"Learning rates: {SEARCH_SPACE['learning_rate']}")
    print(f"Weight decays: {SEARCH_SPACE['weight_decay']}")
    print(f"Output: {output_dir}")

    total_trials = len(args.archs) * len(SEARCH_SPACE["learning_rate"]) * len(SEARCH_SPACE["weight_decay"])
    print(f"Total trials: {total_trials}")

    script_dir = Path(__file__).parent.resolve()

    # Run grid search
    results = grid_search(
        game=args.game,
        archs=args.archs,
        output_dir=output_dir,
        device=args.device,
        script_dir=script_dir,
    )

    # Analyze and print results
    best_by_arch = analyze_results(results)
    print_recommendations(best_by_arch, args.game)

    # Save final results
    save_results(results, output_dir / "tuning_results.csv")

    # Save best config as JSON
    with (output_dir / "best_hyperparams.json").open("w") as f:
        json.dump(best_by_arch, f, indent=2)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
