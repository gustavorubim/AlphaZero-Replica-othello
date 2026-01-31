"""
Utility script to generate a CSV of training/eval scenarios.

Goal: cover a range of network sizes (ResNet and Transformer) and MCTS search budgets
to study the trade-off between model capacity, search, and training budget.

Supports both Othello and Connect Four games.
"""

import argparse
import csv
from pathlib import Path


FIELDNAMES = [
    "scenario_id",
    "game",
    "arch",
    "num_iterations",
    "num_selfplay_iterations",
    "num_parallel_games",
    "batch_size",
    "num_searches",
    "num_res_blocks",
    "num_hidden_channels",
    "num_transformer_layers",
    "num_attention_heads",
    "learning_rate",
    "weight_decay",
    "use_amp",
    "use_compile",
    "cudnn_benchmark",
    "mcts_backend",
    "numba_threads",
    "mcts_async",
    "mcts_max_batch_size",
    "arena_games",
    "early_stop_patience",
    "early_stop_metric",
    "early_stop_min_delta",
    "early_stop_after",
    "memory_size",
    "data_loader_workers",
    "eval_num_searches",
    "eval_temperature",
    "eval_c_puct",
]


def generate_othello_scenarios():
    """Generate Othello scenarios for ablation study."""
    base = {
        "game": "othello",
        "num_iterations": 100,
        "num_selfplay_iterations": 1024,
        # Tuned on RTX 4070 after MCTS CPU optimizations: 256 parallel games was best
        # for self-play moves/sec in our sweep (see tune_performance.py output).
        "num_parallel_games": 256,
        "learning_rate": 0.001,
        "weight_decay": 0.0002,
        "use_amp": True,
        # Enable torch.compile for faster forward/backward when supported by your setup.
        "use_compile": False,
        # Enable cudnn.benchmark to select faster convolution kernels for fixed input sizes (CUDA only).
        "cudnn_benchmark": True,
        # New, faster backend for Othello: compiled Numba tree search.
        "mcts_backend": "numba",
        # Use available CPU cores for Numba-parallel sections (tune per machine).
        "numba_threads": 24,
        # Async batching improves throughput at high parallelism
        "mcts_async": True,
        "arena_games": 0,
        # Early stopping (set patience=0 to disable)
        "early_stop_patience": 5,
        "early_stop_metric": "train_loss",
        "early_stop_min_delta": 0.001,
        "early_stop_after": 5,
        "memory_size": 500000,
        "data_loader_workers": 1,
        "eval_temperature": 0.1,
        "eval_c_puct": 2.5,
    }

    arch_configs = [
        # ResNets
        # Training batch size tuned on RTX 4070: 512 is best for ResNet-medium
        {"name": "res_small", "arch": "resnet", "num_res_blocks": 6, "num_hidden_channels": 96, "batch_size": 512},
        {"name": "res_medium", "arch": "resnet", "num_res_blocks": 10, "num_hidden_channels": 160, "batch_size": 512},
        # Keep smaller batch for largest net to reduce OOM risk
        {"name": "res_large", "arch": "resnet", "num_res_blocks": 12, "num_hidden_channels": 192, "batch_size": 320},
        # Transformers
        {"name": "tr_small", "arch": "transformer", "num_transformer_layers": 4, "num_attention_heads": 4, "num_hidden_channels": 128, "batch_size": 512},
        {"name": "tr_medium", "arch": "transformer", "num_transformer_layers": 6, "num_attention_heads": 4, "num_hidden_channels": 192, "batch_size": 384},
        {"name": "tr_large", "arch": "transformer", "num_transformer_layers": 8, "num_attention_heads": 4, "num_hidden_channels": 224, "batch_size": 320},
    ]

    # Core search budgets to sweep (small, medium, high)
    search_budgets = [2, 16, 128]

    rows = []
    # Primary sweep: arch x search
    for arch_cfg in arch_configs:
        for s_budget in search_budgets:
            cfg = base.copy()
            cfg.update(arch_cfg)
            cfg["num_searches"] = s_budget
            cfg["eval_num_searches"] = s_budget
            cfg["mcts_max_batch_size"] = cfg.get("num_parallel_games", base["num_parallel_games"])
            cfg["scenario_id"] = f"{arch_cfg['name']}_s{s_budget}"
            cfg.setdefault("num_res_blocks", 0)
            cfg.setdefault("num_hidden_channels", 0)
            cfg.setdefault("num_transformer_layers", 0)
            cfg.setdefault("num_attention_heads", 0)
            cfg.pop("name", None)
            rows.append(cfg)

    # Longer training variant: medium Transformer with more iterations/self-play
    long_cfg = base.copy()
    long_cfg.update({
        "arch": "transformer",
        "num_transformer_layers": 6,
        "num_attention_heads": 4,
        "num_hidden_channels": 192,
        "batch_size": 384,
        "num_res_blocks": 0,
        "num_searches": 120,
        "eval_num_searches": 120,
        "num_iterations": 5,
        "num_selfplay_iterations": 768,
        "scenario_id": "tr_medium_longtrain_s120",
        "mcts_max_batch_size": base["num_parallel_games"],
    })
    rows.append(long_cfg)

    # Longer training variant: medium ResNet equivalent
    long_res_cfg = base.copy()
    long_res_cfg.update({
        "arch": "resnet",
        "num_res_blocks": 10,
        "num_hidden_channels": 160,
        "batch_size": 384,
        "num_transformer_layers": 0,
        "num_attention_heads": 0,
        "num_searches": 120,
        "eval_num_searches": 120,
        "num_iterations": 105,
        "num_selfplay_iterations": 768,
        "scenario_id": "res_medium_longtrain_s120",
        "mcts_max_batch_size": base["num_parallel_games"],
    })
    rows.append(long_res_cfg)

    return rows


def generate_connect_four_scenarios():
    """
    Generate Connect Four scenarios for ablation study.

    Key differences from Othello:
    - Smaller board (6x7 vs 8x8) - allows smaller networks
    - Smaller action space (7 vs 65) - higher search budgets beneficial
    - Shorter games (~25 moves vs ~50) - less memory needed
    - Numba MCTS backend now supported for Connect Four

    Hyperparameters tuned via tune_hyperparams.py:
    - ResNet: lr=0.001, weight_decay=0.001
    - Transformer: lr=0.001, weight_decay=0.0001
    """
    # Architecture-specific hyperparameters (tuned via tune_hyperparams.py)
    TUNED_HYPERPARAMS = {
        "resnet": {"learning_rate": 0.001, "weight_decay": 0.0001},
        "transformer": {"learning_rate": 0.003, "weight_decay": 0.0001},
    }

    base = {
        "game": "connect_four",
        "num_iterations": 100,  # Extended training for better convergence
        "num_selfplay_iterations": 512,  # Fewer games per iteration
        "num_parallel_games": 128,  # Smaller batch for 6x7 board
        "use_amp": True,
        "use_compile": False,
        "cudnn_benchmark": True,
        "mcts_backend": "numba",  # Numba backend now works for Connect Four
        "numba_threads": 24,
        "mcts_async": True,
        "arena_games": 0,
        "early_stop_patience": 5,
        "early_stop_metric": "train_loss",
        "early_stop_min_delta": 0.001,
        "early_stop_after": 5,
        "memory_size": 300000,  # Smaller (shorter games)
        "data_loader_workers": 1,
        "eval_temperature": 0.1,
        "eval_c_puct": 2.0,  # Slightly lower C for smaller action space
    }

    # Smaller networks appropriate for 6x7 board (ordered by size: tiny -> large)
    arch_configs = [
        # Tiny models (fastest)
        {"name": "c4_res_tiny", "arch": "resnet", "num_res_blocks": 4, "num_hidden_channels": 64, "batch_size": 512},
        {"name": "c4_tr_tiny", "arch": "transformer", "num_transformer_layers": 2, "num_attention_heads": 4, "num_hidden_channels": 64, "batch_size": 512},
        # Small models
        {"name": "c4_res_small", "arch": "resnet", "num_res_blocks": 6, "num_hidden_channels": 96, "batch_size": 512},
        {"name": "c4_tr_small", "arch": "transformer", "num_transformer_layers": 3, "num_attention_heads": 4, "num_hidden_channels": 96, "batch_size": 512},
        # Medium models
        {"name": "c4_res_medium", "arch": "resnet", "num_res_blocks": 8, "num_hidden_channels": 128, "batch_size": 384},
        {"name": "c4_tr_medium", "arch": "transformer", "num_transformer_layers": 4, "num_attention_heads": 4, "num_hidden_channels": 128, "batch_size": 384},
        # Large models (slowest)
        {"name": "c4_res_large", "arch": "resnet", "num_res_blocks": 10, "num_hidden_channels": 160, "batch_size": 320},
    ]

    # Higher search budgets than Othello (smaller action space makes deeper search more effective)
    search_budgets = [2, 8, 16, 32, 128, 256]

    rows = []
    # Primary sweep: arch x search
    for arch_cfg in arch_configs:
        for s_budget in search_budgets:
            cfg = base.copy()
            cfg.update(arch_cfg)
            # Apply architecture-specific tuned hyperparameters
            cfg.update(TUNED_HYPERPARAMS[arch_cfg["arch"]])
            cfg["num_searches"] = s_budget
            cfg["eval_num_searches"] = s_budget
            cfg["mcts_max_batch_size"] = cfg.get("num_parallel_games", base["num_parallel_games"])
            cfg["scenario_id"] = f"{arch_cfg['name']}_s{s_budget}"
            cfg.setdefault("num_res_blocks", 0)
            cfg.setdefault("num_hidden_channels", 0)
            cfg.setdefault("num_transformer_layers", 0)
            cfg.setdefault("num_attention_heads", 0)
            cfg.pop("name", None)
            rows.append(cfg)

    # Long training variant: medium ResNet with high search
    long_cfg = base.copy()
    long_cfg.update(TUNED_HYPERPARAMS["resnet"])
    long_cfg.update({
        "arch": "resnet",
        "num_res_blocks": 8,
        "num_hidden_channels": 128,
        "batch_size": 384,
        "num_transformer_layers": 0,
        "num_attention_heads": 0,
        "num_searches": 256,
        "eval_num_searches": 256,
        "num_iterations": 150,  # Extended training
        "num_selfplay_iterations": 768,
        "scenario_id": "c4_res_medium_longtrain_s256",
        "mcts_max_batch_size": base["num_parallel_games"],
    })
    rows.append(long_cfg)

    # High search variant: medium Transformer
    high_search_cfg = base.copy()
    high_search_cfg.update(TUNED_HYPERPARAMS["transformer"])
    high_search_cfg.update({
        "arch": "transformer",
        "num_transformer_layers": 4,
        "num_attention_heads": 4,
        "num_hidden_channels": 128,
        "batch_size": 384,
        "num_res_blocks": 0,
        "num_searches": 512,  # Very high search for ablation
        "eval_num_searches": 512,
        "scenario_id": "c4_tr_medium_highsearch_s512",
        "mcts_max_batch_size": base["num_parallel_games"],
    })
    rows.append(high_search_cfg)

    return rows


def estimate_runtime(row: dict) -> float:
    """
    Estimate relative runtime for a scenario.

    Factors: model size, search budget, iterations, self-play games.
    Returns a score where higher = slower.
    """
    # Model complexity: blocks/layers * channels^2 (channels dominate compute)
    if row.get("arch") == "transformer":
        layers = int(row.get("num_transformer_layers", 0))
        channels = int(row.get("num_hidden_channels", 0))
        model_size = layers * (channels ** 2)
    else:  # resnet
        blocks = int(row.get("num_res_blocks", 0))
        channels = int(row.get("num_hidden_channels", 0))
        model_size = blocks * (channels ** 2)

    # Search budget affects self-play time significantly
    num_searches = int(row.get("num_searches", 1))

    # Training iterations and self-play games
    num_iterations = int(row.get("num_iterations", 1))
    num_selfplay = int(row.get("num_selfplay_iterations", 1))

    # Combined runtime estimate
    return model_size * num_searches * num_iterations * num_selfplay


def write_scenarios(output_path: Path, rows: list, sort_by_runtime: bool = True):
    """Write scenarios to CSV file, optionally sorted by estimated runtime (fastest first)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} scenarios to {output_path}")

    # Reorder by estimated runtime if requested (fastest first)
    if sort_by_runtime:
        with output_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            sorted_rows = sorted(reader, key=lambda x: (estimate_runtime(x), x["scenario_id"]))

        with output_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for row in sorted_rows:
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Generate training scenario CSV files.")
    parser.add_argument("--game", type=str, default="all",
                        choices=["othello", "connect_four", "all"],
                        help="Which game(s) to generate scenarios for")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Directory to write scenario files")
    args = parser.parse_args()

    if args.game == "othello":
        rows = generate_othello_scenarios()
        write_scenarios(args.output_dir / "scenarios.csv", rows)
    elif args.game == "connect_four":
        rows = generate_connect_four_scenarios()
        write_scenarios(args.output_dir / "scenarios_connect_four.csv", rows)
    else:
        # Generate both
        othello_rows = generate_othello_scenarios()
        connect_four_rows = generate_connect_four_scenarios()

        # Write separate files
        write_scenarios(args.output_dir / "scenarios_othello.csv", othello_rows)
        write_scenarios(args.output_dir / "scenarios_connect_four.csv", connect_four_rows)

        # Also write combined file
        combined_rows = othello_rows + connect_four_rows
        write_scenarios(args.output_dir / "scenarios.csv", combined_rows)

        print(f"\nGenerated {len(othello_rows)} Othello scenarios")
        print(f"Generated {len(connect_four_rows)} Connect Four scenarios")
        print(f"Total: {len(combined_rows)} scenarios")


if __name__ == "__main__":
    main()
