"""
Utility script to generate a CSV of training scenarios.

Each row corresponds to a set of CLI arguments for fullpipe.py.
Customize the candidate lists below to widen or narrow the sweep.
"""

import csv
from itertools import product
from pathlib import Path


def main():
    output_path = Path("scenarios.csv")

    # Baseline: conservative, medium-size config (Othello)
    baseline = {
        "game": "othello",
        "arch": "resnet",
        "num_iterations": 3,
        "num_selfplay_iterations": 512,
        "num_parallel_games": 64,
        "batch_size": 384,
        "num_searches": 120,
        "num_res_blocks": 10,
        "num_hidden_channels": 160,
        "num_transformer_layers": 6,
        "num_attention_heads": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0002,
        "use_amp": True,
        "use_compile": False,
        "mcts_async": False,
        "mcts_max_batch_size": 64,
        "arena_games": 0,
        "memory_size": 200000,
        "data_loader_workers": 2,
    }

    # Targeted variations: architecture, search budget, and self-play volume
    variations = [
        # Architecture ablations (same budget)
        {"arch": "conv"},
        {"arch": "transformer", "num_transformer_layers": 6, "num_attention_heads": 4},

        # Search budget sweeps
        {"num_searches": 96},
        {"num_searches": 160},
        {"num_searches": 256},

        # Self-play volume
        {"num_selfplay_iterations": 256},
        {"num_selfplay_iterations": 1024},

        # Async MCTS toggle
        {"mcts_async": True, "num_parallel_games": 96, "mcts_max_batch_size": 96},
    ]

    fieldnames = [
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
        "mcts_async",
        "mcts_max_batch_size",
        "arena_games",
        "memory_size",
        "data_loader_workers",
    ]

    rows = []
    scenario_idx = 0
    for delta in variations:
        scenario_idx += 1
        cfg = baseline.copy()
        cfg.update(delta)
        cfg["scenario_id"] = f"scenario_{scenario_idx}"
        # Default mcts_max_batch_size if provided in delta
        if "mcts_max_batch_size" not in cfg:
            cfg["mcts_max_batch_size"] = cfg.get("num_parallel_games", baseline["num_parallel_games"])
        rows.append(cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} scenarios to {output_path}")


if __name__ == "__main__":
    main()
