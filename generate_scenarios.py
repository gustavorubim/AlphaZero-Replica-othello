"""
Utility script to generate a CSV of training/eval scenarios.

Goal: cover a range of network sizes (ResNet and Transformer) and MCTS search budgets
to study the trade-off between model capacity, search, and training budget.
"""

import csv
from pathlib import Path


def main():
    output_path = Path("scenarios.csv")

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
        "early_stop_patience": 10,
        "early_stop_metric": "train_loss",
        "early_stop_min_delta": 0.001,
        "early_stop_after": 10,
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
    # search_budgets = [16, 64, 256]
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

    # Base already uses async + max batching; no separate async-only variants needed.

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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} scenarios to {output_path}")

    #reoder the csv by the search budged and resave the csv
    with output_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        sorted_rows = sorted(reader, key=lambda x: (int(x["num_searches"]), x["scenario_id"]))

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
