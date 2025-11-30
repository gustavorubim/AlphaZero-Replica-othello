"""
Tournament runner: pits trained models against each other and computes Elo.

Assumptions:
- Scenarios are defined in scenarios.csv and checkpoints live under outputs/<scenario_id>/.
- Uses the latest model_*.pt per scenario.
- Evaluation uses a fixed MCTS budget, no Dirichlet noise, and low temperature for fairness.
"""

import argparse
import csv
import glob
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from fullpipe import (
    Othello,
    ResNet,
    ConvNet,
    TransformerNet,
    MCTS,
)


@dataclass
class ModelEntry:
    scenario_id: str
    arch: str
    num_res_blocks: int
    num_hidden_channels: int
    num_transformer_layers: int
    num_attention_heads: int
    checkpoint: Path
    eval_num_searches: int
    eval_temperature: float
    eval_c_puct: float


def load_scenarios(csv_path: Path, outputs_root: Path) -> List[ModelEntry]:
    entries: List[ModelEntry] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario_id = row["scenario_id"]
            scenario_dir = outputs_root / scenario_id
            ckpts = sorted(scenario_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not ckpts:
                print(f"[skip] No checkpoints for {scenario_id}")
                continue
            # Prefer highest iteration number if present
            def iter_num(p: Path):
                m = re.search(r"model_(\d+)_", p.name)
                return int(m.group(1)) if m else -1
            ckpts.sort(key=lambda p: (iter_num(p), p.stat().st_mtime), reverse=True)
            entries.append(
                ModelEntry(
                    scenario_id=scenario_id,
                    arch=row.get("arch", "resnet"),
                    num_res_blocks=int(row.get("num_res_blocks", 10)),
                    num_hidden_channels=int(row.get("num_hidden_channels", 160)),
                    num_transformer_layers=int(row.get("num_transformer_layers", 6)),
                    num_attention_heads=int(row.get("num_attention_heads", 4)),
                    checkpoint=ckpts[0],
                    eval_num_searches=int(row.get("eval_num_searches") or row.get("num_searches", 120)),
                    eval_temperature=float(row.get("eval_temperature") or 0.1),
                    eval_c_puct=float(row.get("eval_c_puct") or row.get("C") or 2.5),
                )
            )
    return entries


def build_model(game, entry: ModelEntry, device: torch.device):
    if entry.arch == "transformer":
        model = TransformerNet(
            game,
            entry.num_hidden_channels,
            entry.num_transformer_layers,
            entry.num_attention_heads,
            device,
        )
    elif entry.arch == "conv":
        model = ConvNet(game, entry.num_hidden_channels, device)
    else:
        model = ResNet(game, entry.num_res_blocks, entry.num_hidden_channels, device)
    state_dict = torch.load(entry.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def play_game(game, mcts_a: MCTS, mcts_b: MCTS) -> int:
    """
    Plays one game. Returns 1 if A wins, -1 if B wins, 0 if draw.
    """
    state = game.get_initial_state()
    player = 1
    while True:
        neutral_state = game.change_perspective(state, player)
        action_probs = mcts_a.search(neutral_state) if player == 1 else mcts_b.search(neutral_state)
        action = int(np.argmax(action_probs))
        state = game.get_next_state(state, action, player)
        value, is_terminal = game.get_value_and_terminated(state, action, player)
        if is_terminal:
            return 1 if value > 0 else (-1 if value < 0 else 0)
        player = game.get_opponent(player)


def update_elo(elo_a: float, elo_b: float, result: float, k: float = 32.0) -> Tuple[float, float]:
    """Elo update for a single game. result=1 A win, 0.5 draw, 0 B win."""
    exp_a = 1.0 / (1.0 + math.pow(10, (elo_b - elo_a) / 400))
    exp_b = 1.0 - exp_a
    new_a = elo_a + k * (result - exp_a)
    new_b = elo_b + k * ((1 - result) - exp_b)
    return new_a, new_b


def run_tournament(entries: List[ModelEntry], args) -> Tuple[List[Dict[str, str]], Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    game = Othello()

    models = {e.scenario_id: build_model(game, e, device) for e in entries}
    mcts_wrappers = {}
    for e in entries:
        eval_args = {
            "C": e.eval_c_puct if e.eval_c_puct is not None else args.c_puct,
            "num_searches": e.eval_num_searches if e.eval_num_searches is not None else args.num_searches,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "temperature": e.eval_temperature if e.eval_temperature is not None else args.temperature,
            "use_amp": False,
        }
        mcts_wrappers[e.scenario_id] = MCTS(game, eval_args, models[e.scenario_id])

    elo: Dict[str, float] = {e.scenario_id: args.elo_start for e in entries}
    results: List[Dict[str, str]] = []

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a_id = entries[i].scenario_id
            b_id = entries[j].scenario_id
            a_mcts = mcts_wrappers[a_id]
            b_mcts = mcts_wrappers[b_id]

            a_wins = b_wins = draws = 0
            for g in range(args.games_per_pair):
                # Alternate starting player
                if g % 2 == 0:
                    outcome = play_game(game, a_mcts, b_mcts)
                else:
                    outcome = -play_game(game, b_mcts, a_mcts)

                if outcome > 0:
                    a_wins += 1
                elif outcome < 0:
                    b_wins += 1
                else:
                    draws += 1

                # Elo update per game
                result = 1.0 if outcome > 0 else 0.5 if outcome == 0 else 0.0
                elo[a_id], elo[b_id] = update_elo(elo[a_id], elo[b_id], result, k=args.elo_k)

            results.append(
                {
                    "a": a_id,
                    "b": b_id,
                    "a_wins": a_wins,
                    "b_wins": b_wins,
                    "draws": draws,
                    "games": a_wins + b_wins + draws,
                }
            )
            print(f"{a_id} vs {b_id}: {a_wins}-{b_wins}-{draws} | Elo: {elo[a_id]:.1f} / {elo[b_id]:.1f}")

    return results, elo


def save_results(results: List[Dict[str, str]], elo: Dict[str, float], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "tournament_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["a", "b", "a_wins", "b_wins", "draws", "games"])
        writer.writeheader()
        writer.writerows(results)
    with (out_dir / "elo_leaderboard.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario_id", "elo"])
        for sid, score in sorted(elo.items(), key=lambda kv: kv[1], reverse=True):
            writer.writerow([sid, f"{score:.1f}"])
    print(f"Saved results to {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run a tournament between scenario checkpoints and compute Elo.")
    parser.add_argument("--csv", type=Path, default=Path("scenarios.csv"), help="Scenario CSV file")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Outputs root containing scenarios")
    parser.add_argument("--results-dir", type=Path, default=Path("analysis/tournament"), help="Where to save results")
    parser.add_argument("--games-per-pair", type=int, default=4, help="Games per matchup (alternate starters)")
    parser.add_argument("--num-searches", type=int, default=120, help="MCTS searches per move during eval")
    parser.add_argument("--temperature", type=float, default=0.1, help="Softmax temperature for action selection")
    parser.add_argument("--c-puct", type=float, default=2.5, dest="c_puct", help="UCB exploration constant")
    parser.add_argument("--elo-start", type=float, default=1000.0, help="Initial Elo for all models")
    parser.add_argument("--elo-k", type=float, default=32.0, help="Elo K-factor")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device for eval")
    return parser.parse_args()


def main():
    args = parse_args()
    entries = load_scenarios(args.csv, args.outputs_dir)
    if len(entries) < 2:
        print("Need at least two checkpoints to run a tournament.")
        return
    results, elo = run_tournament(entries, args)
    save_results(results, elo, args.results_dir)


if __name__ == "__main__":
    main()
