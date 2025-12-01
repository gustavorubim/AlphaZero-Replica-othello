"""
Single-elimination tournament runner.

Flow:
- Load scenarios from scenarios.csv and checkpoints under outputs/<scenario_id>/.
- For each trial:
    * Randomly shuffle participants.
    * Play single-elimination bracket (best-of-N per pairing with alternating starts).
    * Winner advances; repeat until one champion remains.
- Repeat trials (default 10) and aggregate champion counts and match wins.

Outputs (default under analysis/tournament_elim):
- elim_champions.csv: champion per trial
- elim_summary.csv: aggregated champion counts and match wins
"""

import argparse
import csv
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from fullpipe import Othello, ResNet, ConvNet, TransformerNet, MCTS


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


def parse_int(val, default):
    if val in (None, ""):
        return default
    try:
        return int(val)
    except ValueError:
        return default


def parse_float(val, default):
    if val in (None, ""):
        return default
    try:
        return float(val)
    except ValueError:
        return default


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

            def iter_num(p: Path):
                m = re.search(r"model_(\d+)_", p.name)
                return int(m.group(1)) if m else -1

            ckpts.sort(key=lambda p: (iter_num(p), p.stat().st_mtime), reverse=True)
            entries.append(
                ModelEntry(
                    scenario_id=scenario_id,
                    arch=row.get("arch", "resnet"),
                    num_res_blocks=parse_int(row.get("num_res_blocks"), 10),
                    num_hidden_channels=parse_int(row.get("num_hidden_channels"), 160),
                    num_transformer_layers=parse_int(row.get("num_transformer_layers"), 6),
                    num_attention_heads=parse_int(row.get("num_attention_heads"), 4),
                    checkpoint=ckpts[0],
                    eval_num_searches=parse_int(row.get("eval_num_searches") or row.get("num_searches"), 120),
                    eval_temperature=parse_float(row.get("eval_temperature"), 0.1),
                    eval_c_puct=parse_float(row.get("eval_c_puct") or row.get("C"), 2.5),
                )
            )
    return entries


def infer_resnet_params(sd, entry: ModelEntry):
    hidden = sd.get("startBlock.0.weight", None)
    hidden_channels = hidden.shape[0] if hidden is not None else entry.num_hidden_channels
    res_block_indices = set()
    for k in sd.keys():
        if k.startswith("backBone."):
            parts = k.split(".")
            try:
                idx = int(parts[1])
                res_block_indices.add(idx)
            except Exception:
                pass
    num_res_blocks = max(res_block_indices) + 1 if res_block_indices else entry.num_res_blocks
    return num_res_blocks, hidden_channels


def infer_transformer_params(sd, entry: ModelEntry):
    hidden = sd.get("token_embed.weight", None)
    hidden_dim = hidden.shape[0] if hidden is not None else entry.num_hidden_channels
    layer_indices = set()
    for k in sd.keys():
        if k.startswith("encoder.layers"):
            parts = k.split(".")
            try:
                layer_indices.add(int(parts[2]))
            except Exception:
                pass
    num_layers = max(layer_indices) + 1 if layer_indices else entry.num_transformer_layers
    return num_layers, hidden_dim


def build_model(game, entry: ModelEntry, device: torch.device):
    state_dict = torch.load(entry.checkpoint, map_location=device)

    def make_model(e: ModelEntry):
        if e.arch == "transformer":
            return TransformerNet(
                game,
                e.num_hidden_channels,
                e.num_transformer_layers,
                e.num_attention_heads,
                device,
            )
        elif e.arch == "conv":
            return ConvNet(game, e.num_hidden_channels, device)
        else:
            return ResNet(game, e.num_res_blocks, e.num_hidden_channels, device)

    model = make_model(entry)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        if entry.arch == "transformer":
            inferred_layers, inferred_hidden = infer_transformer_params(state_dict, entry)
            entry.num_transformer_layers = inferred_layers
            entry.num_hidden_channels = inferred_hidden
        elif entry.arch == "resnet":
            inferred_blocks, inferred_hidden = infer_resnet_params(state_dict, entry)
            entry.num_res_blocks = inferred_blocks
            entry.num_hidden_channels = inferred_hidden
        elif entry.arch == "conv":
            w = state_dict.get("features.0.weight", None)
            entry.num_hidden_channels = w.shape[0] if w is not None else entry.num_hidden_channels
        model = make_model(entry)
        model.load_state_dict(state_dict)

    model.eval()
    return model


class Agent:
    def select_action(self, state, player):
        raise NotImplementedError


class MCTSAgent(Agent):
    def __init__(self, game, entry: ModelEntry, model):
        eval_args = {
            "C": entry.eval_c_puct,
            "num_searches": entry.eval_num_searches,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "temperature": entry.eval_temperature,
            "use_amp": False,
        }
        self.mcts = MCTS(game, eval_args, model)
        self.game = game
        self.model = model

    def select_action(self, state, player):
        neutral_state = self.game.change_perspective(state, player)
        action_probs = self.mcts.search(neutral_state)
        action = int(np.argmax(action_probs))
        return action


def play_game(game, agent_a: Agent, agent_b: Agent) -> int:
    """
    Plays one game. Returns 1 if A wins, -1 if B wins, 0 if draw.
    """
    state = game.get_initial_state()
    player = 1
    while True:
        action = agent_a.select_action(state, player) if player == 1 else agent_b.select_action(state, player)
        state = game.get_next_state(state, action, player)
        value, is_terminal = game.get_value_and_terminated(state, action, player)
        if is_terminal:
            return 1 if value > 0 else (-1 if value < 0 else 0)
        player = game.get_opponent(player)


def play_match(game, agent_a: Agent, agent_b: Agent, games_per_pair: int) -> int:
    """
    Plays best-of-N (games_per_pair). Returns 1 if A wins majority, -1 if B, 0 if tie.
    Alternate starters each game.
    """
    a_wins = b_wins = 0
    for g in range(games_per_pair):
        if g % 2 == 0:
            outcome = play_game(game, agent_a, agent_b)
        else:
            outcome = -play_game(game, agent_b, agent_a)
        if outcome > 0:
            a_wins += 1
        elif outcome < 0:
            b_wins += 1
    if a_wins > b_wins:
        return 1
    if b_wins > a_wins:
        return -1
    return 0


def run_single_elim(entries: List[ModelEntry], args, device) -> Tuple[str, Dict[str, int]]:
    game = Othello()
    models = {e.scenario_id: build_model(game, e, device) for e in entries}
    agents = {e.scenario_id: MCTSAgent(game, e, models[e.scenario_id]) for e in entries}
    match_wins: Dict[str, int] = {e.scenario_id: 0 for e in entries}

    bracket = [e.scenario_id for e in entries]
    random.shuffle(bracket)
    while len(bracket) > 1:
        next_round = []
        if len(bracket) % 2 == 1:
            bye = bracket.pop()
            next_round.append(bye)
        for i in range(0, len(bracket), 2):
            a_id = bracket[i]
            b_id = bracket[i + 1]
            outcome = play_match(game, agents[a_id], agents[b_id], args.games_per_pair)
            if outcome == 0:
                winner = random.choice([a_id, b_id])
            else:
                winner = a_id if outcome > 0 else b_id
            match_wins[winner] += 1
            next_round.append(winner)
        bracket = next_round
    champion = bracket[0]
    match_wins[champion] += 1
    return champion, match_wins


def main():
    parser = argparse.ArgumentParser(description="Repeated single-elimination tournaments.")
    parser.add_argument("--csv", type=Path, default=Path("scenarios.csv"), help="Scenario CSV file")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Outputs root containing scenarios")
    parser.add_argument("--results-dir", type=Path, default=Path("analysis/tournament_elim"), help="Where to save results")
    parser.add_argument("--games-per-pair", type=int, default=2, help="Games per matchup (best-of-N, alternating starters)")
    parser.add_argument("--trials", type=int, default=10, help="Number of independent single-elim tournaments to run")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device for eval")
    args = parser.parse_args()

    entries = load_scenarios(args.csv, args.outputs_dir)
    if len(entries) < 2:
        print("Need at least two checkpoints to run a tournament.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)

    champion_counts: Dict[str, int] = {e.scenario_id: 0 for e in entries}
    match_win_counts: Dict[str, int] = {e.scenario_id: 0 for e in entries}
    champion_log: List[Dict[str, str]] = []

    for t in range(args.trials):
        champion, wins = run_single_elim(entries, args, device)
        champion_counts[champion] += 1
        for sid, w in wins.items():
            match_win_counts[sid] += w
        champion_log.append({"trial": t + 1, "champion": champion})
        print(f"Trial {t+1}: champion={champion}")

    out_dir = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "elim_champions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trial", "champion"])
        writer.writeheader()
        writer.writerows(champion_log)

    with (out_dir / "elim_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario_id", "champion_count", "match_wins"])
        for sid in sorted(champion_counts.keys()):
            writer.writerow([sid, champion_counts[sid], match_win_counts[sid]])

    print(f"Saved elimination results to {out_dir}")


if __name__ == "__main__":
    main()
