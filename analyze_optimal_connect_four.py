"""
Analyze Connect Four models against perfect play (optimal solver).

Outputs:
- summary.csv: aggregate move/value accuracy and results vs optimal opponent.
- per_position.csv (optional): per-position diagnostics.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import multiprocessing as mp

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fullpipe import ConnectFour, ResNet, ConvNet, TransformerNet, MCTS
from connect_four_solver import ConnectFourSolver, board_to_bitboards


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


def _to_int(val, default):
    if val in (None, ""):
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _to_float(val, default):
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
                m = None
                try:
                    import re
                    m = re.search(r"model_(\d+)_", p.name)
                except Exception:
                    m = None
                return int(m.group(1)) if m else -1

            ckpts.sort(key=lambda p: (iter_num(p), p.stat().st_mtime), reverse=True)
            entries.append(
                ModelEntry(
                    scenario_id=scenario_id,
                    arch=row.get("arch", "resnet"),
                    num_res_blocks=_to_int(row.get("num_res_blocks"), 10),
                    num_hidden_channels=_to_int(row.get("num_hidden_channels"), 160),
                    num_transformer_layers=_to_int(row.get("num_transformer_layers"), 6),
                    num_attention_heads=_to_int(row.get("num_attention_heads"), 4),
                    checkpoint=ckpts[0],
                    eval_num_searches=_to_int(row.get("eval_num_searches") or row.get("num_searches"), 120),
                    eval_temperature=_to_float(row.get("eval_temperature"), 0.1),
                    eval_c_puct=_to_float(row.get("eval_c_puct") or row.get("C"), 2.5),
                )
            )
    return entries


def build_model(game, entry: ModelEntry, device: torch.device):
    state_dict = torch.load(entry.checkpoint, map_location=device)

    def infer_resnet_params(sd):
        hidden = sd.get("startBlock.0.weight", None)
        hidden_channels = hidden.shape[0] if hidden is not None else entry.num_hidden_channels
        res_block_indices = set()
        for k in sd.keys():
            if k.startswith("backBone."):
                parts = k.split(".")
                try:
                    res_block_indices.add(int(parts[1]))
                except Exception:
                    pass
        num_res_blocks = max(res_block_indices) + 1 if res_block_indices else entry.num_res_blocks
        return num_res_blocks, hidden_channels

    def infer_transformer_params(sd):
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

    def make_model(e: ModelEntry):
        if e.arch == "transformer":
            return TransformerNet(
                game,
                e.num_hidden_channels,
                e.num_transformer_layers,
                e.num_attention_heads,
                device,
            )
        if e.arch == "conv":
            return ConvNet(game, e.num_hidden_channels, device)
        return ResNet(game, e.num_res_blocks, e.num_hidden_channels, device)

    model = make_model(entry)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        if entry.arch == "transformer":
            inferred_layers, inferred_hidden = infer_transformer_params(state_dict)
            entry.num_transformer_layers = inferred_layers
            entry.num_hidden_channels = inferred_hidden
        elif entry.arch == "resnet":
            inferred_blocks, inferred_hidden = infer_resnet_params(state_dict)
            entry.num_res_blocks = inferred_blocks
            entry.num_hidden_channels = inferred_hidden
        elif entry.arch == "conv":
            w = state_dict.get("features.0.weight", None)
            entry.num_hidden_channels = w.shape[0] if w is not None else entry.num_hidden_channels
        model = make_model(entry)
        model.load_state_dict(state_dict)

    model.eval()
    return model


def mask_and_normalize(probs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    masked = probs * valid
    total = masked.sum()
    if total <= 0:
        legal = np.nonzero(valid)[0]
        if legal.size == 0:
            return masked
        masked = np.zeros_like(masked)
        masked[legal] = 1.0 / legal.size
        return masked
    return masked / total


def sample_positions(game: ConnectFour, num_positions: int, min_ply: int, max_ply: int, seed: int) -> List[Tuple[np.ndarray, int, int]]:
    rng = np.random.default_rng(seed if seed != 0 else None)
    positions: List[Tuple[np.ndarray, int, int]] = []
    min_ply = max(0, min_ply)
    max_ply = min(42, max_ply)
    attempts = 0
    max_attempts = max(100, num_positions * 30)
    while len(positions) < num_positions and attempts < max_attempts:
        attempts += 1
        state = game.get_initial_state()
        player = 1
        ply_target = int(rng.integers(min_ply, max_ply + 1))
        terminal = False
        for _ in range(ply_target):
            valid = np.nonzero(game.get_valid_moves(state))[0]
            if valid.size == 0:
                terminal = True
                break
            action = int(rng.choice(valid))
            state = game.get_next_state(state, action, player)
            value, terminal = game.get_value_and_terminated(state, action, player)
            if terminal:
                break
            player = game.get_opponent(player)
        if not terminal:
            positions.append((state.copy(), player, ply_target))
    if len(positions) < num_positions:
        print(f"[warn] Only collected {len(positions)} positions (requested {num_positions}).")
    return positions


def board_to_string(state: np.ndarray) -> str:
    rows = []
    for r in range(state.shape[0]):
        row = []
        for c in range(state.shape[1]):
            val = int(state[r, c])
            if val == 1:
                row.append("1")
            elif val == -1:
                row.append("2")
            else:
                row.append("0")
        rows.append("".join(row))
    return "/".join(rows)


def model_policy_and_value(game: ConnectFour, model, state: np.ndarray, player: int) -> Tuple[np.ndarray, float]:
    neutral = game.change_perspective(state, player)
    with torch.no_grad():
        encoded = torch.tensor(game.get_encoded_state(neutral), dtype=torch.float32, device=model.device).unsqueeze(0)
        policy_logits, value = model(encoded)
    policy_probs = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
    valid = game.get_valid_moves(state)
    policy_probs = mask_and_normalize(policy_probs, valid)
    return policy_probs, float(value.item())


def model_policy_and_value_batch(
    game: ConnectFour,
    model,
    states: List[np.ndarray],
    players: List[int],
) -> Tuple[List[np.ndarray], List[float]]:
    neutral_states = [game.change_perspective(s, p) for s, p in zip(states, players)]
    encoded = np.stack([game.get_encoded_state(s) for s in neutral_states]).astype(np.float32, copy=False)
    with torch.no_grad():
        tensor = torch.tensor(encoded, device=model.device)
        policy_logits, values = model(tensor)
    policy_probs = torch.softmax(policy_logits, dim=1).cpu().numpy()
    values = values.squeeze(1).cpu().numpy()

    probs_list: List[np.ndarray] = []
    for idx, state in enumerate(states):
        valid = game.get_valid_moves(state)
        probs_list.append(mask_and_normalize(policy_probs[idx], valid))
    return probs_list, values.tolist()


def select_model_move(
    game: ConnectFour,
    model,
    state: np.ndarray,
    player: int,
    move_source: str,
    mcts: MCTS | None,
) -> Tuple[int, np.ndarray, float]:
    policy_probs, value = model_policy_and_value(game, model, state, player)
    if move_source == "mcts":
        neutral = game.change_perspective(state, player)
        action_probs = mcts.search(neutral) if mcts is not None else policy_probs
        move = int(np.argmax(action_probs))
        return move, action_probs, value
    move = int(np.argmax(policy_probs))
    return move, policy_probs, value


def play_vs_optimal(
    game: ConnectFour,
    model,
    solver: ConnectFourSolver,
    move_source: str,
    mcts: MCTS | None,
    start_positions: List[Tuple[np.ndarray, int, int]],
) -> Tuple[int, int, int]:
    wins = draws = losses = 0
    for g, (state, player, _ply) in enumerate(start_positions):
        state = state.copy()
        model_player = player
        while True:
            if player == model_player:
                move, _, _ = select_model_move(game, model, state, player, move_source, mcts)
            else:
                move, _ = solver.choose_optimal_move(state, player)
                if move < 0:
                    draws += 1
                    break
            state = game.get_next_state(state, move, player)
            value, terminal = game.get_value_and_terminated(state, move, player)
            if terminal:
                if value == 0:
                    draws += 1
                elif player == model_player:
                    wins += 1
                else:
                    losses += 1
                break
            player = game.get_opponent(player)
    return wins, draws, losses


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Connect Four models vs optimal play.")
    parser.add_argument("--csv", type=Path, default=None, help="Scenario CSV file (default: scenarios_connect_four.csv)")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Outputs root containing scenarios")
    parser.add_argument("--results-dir", type=Path, default=Path("analysis/optimal_connect_four"), help="Where to save results")
    parser.add_argument("--positions", type=int, default=200, help="Number of sampled positions for move/value analysis")
    parser.add_argument("--min-ply", type=int, default=8, help="Minimum ply depth for sampled positions")
    parser.add_argument("--max-ply", type=int, default=30, help="Maximum ply depth for sampled positions")
    parser.add_argument("--move-source", type=str, default="policy", choices=["policy", "mcts"], help="Use policy head or MCTS to pick moves")
    parser.add_argument("--games-vs-opt", type=int, default=20, help="Games vs optimal opponent from sampled starts")
    parser.add_argument("--vs-opt-start-min-ply", type=int, default=8, help="Min ply for vs-opt starting positions (0 = from start)")
    parser.add_argument("--vs-opt-start-max-ply", type=int, default=12, help="Max ply for vs-opt starting positions")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device for eval")
    parser.add_argument("--mcts-searches", type=int, default=0, help="Override eval_num_searches for MCTS (0 = use scenario)")
    parser.add_argument("--c-puct", type=float, default=0.0, help="Override eval_c_puct for MCTS (0 = use scenario)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Override eval_temperature for MCTS (0 = use scenario)")
    parser.add_argument("--use-amp", action="store_true", help="Enable autocast AMP for eval on cuda/mps")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (0 = random)")
    parser.add_argument("--write-per-position", action="store_true", help="Write per-position diagnostics CSV")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for policy/value inference")
    parser.add_argument("--solver-workers", type=int, default=0, help="Parallel solver workers (0 = auto, 1 = off)")
    return parser.parse_args()


_SOLVER = None


def _init_solver():
    global _SOLVER
    _SOLVER = ConnectFourSolver()


def _solver_task(args):
    state, player, move, need_best_moves = args
    solver = _SOLVER if _SOLVER is not None else ConnectFourSolver()
    position, mask = board_to_bitboards(state, player)
    optimal_value = solver.solve_value(position, mask)
    chosen_value = solver.move_value(position, mask, move)
    if chosen_value is None:
        chosen_value = -1
    best_moves: List[int] = []
    if need_best_moves:
        result = solver.solve_state(state, player)
        best_moves = result.best_moves
    return optimal_value, chosen_value, best_moves


def write_plots(summary_rows: List[Dict[str, str]], per_position_rows: List[Dict[str, str]], out_dir: Path) -> None:
    if not summary_rows:
        return

    labels = [row["scenario_id"] for row in summary_rows]
    top1 = np.array([float(row["top1_acc"]) for row in summary_rows])
    value_mae = np.array([float(row["value_mae"]) for row in summary_rows])
    avg_regret = np.array([float(row["avg_regret"]) for row in summary_rows])
    vs_opt = np.array([float(row["vs_opt_score"]) for row in summary_rows])
    wins = np.array([float(row["vs_opt_wins"]) for row in summary_rows])
    draws = np.array([float(row["vs_opt_draws"]) for row in summary_rows])
    losses = np.array([float(row["vs_opt_losses"]) for row in summary_rows])
    total_games = wins + draws + losses

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(x, top1, color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Top-1 optimal move accuracy")
    ax.set_title("Move optimality by model")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_move_accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(x, avg_regret, color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Average regret")
    ax.set_title("Average regret vs optimal")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_avg_regret.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(x, value_mae, color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Value MAE")
    ax.set_title("Value head error vs optimal")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_value_mae.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(x, vs_opt, color="#B279A2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Score vs optimal")
    ax.set_title("Outcome score vs optimal")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_vs_opt_score.png", dpi=150)
    plt.close(fig)

    if np.any(total_games > 0):
        win_rate = np.divide(wins, total_games, out=np.zeros_like(wins), where=total_games > 0)
        draw_rate = np.divide(draws, total_games, out=np.zeros_like(draws), where=total_games > 0)
        loss_rate = np.divide(losses, total_games, out=np.zeros_like(losses), where=total_games > 0)
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
        ax.bar(x, win_rate, color="#4C78A8", label="win")
        ax.bar(x, draw_rate, bottom=win_rate, color="#9C755F", label="draw")
        ax.bar(x, loss_rate, bottom=win_rate + draw_rate, color="#E45756", label="loss")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Rate")
        ax.set_title("W/D/L vs optimal")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "plot_vs_opt_wdl.png", dpi=150)
        plt.close(fig)

    if per_position_rows:
        regrets = np.array([float(r["regret"]) for r in per_position_rows])
        value_err = np.array([abs(float(r["model_value"]) - float(r["optimal_value"])) for r in per_position_rows])

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(regrets, bins=30, color="#F58518", alpha=0.8)
        ax.set_title("Regret distribution (per-position)")
        ax.set_xlabel("Regret")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(out_dir / "plot_regret_hist.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(value_err, bins=30, color="#54A24B", alpha=0.8)
        ax.set_title("Value error distribution (per-position)")
        ax.set_xlabel("|value - optimal|")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(out_dir / "plot_value_error_hist.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(top1, vs_opt, color="#4C78A8")
    for i, label in enumerate(labels):
        ax.annotate(label, (top1[i], vs_opt[i]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Top-1 optimal move accuracy")
    ax.set_ylabel("Score vs optimal")
    ax.set_title("Move accuracy vs outcome score")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_accuracy_vs_score.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    game = ConnectFour()

    if args.csv is None:
        default_csv = Path("scenarios_connect_four.csv")
        args.csv = default_csv if default_csv.exists() else Path("scenarios.csv")

    if args.seed:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    entries = load_scenarios(args.csv, args.outputs_dir)
    if len(entries) < 1:
        print("No checkpoints found. Check --csv and --outputs-dir.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    positions = sample_positions(game, args.positions, args.min_ply, args.max_ply, args.seed)

    if args.games_vs_opt > 0 and args.vs_opt_start_min_ply <= 2:
        print("[warn] vs-opt starts near the opening can be slow with the Python solver.")

    solver = ConnectFourSolver()
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, str]] = []
    per_position_rows: List[Dict[str, str]] = []

    for entry in entries:
        print(f"Evaluating {entry.scenario_id} ({entry.checkpoint.name})...")
        model = build_model(game, entry, device)
        eval_num_searches = entry.eval_num_searches if args.mcts_searches <= 0 else args.mcts_searches
        eval_c_puct = entry.eval_c_puct if args.c_puct <= 0 else args.c_puct
        eval_temp = entry.eval_temperature if args.temperature <= 0 else args.temperature

        mcts = None
        if args.move_source == "mcts":
            eval_args = {
                "C": eval_c_puct,
                "num_searches": eval_num_searches,
                "dirichlet_epsilon": 0.0,
                "dirichlet_alpha": 0.3,
                "temperature": eval_temp,
                "use_amp": bool(args.use_amp),
            }
            mcts = MCTS(game, eval_args, model)

        correct_moves = 0
        regret_sum = 0.0
        value_mae_sum = 0.0
        value_sign_correct = 0
        evaluated = 0

        states = [s for s, _p, _ply in positions]
        players = [p for _s, p, _ply in positions]
        plys = [ply for _s, _p, ply in positions]

        move_probs_list: List[np.ndarray] = []
        model_values_list: List[float] = []
        moves_list: List[int] = []

        if args.move_source == "policy":
            batch_size = max(1, int(args.batch_size))
            for start in range(0, len(states), batch_size):
                chunk_states = states[start:start + batch_size]
                chunk_players = players[start:start + batch_size]
                probs, values = model_policy_and_value_batch(game, model, chunk_states, chunk_players)
                for idx, probs_i in enumerate(probs):
                    move = int(np.argmax(probs_i))
                    move_probs_list.append(probs_i)
                    model_values_list.append(float(values[idx]))
                    moves_list.append(move)
        else:
            for state, player in zip(states, players):
                move, move_probs, model_value = select_model_move(game, model, state, player, args.move_source, mcts)
                move_probs_list.append(move_probs)
                model_values_list.append(float(model_value))
                moves_list.append(move)

        need_best_moves = bool(args.write_per_position)
        tasks = [(states[i], players[i], moves_list[i], need_best_moves) for i in range(len(states))]
        solver_workers = int(args.solver_workers)
        if solver_workers == 0:
            solver_workers = max(1, (mp.cpu_count() or 2) - 1)

        if solver_workers > 1:
            with mp.Pool(processes=solver_workers, initializer=_init_solver) as pool:
                solver_results = pool.map(_solver_task, tasks)
        else:
            solver_results = [_solver_task(t) for t in tasks]

        for idx, (optimal_value, chosen_value, best_moves) in enumerate(solver_results):
            move_probs = move_probs_list[idx]
            model_value = model_values_list[idx]
            regret = float(optimal_value - chosen_value)

            correct_moves += 1 if chosen_value == optimal_value else 0
            regret_sum += regret
            value_mae_sum += abs(model_value - optimal_value)
            if (optimal_value == 0 and abs(model_value) < 0.2) or (optimal_value > 0 and model_value > 0) or (optimal_value < 0 and model_value < 0):
                value_sign_correct += 1

            evaluated += 1

            if args.write_per_position:
                optimal_prob = float(move_probs[best_moves].sum()) if best_moves else 0.0
                per_position_rows.append(
                    {
                        "scenario_id": entry.scenario_id,
                        "position_id": str(idx),
                        "ply": str(plys[idx]),
                        "player": str(players[idx]),
                        "optimal_value": str(optimal_value),
                        "model_value": f"{model_value:.4f}",
                        "model_move": str(moves_list[idx]),
                        "model_move_value": str(chosen_value),
                        "model_move_optimal": "1" if chosen_value == optimal_value else "0",
                        "optimal_moves": "|".join(str(m) for m in best_moves),
                        "optimal_prob": f"{optimal_prob:.4f}",
                        "regret": f"{regret:.4f}",
                        "board": board_to_string(states[idx]),
                    }
                )

        if evaluated == 0:
            print(f"[warn] No evaluable positions for {entry.scenario_id}")
            continue

        top1_acc = correct_moves / evaluated
        avg_regret = regret_sum / evaluated
        value_mae = value_mae_sum / evaluated
        value_sign_acc = value_sign_correct / evaluated

        if args.games_vs_opt > 0:
            start_min = min(args.vs_opt_start_min_ply, args.vs_opt_start_max_ply)
            start_max = max(args.vs_opt_start_min_ply, args.vs_opt_start_max_ply)
            start_positions = sample_positions(
                game,
                args.games_vs_opt,
                start_min,
                start_max,
                args.seed + 1 if args.seed else 0,
            )
        else:
            start_positions = []

        wins, draws, losses = play_vs_optimal(
            game,
            model,
            solver,
            args.move_source,
            mcts,
            start_positions,
        )
        total_games = wins + draws + losses
        score = (wins + 0.5 * draws) / total_games if total_games else 0.0

        summary_rows.append(
            {
                "scenario_id": entry.scenario_id,
                "checkpoint": str(entry.checkpoint),
                "positions": str(evaluated),
                "move_source": args.move_source,
                "top1_acc": f"{top1_acc:.4f}",
                "avg_regret": f"{avg_regret:.4f}",
                "value_mae": f"{value_mae:.4f}",
                "value_sign_acc": f"{value_sign_acc:.4f}",
                "vs_opt_games": str(total_games),
                "vs_opt_wins": str(wins),
                "vs_opt_draws": str(draws),
                "vs_opt_losses": str(losses),
                "vs_opt_score": f"{score:.4f}",
            }
        )

        print(
            f"  move_top1={top1_acc:.3f} value_mae={value_mae:.3f} "
            f"vs_opt={wins}-{draws}-{losses}"
        )

    summary_path = results_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        fieldnames = [
            "scenario_id",
            "checkpoint",
            "positions",
            "move_source",
            "top1_acc",
            "avg_regret",
            "value_mae",
            "value_sign_acc",
            "vs_opt_games",
            "vs_opt_wins",
            "vs_opt_draws",
            "vs_opt_losses",
            "vs_opt_score",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    if args.write_per_position and per_position_rows:
        per_pos_path = results_dir / "per_position.csv"
        with per_pos_path.open("w", newline="") as f:
            fieldnames = list(per_position_rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_position_rows)

    write_plots(summary_rows, per_position_rows, results_dir)

    print(f"Saved results to {results_dir}")


if __name__ == "__main__":
    main()
