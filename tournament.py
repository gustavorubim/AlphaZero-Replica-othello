"""
Tournament runner: pits trained models and baselines against each other, computes Elo,
and logs per-game stats for calibration and entropy analysis.

Assumptions:
- Scenarios are defined in scenarios.csv and checkpoints live under outputs/<scenario_id>/.
- Uses the latest model_*.pt per scenario.
- Evaluation uses per-scenario eval settings (eval_num_searches/C/temperature) if present,
  otherwise falls back to CLI defaults.
"""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

from fullpipe import (
    Othello,
    ConnectFour,
    ResNet,
    ConvNet,
    TransformerNet,
    MCTS,
    MCTSNumbaParallel,
    NUMBA_AVAILABLE,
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
    is_baseline: bool = False


def load_scenarios(csv_path: Path, outputs_root: Path) -> List[ModelEntry]:
    entries: List[ModelEntry] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
                    num_res_blocks=_to_int(row.get("num_res_blocks"), 10),
                    num_hidden_channels=_to_int(row.get("num_hidden_channels"), 160),
                    num_transformer_layers=_to_int(row.get("num_transformer_layers"), 6),
                    num_attention_heads=_to_int(row.get("num_attention_heads"), 4),
                    checkpoint=ckpts[0],
                    eval_num_searches=_to_int(row.get("eval_num_searches") or row.get("num_searches"), 120),
                    eval_temperature=_to_float(row.get("eval_temperature"), 0.1),
                    eval_c_puct=_to_float(row.get("eval_c_puct") or row.get("C"), 2.5),
                    is_baseline=False,
                )
            )
    return entries


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda":
        if not torch.cuda.is_available():
            print("[warn] CUDA requested but not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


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
                    idx = int(parts[1])
                    res_block_indices.add(idx)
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
        # heads hard to infer; fall back to entry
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
        elif e.arch == "conv":
            return ConvNet(game, e.num_hidden_channels, device)
        else:
            return ResNet(game, e.num_res_blocks, e.num_hidden_channels, device)

    model = make_model(entry)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # Retry with inferred shapes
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


class Agent:
    def select_action(self, state, player):
        raise NotImplementedError


class MCTSAgent(Agent):
    def __init__(self, game, model_entry: ModelEntry, model, device, mcts_backend: str = "auto", numba_threads: int = 0, use_amp: bool = False):
        eval_args = {
            "C": model_entry.eval_c_puct,
            "num_searches": model_entry.eval_num_searches,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "temperature": model_entry.eval_temperature,
            "use_amp": bool(use_amp),
            "mcts_backend": str(mcts_backend).lower(),
            "numba_threads": int(numba_threads),
        }
        backend = str(eval_args.get("mcts_backend", "python")).lower()
        if backend in ("auto", "numba") and NUMBA_AVAILABLE and isinstance(game, (Othello, ConnectFour)):
            self.mcts = MCTSNumbaParallel(game, eval_args, model)
        else:
            self.mcts = MCTS(game, eval_args, model)
        self.game = game
        self.device = device
        self.model = model

    def select_action(self, state, player):
        neutral_state = self.game.change_perspective(state, player)
        if hasattr(self.mcts, "search_probs"):
            action_probs = self.mcts.search_probs(neutral_state[np.newaxis, :, :].astype(np.int8, copy=False))[0]
        else:
            action_probs = self.mcts.search(neutral_state)
        entropy = -np.sum(action_probs * np.log(action_probs + 1e-12))
        action = int(np.argmax(action_probs))
        return action, action_probs, entropy


class RandomAgent(Agent):
    def __init__(self, game):
        self.game = game

    def select_action(self, state, player):
        canonical_state = self.game.change_perspective(state, player)
        valid = self.game.get_valid_moves(canonical_state)
        probs = valid.astype(np.float64)
        probs /= probs.sum()
        action = int(np.random.choice(len(valid), p=probs))
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        return action, probs, entropy


class GreedyMobilityAgent(Agent):
    """Pick the move that maximizes next-player mobility (num valid moves)."""

    def __init__(self, game):
        self.game = game

    def select_action(self, state, player):
        canonical_state = self.game.change_perspective(state, player)
        valid = self.game.get_valid_moves(canonical_state)
        actions = np.nonzero(valid)[0]
        if len(actions) == 0:
            return self.game.pass_action if hasattr(self.game, "pass_action") else 0, valid, 0.0
        best = actions[0]
        best_score = -1
        for a in actions:
            next_state = self.game.get_next_state(state.copy(), a, player)
            next_state = self.game.change_perspective(next_state, self.game.get_opponent(player))
            score = np.sum(self.game.get_valid_moves(next_state))
            if score > best_score:
                best_score = score
                best = a
        probs = np.zeros_like(valid, dtype=np.float64)
        probs[best] = 1.0
        return best, probs, 0.0


class MinimaxAgent(Agent):
    """Minimax agent with alpha-beta pruning and game-specific heuristics."""

    def __init__(self, game, depth=3):
        self.game = game
        self.depth = depth
        self._is_othello = repr(game) == "Othello"
        self._is_connect_four = repr(game) == "ConnectFour"

    def evaluate(self, state):
        if self._is_othello:
            return self._evaluate_othello(state)
        elif self._is_connect_four:
            return self._evaluate_connect_four(state)
        else:
            # Generic fallback: just count pieces
            return float(np.sum(state == 1) - np.sum(state == -1))

    def _evaluate_othello(self, state):
        """Othello heuristic: mobility + corners + disc count."""
        my_moves = int(np.sum(self.game.get_valid_moves(state)))
        opp_state = self.game.change_perspective(state.copy(), -1)
        opp_moves = int(np.sum(self.game.get_valid_moves(opp_state)))
        mobility = my_moves - opp_moves

        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        my_corners = 0
        opp_corners = 0
        board = state
        for r, c in corners:
            if board[r, c] == 1:
                my_corners += 1
            elif board[r, c] == -1:
                opp_corners += 1
        corner_score = my_corners - opp_corners

        my_discs = int(np.sum(board == 1))
        opp_discs = int(np.sum(board == -1))
        disc_score = my_discs - opp_discs

        return 10.0 * mobility + 100.0 * corner_score + 1.0 * disc_score

    def _evaluate_connect_four(self, state):
        """Connect Four heuristic: center control + threats + connectivity."""
        score = 0.0
        rows, cols = state.shape

        # 1. Center column control (columns 2,3,4 are strategic for 7-column board)
        center_cols = [cols // 2 - 1, cols // 2, cols // 2 + 1]  # [2, 3, 4]
        for col in center_cols:
            weight = 3.0 if col == cols // 2 else 2.0  # Middle column most valuable
            for row in range(rows):
                if state[row, col] == 1:
                    score += weight
                elif state[row, col] == -1:
                    score -= weight

        # 2. Threat detection (3-in-a-row with playable empty spot)
        my_threats = self._count_connect_four_threats(state, 1)
        opp_threats = self._count_connect_four_threats(state, -1)
        score += 50.0 * my_threats
        score -= 50.0 * opp_threats

        # 3. Connected pairs (2-in-a-row patterns)
        my_pairs = self._count_connected_pairs(state, 1)
        opp_pairs = self._count_connected_pairs(state, -1)
        score += 5.0 * my_pairs
        score -= 5.0 * opp_pairs

        # 4. Connected triples without immediate win (potential)
        my_triples = self._count_connected_triples(state, 1)
        opp_triples = self._count_connected_triples(state, -1)
        score += 20.0 * my_triples
        score -= 20.0 * opp_triples

        return score

    def _count_connect_four_threats(self, state, player):
        """Count 3-in-a-row with playable empty spot that can become 4."""
        threats = 0
        rows, cols = state.shape
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for r in range(rows):
            for c in range(cols):
                for dr, dc in directions:
                    threats += self._check_threat_pattern(state, r, c, dr, dc, player)
        return threats

    def _check_threat_pattern(self, state, r, c, dr, dc, player):
        """Check for threatening patterns (3 player pieces + 1 playable empty)."""
        rows, cols = state.shape
        pieces = []
        positions = []

        # Collect 4 positions in this direction
        for i in range(4):
            nr, nc = r + i * dr, c + i * dc
            if 0 <= nr < rows and 0 <= nc < cols:
                pieces.append(state[nr, nc])
                positions.append((nr, nc))
            else:
                return 0  # Out of bounds

        # Check for pattern: exactly 3 player pieces and 1 empty
        if pieces.count(player) == 3 and pieces.count(0) == 1:
            empty_idx = pieces.index(0)
            empty_r, empty_c = positions[empty_idx]
            # Check if empty spot is playable (bottom row or has piece below)
            if empty_r == rows - 1 or state[empty_r + 1, empty_c] != 0:
                return 1
        return 0

    def _count_connected_pairs(self, state, player):
        """Count 2-in-a-row patterns."""
        pairs = 0
        rows, cols = state.shape
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for r in range(rows):
            for c in range(cols):
                if state[r, c] == player:
                    for dr, dc in directions:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and state[nr, nc] == player:
                            pairs += 1
        return pairs // 2  # Avoid double counting

    def _count_connected_triples(self, state, player):
        """Count 3-in-a-row patterns (not necessarily winning threats)."""
        triples = 0
        rows, cols = state.shape
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for r in range(rows):
            for c in range(cols):
                if state[r, c] == player:
                    for dr, dc in directions:
                        count = 1
                        for i in range(1, 3):
                            nr, nc = r + i * dr, c + i * dc
                            if 0 <= nr < rows and 0 <= nc < cols and state[nr, nc] == player:
                                count += 1
                            else:
                                break
                        if count >= 3:
                            triples += 1
        return triples // 3  # Avoid triple counting

    def negamax(self, state, depth, alpha, beta, last_action=None):
        # Check terminal state - need last action for Connect Four
        if last_action is not None:
            term_value, terminated = self.game.get_value_and_terminated(state, last_action, 1)
            if terminated:
                return float(term_value) * 10000.0, None

        if depth == 0:
            return float(self.evaluate(state)), None

        valid = self.game.get_valid_moves(state)
        actions = np.nonzero(valid)[0]
        if len(actions) == 0:
            # No valid moves - check if game over
            if self._is_connect_four:
                # For Connect Four, no valid moves means draw (board full)
                return 0.0, None
            return float(self.evaluate(state)), None

        max_val = -float("inf")
        best_action = int(actions[0])
        np.random.shuffle(actions)

        for action in actions:
            next_state = self.game.get_next_state(state.copy(), int(action), 1)
            next_state_canonical = self.game.change_perspective(next_state, -1)
            val, _ = self.negamax(next_state_canonical, depth - 1, -beta, -alpha, int(action))
            val = -val
            if val > max_val:
                max_val = val
                best_action = int(action)
            alpha = max(alpha, val)
            if alpha >= beta:
                break

        return max_val, best_action

    def select_action(self, state, player):
        canonical_state = self.game.change_perspective(state, player)
        _, action = self.negamax(canonical_state, self.depth, -float("inf"), float("inf"), None)
        if action is None:
            valid = self.game.get_valid_moves(canonical_state)
            actions = np.nonzero(valid)[0]
            action = int(actions[0]) if len(actions) else int(getattr(self.game, "pass_action", 0))
        valid = self.game.get_valid_moves(canonical_state)
        probs = np.zeros_like(valid, dtype=np.float64)
        probs[int(action)] = 1.0
        return int(action), probs, 0.0


def make_baseline_entries() -> List[ModelEntry]:
    dummy_ckpt = Path("baseline")
    baselines = [
        ("baseline_random", "baseline_random"),
        ("baseline_greedy", "baseline_greedy"),
        ("baseline_minimax", "baseline_minimax"),
    ]
    entries: List[ModelEntry] = []
    for sid, arch in baselines:
        entries.append(
            ModelEntry(
                scenario_id=sid,
                arch=arch,
                num_res_blocks=0,
                num_hidden_channels=0,
                num_transformer_layers=0,
                num_attention_heads=0,
                checkpoint=dummy_ckpt,
                eval_num_searches=0,
                eval_temperature=0.0,
                eval_c_puct=0.0,
                is_baseline=True,
            )
        )
    return entries


def play_game(game, agent_a: Agent, agent_b: Agent, model_a=None) -> Tuple[int, List[float], Optional[float]]:
    """
    Plays one game. Returns (outcome, entropies_per_ply, predicted_win_prob)
    outcome: 1 if A wins, -1 if B wins, 0 if draw
    predicted_win_prob: model A's predicted win prob from initial state (if model_a provided)
    """
    state = game.get_initial_state()
    player = 1
    entropies: List[float] = []
    pred_win_prob = None
    if model_a is not None:
        with torch.no_grad():
            encoded = torch.tensor(game.get_encoded_state(state), dtype=torch.float32, device=model_a.device).unsqueeze(0)
            _, value = model_a(encoded)
            pred_win_prob = float((value.item() + 1) / 2)
    while True:
        canonical_state = game.change_perspective(state, player) if hasattr(game, "change_perspective") else state
        valid = game.get_valid_moves(canonical_state)
        if player == 1:
            action, probs, entropy = agent_a.select_action(state, player)
        else:
            action, probs, entropy = agent_b.select_action(state, player)
        if int(valid[action]) == 0:
            # Keep tournaments running, but surface potential bugs loudly.
            print(f"[warn] Illegal move {action} (player={player}); sampling a legal move instead.")
            legal_actions = np.nonzero(valid)[0]
            action = int(np.random.choice(legal_actions)) if legal_actions.size else int(getattr(game, "pass_action", 0))
            probs = np.zeros_like(valid, dtype=np.float64)
            probs[action] = 1.0
            entropy = 0.0
        entropies.append(float(entropy))
        state = self_game_next_state(game, state, action, player)
        value, is_terminal = game.get_value_and_terminated(state, action, player)
        if is_terminal:
            return (1 if value > 0 else (-1 if value < 0 else 0)), entropies, pred_win_prob
        player = game.get_opponent(player)


def self_game_next_state(game, state, action, player):
    """Helper to keep get_next_state logic in one place."""
    return game.get_next_state(state, action, player)


def update_elo(elo_a: float, elo_b: float, result: float, k: float = 32.0) -> Tuple[float, float]:
    """Elo update for a single game. result=1 A win, 0.5 draw, 0 B win."""
    exp_a = 1.0 / (1.0 + math.pow(10, (elo_b - elo_a) / 400))
    exp_b = 1.0 - exp_a
    new_a = elo_a + k * (result - exp_a)
    new_b = elo_b + k * ((1 - result) - exp_b)
    return new_a, new_b


def run_tournament(entries: List[ModelEntry], args) -> Tuple[List[Dict[str, str]], Dict[str, float], List[Dict[str, float]], Dict[int, Dict[str, float]]]:
    device = resolve_device(args.device)
    # Select game based on --game argument
    if args.game == "connect_four":
        game = ConnectFour()
    else:
        game = Othello()
    print(f"Running tournament for {game}")

    models = {e.scenario_id: build_model(game, e, device) for e in entries if not e.is_baseline}
    agents: Dict[str, Agent] = {}
    for e in entries:
        if e.is_baseline:
            if e.arch == "baseline_random":
                agents[e.scenario_id] = RandomAgent(game)
            elif e.arch == "baseline_greedy":
                agents[e.scenario_id] = GreedyMobilityAgent(game)
            elif e.arch == "baseline_minimax":
                agents[e.scenario_id] = MinimaxAgent(game, depth=2) # Depth 2 is fast enough for baseline
        else:
            agents[e.scenario_id] = MCTSAgent(
                game,
                e,
                models[e.scenario_id],
                device,
                mcts_backend=args.mcts_backend,
                numba_threads=args.numba_threads,
                use_amp=args.use_amp,
            )

    elo: Dict[str, float] = {e.scenario_id: args.elo_start for e in entries}
    results: List[Dict[str, str]] = []
    game_rows: List[Dict[str, float]] = []
    entropy_agg: Dict[int, Dict[str, float]] = {}  # ply -> {'sum': , 'count': }

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a_id = entries[i].scenario_id
            b_id = entries[j].scenario_id
            agent_a = agents[a_id]
            agent_b = agents[b_id]
            model_a = models.get(a_id)
            model_b = models.get(b_id)

            a_wins = b_wins = draws = 0
            for g in range(args.games_per_pair):
                if g % 2 == 0:
                    outcome, entropies, pred_wp = play_game(game, agent_a, agent_b, model_a)
                    starter = a_id
                else:
                    o, entropies, pred_wp = play_game(game, agent_b, agent_a, model_b)
                    outcome = -o
                    starter = b_id

                if outcome > 0:
                    a_wins += 1
                elif outcome < 0:
                    b_wins += 1
                else:
                    draws += 1

                result = 1.0 if outcome > 0 else 0.5 if outcome == 0 else 0.0
                elo[a_id], elo[b_id] = update_elo(elo[a_id], elo[b_id], result, k=args.elo_k)

                game_rows.append(
                    {
                        "a": a_id,
                        "b": b_id,
                        "starter": starter,
                        "outcome_for_a": outcome,
                        "pred_win_prob_starter": pred_wp if pred_wp is not None else "",
                        "moves": len(entropies),
                    }
                )

                for idx, ent in enumerate(entropies):
                    agg = entropy_agg.setdefault(idx, {"sum": 0.0, "count": 0})
                    agg["sum"] += ent
                    agg["count"] += 1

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

    return results, elo, game_rows, entropy_agg


def save_results(results: List[Dict[str, str]], elo: Dict[str, float], game_rows: List[Dict[str, float]], entropy_agg: Dict[int, Dict[str, float]], out_dir: Path):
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

    with (out_dir / "game_results.csv").open("w", newline="") as f:
        fieldnames = ["a", "b", "starter", "outcome_for_a", "pred_win_prob_starter", "moves"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(game_rows)

    with (out_dir / "entropy_by_ply.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ply", "avg_entropy", "count"])
        for ply, agg in sorted(entropy_agg.items()):
            avg = agg["sum"] / agg["count"] if agg["count"] > 0 else ""
            writer.writerow([ply, avg, agg["count"]])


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
    parser.add_argument("--mcts-backend", type=str, default="auto", choices=["auto", "python", "numba"], help="MCTS backend for eval")
    parser.add_argument("--numba-threads", type=int, default=0, help="Numba thread count (0=default)")
    parser.add_argument("--use-amp", action="store_true", help="Enable autocast AMP for eval on cuda/mps")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (0 = no seeding)")
    parser.add_argument("--include-baselines", action="store_true", help="Include built-in baseline agents")
    parser.add_argument("--search-presets", type=str, help="Comma-separated eval_num_searches presets to clone scenarios")
    parser.add_argument("--game", type=str, default="othello", choices=["othello", "connect_four"], help="Game to run tournament for")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.seed:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    entries = load_scenarios(args.csv, args.outputs_dir)
    if args.include_baselines:
        entries.extend(make_baseline_entries())
    if args.search_presets:
        presets = [int(x) for x in args.search_presets.split(",") if x.strip()]
        cloned: List[ModelEntry] = []
        for e in entries:
            if e.is_baseline:
                continue
            for p in presets:
                clone = ModelEntry(
                    scenario_id=f"{e.scenario_id}_s{p}",
                    arch=e.arch,
                    num_res_blocks=e.num_res_blocks,
                    num_hidden_channels=e.num_hidden_channels,
                    num_transformer_layers=e.num_transformer_layers,
                    num_attention_heads=e.num_attention_heads,
                    checkpoint=e.checkpoint,
                    eval_num_searches=p,
                    eval_temperature=e.eval_temperature,
                    eval_c_puct=e.eval_c_puct,
                    is_baseline=False,
                )
                cloned.append(clone)
        entries.extend(cloned)
    if len(entries) < 2:
        print("Need at least two checkpoints to run a tournament.")
        return
    results, elo, game_rows, entropy_agg = run_tournament(entries, args)
    save_results(results, elo, game_rows, entropy_agg, args.results_dir)


if __name__ == "__main__":
    main()
