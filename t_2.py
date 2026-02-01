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
import os
import random
import warnings

# Suppress annoying protobuf warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import time
import os

import numpy as np
import torch

from fullpipe import Othello, ConnectFour, ResNet, ConvNet, TransformerNet, MCTS, MCTSNumbaParallel, NUMBA_AVAILABLE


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
    def __init__(self, game, entry: ModelEntry, model, mcts_backend: str = "auto", numba_threads: int = 0, use_amp: bool = False):
        eval_args = {
            "C": entry.eval_c_puct,
            "num_searches": entry.eval_num_searches,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "temperature": entry.eval_temperature,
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
        self.model = model

    def select_action(self, state, player):
        neutral_state = self.game.change_perspective(state, player)
        if hasattr(self.mcts, "search_probs"):
            action_probs = self.mcts.search_probs(neutral_state[np.newaxis, :, :].astype(np.int8, copy=False))[0]
        else:
            action_probs = self.mcts.search(neutral_state)
        action = int(np.argmax(action_probs))
        return action


class RandomAgent(Agent):
    def __init__(self, game):
        self.game = game

    def select_action(self, state, player):
        # Ensure state is from perspective of 'player' (who becomes 1)
        canonical_state = self.game.change_perspective(state, player)
        valid = self.game.get_valid_moves(canonical_state)
        probs = valid.astype(np.float64)
        probs /= probs.sum()
        action = int(np.random.choice(len(valid), p=probs))
        return action


class GreedyMobilityAgent(Agent):
    """Pick the move that maximizes next-player mobility (num valid moves)."""

    def __init__(self, game):
        self.game = game

    def select_action(self, state, player):
        # Ensure state is from perspective of 'player' (who becomes 1)
        canonical_state = self.game.change_perspective(state, player)
        valid = self.game.get_valid_moves(canonical_state)
        actions = np.nonzero(valid)[0]
        if len(actions) == 0:
            return self.game.pass_action if hasattr(self.game, "pass_action") else 0
        
        best = actions[0]
        best_score = -1
        
        # Greedy: Pick move that gives OPPONENT the most moves (or least? usually greedy maximizes own immediate gain / minimizes opponent)
        # The user's original logic maximized opponent mobility valid moves sum.
        # Let's keep it consistent, but fix perspective.
        
        for a in actions:
            # Predict next state from raw state perspective
            # But get_next_state expects raw state. 
            # We have raw state available as `state`.
            next_state_raw = self.game.get_next_state(state.copy(), a, player)
            
            # Now we want to check opponent's mobility. 
            # Opponent is -player. We need their perspective (where they act as 1).
            opp_perspective = self.game.change_perspective(next_state_raw, self.game.get_opponent(player))
            
            score = np.sum(self.game.get_valid_moves(opp_perspective))
            if score > best_score:
                best_score = score
                best = a
        return best


class MinimaxAgent(Agent):
    """Minimax agent with alpha-beta pruning and game-specific heuristics."""

    def __init__(self, game, depth=3):
        self.game = game
        self.depth = depth
        self._is_othello = repr(game) == "Othello"
        self._is_connect_four = repr(game) == "ConnectFour"

    def evaluate(self, state, player):
        if self._is_othello:
            return self._evaluate_othello(state)
        elif self._is_connect_four:
            return self._evaluate_connect_four(state)
        else:
            # Generic fallback: just count pieces
            return float(np.sum(state == 1) - np.sum(state == -1))

    def _evaluate_othello(self, state):
        """Othello heuristic: mobility + corners + disc count."""
        my_moves = np.sum(self.game.get_valid_moves(state))
        opp_state = self.game.change_perspective(state.copy(), -1)
        opp_moves = np.sum(self.game.get_valid_moves(opp_state))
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

        my_discs = np.sum(board == 1)
        opp_discs = np.sum(board == -1)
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
                return term_value * 10000.0, None

        if depth == 0:
            return self.evaluate(state, 1), None

        valid = self.game.get_valid_moves(state)
        actions = np.nonzero(valid)[0]
        if len(actions) == 0:
            # No valid moves - check if game over
            if self._is_connect_four:
                # For Connect Four, no valid moves means draw (board full)
                return 0.0, None
            return self.evaluate(state, 1), None

        max_val = -float('inf')
        best_action = actions[0]

        np.random.shuffle(actions)

        for action in actions:
            next_state = self.game.get_next_state(state.copy(), action, 1)
            next_state_canonical = self.game.change_perspective(next_state, -1)
            val, _ = self.negamax(next_state_canonical, depth - 1, -beta, -alpha, int(action))
            val = -val

            if val > max_val:
                max_val = val
                best_action = action
            alpha = max(alpha, val)
            if alpha >= beta:
                break
        return max_val, best_action

    def select_action(self, state, player):
        canonical_state = self.game.change_perspective(state, player)
        _, action = self.negamax(canonical_state, self.depth, -float('inf'), float('inf'), None)
        return action


def render_board(state, return_string=False):
    """Simple ASCII render of the Othello board."""
    # Assuming standard Othello 8x8
    rows, cols = state.shape
    lines = []
    lines.append("  " + " ".join(str(c) for c in range(cols)))
    for r in range(rows):
        line = [str(r)]
        for c in range(cols):
            val = state[r, c]
            if val == 1:
                line.append("X") # Player 1 (Black/Current)
            elif val == -1:
                line.append("O") # Player -1 (White/Opponent)
            else:
                line.append(".")
        lines.append(" ".join(line))
    
    board_str = "\n".join(lines)
    if return_string:
        return board_str
    print(board_str)
    print()


def play_game(game, agent_a: Agent, agent_b: Agent, name_a: str, name_b: str, animate: bool = False, context: str = "", history: List[str] = None) -> int:
    """
    Plays one game. Returns 1 if A wins, -1 if B wins, 0 if draw.
    """
    if history is None:
        history = []
    state = game.get_initial_state()
    player = 1
    move_count = 0
    if animate:
        os.system("cls" if os.name == "nt" else "clear")
        if history:
            print("\n".join(history))
            print("-" * 40)
        print(context)
        print(f"Start Game: {name_a} (X) vs {name_b} (O)")
        render_board(state)
        time.sleep(0.5)

    while True:
        canonical_state = game.change_perspective(state, player) if hasattr(game, "change_perspective") else state
        valid = game.get_valid_moves(canonical_state)
        action = agent_a.select_action(state, player) if player == 1 else agent_b.select_action(state, player)
        if int(valid[action]) == 0:
            msg = f"[warn] Illegal move {action} by {(name_a if player == 1 else name_b)} (player={player}); sampling a legal move instead."
            print(msg)
            if history is not None:
                history.append(msg)
            legal_actions = np.nonzero(valid)[0]
            action = int(np.random.choice(legal_actions)) if legal_actions.size else int(getattr(game, "pass_action", 0))
        state = game.get_next_state(state, action, player)
        move_count += 1
        
        if animate:
            os.system("cls" if os.name == "nt" else "clear")
            if history:
                print("\n".join(history))
                print("-" * 40)
            print(context)
            print(f"Move {move_count}, Player {player} ({'X' if player==1 else 'O'})")
            render_board(state)
            time.sleep(0.2)
        elif move_count % 10 == 0:
            print(f"    Move {move_count}...", end="\r")
        value, is_terminal = game.get_value_and_terminated(state, action, player)
        if is_terminal:
            winner_name = name_a if value == 1 else (name_b if value == -1 else "Draw")
            msg = f"    Game finished in {move_count} moves. Winner: {winner_name}"
            if animate:
                print(msg)
                if history is not None:
                    final_board = render_board(state, return_string=True)
                    history.append(f"Final Board (Winner: {winner_name}):")
                    history.append(final_board)
                time.sleep(2.0)
            else:
                print(msg)
            return 1 if value > 0 else (-1 if value < 0 else 0)
        
        if move_count > 200:
            msg = f"    Game terminated due to max moves ({move_count})."
            print(msg)
            if animate:
                time.sleep(2.0)
            return 0
            
        player = game.get_opponent(player)


def play_match(game, agent_a: Agent, agent_b: Agent, name_a: str, name_b: str, games_per_pair: int, animate: bool = False, context: str = "", history: List[str] = None) -> int:
    """
    Plays best-of-N (games_per_pair). Returns 1 if A wins majority, -1 if B, 0 if tie.
    Alternate starters each game.
    """
    a_wins = b_wins = 0
    for g in range(games_per_pair):
        game_ctx = f"{context} | Game {g+1}/{games_per_pair}"
        if g % 2 == 0:
            outcome = play_game(game, agent_a, agent_b, name_a, name_b, animate, context=game_ctx, history=history)
        else:
            # When swapping, agent_b becomes A (X) and agent_a becomes B (O)
            outcome = -play_game(game, agent_b, agent_a, name_b, name_a, animate, context=game_ctx, history=history)
        if outcome > 0:
            a_wins += 1
        elif outcome < 0:
            b_wins += 1
            
    result_msg = f"  Match {games_per_pair} games: {a_wins}-{b_wins} ({name_a} wins-{name_b} wins)"
    print(result_msg)
    if history is not None:
        history.append(result_msg)
        
    if a_wins > b_wins:
        return 1
    if b_wins > a_wins:
        return -1
    return 0


def visualize_round(bracket: List[str], round_idx: int) -> str:
    """Generates an ASCII tree visualization of the current round's pairings."""
    tree_lines = [f"Round {round_idx} Bracket:"]
    
    # Handle pairs
    pair_count = len(bracket) // 2
    for i in range(pair_count):
        match_num = i + 1
        p1 = bracket[2 * i]
        p2 = bracket[2 * i + 1]
        tree_lines.append(f" ├── Match {match_num}")
        tree_lines.append(f" │    ├── {p1}")
        tree_lines.append(f" │    └── {p2}")
        
    # Handle bye
    if len(bracket) % 2 == 1:
        bye_player = bracket[-1]
        tree_lines.append(f" └── Bye")
        tree_lines.append(f"      └── {bye_player}")
        
    return "\n".join(tree_lines)

    return 0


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
def run_single_elim(entries: List[ModelEntry], args, device) -> Tuple[str, Dict[str, int]]:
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
                agents[e.scenario_id] = MinimaxAgent(game, depth=2)
        else:
            agents[e.scenario_id] = MCTSAgent(
                game,
                e,
                models[e.scenario_id],
                mcts_backend=args.mcts_backend,
                numba_threads=args.numba_threads,
                use_amp=args.use_amp,
            )
    match_wins: Dict[str, int] = {e.scenario_id: 0 for e in entries}

    bracket = [e.scenario_id for e in entries]
    random.shuffle(bracket)
    round_idx = 1
    history: List[str] = []
    
    # Initial bracket visualization
    tree_viz = visualize_round(bracket, round_idx)
    print(tree_viz)
    history.append(tree_viz)
    history.append("-" * 40)
    
    while len(bracket) > 1:
        msg = f"Round {round_idx}: {len(bracket)} participants"
        print(msg)
        history.append(msg)
        
        next_round = []
        if len(bracket) % 2 == 1:
            bye = bracket.pop()
            next_round.append(bye)
        for i in range(0, len(bracket), 2):
            a_id = bracket[i]
            b_id = bracket[i + 1]
            match_desc = f"Round {round_idx} | {a_id} vs {b_id}"
            
            msg = f" Playing {a_id} vs {b_id}..."
            print(msg)
            history.append(msg)
            
            outcome = play_match(game, agents[a_id], agents[b_id], a_id, b_id, args.games_per_pair, args.animate, context=match_desc, history=history)
            if outcome == 0:
                winner = random.choice([a_id, b_id])
            else:
                winner = a_id if outcome > 0 else b_id
            match_wins[winner] += 1
            next_round.append(winner)
        bracket = next_round
        round_idx += 1
        
        # Visualize next round bracket if there is one
        if len(bracket) > 1:
            tree_viz = visualize_round(bracket, round_idx)
            print(tree_viz)
            history.append(tree_viz)
            history.append("-" * 40)
        
        # Visualize next round bracket if there is one
        if len(bracket) > 1:
            tree_viz = visualize_round(bracket, round_idx)
            print(tree_viz)
            history.append(tree_viz)
            history.append("-" * 40)
            
    champion = bracket[0]
    match_wins[champion] += 1
    
    msg = f"Champion: {champion}"
    print(msg)
    history.append(msg)
    
    return champion, match_wins


def main():
    parser = argparse.ArgumentParser(description="Repeated single-elimination tournaments.")
    parser.add_argument("--csv", type=Path, default=Path("scenarios.csv"), help="Scenario CSV file")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Outputs root containing scenarios")
    parser.add_argument("--results-dir", type=Path, default=Path("analysis/tournament_elim"), help="Where to save results")
    parser.add_argument("--games-per-pair", type=int, default=1, help="Games per matchup (best-of-N, alternating starters)")
    parser.add_argument("--trials", type=int, default=1, help="Number of independent single-elim tournaments to run")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device for eval")
    parser.add_argument("--include-baselines", action="store_true", help="Include built-in baseline agents")
    parser.add_argument("--animate", action="store_true", help="Visualize the games in terminal")
    parser.add_argument("--mcts-backend", type=str, default="numba", choices=["auto", "python", "numba"], help="MCTS backend for eval")
    parser.add_argument("--numba-threads", type=int, default=24, help="Numba thread count (0=default)")
    parser.add_argument("--use-amp", action="store_true", help="Enable autocast AMP for eval on cuda/mps")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (0 = no seeding)")
    parser.add_argument("--game", type=str, default="othello", choices=["othello", "connect_four"], help="Game to run tournament for")
    args = parser.parse_args()

    if args.seed:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    entries = load_scenarios(args.csv, args.outputs_dir)
    if args.include_baselines:
        entries.extend(make_baseline_entries())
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
