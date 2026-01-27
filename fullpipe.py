# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS & SETUP
# ═══════════════════════════════════════════════════════════════════════════════

import copy
import os
import warnings

# Suppress annoying protobuf warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math
import logging
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from collections import deque

from torch.utils.data import DataLoader, Dataset

# Try to import tqdm for progress bars
try:
    from tqdm import trange
except ImportError:
    def trange(*args, **kwargs):
        return range(*args)

# Try to import TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

# Optional numba acceleration for Othello
try:
    import numba
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    numba = None
    prange = range
    NUMBA_AVAILABLE = False

# Setup logger
logger = logging.getLogger(__name__)


_NUMBA_THREADS_SET: Optional[int] = None


def _maybe_set_numba_threads(num_threads: Optional[int]) -> None:
    global _NUMBA_THREADS_SET
    if not NUMBA_AVAILABLE or numba is None:
        return
    if num_threads is None:
        return
    try:
        n = int(num_threads)
    except Exception:
        return
    if n <= 0:
        return
    if _NUMBA_THREADS_SET == n:
        return
    try:
        numba.set_num_threads(n)
        _NUMBA_THREADS_SET = n
    except Exception:
        return


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_policy(policy: np.ndarray, valid_moves: np.ndarray) -> np.ndarray:
    """
    Normalize policy distribution over valid moves with fallback.

    Ensures policy sums to 1.0 over valid moves. If policy sum is invalid
    (NaN, Inf, or zero), falls back to uniform distribution over valid moves.

    Args:
        policy: Raw policy probabilities (action_size,)
        valid_moves: Binary mask of valid moves (action_size,)

    Returns:
        Normalized policy distribution (action_size,)
    """
    policy = policy * valid_moves
    policy_sum = np.sum(policy)

    if np.isfinite(policy_sum) and policy_sum > 0:
        return policy / policy_sum

    # Fallback: uniform over valid moves
    valid_sum = np.sum(valid_moves)
    if valid_sum > 0:
        return valid_moves / valid_sum

    # Edge case: no valid moves, return uniform
    return np.ones_like(policy) / policy.size


def normalize_policy_torch(policy: torch.Tensor, valid_moves: torch.Tensor) -> torch.Tensor:
    """
    Torch version of normalize_policy. Expects batched tensors on the same device.

    Args:
        policy: (B, A) probabilities.
        valid_moves: (B, A) binary mask (0/1).
    """
    policy = policy * valid_moves
    sums = policy.sum(dim=1, keepdim=True)
    valid_sums = valid_moves.sum(dim=1, keepdim=True)

    uniform_valid = valid_moves / valid_sums.clamp(min=1.0)
    uniform_all = torch.full_like(policy, 1.0 / policy.size(1))

    out = torch.where(
        sums > 0,
        policy / sums.clamp(min=1e-12),
        torch.where(valid_sums > 0, uniform_valid, uniform_all),
    )
    return out


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string (e.g., '02:15:30')."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def count_parameters(model: nn.Module) -> int:
    """Count total number of trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _triton_is_available() -> bool:
    """
    torch.compile on CUDA typically relies on Triton via torch._inductor.
    On some Windows installs Triton is unavailable; detect this early to avoid runtime crashes.
    """
    try:
        import triton  # type: ignore
        _ = triton.__version__
        return True
    except Exception:
        return False


class ReplayDataset(Dataset):
    """Simple dataset wrapper around a replay buffer (sequence of tuples)."""
    def __init__(self, buffer: deque):
        self.buffer = buffer

    def __len__(self) -> int:
        return len(self.buffer)

    def __getitem__(self, idx: int):
        return self.buffer[idx]


def replay_collate(batch):
    """Collate function to stack numpy samples into torch tensors."""
    states, policies, values = zip(*batch)
    states = torch.as_tensor(np.stack(states), dtype=torch.float32)
    policies = torch.as_tensor(np.stack(policies), dtype=torch.float32)
    values = torch.as_tensor(np.array(values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
    return states, policies, values


if NUMBA_AVAILABLE:
    _OTHELLO_DIRECTIONS = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    @njit(cache=True)
    def _othello_valid_moves_numba(state):
        """
        Numba-accelerated valid move computation for an 8x8 Othello board.
        Expects perspective where current player is encoded as 1 and opponent as -1.
        """
        rows, cols = state.shape
        pass_action = rows * cols
        valid = np.zeros(pass_action + 1, dtype=np.uint8)

        for row in range(rows):
            for col in range(cols):
                if state[row, col] != 0:
                    continue
                for dr, dc in _OTHELLO_DIRECTIONS:
                    r = row + dr
                    c = col + dc
                    seen_opponent = False
                    while 0 <= r < rows and 0 <= c < cols and state[r, c] == -1:
                        seen_opponent = True
                        r += dr
                        c += dc
                    if seen_opponent and 0 <= r < rows and 0 <= c < cols and state[r, c] == 1:
                        idx = row * cols + col
                        valid[idx] = 1
                        break

        if np.sum(valid[:pass_action]) == 0:
            valid[pass_action] = 1
        return valid


    @njit(cache=True)
    def _othello_next_state_numba(state, action, player):
        """
        Numba-accelerated get_next_state for Othello.
        Modifies state in-place and returns it.
        """
        rows, cols = state.shape
        pass_action = rows * cols
        
        if action == pass_action:
            return state
            
        row = action // cols
        col = action % cols
        
        state[row, col] = player
        
        for dr, dc in _OTHELLO_DIRECTIONS:
            r = row + dr
            c = col + dc
            path_len = 0
            
            # Trace path of opponent's pieces
            while 0 <= r < rows and 0 <= c < cols and state[r, c] == -player:
                r += dr
                c += dc
                path_len += 1
            
            # If path ends in own piece, flip everything in between
            if path_len > 0 and 0 <= r < rows and 0 <= c < cols and state[r, c] == player:
                r = row + dr
                c = col + dc
                for _ in range(path_len):
                    state[r, c] = player
                    r += dr
                    c += dc
                    
        return state


    @njit(cache=True)
    def _othello_has_any_move_numba(state, player):
        """
        Numba-accelerated check for whether `player` has any legal (non-pass) move.

        Works on states encoded with pieces in {-1, 0, 1}.
        """
        rows, cols = state.shape

        for row in range(rows):
            for col in range(cols):
                if state[row, col] != 0:
                    continue
                for dr, dc in _OTHELLO_DIRECTIONS:
                    r = row + dr
                    c = col + dc
                    seen_opponent = False
                    while 0 <= r < rows and 0 <= c < cols and state[r, c] == -player:
                        seen_opponent = True
                        r += dr
                        c += dc
                    if seen_opponent and 0 <= r < rows and 0 <= c < cols and state[r, c] == player:
                        return True
        return False


    @njit(cache=True)
    def _othello_terminal_value_numba(state):
        """
        Return (value, is_terminal) for Othello from +1 (current player) perspective.
        """
        rows, cols = state.shape
        board_full = True
        for r in range(rows):
            for c in range(cols):
                if state[r, c] == 0:
                    board_full = False
                    break
            if not board_full:
                break

        if not board_full:
            # If either side has a move, not terminal.
            if _othello_has_any_move_numba(state, 1) or _othello_has_any_move_numba(state, -1):
                return 0.0, False

        # Terminal: score by disc count.
        p = 0
        o = 0
        for r in range(rows):
            for c in range(cols):
                v = state[r, c]
                if v == 1:
                    p += 1
                elif v == -1:
                    o += 1
        if p > o:
            return 1.0, True
        if p < o:
            return -1.0, True
        return 0.0, True


    @njit(cache=True, parallel=True)
    def _encode_othello_states_numba(states_i8, out_f32):
        """
        Encode batch of Othello states to (B, 3, 8, 8) float32.
        Channel order: opponent (-1), empty (0), current (+1).
        """
        bsz = states_i8.shape[0]
        for b in prange(bsz):
            for r in range(8):
                for c in range(8):
                    v = states_i8[b, r, c]
                    out_f32[b, 0, r, c] = 1.0 if v == -1 else 0.0
                    out_f32[b, 1, r, c] = 1.0 if v == 0 else 0.0
                    out_f32[b, 2, r, c] = 1.0 if v == 1 else 0.0


    @njit(cache=True, parallel=True)
    def _mcts_numba_select_leaves(
        node_states,
        expanded,
        node_visits,
        edge_N,
        edge_W,
        edge_P,
        child,
        parent_node,
        parent_action,
        node_count,
        cpuct,
    ):
        """
        One MCTS simulation step for all games.

        Returns:
          leaf_nodes: (G,) int16 node index to expand, or -1 if terminal handled.
        """
        num_games = node_states.shape[0]
        action_size = edge_P.shape[2]
        leaf_nodes = np.full((num_games,), -1, dtype=np.int16)

        for g in prange(num_games):
            node = 0

            # Traverse until an unexpanded node is reached.
            while expanded[g, node] != 0:
                # Select action by PUCT over valid moves.
                state = node_states[g, node]
                valid = _othello_valid_moves_numba(state)
                sqrt_visits = math.sqrt(max(1, node_visits[g, node]))
                best_action = -1
                best_ucb = -1e30

                for a in range(action_size):
                    if valid[a] == 0:
                        continue
                    n = edge_N[g, node, a]
                    if n == 0:
                        q = 0.5  # 0.5*(1 + 0)
                    else:
                        q = 0.5 * (1.0 + (edge_W[g, node, a] / n))
                    u = cpuct * (sqrt_visits / (n + 1.0)) * edge_P[g, node, a]
                    ucb = q + u
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_action = a

                if best_action < 0:
                    break

                nxt = child[g, node, best_action]
                if nxt < 0:
                    nxt = node_count[g]
                    node_count[g] = nxt + 1
                    child[g, node, best_action] = nxt

                    # Initialize child node and state.
                    parent_node[g, nxt] = node
                    parent_action[g, nxt] = best_action
                    expanded[g, nxt] = 0
                    node_visits[g, nxt] = 0
                    for a in range(action_size):
                        child[g, nxt, a] = -1
                        edge_N[g, nxt, a] = 0
                        edge_W[g, nxt, a] = 0.0
                        edge_P[g, nxt, a] = 0.0

                    # Copy parent state then apply action as player=+1, then flip perspective.
                    for r in range(8):
                        for c in range(8):
                            node_states[g, nxt, r, c] = node_states[g, node, r, c]
                    _othello_next_state_numba(node_states[g, nxt], best_action, 1)
                    for r in range(8):
                        for c in range(8):
                            node_states[g, nxt, r, c] = -node_states[g, nxt, r, c]

                node = nxt

            # Leaf reached: either terminal or needs NN expansion.
            v, is_term = _othello_terminal_value_numba(node_states[g, node])
            if is_term:
                # Backpropagate terminal value.
                cur = node
                value = v
                node_visits[g, cur] += 1
                while parent_node[g, cur] >= 0:
                    p = parent_node[g, cur]
                    a = parent_action[g, cur]
                    value = -value
                    node_visits[g, p] += 1
                    edge_N[g, p, a] += 1
                    edge_W[g, p, a] += value
                    cur = p
            else:
                leaf_nodes[g] = node

        return leaf_nodes


    @njit(cache=True, parallel=True)
    def _mcts_numba_expand_and_backprop(
        node_states,
        expanded,
        node_visits,
        edge_N,
        edge_W,
        edge_P,
        parent_node,
        parent_action,
        leaf_games,
        leaf_nodes,
        leaf_policy,
        leaf_value,
    ):
        """
        Apply NN policy/value to leaf nodes, expand them, and backpropagate.
        leaf_policy: (L, A) float32 already softmaxed.
        leaf_value: (L,) float32 in [-1, 1] from leaf perspective.
        """
        lcount = leaf_nodes.shape[0]
        action_size = leaf_policy.shape[1]

        for i in prange(lcount):
            g = leaf_games[i]
            node = leaf_nodes[i]

            # Normalize policy over valid moves at this node and store priors.
            valid = _othello_valid_moves_numba(node_states[g, node])
            s = 0.0
            for a in range(action_size):
                p = leaf_policy[i, a] if valid[a] != 0 else 0.0
                edge_P[g, node, a] = p
                s += p
            if s > 0:
                inv = 1.0 / s
                for a in range(action_size):
                    edge_P[g, node, a] *= inv
            else:
                # Fallback uniform over valid.
                vs = 0
                for a in range(action_size):
                    vs += 1 if valid[a] != 0 else 0
                if vs > 0:
                    inv = 1.0 / vs
                    for a in range(action_size):
                        edge_P[g, node, a] = inv if valid[a] != 0 else 0.0

            expanded[g, node] = 1

            # Backprop from leaf.
            cur = node
            value = leaf_value[i]
            node_visits[g, cur] += 1
            while parent_node[g, cur] >= 0:
                p = parent_node[g, cur]
                a = parent_action[g, cur]
                value = -value
                node_visits[g, p] += 1
                edge_N[g, p, a] += 1
                edge_W[g, p, a] += value
                cur = p


    # ───────────────────────────────────────────────────────────────────────────
    # CONNECT FOUR NUMBA FUNCTIONS
    # ───────────────────────────────────────────────────────────────────────────

    @njit(cache=True)
    def _connect_four_valid_moves_numba(state):
        """
        Numba-accelerated valid move computation for 6x7 Connect Four.
        Returns (7,) uint8 array where 1 = column playable, 0 = full.
        """
        cols = state.shape[1]
        valid = np.zeros(cols, dtype=np.uint8)
        for col in range(cols):
            if state[0, col] == 0:  # Top row empty = column playable
                valid[col] = 1
        return valid

    @njit(cache=True)
    def _connect_four_find_row_numba(state, col):
        """Find the lowest empty row in a column. Returns -1 if column is full."""
        rows = state.shape[0]
        for row in range(rows - 1, -1, -1):
            if state[row, col] == 0:
                return row
        return -1

    @njit(cache=True)
    def _connect_four_next_state_numba(state, action, player):
        """
        Numba-accelerated get_next_state for Connect Four.
        Modifies state in-place and returns it.
        action: column index (0-6)
        """
        row = _connect_four_find_row_numba(state, action)
        if row >= 0:
            state[row, action] = player
        return state

    @njit(cache=True)
    def _connect_four_check_win_numba(state, last_row, last_col, player):
        """
        Check if the last move resulted in 4-in-a-row.
        Returns True if player wins.
        """
        rows, cols = state.shape
        # Check 4 directions: horizontal, vertical, diagonal down-right, diagonal down-left
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))

        for d in range(4):
            dr = directions[d][0]
            dc = directions[d][1]
            count = 1  # Count the placed piece

            # Count in positive direction
            r, c = last_row + dr, last_col + dc
            while 0 <= r < rows and 0 <= c < cols and state[r, c] == player:
                count += 1
                r += dr
                c += dc

            # Count in negative direction
            r, c = last_row - dr, last_col - dc
            while 0 <= r < rows and 0 <= c < cols and state[r, c] == player:
                count += 1
                r -= dr
                c -= dc

            if count >= 4:
                return True
        return False

    @njit(cache=True)
    def _connect_four_terminal_value_numba(state, last_action):
        """
        Return (value, is_terminal) for Connect Four.
        Checks win condition and board full.
        Value is from perspective of player who just moved (+1 = current player won).

        Note: This is called AFTER perspective flip, so we check if player -1 won
        (which means the previous player, from current perspective, won).
        """
        rows, cols = state.shape

        # Find the row where last piece was placed
        last_col = last_action
        last_row = -1
        for r in range(rows):
            if state[r, last_col] != 0:
                last_row = r
                break

        if last_row >= 0:
            # Check if -1 won (the player who just moved, before perspective flip)
            player = state[last_row, last_col]
            if _connect_four_check_win_numba(state, last_row, last_col, player):
                # The player at this position won; from current perspective that's -1
                # which means the previous player won, so current player lost
                return -1.0, True

        # Check if board is full (draw)
        board_full = True
        for c in range(cols):
            if state[0, c] == 0:
                board_full = False
                break

        if board_full:
            return 0.0, True

        return 0.0, False

    @njit(cache=True, parallel=True)
    def _encode_connect_four_states_numba(states_i8, out_f32):
        """
        Encode batch of Connect Four states to (B, 3, 6, 7) float32.
        Channel order: opponent (-1), empty (0), current (+1).
        """
        bsz = states_i8.shape[0]
        rows = states_i8.shape[1]
        cols = states_i8.shape[2]
        for b in prange(bsz):
            for r in range(rows):
                for c in range(cols):
                    v = states_i8[b, r, c]
                    out_f32[b, 0, r, c] = 1.0 if v == -1 else 0.0
                    out_f32[b, 1, r, c] = 1.0 if v == 0 else 0.0
                    out_f32[b, 2, r, c] = 1.0 if v == 1 else 0.0

    @njit(cache=True, parallel=True)
    def _mcts_numba_select_leaves_c4(
        node_states,
        expanded,
        node_visits,
        edge_N,
        edge_W,
        edge_P,
        child,
        parent_node,
        parent_action,
        node_count,
        cpuct,
    ):
        """
        One MCTS simulation step for all games (Connect Four version).

        Returns:
          leaf_nodes: (G,) int16 node index to expand, or -1 if terminal handled.
        """
        num_games = node_states.shape[0]
        rows = node_states.shape[2]
        cols = node_states.shape[3]
        action_size = edge_P.shape[2]
        leaf_nodes = np.full((num_games,), -1, dtype=np.int16)

        for g in prange(num_games):
            node = 0
            last_action = -1

            # Traverse until an unexpanded node is reached.
            while expanded[g, node] != 0:
                # Select action by PUCT over valid moves.
                state = node_states[g, node]
                valid = _connect_four_valid_moves_numba(state)
                sqrt_visits = math.sqrt(max(1, node_visits[g, node]))
                best_action = -1
                best_ucb = -1e30

                for a in range(action_size):
                    if valid[a] == 0:
                        continue
                    n = edge_N[g, node, a]
                    if n == 0:
                        q = 0.5  # 0.5*(1 + 0)
                    else:
                        q = 0.5 * (1.0 + (edge_W[g, node, a] / n))
                    u = cpuct * (sqrt_visits / (n + 1.0)) * edge_P[g, node, a]
                    ucb = q + u
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_action = a

                if best_action < 0:
                    break

                nxt = child[g, node, best_action]
                if nxt < 0:
                    nxt = node_count[g]
                    node_count[g] = nxt + 1
                    child[g, node, best_action] = nxt

                    # Initialize child node and state.
                    parent_node[g, nxt] = node
                    parent_action[g, nxt] = best_action
                    expanded[g, nxt] = 0
                    node_visits[g, nxt] = 0
                    for a in range(action_size):
                        child[g, nxt, a] = -1
                        edge_N[g, nxt, a] = 0
                        edge_W[g, nxt, a] = 0.0
                        edge_P[g, nxt, a] = 0.0

                    # Copy parent state then apply action as player=+1, then flip perspective.
                    for r in range(rows):
                        for c in range(cols):
                            node_states[g, nxt, r, c] = node_states[g, node, r, c]
                    _connect_four_next_state_numba(node_states[g, nxt], best_action, 1)
                    for r in range(rows):
                        for c in range(cols):
                            node_states[g, nxt, r, c] = -node_states[g, nxt, r, c]

                last_action = best_action
                node = nxt

            # Leaf reached: either terminal or needs NN expansion.
            if last_action >= 0:
                v, is_term = _connect_four_terminal_value_numba(node_states[g, node], last_action)
            else:
                # Root node or no action taken - check if board is full
                is_term = True
                for c in range(cols):
                    if node_states[g, node, 0, c] == 0:
                        is_term = False
                        break
                v = 0.0

            if is_term:
                # Backpropagate terminal value.
                cur = node
                value = v
                node_visits[g, cur] += 1
                while parent_node[g, cur] >= 0:
                    p = parent_node[g, cur]
                    a = parent_action[g, cur]
                    value = -value
                    node_visits[g, p] += 1
                    edge_N[g, p, a] += 1
                    edge_W[g, p, a] += value
                    cur = p
            else:
                leaf_nodes[g] = node

        return leaf_nodes

    @njit(cache=True, parallel=True)
    def _mcts_numba_expand_and_backprop_c4(
        node_states,
        expanded,
        node_visits,
        edge_N,
        edge_W,
        edge_P,
        parent_node,
        parent_action,
        leaf_games,
        leaf_nodes,
        leaf_policy,
        leaf_value,
    ):
        """
        Apply NN policy/value to leaf nodes, expand them, and backpropagate (Connect Four).
        leaf_policy: (L, A) float32 already softmaxed.
        leaf_value: (L,) float32 in [-1, 1] from leaf perspective.
        """
        lcount = leaf_nodes.shape[0]
        action_size = leaf_policy.shape[1]

        for i in prange(lcount):
            g = leaf_games[i]
            node = leaf_nodes[i]

            # Normalize policy over valid moves at this node and store priors.
            valid = _connect_four_valid_moves_numba(node_states[g, node])
            s = 0.0
            for a in range(action_size):
                p = leaf_policy[i, a] if valid[a] != 0 else 0.0
                edge_P[g, node, a] = p
                s += p
            if s > 0:
                inv = 1.0 / s
                for a in range(action_size):
                    edge_P[g, node, a] *= inv
            else:
                # Fallback uniform over valid.
                vs = 0
                for a in range(action_size):
                    vs += 1 if valid[a] != 0 else 0
                if vs > 0:
                    inv = 1.0 / vs
                    for a in range(action_size):
                        edge_P[g, node, a] = inv if valid[a] != 0 else 0.0

            expanded[g, node] = 1

            # Backprop from leaf.
            cur = node
            value = leaf_value[i]
            node_visits[g, cur] += 1
            while parent_node[g, cur] >= 0:
                p = parent_node[g, cur]
                a = parent_action[g, cur]
                value = -value
                node_visits[g, p] += 1
                edge_N[g, p, a] += 1
                edge_W[g, p, a] += value
                cur = p


# ═══════════════════════════════════════════════════════════════════════════════
# GAME IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

class TicTacToe:
    def __init__(self):
        self.row_count = 3
        self.column_count = 3
        self.action_size = self.row_count * self.column_count
        
    def __repr__(self):
        return "TicTacToe"
        
    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count), dtype=np.int8)
    
    def get_next_state(self, state, action, player):
        row = action // self.column_count
        column = action % self.column_count
        state[row, column] = player
        return state
    
    def get_valid_moves(self, state):
        return (state.reshape(-1) == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action == None:
            return False
        
        row = action // self.column_count
        column = action % self.column_count
        player = state[row, column]
        
        return (
            np.sum(state[row, :]) == player * self.column_count
            or np.sum(state[:, column]) == player * self.row_count
            or np.sum(np.diag(state)) == player * self.row_count
            or np.sum(np.diag(np.flip(state, axis=0))) == player * self.row_count
        )
    
    def get_value_and_terminated(self, state, action, player):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state
    

class ConnectFour:
    def __init__(self):
        self.row_count = 6
        self.column_count = 7
        self.action_size = self.column_count
        self.in_a_row = 4
        
    def __repr__(self):
        return "ConnectFour"
        
    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count), dtype=np.int8)
    
    def get_next_state(self, state, action, player):
        row = np.max(np.where(state[:, action] == 0))
        state[row, action] = player
        return state
    
    def get_valid_moves(self, state):
        return (state[0] == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action == None:
            return False
        
        row = np.min(np.where(state[:, action] != 0))
        column = action
        player = state[row][column]

        def count(offset_row, offset_column):
            for i in range(1, self.in_a_row):
                r = row + offset_row * i
                c = action + offset_column * i
                if (
                    r < 0 
                    or r >= self.row_count
                    or c < 0 
                    or c >= self.column_count
                    or state[r][c] != player
                ):
                    return i - 1
            return self.in_a_row - 1

        return (
            count(1, 0) >= self.in_a_row - 1 # vertical
            or (count(0, 1) + count(0, -1)) >= self.in_a_row - 1 # horizontal
            or (count(1, 1) + count(-1, -1)) >= self.in_a_row - 1 # top left diagonal
            or (count(1, -1) + count(-1, 1)) >= self.in_a_row - 1 # top right diagonal
        )
    
    def get_value_and_terminated(self, state, action, player):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state


class Othello:
    def __init__(self, use_numba: bool = True):
        self.row_count = 8
        self.column_count = 8
        self.pass_action = self.row_count * self.column_count
        self.action_size = self.pass_action + 1
        self.use_numba = bool(NUMBA_AVAILABLE and use_numba)
        self.directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
    def __repr__(self):
        return "Othello"
        
    def get_initial_state(self):
        state = np.zeros((self.row_count, self.column_count), dtype=np.int8)
        mid = self.row_count // 2
        state[mid - 1, mid - 1] = -1
        state[mid, mid] = -1
        state[mid - 1, mid] = 1
        state[mid, mid - 1] = 1
        return state
    
    def _in_bounds(self, row, col):
        return 0 <= row < self.row_count and 0 <= col < self.column_count
    
    def _discs_to_flip(self, state, row, col, player):
        if state[row, col] != 0:
            return []
        
        to_flip = []
        for dr, dc in self.directions:
            r, c = row + dr, col + dc
            path = []
            while self._in_bounds(r, c) and state[r, c] == -player:
                path.append((r, c))
                r += dr
                c += dc
            if self._in_bounds(r, c) and state[r, c] == player and path:
                to_flip.extend(path)
        return to_flip
    
    def get_next_state(self, state, action, player):
        if self.use_numba:
            # Numba func mutates in place; keep state as int8 to avoid per-call copies.
            state_i8 = state if state.dtype == np.int8 else state.astype(np.int8, copy=False)
            return _othello_next_state_numba(state_i8, action, player)

        if action == self.pass_action:
            return state
        
        row = action // self.column_count
        column = action % self.column_count
        flips = self._discs_to_flip(state, row, column, player)
        
        state[row, column] = player
        for r, c in flips:
            state[r, c] = player
        return state
    
    def get_valid_moves(self, state):
        if self.use_numba:
            # Numba path expects player=1 perspective
            state_i8 = state if state.dtype == np.int8 else state.astype(np.int8, copy=False)
            return _othello_valid_moves_numba(state_i8)

        valid = np.zeros(self.action_size, dtype=np.uint8)
        for row in range(self.row_count):
            for col in range(self.column_count):
                if state[row, col] != 0:
                    continue
                if self._discs_to_flip(state, row, col, 1):
                    idx = row * self.column_count + col
                    valid[idx] = 1
        if np.sum(valid[:self.pass_action]) == 0:
            valid[self.pass_action] = 1
        return valid
    
    def _has_any_move(self, state, player):
        if self.use_numba:
            state_i8 = state if state.dtype == np.int8 else state.astype(np.int8, copy=False)
            return bool(_othello_has_any_move_numba(state_i8, player))

        perspective_state = self.change_perspective(state, player)
        valid = self.get_valid_moves(perspective_state)
        return np.sum(valid[:self.pass_action]) > 0
    
    def check_win(self, state, action):
        # Othello has no instant-win condition; winner determined at terminal state
        return False
    
    def get_value_and_terminated(self, state, action, player):
        board_full = np.all(state != 0)
        current_has_move = self._has_any_move(state, player)
        opponent_has_move = self._has_any_move(state, self.get_opponent(player))
        
        if board_full or (not current_has_move and not opponent_has_move):
            player_discs = np.sum(state == player)
            opponent_discs = np.sum(state == self.get_opponent(player))
            if player_discs > opponent_discs:
                return 1, True
            if player_discs < opponent_discs:
                return -1, True
            return 0, True
        
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state


# ═══════════════════════════════════════════════════════════════════════════════
# NEURAL NETWORK MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class ResNet(nn.Module):
    def __init__(self, game, num_resBlocks, num_hidden, device):
        super().__init__()
        
        self.device = device
        self.startBlock = nn.Sequential(
            nn.Conv2d(3, num_hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_hidden),
            nn.ReLU()
        )
        
        self.backBone = nn.ModuleList(
            [ResBlock(num_hidden) for i in range(num_resBlocks)]
        )
        
        self.policyHead = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * game.row_count * game.column_count, game.action_size)
        )
        
        self.valueHead = nn.Sequential(
            nn.Conv2d(num_hidden, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3 * game.row_count * game.column_count, 1),
            nn.Tanh()
        )
        
        self.to(device)
        
    def forward(self, x):
        x = self.startBlock(x)
        for resBlock in self.backBone:
            x = resBlock(x)
        policy = self.policyHead(x)
        value = self.valueHead(x)
        return policy, value


class ConvNet(nn.Module):
    """Simpler convolutional baseline."""
    def __init__(self, game, num_hidden, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(3, num_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.policyHead = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * game.row_count * game.column_count, game.action_size)
        )
        self.valueHead = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, 1),
            nn.Tanh()
        )
        self.to(device)

    def forward(self, x):
        x = self.features(x)
        policy = self.policyHead(x)
        value = self.valueHead(x)
        return policy, value


def get_2d_sinusoidal_pos_embed(d_model, height, width):
    """Generate 2D sinusoidal positional embeddings."""
    pe = torch.zeros(height * width, d_model)
    position_h = torch.arange(height).unsqueeze(1).float()
    position_w = torch.arange(width).unsqueeze(1).float()

    # Use half dimensions for height, half for width
    d_half = d_model // 2
    pe_h = torch.zeros(height, d_half)
    pe_w = torch.zeros(width, d_half)

    div_term_h = torch.exp(torch.arange(0, d_half, 2).float() * -(math.log(10000.0) / d_half))
    pe_h[:, 0::2] = torch.sin(position_h * div_term_h)
    pe_h[:, 1::2] = torch.cos(position_h * div_term_h)

    div_term_w = torch.exp(torch.arange(0, d_half, 2).float() * -(math.log(10000.0) / d_half))
    pe_w[:, 0::2] = torch.sin(position_w * div_term_w)
    pe_w[:, 1::2] = torch.cos(position_w * div_term_w)

    # Combine: each position gets [pe_h[row], pe_w[col]]
    for i in range(height):
        for j in range(width):
            pe[i * width + j, :d_half] = pe_h[i]
            pe[i * width + j, d_half:] = pe_w[j]

    return pe.unsqueeze(0)  # (1, H*W, d_model)


class TransformerNet(nn.Module):
    """Transformer encoder-based policy/value network with spatial awareness."""
    def __init__(self, game, d_model, num_layers, num_heads, device):
        super().__init__()
        self.device = device
        self.game = game
        self.row_count = game.row_count
        self.col_count = game.column_count
        self.token_count = game.row_count * game.column_count
        self.d_model = d_model

        # Convolutional patch embedding (maintains some spatial inductive bias)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(),
        )

        # 2D sinusoidal positional encoding (fixed, not learned from zeros)
        pos_embed = get_2d_sinusoidal_pos_embed(d_model, game.row_count, game.column_count)
        self.register_buffer('pos_embed', pos_embed)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Convolutional policy head (like ResNet)
        self.policy_head = nn.Sequential(
            nn.Conv2d(d_model, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * game.row_count * game.column_count, game.action_size)
        )

        # Convolutional value head (like ResNet)
        self.value_head = nn.Sequential(
            nn.Conv2d(d_model, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3 * game.row_count * game.column_count, 1),
            nn.Tanh()
        )

        self.to(device)

    def forward(self, x):
        # x: (B, 3, H, W)
        b, c, h, w = x.shape

        # Convolutional embedding
        x = self.patch_embed(x)  # (B, d_model, H, W)

        # Reshape for transformer: (B, H*W, d_model)
        tokens = x.view(b, self.d_model, h * w).permute(0, 2, 1)

        # Add positional encoding
        tokens = tokens + self.pos_embed

        # Transformer encoder
        out = self.encoder(tokens)
        out = self.norm(out)

        # Reshape back to 2D for conv heads: (B, d_model, H, W)
        out_2d = out.permute(0, 2, 1).view(b, self.d_model, h, w)

        policy = self.policy_head(out_2d)
        value = self.value_head(out_2d)

        return policy, value
        
        
class ResBlock(nn.Module):
    def __init__(self, num_hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        x = F.relu(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO TREE SEARCH
# ═══════════════════════════════════════════════════════════════════════════════

class Node:
    __slots__ = (
        "game",
        "args",
        "state",
        "parent",
        "action_taken",
        "prior",
        "children",
        "visit_count",
        "value_sum",
    )
    def __init__(self, game, args, state, parent=None, action_taken=None, prior=0, visit_count=0):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior
        
        self.children = []
        
        self.visit_count = visit_count
        self.value_sum = 0
        
    def is_fully_expanded(self):
        return len(self.children) > 0
    
    def select(self):
        best_child = None
        best_ucb = -np.inf
        
        # Optimization: Precompute constants for this selection step
        sqrt_visit = math.sqrt(self.visit_count)
        cpuct = self.args['C']
        
        for child in self.children:
            # Inline UCB calculation to avoid method call overhead and repeated srqt
            if child.visit_count == 0:
                q_value = 0
            else:
                q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
            
            ucb = q_value + cpuct * (sqrt_visit / (child.visit_count + 1)) * child.prior
            
            if ucb > best_ucb:
                best_child = child
                best_ucb = ucb
                
        return best_child
    
    def get_ucb(self, child):
        if child.visit_count == 0:
            q_value = 0
        else:
            q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
        return q_value + self.args['C'] * (math.sqrt(self.visit_count) / (child.visit_count + 1)) * child.prior
    
    def expand(self, policy):
        for action, prob in enumerate(policy):
            if prob > 0:
                child_state = self.state.copy()
                child_state = self.game.get_next_state(child_state, action, 1)
                # In-place perspective flip (child_state is already a fresh copy).
                child_state *= -1

                child = Node(self.game, self.args, child_state, self, action, prob)
                self.children.append(child)
                
        return child
            
    def backpropagate(self, value):
        node = self
        current_value = value
        while node is not None:
            node.value_sum += current_value
            node.visit_count += 1
            current_value = node.game.get_opponent_value(current_value)
            node = node.parent  


class MCTS:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        self.use_amp = bool(args.get('use_amp', False) and self.model.device.type in ('cuda', 'mps'))
        
    @torch.inference_mode()
    def search(self, state):
        root = Node(self.game, self.args, state, visit_count=1)
        
        with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
            policy, _ = self.model(
                torch.tensor(self.game.get_encoded_state(state), device=self.model.device).unsqueeze(0)
            )
        policy_probs = torch.softmax(policy, dim=1)
        if float(self.args['dirichlet_epsilon']) > 0:
            try:
                concentration = torch.full(
                    (self.game.action_size,),
                    float(self.args['dirichlet_alpha']),
                    device=self.model.device,
                    dtype=policy_probs.dtype,
                )
                noise = torch.distributions.Dirichlet(concentration).sample((1,))
                eps = float(self.args['dirichlet_epsilon'])
                policy_probs = (1 - eps) * policy_probs + eps * noise
            except Exception:
                pass

        policy = policy_probs.squeeze(0).cpu().numpy()
        valid_moves = self.game.get_valid_moves(state)
        policy = normalize_policy(policy, valid_moves)
        root.expand(policy)
        
        for search in range(self.args['num_searches']):
            node = root
            
            while node.is_fully_expanded():
                node = node.select()
                
            value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken, player=-1)
            value = self.game.get_opponent_value(value)
            
            if not is_terminal:
                with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
                    policy, value = self.model(
                        torch.tensor(self.game.get_encoded_state(node.state), device=self.model.device).unsqueeze(0)
                    )
                policy_probs = torch.softmax(policy, dim=1)
                policy = policy_probs.squeeze(0).cpu().numpy()
                valid_moves = self.game.get_valid_moves(node.state)
                policy = normalize_policy(policy, valid_moves)
                value = value.item()
                
                node.expand(policy)
                
            node.backpropagate(value)    
            
            
        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[child.action_taken] = child.visit_count
        action_probs /= np.sum(action_probs)
        return action_probs


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

class AlphaZero:
    def __init__(self, model, optimizer, game, args):
        self.model = model
        self.optimizer = optimizer
        self.game = game
        self.args = args
        self.mcts = MCTS(game, args, model)
        self.use_amp = bool(self.args.get('use_amp', False) and self.model.device.type in ('cuda', 'mps'))
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp and self.model.device.type == 'cuda')
        self.memory = deque(maxlen=self.args.get('memory_size', 100000))
        
    def selfPlay(self):
        memory = []
        player = 1
        state = self.game.get_initial_state()
        
        while True:
            neutral_state = self.game.change_perspective(state, player)
            action_probs = self.mcts.search(neutral_state)
            
            memory.append((neutral_state, action_probs, player))

            temperature_action_probs = action_probs ** (1 / self.args['temperature'])
            valid_moves = self.game.get_valid_moves(state)
            temperature_action_probs = normalize_policy(temperature_action_probs, valid_moves)

            action = np.random.choice(self.game.action_size, p=temperature_action_probs)
            
            state = self.game.get_next_state(state, action, player)
            
            value, is_terminal = self.game.get_value_and_terminated(state, action, player)
            
            if is_terminal:
                returnMemory = []
                for hist_neutral_state, hist_action_probs, hist_player in memory:
                    hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                    returnMemory.append((
                        self.game.get_encoded_state(hist_neutral_state),
                        hist_action_probs,
                        hist_outcome
                    ))
                return returnMemory
            
            player = self.game.get_opponent(player)
                
    def train(self, memory):
        if len(memory) == 0:
            return

        loader = DataLoader(
            ReplayDataset(memory),
            batch_size=self.args['batch_size'],
            shuffle=True,
            num_workers=self.args.get('data_loader_workers', 0),
            pin_memory=bool(self.args.get('pin_memory', True)),
            collate_fn=replay_collate,
        )

        for state, policy_targets, value_targets in loader:
            state = state.to(self.model.device, non_blocking=True)
            policy_targets = policy_targets.to(self.model.device, non_blocking=True)
            value_targets = value_targets.to(self.model.device, non_blocking=True)

            with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
                out_policy, out_value = self.model(state)

                policy_loss = F.cross_entropy(out_policy, policy_targets)
                value_loss = F.mse_loss(out_value, value_targets)
                loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            if self.use_amp and self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
    
    def learn(self):
        for iteration in range(self.args['num_iterations']):
            self.model.eval()
            for selfPlay_iteration in trange(self.args['num_selfplay_iterations']):
                self.memory.extend(self.selfPlay())
                
            self.model.train()
            for epoch in trange(self.args['num_epochs']):
                self.train(self.memory)
            
            torch.save(self.model.state_dict(), f"model_{iteration}_{self.game}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_{iteration}_{self.game}.pt")

class MCTSParallel:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        self.use_amp = bool(args.get('use_amp', False) and self.model.device.type in ('cuda', 'mps'))
        self._dirichlet_alpha = float(self.args['dirichlet_alpha'])
        self._dirichlet_epsilon = float(self.args['dirichlet_epsilon'])
        
    @torch.inference_mode()
    def search(self, states, spGames):
        encoded_states = self.game.get_encoded_state(states)
        state_tensor = torch.from_numpy(encoded_states).to(self.model.device)
        with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
            policy_logits, _ = self.model(state_tensor)

        policy_probs = torch.softmax(policy_logits, dim=1)
        if self._dirichlet_epsilon > 0:
            try:
                concentration = torch.full(
                    (self.game.action_size,),
                    self._dirichlet_alpha,
                    device=self.model.device,
                    dtype=policy_probs.dtype,
                )
                noise = torch.distributions.Dirichlet(concentration).sample((policy_probs.size(0),))
                policy_probs = (1 - self._dirichlet_epsilon) * policy_probs + self._dirichlet_epsilon * noise
            except Exception:
                pass

        policy = policy_probs.cpu().numpy()
        
        for i, spg in enumerate(spGames):
            spg_policy = policy[i]
            valid_moves = self.game.get_valid_moves(states[i])
            spg_policy = normalize_policy(spg_policy, valid_moves)

            spg.root = Node(self.game, self.args, states[i], visit_count=1)
            spg.root.expand(spg_policy)
        max_batch = max(1, int(self.args.get('mcts_max_batch_size', len(spGames))))
        async_mode = bool(self.args.get('mcts_async', False))

        def _expand_pending(pending_items):
            mapping_indices = [idx for idx, _ in pending_items]
            states_batch = np.stack([spGames[idx].node.state for idx in mapping_indices])
            encoded_batch = self.game.get_encoded_state(states_batch)
            batch_tensor = torch.from_numpy(encoded_batch).to(self.model.device)

            with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
                policy_logits, value_out = self.model(batch_tensor)

            # Combine policy probs and values so we only transfer once.
            policy_probs = torch.softmax(policy_logits, dim=1)

            combined = torch.cat([policy_probs, value_out], dim=1).float()
            combined_cpu = combined.cpu().numpy()
            policy_batch = combined_cpu[:, :self.game.action_size]
            value_batch = combined_cpu[:, self.game.action_size:]

            for local_idx, mapping_idx in enumerate(mapping_indices):
                node = spGames[mapping_idx].node
                spg_policy = policy_batch[local_idx]
                spg_value = float(value_batch[local_idx, 0])
                valid_moves = self.game.get_valid_moves(node.state)
                spg_policy = normalize_policy(spg_policy, valid_moves)

                node.expand(spg_policy)
                node.backpropagate(spg_value)

        for search in range(self.args['num_searches']):
            pending = []

            for idx, spg in enumerate(spGames):
                spg.node = None
                node = spg.root

                while node.is_fully_expanded():
                    node = node.select()

                value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken, player=-1)
                value = self.game.get_opponent_value(value)
                
                if is_terminal:
                    node.backpropagate(value)
                else:
                    spg.node = node
                    pending.append((idx, node))
                    if async_mode and len(pending) >= max_batch:
                        _expand_pending(pending)
                        pending = []

            if pending:
                _expand_pending(pending)


class MCTSNumbaParallel:
    """
    Numba-accelerated MCTS backend that avoids Python Node objects by keeping the tree
    in fixed-size numpy arrays and running the inner loop in Numba.
    Supports Othello and Connect Four.
    """
    def __init__(self, game, args, model):
        if not NUMBA_AVAILABLE:
            raise RuntimeError("MCTSNumbaParallel requires NUMBA.")
        if not isinstance(game, (Othello, ConnectFour)):
            raise RuntimeError("MCTSNumbaParallel requires Othello or ConnectFour.")
        self.game = game
        self.args = args
        self.model = model
        self.use_amp = bool(args.get('use_amp', False) and self.model.device.type in ('cuda', 'mps'))
        _maybe_set_numba_threads(self.args.get("numba_threads"))

        self._cpuct = float(self.args['C'])
        self._dirichlet_alpha = float(self.args['dirichlet_alpha'])
        self._dirichlet_epsilon = float(self.args['dirichlet_epsilon'])

        # Game type flags for conditional dispatch
        self._is_othello = isinstance(game, Othello)
        self._is_connect_four = isinstance(game, ConnectFour)

        self._max_nodes = None
        self._buf = {}

    def _ensure_buffers(self, num_games: int, num_searches: int, action_size: int):
        max_nodes = int(num_searches) + 1
        if self._max_nodes == max_nodes and self._buf.get("num_games") == num_games:
            return
        self._max_nodes = max_nodes
        self._buf["num_games"] = num_games

        # Dynamic board dimensions based on game type
        rows = self.game.row_count
        cols = self.game.column_count

        self._buf["node_states"] = np.zeros((num_games, max_nodes, rows, cols), dtype=np.int8)
        self._buf["expanded"] = np.zeros((num_games, max_nodes), dtype=np.uint8)
        self._buf["node_visits"] = np.zeros((num_games, max_nodes), dtype=np.int32)

        self._buf["edge_N"] = np.zeros((num_games, max_nodes, action_size), dtype=np.int32)
        self._buf["edge_W"] = np.zeros((num_games, max_nodes, action_size), dtype=np.float32)
        self._buf["edge_P"] = np.zeros((num_games, max_nodes, action_size), dtype=np.float32)
        self._buf["child"] = np.full((num_games, max_nodes, action_size), -1, dtype=np.int16)

        self._buf["parent_node"] = np.full((num_games, max_nodes), -1, dtype=np.int16)
        self._buf["parent_action"] = np.full((num_games, max_nodes), -1, dtype=np.int16)
        self._buf["node_count"] = np.ones((num_games,), dtype=np.int16)

        self._buf["encoded_all"] = np.empty((num_games, 3, rows, cols), dtype=np.float32)

    @torch.inference_mode()
    def search_probs(self, states: np.ndarray) -> np.ndarray:
        """
        Run MCTS and return root action probabilities for each state.

        Args:
            states: (B, rows, cols) int8 in +1-to-play perspective.
        Returns:
            probs: (B, action_size) float32
        """
        num_games = int(states.shape[0])
        num_searches = int(self.args['num_searches'])
        action_size = int(self.game.action_size)
        rows = self.game.row_count
        cols = self.game.column_count
        self._ensure_buffers(num_games, num_searches, action_size)

        node_states = self._buf["node_states"]
        expanded = self._buf["expanded"]
        node_visits = self._buf["node_visits"]
        edge_N = self._buf["edge_N"]
        edge_W = self._buf["edge_W"]
        edge_P = self._buf["edge_P"]
        child = self._buf["child"]
        parent_node = self._buf["parent_node"]
        parent_action = self._buf["parent_action"]
        node_count = self._buf["node_count"]
        encoded_all = self._buf["encoded_all"]

        # Reset per-search buffers.
        expanded.fill(0)
        node_visits.fill(0)
        edge_N.fill(0)
        edge_W.fill(0)
        edge_P.fill(0)
        child.fill(-1)
        parent_node.fill(-1)
        parent_action.fill(-1)
        node_count.fill(1)

        # Initialize roots.
        node_states[:, 0, :, :] = states
        node_visits[:, 0] = 1
        expanded[:, 0] = 1

        # Root NN eval (batched) - use game-specific encoding.
        if self._is_othello:
            _encode_othello_states_numba(states, encoded_all)
        else:
            _encode_connect_four_states_numba(states, encoded_all)
        state_tensor = torch.from_numpy(encoded_all).to(self.model.device)
        with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
            policy_logits, _ = self.model(state_tensor)
        policy_probs = torch.softmax(policy_logits, dim=1)

        # Dirichlet noise at root (optional).
        if self._dirichlet_epsilon > 0:
            try:
                concentration = torch.full(
                    (action_size,),
                    self._dirichlet_alpha,
                    device=self.model.device,
                    dtype=policy_probs.dtype,
                )
                noise = torch.distributions.Dirichlet(concentration).sample((policy_probs.size(0),))
                policy_probs = (1 - self._dirichlet_epsilon) * policy_probs + self._dirichlet_epsilon * noise
            except Exception:
                pass

        root_policy = policy_probs.to(device="cpu", dtype=torch.float32).numpy()
        # Store root priors normalized over valid moves.
        for g in range(num_games):
            valid = self.game.get_valid_moves(states[g])
            p = normalize_policy(root_policy[g], valid)
            edge_P[g, 0, :] = p

        # Simulations - use game-specific MCTS kernels.
        for _ in range(num_searches):
            if self._is_othello:
                leaf_nodes = _mcts_numba_select_leaves(
                    node_states,
                    expanded,
                    node_visits,
                    edge_N,
                    edge_W,
                    edge_P,
                    child,
                    parent_node,
                    parent_action,
                    node_count,
                    self._cpuct,
                )
            else:
                leaf_nodes = _mcts_numba_select_leaves_c4(
                    node_states,
                    expanded,
                    node_visits,
                    edge_N,
                    edge_W,
                    edge_P,
                    child,
                    parent_node,
                    parent_action,
                    node_count,
                    self._cpuct,
                )

            # Collect non-terminal leaves.
            leaf_games = np.flatnonzero(leaf_nodes >= 0).astype(np.int16)
            if leaf_games.size == 0:
                continue
            leaf_node_idx = leaf_nodes[leaf_games].astype(np.int16)
            # Encode leaf states for NN - use game-specific encoding.
            leaf_states = node_states[leaf_games, leaf_node_idx, :, :]
            encoded = np.empty((leaf_states.shape[0], 3, rows, cols), dtype=np.float32)
            if self._is_othello:
                _encode_othello_states_numba(leaf_states, encoded)
            else:
                _encode_connect_four_states_numba(leaf_states, encoded)

            batch_tensor = torch.from_numpy(encoded).to(self.model.device)
            with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
                policy_logits, value_out = self.model(batch_tensor)
            policy_probs = torch.softmax(policy_logits, dim=1).to(device="cpu", dtype=torch.float32).numpy()
            values = value_out.to(device="cpu", dtype=torch.float32).view(-1).numpy()

            if self._is_othello:
                _mcts_numba_expand_and_backprop(
                    node_states,
                    expanded,
                    node_visits,
                    edge_N,
                    edge_W,
                    edge_P,
                    parent_node,
                    parent_action,
                    leaf_games,
                    leaf_node_idx,
                    policy_probs.astype(np.float32, copy=False),
                    values.astype(np.float32, copy=False),
                )
            else:
                _mcts_numba_expand_and_backprop_c4(
                    node_states,
                    expanded,
                    node_visits,
                    edge_N,
                    edge_W,
                    edge_P,
                    parent_node,
                    parent_action,
                    leaf_games,
                    leaf_node_idx,
                    policy_probs.astype(np.float32, copy=False),
                    values.astype(np.float32, copy=False),
                )

        # Build action probs from root visit counts.
        probs = edge_N[:, 0, :].astype(np.float32)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs /= row_sums
        return probs


class SPG:
    """Container for single self-play game state in parallel simulations."""
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None


class AlphaZeroParallel:
    def __init__(self, model, optimizer, game, args, writer=None):
        self.model = model
        self.optimizer = optimizer
        self.game = game
        self.args = args
        _maybe_set_numba_threads(self.args.get("numba_threads"))
        mcts_backend = str(self.args.get("mcts_backend", "python")).lower()
        if mcts_backend == "numba":
            if NUMBA_AVAILABLE and isinstance(game, (Othello, ConnectFour)):
                self.mcts = MCTSNumbaParallel(game, args, model)
                logger.info(f"MCTS backend: numba (array-based) for {game}")
            else:
                logger.warning("Requested mcts_backend=numba but unavailable; falling back to python backend.")
                self.mcts = MCTSParallel(game, args, model)
        else:
            self.mcts = MCTSParallel(game, args, model)
        self.writer = writer  # TensorBoard SummaryWriter
        # AMP (automatic mixed precision) only reliably works on CUDA. MPS has buggy autocast support
        # that can cause NaN losses during training, so we disable it on MPS.
        self.use_amp = bool(self.args.get('use_amp', False) and self.model.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        self.memory = deque(maxlen=self.args.get('memory_size', 100000))
        self.best_model_state = copy.deepcopy(self.model.state_dict())
        
    def selfPlay(self):
        return_memory = []
        player = 1
        spGames = [SPG(self.game) for spg in range(self.args['num_parallel_games'])]

        # Track game statistics
        game_lengths = []
        game_outcomes = []  # 1=win, 0=draw for player 1
        disc_diffs = []
        policy_entropies = []
        valid_move_counts = []
        pass_moves = 0
        
        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            neutral_states = self.game.change_perspective(states, player)
            if hasattr(self.mcts, "search_probs"):
                action_probs_batch = self.mcts.search_probs(neutral_states)
            else:
                action_probs_batch = None
                self.mcts.search(neutral_states, spGames)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                if action_probs_batch is not None:
                    action_probs = action_probs_batch[i]
                    neutral_state = neutral_states[i]
                else:
                    action_probs = np.zeros(self.game.action_size)
                    for child in spg.root.children:
                        action_probs[child.action_taken] = child.visit_count
                    action_probs /= np.sum(action_probs)
                    neutral_state = spg.root.state

                # Track exploration stats
                entropy = -np.sum(action_probs * np.log(action_probs + 1e-12))
                policy_entropies.append(entropy)

                spg.memory.append((neutral_state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                valid_moves = self.game.get_valid_moves(neutral_state)
                temperature_action_probs = normalize_policy(temperature_action_probs, valid_moves)
                valid_move_counts.append(np.sum(valid_moves))

                action = np.random.choice(self.game.action_size, p=temperature_action_probs)
                if hasattr(self.game, "pass_action") and action == self.game.pass_action:
                    pass_moves += 1

                spg.state = self.game.get_next_state(spg.state, action, player)

                value, is_terminal = self.game.get_value_and_terminated(spg.state, action, player)

                if is_terminal:
                    # Track game statistics
                    game_lengths.append(len(spg.memory))
                    disc_diff = float(np.sum(spg.state == 1) - np.sum(spg.state == -1))
                    disc_diffs.append(disc_diff)
                    # value is from perspective of last player, convert to player 1
                    p1_outcome = value if player == 1 else self.game.get_opponent_value(value)
                    game_outcomes.append(p1_outcome)

                    for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                        hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                        return_memory.append((
                            self.game.get_encoded_state(hist_neutral_state),
                            hist_action_probs,
                            hist_outcome
                        ))
                    del spGames[i]
                    
            player = self.game.get_opponent(player)

        # Return memory and statistics
        total = len(game_outcomes)
        wins = int(np.sum(np.array(game_outcomes) == 1)) if total > 0 else 0
        draws = int(np.sum(np.array(game_outcomes) == 0)) if total > 0 else 0
        losses = int(np.sum(np.array(game_outcomes) == -1)) if total > 0 else 0
        stats = {
            'game_lengths': game_lengths,
            'game_outcomes': game_outcomes,
            'num_games': len(game_outcomes),
            'avg_game_length': np.mean(game_lengths) if game_lengths else 0,
            'avg_disc_diff': float(np.mean(disc_diffs)) if disc_diffs else 0.0,
            'disc_diff_std': float(np.std(disc_diffs)) if disc_diffs else 0.0,
            'win_rate': (wins / total) if total > 0 else 0.0,
            'draw_rate': (draws / total) if total > 0 else 0.0,
            'loss_rate': (losses / total) if total > 0 else 0.0,
            'avg_policy_entropy': float(np.mean(policy_entropies)) if policy_entropies else 0.0,
            'avg_valid_moves': float(np.mean(valid_move_counts)) if valid_move_counts else 0.0,
            'pass_rate': float(pass_moves / len(policy_entropies)) if policy_entropies else 0.0,
            'total_moves': len(policy_entropies),
        }
        return return_memory, stats

    def train(self, memory):
        if len(memory) == 0:
            return {'loss': 0, 'policy_loss': 0, 'value_loss': 0, 'num_batches': 0}

        if str(self.args.get('train_backend', 'tensor')).lower() == 'tensor' and self.model.device.type in ('cuda', 'mps'):
            return self._train_one_epoch_tensor(memory)

        loader = DataLoader(
            ReplayDataset(memory),
            batch_size=self.args['batch_size'],
            shuffle=True,
            num_workers=self.args.get('data_loader_workers', 0),
            pin_memory=bool(self.args.get('pin_memory', True)),
            collate_fn=replay_collate,
            persistent_workers=bool(self.args.get('data_loader_workers', 0)),
        )

        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0

        # non_blocking=True causes numerical instability on MPS (Apple Silicon GPU).
        non_blocking = self.model.device.type == 'cuda'

        for state, policy_targets, value_targets in loader:
            state = state.to(self.model.device, non_blocking=non_blocking)
            policy_targets = policy_targets.to(self.model.device, non_blocking=non_blocking)
            value_targets = value_targets.to(self.model.device, non_blocking=non_blocking)

            with torch.amp.autocast(self.model.device.type, enabled=self.use_amp):
                out_policy, out_value = self.model(state)

                policy_loss = F.cross_entropy(out_policy, policy_targets)
                value_loss = F.mse_loss(out_value, value_targets)
                loss = policy_loss + value_loss

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp and self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # Track losses
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

        # Return average losses
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0,
            'policy_loss': total_policy_loss / num_batches if num_batches > 0 else 0,
            'value_loss': total_value_loss / num_batches if num_batches > 0 else 0,
            'num_batches': num_batches
        }

    def _prepare_training_tensors(self, memory):
        states_np, policies_np, values_np = zip(*memory)
        states = torch.as_tensor(np.stack(states_np), dtype=torch.float32)
        policies = torch.as_tensor(np.stack(policies_np), dtype=torch.float32)
        values = torch.as_tensor(np.array(values_np, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)

        if self.model.device.type == 'cuda':
            states = states.pin_memory()
            policies = policies.pin_memory()
            values = values.pin_memory()

        return states, policies, values

    def _train_one_epoch_tensor(self, memory_or_tensors):
        if isinstance(memory_or_tensors, tuple):
            states_cpu, policies_cpu, values_cpu = memory_or_tensors
        else:
            states_cpu, policies_cpu, values_cpu = self._prepare_training_tensors(memory_or_tensors)

        n = states_cpu.shape[0]
        batch_size = int(self.args['batch_size'])
        device = self.model.device

        # non_blocking=True causes numerical instability on MPS (Apple Silicon GPU).
        # Only use non_blocking on CUDA where it's properly supported.
        non_blocking = device.type == 'cuda'

        perm = torch.randperm(n)
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            state = states_cpu.index_select(0, idx).to(device, non_blocking=non_blocking)
            policy_targets = policies_cpu.index_select(0, idx).to(device, non_blocking=non_blocking)
            value_targets = values_cpu.index_select(0, idx).to(device, non_blocking=non_blocking)

            with torch.amp.autocast(device.type, enabled=self.use_amp):
                out_policy, out_value = self.model(state)
                policy_loss = F.cross_entropy(out_policy, policy_targets)
                value_loss = F.mse_loss(out_value, value_targets)
                loss = policy_loss + value_loss

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp and self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += float(loss.detach().item())
            total_policy_loss += float(policy_loss.detach().item())
            total_value_loss += float(value_loss.detach().item())
            num_batches += 1

        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0,
            'policy_loss': total_policy_loss / num_batches if num_batches > 0 else 0,
            'value_loss': total_value_loss / num_batches if num_batches > 0 else 0,
            'num_batches': num_batches
        }

    @torch.no_grad()
    def _play_arena_game(self, current_model, opponent_model, current_is_player_one=True):
        """Play a single arena game; returns outcome from current_model perspective."""
        arena_args = {**self.args, 'dirichlet_epsilon': 0.0}
        mcts_current = MCTS(self.game, arena_args, current_model)
        mcts_opponent = MCTS(self.game, arena_args, opponent_model)

        state = self.game.get_initial_state()
        player = 1
        while True:
            neutral_state = self.game.change_perspective(state, player)
            action_probs = mcts_current.search(neutral_state) if ((player == 1) == current_is_player_one) else mcts_opponent.search(neutral_state)
            action = int(np.argmax(action_probs))

            state = self.game.get_next_state(state, action, player)
            value, is_terminal = self.game.get_value_and_terminated(state, action, player)

            if is_terminal:
                player1_outcome = value if player == 1 else self.game.get_opponent_value(value)
                return player1_outcome if current_is_player_one else self.game.get_opponent_value(player1_outcome)

            player = self.game.get_opponent(player)

    def _run_arena(self, num_games: int):
        if num_games <= 0 or self.best_model_state is None:
            return None

        try:
            opponent_model = copy.deepcopy(self.model).to(self.model.device)
        except Exception:
            num_res_blocks = len(getattr(self.model, "backBone", []))
            # Extract hidden channels from the first conv layer in startBlock
            start_block = getattr(self.model, "startBlock", None)
            num_hidden = None
            if start_block and isinstance(start_block[0], nn.Conv2d):
                num_hidden = start_block[0].out_channels
            opponent_model = ResNet(self.game, num_res_blocks, num_hidden or 128, self.model.device)
        opponent_model.load_state_dict(self.best_model_state)
        opponent_model.eval()
        self.model.eval()

        wins = draws = losses = 0
        with torch.no_grad():
            for game_idx in range(num_games):
                current_is_first = (game_idx % 2 == 0)
                outcome = self._play_arena_game(self.model, opponent_model, current_is_player_one=current_is_first)
                if outcome > 0:
                    wins += 1
                elif outcome < 0:
                    losses += 1
                else:
                    draws += 1

        total = wins + draws + losses
        return {
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'win_rate': wins / total if total > 0 else 0.0,
            'draw_rate': draws / total if total > 0 else 0.0,
            'games': total,
        }

    def learn(self, start_iteration=0):
        """
        Main training loop with comprehensive logging.

        Args:
            start_iteration: Iteration to start from (for resume)
        """
        global_step = start_iteration * self.args['num_epochs']

        # Early stopping (optional). Note: for AlphaZero-style RL, arena-based stopping is preferred.
        early_stop_patience = int(self.args.get('early_stop_patience', 0) or 0)
        early_stop_metric = str(self.args.get('early_stop_metric', 'none') or 'none').lower()
        early_stop_min_delta = float(self.args.get('early_stop_min_delta', 0.0) or 0.0)
        early_stop_after = int(self.args.get('early_stop_after', 0) or 0)

        early_stop_enabled = early_stop_patience > 0 and early_stop_metric not in ('none', '')
        if early_stop_enabled and early_stop_metric.startswith('arena') and int(self.args.get('arena_games', 0) or 0) <= 0:
            logger.warning("Early stopping based on arena requested but arena_games=0; disabling early stopping.")
            early_stop_enabled = False

        best_metric = None
        no_improve_iters = 0

        for iteration in range(start_iteration, self.args['num_iterations']):
            iter_start_time = time.time()

            logger.info(f"{'='*70}")
            logger.info(f"Starting Iteration {iteration + 1}/{self.args['num_iterations']}")
            logger.info(f"{'='*70}")

            # ============ Self-Play Phase ============
            logger.info(f"Self-play: Generating {self.args['num_selfplay_iterations']} games "
                       f"({self.args['num_parallel_games']} parallel)...")

            all_stats = []
            selfplay_start_time = time.time()

            self.model.eval()
            num_self_play_batches = self.args['num_selfplay_iterations'] // self.args['num_parallel_games']

            with trange(self.args['num_selfplay_iterations'], desc="Self-play games", unit="game") as pbar:
                for _ in range(num_self_play_batches):
                    batch_memory, batch_stats = self.selfPlay()
                    self.memory.extend(batch_memory)
                    all_stats.append(batch_stats)
                    # Each batch generates batch_stats['num_games'] games; update progress accordingly
                    pbar.update(batch_stats.get('num_games', self.args['num_parallel_games']))

            selfplay_time = time.time() - selfplay_start_time

            # Aggregate self-play statistics
            total_games = sum(s['num_games'] for s in all_stats)
            avg_game_length = np.mean([s['avg_game_length'] for s in all_stats])
            avg_disc_diff = np.mean([s['avg_disc_diff'] for s in all_stats]) if all_stats else 0.0
            disc_diff_std = np.mean([s['disc_diff_std'] for s in all_stats]) if all_stats else 0.0
            if total_games > 0:
                win_rate = sum(s['win_rate'] * s['num_games'] for s in all_stats) / total_games
                draw_rate = sum(s['draw_rate'] * s['num_games'] for s in all_stats) / total_games
                loss_rate = sum(s['loss_rate'] * s['num_games'] for s in all_stats) / total_games
            else:
                win_rate = 0.0
                draw_rate = 0.0
                loss_rate = 0.0
            avg_policy_entropy = np.mean([s['avg_policy_entropy'] for s in all_stats]) if all_stats else 0.0
            avg_valid_moves = np.mean([s['avg_valid_moves'] for s in all_stats]) if all_stats else 0.0
            pass_rate = np.mean([s['pass_rate'] for s in all_stats]) if all_stats else 0.0
            total_moves = np.sum([s.get('total_moves', 0) for s in all_stats])
            games_per_sec = total_games / selfplay_time if selfplay_time > 0 else 0

            logger.info(f"Self-play completed: {total_games} games in {format_time(selfplay_time)} "
                       f"({games_per_sec:.1f} games/sec)")
            logger.info(f"  Outcomes: Win={win_rate*100:.1f}%, Draw={draw_rate*100:.1f}%, Loss={loss_rate*100:.1f}%")
            logger.info(f"  Avg game length: {avg_game_length:.1f} moves")
            logger.info(f"  Disc diff (P1 - P2): mean={avg_disc_diff:.2f}, std={disc_diff_std:.2f}")
            logger.info(f"  Policy entropy: {avg_policy_entropy:.3f}, valid moves avg: {avg_valid_moves:.2f}, pass rate: {pass_rate*100:.2f}%")
            logger.info(f"Memory buffer: {len(self.memory):,} positions stored (max {self.memory.maxlen:,})")

            # TensorBoard logging for self-play
            if self.writer:
                self.writer.add_scalar('selfplay/win_rate', win_rate, iteration)
                self.writer.add_scalar('selfplay/draw_rate', draw_rate, iteration)
                self.writer.add_scalar('selfplay/loss_rate', loss_rate, iteration)
                self.writer.add_scalar('selfplay/avg_game_length', avg_game_length, iteration)
                self.writer.add_scalar('selfplay/games_per_sec', games_per_sec, iteration)
                self.writer.add_scalar('selfplay/memory_size', len(self.memory), iteration)
                self.writer.add_scalar('selfplay/policy_entropy', avg_policy_entropy, iteration)
                self.writer.add_scalar('selfplay/avg_valid_moves', avg_valid_moves, iteration)
                self.writer.add_scalar('selfplay/pass_rate', pass_rate, iteration)
                self.writer.add_scalar('selfplay/disc_diff_mean', avg_disc_diff, iteration)
                self.writer.add_scalar('selfplay/disc_diff_std', disc_diff_std, iteration)
                self.writer.add_scalar('selfplay/total_moves', total_moves, iteration)
                self.writer.add_scalar('system/selfplay_time_sec', selfplay_time, iteration)
                # Flush at iteration end to reduce I/O stalls.

            # ============ Training Phase ============
            logger.info(f"Training: {self.args['num_epochs']} epochs over {len(self.memory):,} samples")

            training_start_time = time.time()
            self.model.train()

            prepared = None
            if str(self.args.get('train_backend', 'tensor')).lower() == 'tensor' and self.model.device.type in ('cuda', 'mps'):
                prepared = self._prepare_training_tensors(self.memory)

            loss_dict = {'loss': float('nan'), 'policy_loss': float('nan'), 'value_loss': float('nan'), 'num_batches': 0}
            for epoch in trange(self.args['num_epochs'], desc="Training"):
                epoch_start_time = time.time()

                loss_dict = self._train_one_epoch_tensor(prepared) if prepared is not None else self.train(self.memory)

                epoch_time = time.time() - epoch_start_time
                samples_per_sec = len(self.memory) / epoch_time if epoch_time > 0 else 0

                logger.info(f"  Epoch {epoch + 1}/{self.args['num_epochs']} - "
                           f"Loss: {loss_dict['loss']:.4f} (policy={loss_dict['policy_loss']:.4f}, "
                           f"value={loss_dict['value_loss']:.4f}) | "
                           f"Time: {format_time(epoch_time)} | "
                           f"Speed: {samples_per_sec:.0f} samples/sec")

                # TensorBoard logging for training
                if self.writer:
                    global_step += 1
                    self.writer.add_scalar('train/loss_total', loss_dict['loss'], global_step)
                    self.writer.add_scalar('train/loss_policy', loss_dict['policy_loss'], global_step)
                    self.writer.add_scalar('train/loss_value', loss_dict['value_loss'], global_step)
                    self.writer.add_scalar('system/training_samples_per_sec', samples_per_sec, global_step)
                    if (epoch + 1) % int(self.args.get('tensorboard_flush_every', 1)) == 0:
                        self.writer.flush()

            training_time = time.time() - training_start_time

            # ============ Arena Evaluation ============
            arena_result = None
            if self.args.get('arena_games', 0) > 0 and ((iteration + 1) % self.args.get('arena_interval', 1) == 0):
                logger.info(f"Arena: evaluating current model vs best over {self.args['arena_games']} games...")
                arena_result = self._run_arena(self.args['arena_games'])
                if arena_result:
                    logger.info(f"Arena result: win_rate={arena_result['win_rate']*100:.1f}% "
                                f"(W/D/L {arena_result['wins']}/{arena_result['draws']}/{arena_result['losses']})")
                    if arena_result['win_rate'] >= self.args.get('arena_win_rate', 0.55):
                        logger.info("Arena acceptance threshold met; updating best model.")
                        self.best_model_state = copy.deepcopy(self.model.state_dict())
                    else:
                        logger.info("Arena threshold not met; reverting to previous best model for next iteration.")
                        self.model.load_state_dict(self.best_model_state)
                else:
                    logger.info("Arena skipped (no baseline available).")
                if self.writer and arena_result:
                    self.writer.add_scalar('arena/win_rate', arena_result['win_rate'], iteration)
                    self.writer.add_scalar('arena/wins', arena_result['wins'], iteration)
                    self.writer.add_scalar('arena/draws', arena_result['draws'], iteration)
                    self.writer.add_scalar('arena/losses', arena_result['losses'], iteration)
                    # Flush at iteration end to reduce I/O stalls.

            # ============ Checkpoint Saving ============
            model_path = f"model_{iteration}_{self.game}.pt"
            optimizer_path = f"optimizer_{iteration}_{self.game}.pt"

            try:
                torch.save(self.model.state_dict(), model_path)
                torch.save(self.optimizer.state_dict(), optimizer_path)
                model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)
                logger.info(f"Checkpoint saved: {model_path} ({model_size_mb:.1f}MB)")
            except Exception as e:
                logger.error(f"Failed to save checkpoint: {e}")

            # ============ Iteration Summary ============
            iter_time = time.time() - iter_start_time

            logger.info(f"\nIteration {iteration + 1} Summary:")
            logger.info(f"  Total time: {format_time(iter_time)} "
                       f"(selfplay={format_time(selfplay_time)}, training={format_time(training_time)})")
            logger.info(f"  Final loss: {loss_dict['loss']:.4f} "
                       f"(policy={loss_dict['policy_loss']:.4f}, value={loss_dict['value_loss']:.4f})")

            if self.writer:
                self.writer.add_scalar('system/iteration_time_sec', iter_time, iteration)
                self.writer.add_scalar('system/training_time_sec', training_time, iteration)
                self.writer.add_scalar('system/memory_buffer_mb', len(self.memory) * 48 / (1024 * 1024), iteration)
                self.writer.flush()

            # ============ Early Stopping (optional) ============
            if early_stop_enabled and (iteration + 1) >= early_stop_after:
                if early_stop_metric == 'arena_rejects':
                    if arena_result is not None:
                        accepted = bool(arena_result.get('win_rate', 0.0) >= self.args.get('arena_win_rate', 0.55))
                        no_improve_iters = 0 if accepted else (no_improve_iters + 1)
                        logger.info(f"Early-stop (arena_rejects): {no_improve_iters}/{early_stop_patience} consecutive rejections")
                        if no_improve_iters >= early_stop_patience:
                            logger.info("Early stopping triggered (arena_rejects).")
                            break
                else:
                    current = None
                    if early_stop_metric == 'train_loss':
                        current = float(loss_dict.get('loss', float('nan')))
                    elif early_stop_metric == 'policy_loss':
                        current = float(loss_dict.get('policy_loss', float('nan')))
                    elif early_stop_metric == 'value_loss':
                        current = float(loss_dict.get('value_loss', float('nan')))
                    elif early_stop_metric == 'arena_win_rate':
                        current = None if arena_result is None else float(arena_result.get('win_rate', float('nan')))

                    if current is None or not math.isfinite(current):
                        logger.warning(f"Early-stop metric '{early_stop_metric}' unavailable this iteration; skipping check.")
                    else:
                        higher_is_better = early_stop_metric == 'arena_win_rate'
                        if best_metric is None:
                            best_metric = current
                            no_improve_iters = 0
                        else:
                            delta = (current - best_metric) if higher_is_better else (best_metric - current)
                            improved = delta > early_stop_min_delta
                            if improved:
                                best_metric = current
                                no_improve_iters = 0
                            else:
                                no_improve_iters += 1

                        logger.info(
                            f"Early-stop ({early_stop_metric}): current={current:.6f}, best={best_metric:.6f}, "
                            f"no_improve={no_improve_iters}/{early_stop_patience}"
                        )
                        if no_improve_iters >= early_stop_patience:
                            logger.info(f"Early stopping triggered ({early_stop_metric}).")
                            break

        logger.info(f"\n{'='*70}")
        logger.info(f"Training completed!")
        logger.info(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION & MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize_config_keys(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize legacy config keys to snake_case used in argparse."""
    key_map = {
        'num_selfPlay_iterations': 'num_selfplay_iterations',
    }
    for old, new in key_map.items():
        if old in config and new not in config:
            config[new] = config.pop(old)

    # Ensure toggles exist
    config.setdefault('use_amp', False)
    config.setdefault('use_compile', False)
    config.setdefault('cudnn_benchmark', False)
    config.setdefault('pin_memory', True)
    config.setdefault('memory_size', 100000)
    config.setdefault('data_loader_workers', 0)
    config.setdefault('mcts_async', False)
    config.setdefault('mcts_max_batch_size', config.get('num_parallel_games', 1))
    config.setdefault('mcts_backend', 'numba')
    config.setdefault('train_backend', 'tensor')
    config.setdefault('tensorboard_flush_every', 1)
    config.setdefault('numba_threads', 0)
    config.setdefault('use_numba_othello', True)
    config.setdefault('arena_games', 0)
    config.setdefault('arena_interval', 1)
    config.setdefault('arena_win_rate', 0.55)
    config.setdefault('arch', 'resnet')
    config.setdefault('num_transformer_layers', 4)
    config.setdefault('num_attention_heads', 4)
    config.setdefault('early_stop_patience', 0)
    config.setdefault('early_stop_metric', 'none')
    config.setdefault('early_stop_min_delta', 0.0)
    config.setdefault('early_stop_after', 0)

    num_selfplay_iterations = int(config.get('num_selfplay_iterations', 0) or 0)
    num_parallel_games = int(config.get('num_parallel_games', 0) or 0)
    if num_selfplay_iterations > 0 and num_parallel_games > num_selfplay_iterations:
        config['num_parallel_games'] = num_selfplay_iterations

    mcts_max_batch_size = int(config.get('mcts_max_batch_size', 0) or 0)
    if mcts_max_batch_size <= 0:
        config['mcts_max_batch_size'] = int(config.get('num_parallel_games', 1) or 1)
    elif config.get('num_parallel_games') and mcts_max_batch_size > int(config['num_parallel_games']):
        config['mcts_max_batch_size'] = int(config['num_parallel_games'])

    return config


def load_config(config_path: str = "config.json", game_name: str = "connect_four") -> Dict[str, Any]:
    """
    Load configuration from JSON file.

    Args:
        config_path: Path to config.json
        game_name: Name of game (connect_four, tic_tac_toe, or othello)

    Returns:
        Dictionary with configuration parameters
    """
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Get game-specific config
        game_config = config['games'][game_name]

        # Merge with global config
        result = {
        'game_name': game_name,
        'arch': game_config.get('arch', 'resnet'),
        'num_res_blocks': game_config['num_res_blocks'],
        'num_hidden_channels': game_config['num_hidden_channels'],
        'num_transformer_layers': game_config.get('num_transformer_layers', 4),
        'num_attention_heads': game_config.get('num_attention_heads', 4),
        'learning_rate': game_config['optimizer']['lr'],
        'weight_decay': game_config['optimizer']['weight_decay'],
    }

        # Add all args from game config
        result.update(game_config['args'])

        result = _normalize_config_keys(result)

        # Add global settings
        result['tensorboard_enabled'] = config['global']['tensorboard']['enabled']
        result['tensorboard_root'] = config['global']['tensorboard']['root']

        return result

    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found, using defaults")
        return get_default_config(game_name)
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return get_default_config(game_name)


def get_default_config(game_name: str) -> Dict[str, Any]:
    """Get default configuration if config.json not found."""
    if game_name == "tic_tac_toe":
        return {
            'game_name': 'tic_tac_toe',
            'arch': 'resnet',
            'num_res_blocks': 6,
            'num_hidden_channels': 96,
            'num_transformer_layers': 4,
            'num_attention_heads': 4,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'C': 2.0,
            'num_searches': 96,
            'num_iterations': 20,
            'num_selfplay_iterations': 512,
            'num_parallel_games': 8,
            'num_epochs': 5,
            'batch_size': 128,
            'temperature': 1.0,
            'dirichlet_epsilon': 0.2,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
            'memory_size': 100000,
            'data_loader_workers': 0,
            'pin_memory': True,
            'mcts_max_batch_size': 8,
            'mcts_async': False,
            'arena_games': 0,
            'arena_interval': 1,
            'arena_win_rate': 0.55,
        }
    elif game_name == "othello":
        return {
            'game_name': 'othello',
            'num_res_blocks': 12,
            'num_hidden_channels': 160,
            'learning_rate': 0.001,
            'weight_decay': 0.0002,
            'C': 2.5,
            'num_searches': 30,
            'num_iterations': 5,
            'num_selfplay_iterations': 500,
            'num_parallel_games': 100,
            'num_epochs': 5,
            'batch_size': 128,
            'temperature': 1.0,
            'dirichlet_epsilon': 0.25,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
            'use_numba_othello': True,
            'memory_size': 200000,
            'data_loader_workers': 2,
            'pin_memory': True,
            'mcts_max_batch_size': 64,
            'mcts_async': False,
            'arena_games': 20,
            'arena_interval': 1,
            'arena_win_rate': 0.55,
        }
    else:  # connect_four
        return {
            'game_name': 'connect_four',
            'arch': 'resnet',
            'num_res_blocks': 12,
            'num_hidden_channels': 192,
            'num_transformer_layers': 6,
            'num_attention_heads': 4,
            'learning_rate': 0.0015,
            'weight_decay': 0.00025,
            'C': 2.5,
            'num_searches': 256,
            'num_iterations': 5,
            'num_selfplay_iterations': 500,
            'num_parallel_games': 100,
            'num_epochs': 5,
            'batch_size': 128,
            'temperature': 1.00,
            'dirichlet_epsilon': 0.25,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
            'memory_size': 150000,
            'data_loader_workers': 2,
            'pin_memory': True,
            'mcts_max_batch_size': 64,
            'mcts_async': False,
            'arena_games': 20,
            'arena_interval': 1,
            'arena_win_rate': 0.55,
        }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='AlphaZero Training for Board Games',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument('--game', type=str, required=True,
                       choices=['connect_four', 'tic_tac_toe', 'othello'],
                       help='Game to train on')

    # Model architecture
    parser.add_argument('--arch', type=str, choices=['resnet', 'conv', 'transformer'],
                       help='Model architecture to use')
    parser.add_argument('--num-res-blocks', type=int,
                       help='Number of residual blocks in ResNet')
    parser.add_argument('--num-hidden', type=int,
                       help='Number of hidden channels in ResNet')
    parser.add_argument('--num-transformer-layers', type=int,
                       help='Number of transformer encoder layers')
    parser.add_argument('--num-attention-heads', type=int,
                       help='Number of attention heads for transformer')

    # Optimizer
    parser.add_argument('--learning-rate', '--lr', type=float, dest='learning_rate',
                       help='Learning rate for optimizer')
    parser.add_argument('--weight-decay', type=float,
                       help='Weight decay for optimizer')

    # MCTS parameters
    parser.add_argument('--num-searches', type=int,
                       help='Number of MCTS simulations per move')
    parser.add_argument('--c-puct', type=float, dest='C',
                       help='UCB exploration constant')
    parser.add_argument('--dirichlet-epsilon', type=float,
                       help='Dirichlet noise weight')
    parser.add_argument('--dirichlet-alpha', type=float,
                       help='Dirichlet concentration parameter')

    # Training parameters
    parser.add_argument('--num-iterations', type=int,
                       help='Total number of training iterations')
    parser.add_argument('--num-selfplay-iterations', type=int, dest='num_selfplay_iterations',
                       help='Number of self-play games per iteration')
    parser.add_argument('--num-parallel-games', type=int,
                       help='Number of parallel self-play games')
    parser.add_argument('--num-epochs', type=int,
                       help='Training epochs per iteration')
    parser.add_argument('--batch-size', type=int,
                       help='Training batch size')
    parser.add_argument('--temperature', type=float,
                       help='Action selection temperature')
    parser.add_argument('--memory-size', type=int, dest='memory_size',
                       help='Replay buffer size')
    parser.add_argument('--data-loader-workers', type=int, dest='data_loader_workers',
                       help='Number of DataLoader workers')
    parser.add_argument('--pin-memory', dest='pin_memory', action='store_true', default=None,
                       help='Enable DataLoader pin_memory')
    parser.add_argument('--no-pin-memory', dest='pin_memory', action='store_false',
                       help='Disable DataLoader pin_memory')

    # Performance toggles
    parser.add_argument('--use-amp', dest='use_amp', action='store_true',
                       help='Enable mixed-precision (AMP) for training/inference')
    parser.add_argument('--no-amp', dest='use_amp', action='store_false',
                       help='Disable mixed-precision (AMP)')
    parser.add_argument('--use-compile', dest='use_compile', action='store_true',
                       help='Enable torch.compile on the model')
    parser.add_argument('--no-compile', dest='use_compile', action='store_false',
                       help='Disable torch.compile on the model')
    parser.add_argument('--cudnn-benchmark', dest='cudnn_benchmark', action='store_true',
                       help='Enable cudnn.benchmark for faster convolutions on fixed input sizes')
    parser.add_argument('--mcts-async', dest='mcts_async', action='store_true', default=None,
                       help='Enable async-ready batching inside parallel MCTS')
    parser.add_argument('--no-mcts-async', dest='mcts_async', action='store_false',
                       help='Disable async-ready batching inside parallel MCTS')
    parser.add_argument('--mcts-max-batch-size', type=int, dest='mcts_max_batch_size',
                       help='Max batch size for leaf expansions in parallel MCTS')
    parser.add_argument('--mcts-backend', type=str, choices=['python', 'numba'], dest='mcts_backend',
                       help='MCTS implementation backend (python Node objects or numba array-based; othello only)')
    parser.add_argument('--numba-threads', type=int, dest='numba_threads',
                       help='Number of threads for Numba (0 = default)')
    parser.add_argument('--train-backend', type=str, choices=['dataloader', 'tensor'], dest='train_backend',
                       help='Training input pipeline backend (dataloader or prebatched tensor)')
    parser.add_argument('--tensorboard-flush-every', type=int, dest='tensorboard_flush_every',
                       help='Flush TensorBoard every N epochs (reduces I/O stalls)')
    parser.add_argument('--use-numba-othello', dest='use_numba_othello', action='store_true', default=None,
                       help='Enable numba fast-path for Othello move generation')
    parser.add_argument('--no-numba-othello', dest='use_numba_othello', action='store_false',
                       help='Disable numba fast-path for Othello move generation')

    # Early stopping (optional)
    parser.add_argument('--early-stop-patience', type=int, dest='early_stop_patience',
                       help='Stop after N iterations without improvement (0 disables)')
    parser.add_argument('--early-stop-metric', type=str, dest='early_stop_metric',
                       choices=['none', 'train_loss', 'policy_loss', 'value_loss', 'arena_win_rate', 'arena_rejects'],
                       help='Metric to monitor for early stopping')
    parser.add_argument('--early-stop-min-delta', type=float, dest='early_stop_min_delta',
                       help='Minimum change to qualify as improvement')
    parser.add_argument('--early-stop-after', type=int, dest='early_stop_after',
                       help='Start checking early stop after this iteration (0 = immediately, otherwise 1-indexed)')

    # System
    parser.add_argument('--device', type=str, default='auto',
                       choices=['cuda', 'cpu', 'mps', 'auto'],
                       help='Device to use (default: auto-detect)')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed for reproducibility')

    # Checkpointing
    parser.add_argument('--resume', type=str,
                       help='Path to checkpoint to resume from')

    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--log-dir', type=str, default='runs',
                       help='Directory for TensorBoard logs')
    parser.add_argument('--tensorboard', dest='tensorboard_enabled',
                       action='store_true', default=None,
                       help='Enable TensorBoard logging')
    parser.add_argument('--no-tensorboard', dest='tensorboard_enabled',
                       action='store_false',
                       help='Disable TensorBoard logging')
    parser.add_argument('--arena-games', type=int,
                       help='Number of arena games between current and best model')
    parser.add_argument('--arena-interval', type=int,
                       help='Run arena every N iterations')
    parser.add_argument('--arena-win-rate', type=float,
                       help='Win-rate threshold to accept new model')

    return parser.parse_args()


def setup_logging(level: str = 'INFO'):
    """Configure Python logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='[%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )


def main():
    """Main entry point for training."""
    # Parse arguments
    args = parse_args()

    # Setup logging
    setup_logging(args.log_level)

    logger.info("="*70)
    logger.info("AlphaZero Training")
    logger.info("="*70)

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger.info(f"Random seed: {args.seed}")

    # Load configuration from file
    config = load_config("config.json", args.game)

    # Override with command-line arguments
    for key, value in vars(args).items():
        if value is None:
            continue
        # CLI uses --num-hidden (args.num_hidden) but config uses num_hidden_channels.
        if key == "num_hidden":
            config["num_hidden_channels"] = value
            continue
        if key in config:
            config[key] = value

    config = _normalize_config_keys(config)

    # Create game instance
    if config['game_name'] == 'tic_tac_toe':
        game = TicTacToe()
    elif config['game_name'] == 'othello':
        game = Othello(use_numba=config.get('use_numba_othello', True))
    else:
        game = ConnectFour()

    logger.info(f"Game: {game} ({game.row_count}x{game.column_count}, action_size={game.action_size})")

    # Setup device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    logger.info(f"Device: {device}")
    if device.type == 'cuda':
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        if config.get('cudnn_benchmark', False):
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            logger.info("  cudnn.benchmark: enabled")
    elif device.type == 'mps':
        logger.info("  Apple Metal (MPS) backend enabled")
        if config.get('pin_memory', True):
            logger.info("  pin_memory disabled for MPS")
            config['pin_memory'] = False

    # Create model
    arch = config.get('arch', 'resnet')
    if arch == 'transformer':
        model = TransformerNet(
            game,
            config['num_hidden_channels'],
            config.get('num_transformer_layers', 4),
            config.get('num_attention_heads', 4),
            device
        )
    elif arch == 'conv':
        model = ConvNet(
            game,
            config['num_hidden_channels'],
            device
        )
    else:
        model = ResNet(
            game,
            config['num_res_blocks'],
            config['num_hidden_channels'],
            device
        )

    if config.get('use_compile', False):
        # Prefer to fail fast here rather than crash later during self-play/training.
        if device.type == "cuda" and not _triton_is_available():
            logger.warning("torch.compile requested but Triton is not available; continuing without compile.")
            config["use_compile"] = False
        else:
            uncompiled_model = model
            try:
                model = torch.compile(model)
                # Trigger compilation immediately so we can fall back cleanly if it fails.
                with torch.no_grad():
                    dummy = torch.zeros((1, 3, game.row_count, game.column_count), device=device, dtype=torch.float32)
                    _ = model(dummy)
                logger.info("Model compiled with torch.compile()")
            except Exception as e:
                logger.warning(f"torch.compile failed, continuing without compile: {e}")
                model = uncompiled_model
                config["use_compile"] = False

    param_count = count_parameters(model)
    logger.info(f"Model: {arch} - params={param_count/1e6:.1f}M")
    if arch == 'resnet':
        logger.info(f"  ResNet: res_blocks={config['num_res_blocks']}, hidden={config['num_hidden_channels']}")
    elif arch == 'transformer':
        logger.info(f"  Transformer: layers={config.get('num_transformer_layers', 4)}, heads={config.get('num_attention_heads', 4)}, d_model={config['num_hidden_channels']}")
    else:
        logger.info(f"  ConvNet: hidden={config['num_hidden_channels']}")

    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    logger.info(f"Optimizer: Adam(lr={config['learning_rate']}, wd={config['weight_decay']})")

    # Prepare args dict for training
    training_args = {
        'C': config['C'],
        'num_searches': config['num_searches'],
        'num_iterations': config['num_iterations'],
        'num_selfplay_iterations': config.get('num_selfplay_iterations', config.get('num_selfPlay_iterations')),
        'num_parallel_games': config['num_parallel_games'],
        'num_epochs': config['num_epochs'],
        'batch_size': config['batch_size'],
        'temperature': config['temperature'],
        'dirichlet_epsilon': config['dirichlet_epsilon'],
        'dirichlet_alpha': config['dirichlet_alpha'],
        'use_amp': config.get('use_amp', False),
        'cudnn_benchmark': config.get('cudnn_benchmark', False),
        'memory_size': config.get('memory_size', 100000),
        'data_loader_workers': config.get('data_loader_workers', 0),
        'pin_memory': config.get('pin_memory', True),
        'mcts_max_batch_size': config.get('mcts_max_batch_size', config.get('num_parallel_games', 1)),
        'mcts_async': config.get('mcts_async', False),
        'mcts_backend': config.get('mcts_backend', 'python'),
        'train_backend': config.get('train_backend', 'tensor'),
        'tensorboard_flush_every': config.get('tensorboard_flush_every', 1),
        'numba_threads': config.get('numba_threads', 0),
        'arena_games': config.get('arena_games', 0),
        'arena_interval': config.get('arena_interval', 1),
        'arena_win_rate': config.get('arena_win_rate', 0.55),
        'early_stop_patience': int(config.get('early_stop_patience', 0) or 0),
        'early_stop_metric': str(config.get('early_stop_metric', 'none') or 'none'),
        'early_stop_min_delta': float(config.get('early_stop_min_delta', 0.0) or 0.0),
        'early_stop_after': int(config.get('early_stop_after', 0) or 0),
    }

    logger.info("Hyperparameters:")
    logger.info(f"  Iterations: {training_args['num_iterations']}")
    logger.info(f"  Self-play games: {training_args['num_selfplay_iterations']} ({training_args['num_parallel_games']} parallel)")
    logger.info(f"  MCTS searches: {training_args['num_searches']}")
    logger.info(f"  Training: {training_args['num_epochs']} epochs, batch_size={training_args['batch_size']}")
    logger.info(f"  Temperature: {training_args['temperature']}")
    logger.info(f"  Replay buffer: {training_args['memory_size']:,} | DataLoader workers: {training_args['data_loader_workers']} | pin_memory: {training_args['pin_memory']}")
    logger.info(f"  Arena: games={training_args['arena_games']}, interval={training_args['arena_interval']}, accept if win_rate>={training_args['arena_win_rate']*100:.1f}%")
    logger.info(f"  AMP: {'on' if training_args['use_amp'] else 'off'}; compile: {'on' if config.get('use_compile', False) else 'off'}; cudnn.benchmark: {'on' if training_args['cudnn_benchmark'] else 'off'}")
    if training_args['early_stop_patience'] > 0 and str(training_args['early_stop_metric']).lower() not in ('none', ''):
        logger.info(f"  Early stop: metric={training_args['early_stop_metric']}, patience={training_args['early_stop_patience']}, min_delta={training_args['early_stop_min_delta']}, after={training_args['early_stop_after']}")

    # Setup TensorBoard
    writer = None
    if config.get('tensorboard_enabled', True) and TENSORBOARD_AVAILABLE:
        log_dir = Path(args.log_dir) / f"{game}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        writer = SummaryWriter(log_dir)
        logger.info(f"TensorBoard: Logging to {log_dir}")
        logger.info(f"  View with: tensorboard --logdir {args.log_dir}")

        # Log hyperparameters to TensorBoard
        writer.add_text('config/game', str(game))
        writer.add_text('config/device', str(device))
        for key, value in training_args.items():
            writer.add_text(f'config/{key}', str(value))
    elif not TENSORBOARD_AVAILABLE:
        logger.warning("TensorBoard not available (install with: pip install tensorboard)")

    # Handle checkpoint resume
    start_iteration = 0
    if args.resume:
        try:
            logger.info(f"Resuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint)
            # Extract iteration from filename (e.g., model_5_ConnectFour.pt -> 5)
            import re
            match = re.search(r'model_(\d+)_', args.resume)
            if match:
                start_iteration = int(match.group(1)) + 1
                logger.info(f"Continuing from iteration {start_iteration}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            logger.info("Starting from scratch...")

    logger.info("="*70)

    # Create trainer and start training
    trainer = AlphaZeroParallel(model, optimizer, game, training_args, writer=writer)

    try:
        trainer.learn(start_iteration=start_iteration)
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user (Ctrl+C)")
        logger.info("Saving emergency checkpoint...")
        try:
            torch.save(model.state_dict(), f"emergency_{game}.pt")
            logger.info(f"Emergency checkpoint saved: emergency_{game}.pt")
        except Exception as e:
            logger.error(f"Failed to save emergency checkpoint: {e}")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    finally:
        if writer:
            writer.close()
            logger.info("TensorBoard writer closed")


if __name__ == "__main__":
    main()
