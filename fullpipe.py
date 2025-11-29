# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS & SETUP
# ═══════════════════════════════════════════════════════════════════════════════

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

# Try to import tqdm for progress bars
try:
    from tqdm import trange
except ImportError:
    trange = range

# Try to import TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

# Setup logger
logger = logging.getLogger(__name__)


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
        return np.zeros((self.row_count, self.column_count))
    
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
        return np.zeros((self.row_count, self.column_count))
    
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
    def __init__(self):
        self.row_count = 8
        self.column_count = 8
        self.pass_action = self.row_count * self.column_count
        self.action_size = self.pass_action + 1
        self.directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
    def __repr__(self):
        return "Othello"
        
    def get_initial_state(self):
        state = np.zeros((self.row_count, self.column_count))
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
        
        for child in self.children:
            ucb = self.get_ucb(child)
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
                child_state = self.game.change_perspective(child_state, player=-1)

                child = Node(self.game, self.args, child_state, self, action, prob)
                self.children.append(child)
                
        return child
            
    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1
        
        value = self.game.get_opponent_value(value)
        if self.parent is not None:
            self.parent.backpropagate(value)  


class MCTS:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        self.use_amp = bool(args.get('use_amp', False) and self.model.device.type == 'cuda')
        
    @torch.no_grad()
    def search(self, state):
        root = Node(self.game, self.args, state, visit_count=1)
        
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            policy, _ = self.model(
                torch.tensor(self.game.get_encoded_state(state), device=self.model.device).unsqueeze(0)
            )
        policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()
        policy = (1 - self.args['dirichlet_epsilon']) * policy + self.args['dirichlet_epsilon'] \
            * np.random.dirichlet([self.args['dirichlet_alpha']] * self.game.action_size)
        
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
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    policy, value = self.model(
                        torch.tensor(self.game.get_encoded_state(node.state), device=self.model.device).unsqueeze(0)
                    )
                policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()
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
        self.use_amp = bool(self.args.get('use_amp', False) and self.model.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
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
        random.shuffle(memory)
        for batchIdx in range(0, len(memory), self.args['batch_size']):
            sample = memory[batchIdx:min(len(memory) - 1, batchIdx + self.args['batch_size'])] # Change to memory[batchIdx:batchIdx+self.args['batch_size']] in case of an error
            state, policy_targets, value_targets = zip(*sample)
            
            state, policy_targets, value_targets = np.array(state), np.array(policy_targets), np.array(value_targets).reshape(-1, 1)
            
            state = torch.tensor(state, dtype=torch.float32, device=self.model.device)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.model.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.model.device)
            
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                out_policy, out_value = self.model(state)
                
                policy_loss = F.cross_entropy(out_policy, policy_targets)
                value_loss = F.mse_loss(out_value, value_targets)
                loss = policy_loss + value_loss
            
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
    
    def learn(self):
        for iteration in range(self.args['num_iterations']):
            memory = []
            
            self.model.eval()
            for selfPlay_iteration in trange(self.args['num_selfplay_iterations']):
                memory += self.selfPlay()
                
            self.model.train()
            for epoch in trange(self.args['num_epochs']):
                self.train(memory)
            
            torch.save(self.model.state_dict(), f"model_{iteration}_{self.game}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_{iteration}_{self.game}.pt")

class MCTSParallel:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        self.use_amp = bool(args.get('use_amp', False) and self.model.device.type == 'cuda')
        
    @torch.no_grad()
    def search(self, states, spGames):
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            policy, _ = self.model(
                torch.tensor(self.game.get_encoded_state(states), device=self.model.device)
            )
        policy = torch.softmax(policy, axis=1).cpu().numpy()
        policy = (1 - self.args['dirichlet_epsilon']) * policy + self.args['dirichlet_epsilon'] \
            * np.random.dirichlet([self.args['dirichlet_alpha']] * self.game.action_size, size=policy.shape[0])
        
        for i, spg in enumerate(spGames):
            spg_policy = policy[i]
            valid_moves = self.game.get_valid_moves(states[i])
            spg_policy = normalize_policy(spg_policy, valid_moves)

            spg.root = Node(self.game, self.args, states[i], visit_count=1)
            spg.root.expand(spg_policy)
        
        for search in range(self.args['num_searches']):
            for spg in spGames:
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
                    
            expandable_spGames = [mappingIdx for mappingIdx in range(len(spGames)) if spGames[mappingIdx].node is not None]
                    
            if len(expandable_spGames) > 0:
                states = np.stack([spGames[mappingIdx].node.state for mappingIdx in expandable_spGames])
                
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    policy, value = self.model(
                        torch.tensor(self.game.get_encoded_state(states), device=self.model.device)
                    )
                policy = torch.softmax(policy, axis=1).cpu().numpy()
                value = value.cpu().numpy()
                
            for i, mappingIdx in enumerate(expandable_spGames):
                node = spGames[mappingIdx].node
                spg_policy, spg_value = policy[i], value[i]

                valid_moves = self.game.get_valid_moves(node.state)
                spg_policy = normalize_policy(spg_policy, valid_moves)

                node.expand(spg_policy)
                node.backpropagate(spg_value)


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
        self.mcts = MCTSParallel(game, args, model)
        self.writer = writer  # TensorBoard SummaryWriter
        self.use_amp = bool(self.args.get('use_amp', False) and self.model.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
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
            
            self.mcts.search(neutral_states, spGames)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                # Track exploration stats
                entropy = -np.sum(action_probs * np.log(action_probs + 1e-12))
                policy_entropies.append(entropy)

                spg.memory.append((spg.root.state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                valid_moves = self.game.get_valid_moves(spg.root.state)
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
        stats = {
            'game_lengths': game_lengths,
            'game_outcomes': game_outcomes,
            'num_games': len(game_outcomes),
            'avg_game_length': np.mean(game_lengths) if game_lengths else 0,
            'avg_disc_diff': float(np.mean(disc_diffs)) if disc_diffs else 0.0,
            'disc_diff_std': float(np.std(disc_diffs)) if disc_diffs else 0.0,
            'win_rate': np.mean([1 for o in game_outcomes if o == 1]) if game_outcomes else 0,
            'draw_rate': np.mean([1 for o in game_outcomes if o == 0]) if game_outcomes else 0,
            'loss_rate': np.mean([1 for o in game_outcomes if o == -1]) if game_outcomes else 0,
            'avg_policy_entropy': float(np.mean(policy_entropies)) if policy_entropies else 0.0,
            'avg_valid_moves': float(np.mean(valid_move_counts)) if valid_move_counts else 0.0,
            'pass_rate': float(pass_moves / len(policy_entropies)) if policy_entropies else 0.0,
            'total_moves': len(policy_entropies),
        }
        return return_memory, stats

    def train(self, memory):
        random.shuffle(memory)

        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0

        for batchIdx in range(0, len(memory), self.args['batch_size']):
            sample = memory[batchIdx:min(len(memory), batchIdx + self.args['batch_size'])]
            state, policy_targets, value_targets = zip(*sample)

            state, policy_targets, value_targets = np.array(state), np.array(policy_targets), np.array(value_targets).reshape(-1, 1)

            state = torch.tensor(state, dtype=torch.float32, device=self.model.device)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.model.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.model.device)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                out_policy, out_value = self.model(state)

                policy_loss = F.cross_entropy(out_policy, policy_targets)
                value_loss = F.mse_loss(out_value, value_targets)
                loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            if self.use_amp:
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

    def learn(self, start_iteration=0):
        """
        Main training loop with comprehensive logging.

        Args:
            start_iteration: Iteration to start from (for resume)
        """
        global_step = start_iteration * self.args['num_epochs']

        for iteration in range(start_iteration, self.args['num_iterations']):
            iter_start_time = time.time()

            logger.info(f"{'='*70}")
            logger.info(f"Starting Iteration {iteration + 1}/{self.args['num_iterations']}")
            logger.info(f"{'='*70}")

            # ============ Self-Play Phase ============
            logger.info(f"Self-play: Generating {self.args['num_selfplay_iterations']} games "
                       f"({self.args['num_parallel_games']} parallel)...")

            memory = []
            all_stats = []
            selfplay_start_time = time.time()

            self.model.eval()
            num_self_play_batches = self.args['num_selfplay_iterations'] // self.args['num_parallel_games']

            with trange(self.args['num_selfplay_iterations'], desc="Self-play games", unit="game") as pbar:
                for _ in range(num_self_play_batches):
                    batch_memory, batch_stats = self.selfPlay()
                    memory += batch_memory
                    all_stats.append(batch_stats)
                    # Each batch generates batch_stats['num_games'] games; update progress accordingly
                    pbar.update(batch_stats.get('num_games', self.args['num_parallel_games']))

            selfplay_time = time.time() - selfplay_start_time

            # Aggregate self-play statistics
            total_games = sum(s['num_games'] for s in all_stats)
            avg_game_length = np.mean([s['avg_game_length'] for s in all_stats])
            avg_disc_diff = np.mean([s['avg_disc_diff'] for s in all_stats]) if all_stats else 0.0
            disc_diff_std = np.mean([s['disc_diff_std'] for s in all_stats]) if all_stats else 0.0
            win_rate = np.mean([s['win_rate'] for s in all_stats])
            draw_rate = np.mean([s['draw_rate'] for s in all_stats])
            loss_rate = np.mean([s['loss_rate'] for s in all_stats])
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
            logger.info(f"Memory buffer: {len(memory):,} positions stored")

            # TensorBoard logging for self-play
            if self.writer:
                self.writer.add_scalar('selfplay/win_rate', win_rate, iteration)
                self.writer.add_scalar('selfplay/draw_rate', draw_rate, iteration)
                self.writer.add_scalar('selfplay/loss_rate', loss_rate, iteration)
                self.writer.add_scalar('selfplay/avg_game_length', avg_game_length, iteration)
                self.writer.add_scalar('selfplay/games_per_sec', games_per_sec, iteration)
                self.writer.add_scalar('selfplay/memory_size', len(memory), iteration)
                self.writer.add_scalar('selfplay/policy_entropy', avg_policy_entropy, iteration)
                self.writer.add_scalar('selfplay/avg_valid_moves', avg_valid_moves, iteration)
                self.writer.add_scalar('selfplay/pass_rate', pass_rate, iteration)
                self.writer.add_scalar('selfplay/disc_diff_mean', avg_disc_diff, iteration)
                self.writer.add_scalar('selfplay/disc_diff_std', disc_diff_std, iteration)
                self.writer.add_scalar('selfplay/total_moves', total_moves, iteration)
                self.writer.add_scalar('system/selfplay_time_sec', selfplay_time, iteration)
                self.writer.flush()  # Flush to disk immediately

            # ============ Training Phase ============
            logger.info(f"Training: {self.args['num_epochs']} epochs over {len(memory):,} samples")

            training_start_time = time.time()
            self.model.train()

            for epoch in trange(self.args['num_epochs'], desc="Training"):
                epoch_start_time = time.time()

                loss_dict = self.train(memory)

                epoch_time = time.time() - epoch_start_time
                samples_per_sec = len(memory) / epoch_time if epoch_time > 0 else 0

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
                    self.writer.flush()  # Flush to disk immediately

            training_time = time.time() - training_start_time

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
                self.writer.add_scalar('system/memory_buffer_mb', len(memory) * 48 / (1024 * 1024), iteration)
                self.writer.flush()  # Flush to disk immediately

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
            'num_res_blocks': game_config['num_res_blocks'],
            'num_hidden_channels': game_config['num_hidden_channels'],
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
            'num_res_blocks': 6,
            'num_hidden_channels': 96,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'C': 2.0,
            'num_searches': 96,
            'num_iterations': 20,
            'num_selfplay_iterations': 512,
            'num_parallel_games': 8,
            'num_epochs': 6,
            'batch_size': 128,
            'temperature': 1.2,
            'dirichlet_epsilon': 0.2,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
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
            'num_iterations': 10,
            'num_selfplay_iterations': 500,
            'num_parallel_games': 100,
            'num_epochs': 8,
            'batch_size': 128,
            'temperature': 1.25,
            'dirichlet_epsilon': 0.25,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
        }
    else:  # connect_four
        return {
            'game_name': 'connect_four',
            'num_res_blocks': 12,
            'num_hidden_channels': 192,
            'learning_rate': 0.0015,
            'weight_decay': 0.00025,
            'C': 2.5,
            'num_searches': 256,
            'num_iterations': 10,
            'num_selfplay_iterations': 500,
            'num_parallel_games': 100,
            'num_epochs': 8,
            'batch_size': 128,
            'temperature': 1.25,
            'dirichlet_epsilon': 0.25,
            'dirichlet_alpha': 0.3,
            'tensorboard_enabled': True,
            'tensorboard_root': 'runs',
            'use_amp': False,
            'use_compile': False,
            'cudnn_benchmark': False,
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
    parser.add_argument('--num-res-blocks', type=int,
                       help='Number of residual blocks in ResNet')
    parser.add_argument('--num-hidden', type=int,
                       help='Number of hidden channels in ResNet')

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

    # System
    parser.add_argument('--device', type=str, default='auto',
                       choices=['cuda', 'cpu', 'auto'],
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
        if value is not None and key in config:
            config[key] = value

    config = _normalize_config_keys(config)

    # Create game instance
    if config['game_name'] == 'tic_tac_toe':
        game = TicTacToe()
    elif config['game_name'] == 'othello':
        game = Othello()
    else:
        game = ConnectFour()

    logger.info(f"Game: {game} ({game.row_count}x{game.column_count}, action_size={game.action_size})")

    # Setup device
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # Create model
    model = ResNet(
        game,
        config['num_res_blocks'],
        config['num_hidden_channels'],
        device
    )
    if config.get('use_compile', False):
        try:
            model = torch.compile(model)
            logger.info("Model compiled with torch.compile()")
        except Exception as e:
            logger.warning(f"torch.compile failed, continuing without compile: {e}")

    param_count = count_parameters(model)
    logger.info(f"Model: ResNet(res_blocks={config['num_res_blocks']}, "
               f"hidden={config['num_hidden_channels']}) - {param_count/1e6:.1f}M parameters")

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
    }

    logger.info("Hyperparameters:")
    logger.info(f"  Iterations: {training_args['num_iterations']}")
    logger.info(f"  Self-play games: {training_args['num_selfplay_iterations']} ({training_args['num_parallel_games']} parallel)")
    logger.info(f"  MCTS searches: {training_args['num_searches']}")
    logger.info(f"  Training: {training_args['num_epochs']} epochs, batch_size={training_args['batch_size']}")
    logger.info(f"  Temperature: {training_args['temperature']}")
    logger.info(f"  AMP: {'on' if training_args['use_amp'] else 'off'}; compile: {'on' if config.get('use_compile', False) else 'off'}; cudnn.benchmark: {'on' if training_args['cudnn_benchmark'] else 'off'}")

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
