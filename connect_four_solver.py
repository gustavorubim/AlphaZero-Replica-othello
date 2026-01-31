"""
Connect Four perfect-play solver using bitboards and negamax with alpha-beta.

This is an on-demand solver (no precomputed database). It caches results in a
transposition table, which acts like a tablebase during analysis runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import time

import numpy as np


WIDTH = 7
HEIGHT = 6
HEIGHT1 = HEIGHT + 1

# Bitboard masks (7 columns, 6 rows + sentinel row).
BOTTOM_MASK = [1 << (c * HEIGHT1) for c in range(WIDTH)]
TOP_MASK = [1 << (HEIGHT - 1 + c * HEIGHT1) for c in range(WIDTH)]
COLUMN_MASK = [((1 << HEIGHT) - 1) << (c * HEIGHT1) for c in range(WIDTH)]
BOARD_MASK = sum(COLUMN_MASK)

MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6]


def is_winning_position(position: int) -> bool:
    # Vertical
    m = position & (position >> 1)
    if m & (m >> 2):
        return True
    # Horizontal
    m = position & (position >> 7)
    if m & (m >> 14):
        return True
    # Diagonal /
    m = position & (position >> 6)
    if m & (m >> 12):
        return True
    # Diagonal \
    m = position & (position >> 8)
    if m & (m >> 16):
        return True
    return False


def board_to_bitboards(state: np.ndarray, player: int) -> Tuple[int, int]:
    """Return (position, mask) bitboards for the player to move.

    position: bitboard of current player's stones.
    mask: bitboard of all occupied stones.
    """
    position = 0
    mask = 0
    for r in range(HEIGHT):
        for c in range(WIDTH):
            cell = int(state[r, c])
            if cell == 0:
                continue
            bit_row = (HEIGHT - 1) - r
            bit = 1 << (c * HEIGHT1 + bit_row)
            mask |= bit
            if cell == player:
                position |= bit
    return position, mask


@dataclass
class SolveResult:
    value: int
    best_moves: List[int]
    move_values: Dict[int, int]
    nodes: int
    cache_size: int
    elapsed_s: float


class ConnectFourSolver:
    def __init__(self):
        self._tt: Dict[Tuple[int, int], int] = {}
        self.nodes = 0
        self.cache_hits = 0
        # Known solved result: first player wins from the empty board.
        self._tt[(0, 0)] = 1

    def clear_cache(self) -> None:
        self._tt.clear()

    def can_play(self, mask: int, col: int) -> bool:
        return (mask & TOP_MASK[col]) == 0

    def _negamax(self, position: int, mask: int, alpha: int, beta: int) -> int:
        key = (position, mask)
        if key in self._tt:
            self.cache_hits += 1
            return self._tt[key]

        self.nodes += 1

        # If opponent has already won, current player loses.
        if is_winning_position(position ^ mask):
            self._tt[key] = -1
            return -1

        if mask == BOARD_MASK:
            self._tt[key] = 0
            return 0

        best = -1
        opp_position = position ^ mask
        for col in MOVE_ORDER:
            if not self.can_play(mask, col):
                continue
            move = (mask + BOTTOM_MASK[col]) & COLUMN_MASK[col]
            if is_winning_position(position | move):
                self._tt[key] = 1
                return 1
            score = -self._negamax(opp_position, mask | move, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
            if best == 1:
                break

        self._tt[key] = best
        return best

    def solve_value(self, position: int, mask: int) -> int:
        return self._negamax(position, mask, -1, 1)

    def move_value(self, position: int, mask: int, col: int) -> int | None:
        if not self.can_play(mask, col):
            return None
        move = (mask + BOTTOM_MASK[col]) & COLUMN_MASK[col]
        if is_winning_position(position | move):
            return 1
        opp_position = position ^ mask
        return -self._negamax(opp_position, mask | move, -1, 1)

    def best_move(self, position: int, mask: int) -> Tuple[int, int]:
        if mask == 0:
            return 3, 1
        value = self.solve_value(position, mask)
        for col in MOVE_ORDER:
            mv = self.move_value(position, mask, col)
            if mv is None:
                continue
            if mv == value:
                return col, value
        return -1, value

    def evaluate_moves(self, position: int, mask: int) -> Dict[int, int]:
        values: Dict[int, int] = {}
        if mask == BOARD_MASK:
            return values
        opp_position = position ^ mask
        for col in MOVE_ORDER:
            if not self.can_play(mask, col):
                continue
            move = (mask + BOTTOM_MASK[col]) & COLUMN_MASK[col]
            if is_winning_position(position | move):
                values[col] = 1
            else:
                values[col] = -self._negamax(opp_position, mask | move, -1, 1)
        return values

    def solve_state(self, state: np.ndarray, player: int) -> SolveResult:
        position, mask = board_to_bitboards(state, player)
        self.nodes = 0
        self.cache_hits = 0
        start = time.perf_counter()
        move_values = self.evaluate_moves(position, mask)
        if not move_values:
            value = 0
            best_moves: List[int] = []
        else:
            value = max(move_values.values())
            best_moves = [m for m, v in move_values.items() if v == value]
        elapsed = time.perf_counter() - start
        return SolveResult(
            value=value,
            best_moves=best_moves,
            move_values=move_values,
            nodes=self.nodes,
            cache_size=len(self._tt),
            elapsed_s=elapsed,
        )

    def choose_optimal_move(self, state: np.ndarray, player: int) -> Tuple[int, int]:
        """Return (best_move, value) for the player to move."""
        position, mask = board_to_bitboards(state, player)
        if mask == BOARD_MASK:
            return -1, 0
        return self.best_move(position, mask)
