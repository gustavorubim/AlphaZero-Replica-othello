"""
Connect Four perfect-play solver using bitboards and negamax with alpha-beta.

This is an on-demand solver (no precomputed database). It caches results in a
transposition table, which acts like a tablebase during analysis runs.

Supports two backends:
- Python (dict-based TT, no dependencies)
- Numba (JIT-compiled with numpy array TT, ~10-50x faster)

The Numba backend is auto-selected when numba is available. Pass use_numba=False
to force the Python backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Dict, List, Tuple
import itertools
import time

import numpy as np

# Optional numba acceleration (matching fullpipe.py pattern)
try:
    import numba
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    numba = None
    NUMBA_AVAILABLE = False


WIDTH = 7
HEIGHT = 6
HEIGHT1 = HEIGHT + 1

# Bitboard masks (7 columns, 6 rows + sentinel row).
BOTTOM_MASK = [1 << (c * HEIGHT1) for c in range(WIDTH)]
TOP_MASK = [1 << (HEIGHT - 1 + c * HEIGHT1) for c in range(WIDTH)]
COLUMN_MASK = [((1 << HEIGHT) - 1) << (c * HEIGHT1) for c in range(WIDTH)]
BOARD_MASK = sum(COLUMN_MASK)

MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6]

DEFAULT_MAX_TT_SIZE = 8_388_608  # 2^23, ~144MB total


def _next_power_of_2(n: int) -> int:
    """Round up to the next power of 2 (or return n if already a power of 2)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()

# Numpy constant arrays for JIT functions
_NB_BOTTOM = np.array(BOTTOM_MASK, dtype=np.int64)
_NB_TOP = np.array(TOP_MASK, dtype=np.int64)
_NB_COL = np.array(COLUMN_MASK, dtype=np.int64)
_NB_MOVE_ORDER = np.array(MOVE_ORDER, dtype=np.int64)
_NB_BOARD_MASK = np.int64(BOARD_MASK)

# Hash constants for TT (large primes)
_HASH_P1 = np.int64(0x5D588B656C078965)
_HASH_P2 = np.int64(0x2C4E19C753574F27)
_TT_PROBE_WINDOW = 16


# ─────────────────────────────────────────────────────────────────────────────
# Numba JIT functions
# ─────────────────────────────────────────────────────────────────────────────

if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _nb_is_winning(position):
        """Check if the given position bitboard has 4-in-a-row."""
        # Vertical
        m = position & (position >> np.int64(1))
        if m & (m >> np.int64(2)):
            return True
        # Horizontal
        m = position & (position >> np.int64(7))
        if m & (m >> np.int64(14)):
            return True
        # Diagonal /
        m = position & (position >> np.int64(6))
        if m & (m >> np.int64(12)):
            return True
        # Diagonal \
        m = position & (position >> np.int64(8))
        if m & (m >> np.int64(16)):
            return True
        return False

    @njit(cache=True)
    def _nb_can_win_col(position, mask, bottom, top, col_mask, c):
        """Check if playing in column c would win for position's owner."""
        if (mask & top[c]) != np.int64(0):
            return False
        move = (mask + bottom[c]) & col_mask[c]
        return _nb_is_winning(position | move)

    @njit(cache=True)
    def _nb_count_threats(position, mask, bottom, top, col_mask):
        """Count how many columns give an immediate win for `position`.
        Returns (threat_count, last_threat_col).
        """
        count = np.int8(0)
        last_col = np.int8(-1)
        for c in range(np.int64(7)):
            if (mask & top[c]) != np.int64(0):
                continue
            move = (mask + bottom[c]) & col_mask[c]
            if _nb_is_winning(position | move):
                count += np.int8(1)
                last_col = np.int8(c)
                if count >= np.int8(2):
                    return count, last_col
        return count, last_col

    @njit(cache=True)
    def _nb_mirror_bitboard(bb, col_mask):
        """Mirror a bitboard horizontally: swap columns 0<->6, 1<->5, 2<->4, 3 stays."""
        result = np.int64(0)
        for c in range(np.int64(7)):
            bits = bb & col_mask[c]
            mirror_c = np.int64(6) - c
            if mirror_c > c:
                shift = (mirror_c - c) * np.int64(7)  # HEIGHT1 = 7
                result |= bits << shift
            elif mirror_c < c:
                shift = (c - mirror_c) * np.int64(7)
                result |= bits >> shift
            else:
                result |= bits
        return result

    @njit(cache=True)
    def _nb_is_symmetric(position, mask, col_mask):
        """Check if the board is symmetric (mirror equals original)."""
        return (_nb_mirror_bitboard(position, col_mask) == position and
                _nb_mirror_bitboard(mask, col_mask) == mask)

    @njit(cache=True)
    def _nb_tt_hash(position, mask, tt_mask):
        """Compute hash index for the transposition table."""
        h = (position * _HASH_P1) ^ (mask * _HASH_P2)
        h = h & np.int64(0x7FFFFFFFFFFFFFFF)
        return h & tt_mask

    @njit(cache=True)
    def _nb_tt_lookup(tt_pos, tt_mask, tt_val, tt_occ, position, mask, tt_mask_val):
        """Look up a position in the TT. Returns (found, value)."""
        idx = _nb_tt_hash(position, mask, tt_mask_val)
        for i in range(_TT_PROBE_WINDOW):
            slot = (idx + np.int64(i)) & tt_mask_val
            if not tt_occ[slot]:
                return False, np.int8(0)
            if tt_pos[slot] == position and tt_mask[slot] == mask:
                return True, tt_val[slot]
        return False, np.int8(0)

    @njit(cache=True)
    def _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ, position, mask, value, tt_mask_val):
        """Store a position in the TT with linear probing."""
        idx = _nb_tt_hash(position, mask, tt_mask_val)
        for i in range(_TT_PROBE_WINDOW):
            slot = (idx + np.int64(i)) & tt_mask_val
            if not tt_occ[slot]:
                tt_pos[slot] = position
                tt_mask[slot] = mask
                tt_val[slot] = value
                tt_occ[slot] = True
                return
            if tt_pos[slot] == position and tt_mask[slot] == mask:
                tt_val[slot] = value
                return
        # All probe slots full — overwrite the first slot
        slot = idx & tt_mask_val
        tt_pos[slot] = position
        tt_mask[slot] = mask
        tt_val[slot] = value
        tt_occ[slot] = True

    @njit(cache=True)
    def _nb_negamax(position, mask, alpha, beta,
                    tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                    bottom, top, col_mask, move_order, board_mask,
                    s_pos, s_mask, s_alpha, s_beta, s_best, s_ci):
        """Iterative negamax with alpha-beta pruning, TT, threat detection,
        forced-move pruning, and improved move ordering.

        Uses an explicit stack (pre-allocated numpy arrays) to avoid
        C stack overflow on deep game trees (up to 42 plies).
        Stack arrays are passed in from callers for reuse.

        Additional stack arrays for move ordering:
        - s_moves: per-frame ordered move list (7 moves per frame)
        - s_nmoves: number of moves per frame
        - s_forced: forced blocking column (-1 if none)
        """
        MAX_DEPTH = 44
        # Move ordering stack: each frame has up to 7 ordered moves
        s_moves = np.empty(MAX_DEPTH * 7, dtype=np.int8)
        s_nmoves = np.empty(MAX_DEPTH, dtype=np.int8)
        s_forced = np.empty(MAX_DEPTH, dtype=np.int8)

        # Initialize root frame
        sp = np.int64(0)
        s_pos[0] = position
        s_mask[0] = mask
        s_alpha[0] = alpha
        s_beta[0] = beta
        s_best[0] = np.int8(-2)  # uninitialized marker
        s_ci[0] = np.int8(0)

        return_value = np.int8(0)
        has_return = False

        while sp >= np.int64(0):
            cur_pos = s_pos[sp]
            cur_mask = s_mask[sp]

            if has_return:
                # Child just returned — process its score
                has_return = False
                score = -return_value
                if score > s_best[sp]:
                    s_best[sp] = score
                if s_best[sp] > s_alpha[sp]:
                    s_alpha[sp] = s_best[sp]
                pruned = False
                if s_alpha[sp] >= s_beta[sp]:
                    pruned = True
                if s_best[sp] == np.int8(1):
                    pruned = True
                if pruned:
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, s_best[sp], tt_mask_val)
                    return_value = s_best[sp]
                    has_return = True
                    sp -= np.int64(1)
                    continue
                # Advance to next move
                s_ci[sp] += np.int8(1)

            # First visit — check TT, terminals, threats, build move list
            if s_best[sp] == np.int8(-2):
                found, cached_val = _nb_tt_lookup(
                    tt_pos, tt_mask, tt_val, tt_occ,
                    cur_pos, cur_mask, tt_mask_val)
                if found:
                    return_value = cached_val
                    has_return = True
                    sp -= np.int64(1)
                    continue

                # Opponent just won
                opp_pos = cur_pos ^ cur_mask
                if _nb_is_winning(opp_pos):
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, np.int8(-1), tt_mask_val)
                    return_value = np.int8(-1)
                    has_return = True
                    sp -= np.int64(1)
                    continue

                # Board full — draw
                if cur_mask == board_mask:
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, np.int8(0), tt_mask_val)
                    return_value = np.int8(0)
                    has_return = True
                    sp -= np.int64(1)
                    continue

                # Check if we can win immediately (before checking opponent threats)
                our_threats, _ = _nb_count_threats(
                    cur_pos, cur_mask, bottom, top, col_mask)
                if our_threats > np.int8(0):
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, np.int8(1), tt_mask_val)
                    return_value = np.int8(1)
                    has_return = True
                    sp -= np.int64(1)
                    continue

                # Threat detection: check if opponent has immediate wins
                opp_threats, opp_threat_col = _nb_count_threats(
                    opp_pos, cur_mask, bottom, top, col_mask)

                if opp_threats >= np.int8(2):
                    # Opponent has 2+ winning moves — unblockable loss
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, np.int8(-1), tt_mask_val)
                    return_value = np.int8(-1)
                    has_return = True
                    sp -= np.int64(1)
                    continue

                # Build ordered move list for this frame
                base = sp * np.int64(7)
                nm = np.int8(0)

                if opp_threats == np.int8(1):
                    # Forced move: must block the single threat
                    s_forced[sp] = opp_threat_col
                    if (cur_mask & top[opp_threat_col]) == np.int64(0):
                        s_moves[base] = opp_threat_col
                        nm = np.int8(1)
                else:
                    s_forced[sp] = np.int8(-1)
                    # Move ordering: blocking moves first, then center-out
                    # First pass: find columns where opponent wins (blocking moves)
                    for mi in range(np.int64(7)):
                        c = move_order[mi]
                        if (cur_mask & top[c]) != np.int64(0):
                            continue
                        move = (cur_mask + bottom[c]) & col_mask[c]
                        # Check if opponent would win in this column
                        # (i.e., after our move elsewhere, they'd play here)
                        # We want to prioritize blocking columns
                        new_mask = cur_mask | move
                        new_opp = cur_pos ^ cur_mask  # opponent's position
                        # Check if NOT playing here lets opponent win here next turn
                        if _nb_is_winning(new_opp | move):
                            # This is a blocking move — prioritize it
                            s_moves[base + nm] = np.int8(c)
                            nm += np.int8(1)
                    # Second pass: non-blocking moves in center-first order
                    for mi in range(np.int64(7)):
                        c = move_order[mi]
                        if (cur_mask & top[c]) != np.int64(0):
                            continue
                        # Skip if already added as blocking move
                        already = False
                        for k in range(nm):
                            if s_moves[base + k] == np.int8(c):
                                already = True
                                break
                        if not already:
                            s_moves[base + nm] = np.int8(c)
                            nm += np.int8(1)

                s_nmoves[sp] = nm
                s_best[sp] = np.int8(-1)
                s_ci[sp] = np.int8(0)

            # Try moves from ordered move list starting at s_ci[sp]
            found_move = False
            popped = False
            ci = s_ci[sp]
            base = sp * np.int64(7)
            nm = s_nmoves[sp]
            while ci < nm:
                c = s_moves[base + ci]
                move = (cur_mask + bottom[c]) & col_mask[c]
                # Instant win
                if _nb_is_winning(cur_pos | move):
                    _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                                 cur_pos, cur_mask, np.int8(1), tt_mask_val)
                    return_value = np.int8(1)
                    has_return = True
                    sp -= np.int64(1)
                    popped = True
                    break
                # "Recurse" — push child frame
                opp_pos = cur_pos ^ cur_mask
                new_mask = cur_mask | move
                s_ci[sp] = ci  # save current move index
                sp += np.int64(1)
                s_pos[sp] = opp_pos
                s_mask[sp] = new_mask
                s_alpha[sp] = -s_beta[sp - np.int64(1)]
                s_beta[sp] = -s_alpha[sp - np.int64(1)]
                s_best[sp] = np.int8(-2)
                s_ci[sp] = np.int8(0)
                found_move = True
                break
            # end while ci

            if popped:
                continue

            if not found_move:
                # All moves exhausted — return best
                _nb_tt_store(tt_pos, tt_mask, tt_val, tt_occ,
                             cur_pos, cur_mask, s_best[sp], tt_mask_val)
                return_value = s_best[sp]
                has_return = True
                sp -= np.int64(1)

        return return_value

    @njit(cache=True)
    def _nb_evaluate_moves(position, mask,
                           tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                           bottom, top, col_mask, move_order, board_mask):
        """Evaluate all legal moves. Returns int8[7] with -2 for illegal columns.

        Exploits board symmetry: if the board is symmetric, only evaluates
        columns 0-3 and mirrors results to columns 4-6.
        """
        MAX_DEPTH = 44
        s_pos = np.empty(MAX_DEPTH, dtype=np.int64)
        s_mask = np.empty(MAX_DEPTH, dtype=np.int64)
        s_alpha = np.empty(MAX_DEPTH, dtype=np.int8)
        s_beta = np.empty(MAX_DEPTH, dtype=np.int8)
        s_best = np.empty(MAX_DEPTH, dtype=np.int8)
        s_ci = np.empty(MAX_DEPTH, dtype=np.int8)

        values = np.full(7, np.int8(-2), dtype=np.int8)
        if mask == board_mask:
            return values

        symmetric = _nb_is_symmetric(position, mask, col_mask)
        opp_position = position ^ mask

        for ci in range(np.int64(7)):
            c = move_order[ci]
            # If symmetric, skip columns 4, 5, 6 (mirrors of 2, 1, 0)
            if symmetric and c > np.int64(3):
                continue
            if (mask & top[c]) != np.int64(0):
                continue
            move = (mask + bottom[c]) & col_mask[c]
            if _nb_is_winning(position | move):
                values[c] = np.int8(1)
            else:
                score = -_nb_negamax(opp_position, mask | move,
                                     np.int8(-1), np.int8(1),
                                     tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                                     bottom, top, col_mask, move_order,
                                     board_mask,
                                     s_pos, s_mask, s_alpha, s_beta, s_best, s_ci)
                values[c] = score

        # Mirror results for symmetric boards
        if symmetric:
            for c in range(np.int64(3)):
                mirror_c = np.int64(6) - c
                if values[c] != np.int8(-2) and values[mirror_c] == np.int8(-2):
                    # Only copy if mirror column is playable
                    if (mask & top[mirror_c]) == np.int64(0):
                        values[mirror_c] = values[c]

        return values

    @njit(cache=True)
    def _nb_board_to_bitboards(state, player):
        """Convert board array to (position, mask) bitboards."""
        position = np.int64(0)
        mask = np.int64(0)
        for r in range(HEIGHT):
            for c in range(WIDTH):
                cell = state[r, c]
                if cell == 0:
                    continue
                bit_row = (HEIGHT - 1) - r
                bit = np.int64(1) << np.int64(c * HEIGHT1 + bit_row)
                mask |= bit
                if cell == player:
                    position |= bit
        return position, mask

    @njit(cache=True)
    def _nb_solve_value(position, mask,
                        tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                        bottom, top, col_mask, move_order, board_mask):
        """Solve a position returning its value."""
        MAX_DEPTH = 44
        s_pos = np.empty(MAX_DEPTH, dtype=np.int64)
        s_mask = np.empty(MAX_DEPTH, dtype=np.int64)
        s_alpha = np.empty(MAX_DEPTH, dtype=np.int8)
        s_beta = np.empty(MAX_DEPTH, dtype=np.int8)
        s_best = np.empty(MAX_DEPTH, dtype=np.int8)
        s_ci = np.empty(MAX_DEPTH, dtype=np.int8)
        return _nb_negamax(position, mask, np.int8(-1), np.int8(1),
                           tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                           bottom, top, col_mask, move_order, board_mask,
                           s_pos, s_mask, s_alpha, s_beta, s_best, s_ci)

    @njit(cache=True)
    def _nb_best_move(position, mask,
                      tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                      bottom, top, col_mask, move_order, board_mask):
        """Return (best_col, value) for the position."""
        if mask == np.int64(0):
            return np.int64(3), np.int8(1)
        MAX_DEPTH = 44
        s_pos = np.empty(MAX_DEPTH, dtype=np.int64)
        s_mask = np.empty(MAX_DEPTH, dtype=np.int64)
        s_alpha = np.empty(MAX_DEPTH, dtype=np.int8)
        s_beta = np.empty(MAX_DEPTH, dtype=np.int8)
        s_best = np.empty(MAX_DEPTH, dtype=np.int8)
        s_ci = np.empty(MAX_DEPTH, dtype=np.int8)
        value = _nb_solve_value(position, mask,
                                tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                                bottom, top, col_mask, move_order, board_mask)
        for ci in range(np.int64(7)):
            c = move_order[ci]
            # Can play?
            if (mask & top[c]) != np.int64(0):
                continue
            move = (mask + bottom[c]) & col_mask[c]
            if _nb_is_winning(position | move):
                mv = np.int8(1)
            else:
                opp_position = position ^ mask
                mv = -_nb_negamax(opp_position, mask | move,
                                  np.int8(-1), np.int8(1),
                                  tt_pos, tt_mask, tt_val, tt_occ, tt_mask_val,
                                  bottom, top, col_mask, move_order,
                                  board_mask,
                                  s_pos, s_mask, s_alpha, s_beta, s_best, s_ci)
            if mv == value:
                return np.int64(c), value
        return np.int64(-1), value


# ─────────────────────────────────────────────────────────────────────────────
# Python backend (unchanged logic)
# ─────────────────────────────────────────────────────────────────────────────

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
    """Return (position, mask) bitboards for the player to move."""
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
    def __init__(self, max_tt_size: int = DEFAULT_MAX_TT_SIZE, use_numba: bool = True):
        self._use_numba = NUMBA_AVAILABLE and use_numba

        if self._use_numba:
            tt_size = _next_power_of_2(max_tt_size)
            self._tt_size = tt_size
            self._tt_mask_val = np.int64(tt_size - 1)
            self._tt_pos = np.zeros(tt_size, dtype=np.int64)
            self._tt_mask = np.zeros(tt_size, dtype=np.int64)
            self._tt_val = np.zeros(tt_size, dtype=np.int8)
            self._tt_occ = np.zeros(tt_size, dtype=np.bool_)
            # Store constant arrays as instance attrs for passing to JIT
            self._nb_bottom = _NB_BOTTOM
            self._nb_top = _NB_TOP
            self._nb_col = _NB_COL
            self._nb_move_order = _NB_MOVE_ORDER
            self._nb_board_mask = _NB_BOARD_MASK
        else:
            self._tt: Dict[Tuple[int, int], int] = {}
            self._max_tt_size = max_tt_size
            self._evict_counter = 0
            # Known solved result: first player wins from the empty board.
            self._tt[(0, 0)] = 1

        self.nodes = 0
        self.cache_hits = 0

    def clear_cache(self) -> None:
        if self._use_numba:
            self._tt_occ[:] = False
        else:
            self._tt.clear()

    # ── Python backend helpers (unchanged) ──────────────────────────────

    def _maybe_evict(self) -> None:
        if len(self._tt) > self._max_tt_size:
            # Avoid materializing all keys to reduce memory spikes.
            n_remove = len(self._tt) // 4
            keys = list(itertools.islice(self._tt.keys(), n_remove))
            for k in keys:
                del self._tt[k]

    def can_play(self, mask: int, col: int) -> bool:
        return (mask & TOP_MASK[col]) == 0

    def _negamax_py(self, position: int, mask: int, alpha: int, beta: int) -> int:
        key = (position, mask)
        if key in self._tt:
            self.cache_hits += 1
            return self._tt[key]

        self.nodes += 1
        self._evict_counter += 1
        if self._evict_counter >= 50_000:
            self._evict_counter = 0
            self._maybe_evict()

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
            score = -self._negamax_py(opp_position, mask | move, -beta, -alpha)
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

    # ── Public interface (dispatches to Numba or Python) ────────────────

    def solve_value(self, position: int, mask: int) -> int:
        if self._use_numba:
            return int(_nb_solve_value(
                np.int64(position), np.int64(mask),
                self._tt_pos, self._tt_mask, self._tt_val, self._tt_occ,
                self._tt_mask_val,
                self._nb_bottom, self._nb_top, self._nb_col,
                self._nb_move_order, self._nb_board_mask))
        return self._negamax_py(position, mask, -1, 1)

    def move_value(self, position: int, mask: int, col: int) -> int | None:
        if not self.can_play(mask, col):
            return None
        move = (mask + BOTTOM_MASK[col]) & COLUMN_MASK[col]
        if is_winning_position(position | move):
            return 1
        opp_position = position ^ mask
        if self._use_numba:
            return int(-_nb_solve_value(
                np.int64(opp_position), np.int64(mask | move),
                self._tt_pos, self._tt_mask, self._tt_val, self._tt_occ,
                self._tt_mask_val,
                self._nb_bottom, self._nb_top, self._nb_col,
                self._nb_move_order, self._nb_board_mask))
        return -self._negamax_py(opp_position, mask | move, -1, 1)

    def best_move(self, position: int, mask: int) -> Tuple[int, int]:
        if self._use_numba:
            col, val = _nb_best_move(
                np.int64(position), np.int64(mask),
                self._tt_pos, self._tt_mask, self._tt_val, self._tt_occ,
                self._tt_mask_val,
                self._nb_bottom, self._nb_top, self._nb_col,
                self._nb_move_order, self._nb_board_mask)
            return int(col), int(val)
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
        if self._use_numba:
            vals = _nb_evaluate_moves(
                np.int64(position), np.int64(mask),
                self._tt_pos, self._tt_mask, self._tt_val, self._tt_occ,
                self._tt_mask_val,
                self._nb_bottom, self._nb_top, self._nb_col,
                self._nb_move_order, self._nb_board_mask)
            result: Dict[int, int] = {}
            for c in range(7):
                if vals[c] != -2:
                    result[c] = int(vals[c])
            return result
        # Python backend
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
                values[col] = -self._negamax_py(opp_position, mask | move, -1, 1)
        return values

    def solve_state(self, state: np.ndarray, player: int) -> SolveResult:
        if self._use_numba:
            position, mask = _nb_board_to_bitboards(
                state.astype(np.int8), np.int8(player))
            position = np.int64(position)
            mask = np.int64(mask)
        else:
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
        cache_size = int(np.sum(self._tt_occ)) if self._use_numba else len(self._tt)
        return SolveResult(
            value=value,
            best_moves=best_moves,
            move_values=move_values,
            nodes=self.nodes,
            cache_size=cache_size,
            elapsed_s=elapsed,
        )

    def choose_optimal_move(self, state: np.ndarray, player: int) -> Tuple[int, int]:
        """Return (best_move, value) for the player to move."""
        if self._use_numba:
            position, mask = _nb_board_to_bitboards(
                state.astype(np.int8), np.int8(player))
            position = np.int64(position)
            mask = np.int64(mask)
        else:
            position, mask = board_to_bitboards(state, player)
        if mask == BOARD_MASK:
            return -1, 0
        return self.best_move(position, mask)

    @classmethod
    def from_shared_tt(cls, shm_names: Dict[str, str], tt_size: int) -> 'ConnectFourSolver':
        """Create a solver that attaches to an existing shared-memory TT.

        Args:
            shm_names: dict with keys 'pos', 'mask', 'val', 'occ' mapping to
                       SharedMemory names.
            tt_size: size of the TT (must be power of 2).
        """
        solver = cls.__new__(cls)
        solver._use_numba = True
        solver._tt_size = tt_size
        solver._tt_mask_val = np.int64(tt_size - 1)
        solver.nodes = 0
        solver.cache_hits = 0
        solver._nb_bottom = _NB_BOTTOM
        solver._nb_top = _NB_TOP
        solver._nb_col = _NB_COL
        solver._nb_move_order = _NB_MOVE_ORDER
        solver._nb_board_mask = _NB_BOARD_MASK

        # Attach to shared memory
        solver._shm_pos = shared_memory.SharedMemory(name=shm_names['pos'], create=False)
        solver._shm_mask = shared_memory.SharedMemory(name=shm_names['mask'], create=False)
        solver._shm_val = shared_memory.SharedMemory(name=shm_names['val'], create=False)
        solver._shm_occ = shared_memory.SharedMemory(name=shm_names['occ'], create=False)

        solver._tt_pos = np.ndarray(tt_size, dtype=np.int64, buffer=solver._shm_pos.buf)
        solver._tt_mask = np.ndarray(tt_size, dtype=np.int64, buffer=solver._shm_mask.buf)
        solver._tt_val = np.ndarray(tt_size, dtype=np.int8, buffer=solver._shm_val.buf)
        solver._tt_occ = np.ndarray(tt_size, dtype=np.bool_, buffer=solver._shm_occ.buf)

        return solver

    def close_shared(self) -> None:
        """Close shared memory handles (call from worker processes)."""
        for attr in ('_shm_pos', '_shm_mask', '_shm_val', '_shm_occ'):
            shm = getattr(self, attr, None)
            if shm is not None:
                shm.close()


def create_shared_tt(tt_size: int) -> Tuple[Dict[str, str], List[shared_memory.SharedMemory]]:
    """Create shared-memory arrays for a transposition table.

    Returns (shm_names, shm_list) where shm_names maps 'pos', 'mask', 'val', 'occ'
    to SharedMemory names, and shm_list contains the SharedMemory objects for cleanup.
    """
    tt_size = _next_power_of_2(tt_size)
    shm_pos = shared_memory.SharedMemory(create=True, size=tt_size * 8)  # int64
    shm_mask = shared_memory.SharedMemory(create=True, size=tt_size * 8)
    shm_val = shared_memory.SharedMemory(create=True, size=tt_size * 1)  # int8
    shm_occ = shared_memory.SharedMemory(create=True, size=tt_size * 1)  # bool

    # Zero-initialize
    pos_arr = np.ndarray(tt_size, dtype=np.int64, buffer=shm_pos.buf)
    mask_arr = np.ndarray(tt_size, dtype=np.int64, buffer=shm_mask.buf)
    val_arr = np.ndarray(tt_size, dtype=np.int8, buffer=shm_val.buf)
    occ_arr = np.ndarray(tt_size, dtype=np.bool_, buffer=shm_occ.buf)
    pos_arr[:] = 0
    mask_arr[:] = 0
    val_arr[:] = 0
    occ_arr[:] = False

    shm_names = {
        'pos': shm_pos.name,
        'mask': shm_mask.name,
        'val': shm_val.name,
        'occ': shm_occ.name,
    }
    return shm_names, [shm_pos, shm_mask, shm_val, shm_occ], tt_size
