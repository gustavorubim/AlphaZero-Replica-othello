"""
Analyze Connect Four models against perfect play (optimal solver).

Supports three phases that can run independently:
  --phase solve     Sample & solve positions (expensive, run once)
  --phase evaluate  Evaluate models against cached solutions (cheap per model)
  --phase plot      Generate plots from summary/per-position CSVs
  --phase all       Run all phases sequentially (default)

Outputs:
- solved_positions.npz: cached solver results (reusable across runs)
- summary.csv: aggregate metrics per scenario with confidence intervals
- per_position.csv (optional): per-position diagnostics
- plot_*.png: heatmaps, scaling law, regret-by-ply, calibration, grouped bars
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fullpipe import ConnectFour, ResNet, ConvNet, TransformerNet, MCTS
from connect_four_solver import ConnectFourSolver, board_to_bitboards, NUMBA_AVAILABLE, create_shared_tt, _next_power_of_2

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kw):
        return it

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda":
        if not torch.cuda.is_available():
            print("[warn] CUDA requested but not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_solver_backend(backend: str) -> Tuple[bool, str]:
    backend = backend.lower()
    if backend not in ("auto", "numba", "python"):
        return (NUMBA_AVAILABLE, "auto")
    if backend == "python":
        return (False, "python")
    if backend == "numba":
        if not NUMBA_AVAILABLE:
            print("[warn] Numba requested but not available; falling back to Python solver.")
            return (False, "python")
        return (True, "numba")
    # auto
    return (NUMBA_AVAILABLE, "numba" if NUMBA_AVAILABLE else "python")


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
    try:
        state_dict = torch.load(entry.checkpoint, map_location=device, weights_only=True)
    except TypeError:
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
            return TransformerNet(game, e.num_hidden_channels, e.num_transformer_layers, e.num_attention_heads, device)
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


# ---------------------------------------------------------------------------
# Position sampling
# ---------------------------------------------------------------------------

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


def sample_positions_stratified(game: ConnectFour, num_positions: int, min_ply: int, max_ply: int, seed: int, num_strata: int = 5) -> List[Tuple[np.ndarray, int, int]]:
    """Sample positions with equal representation across ply strata."""
    boundaries = np.linspace(min_ply, max_ply, num_strata + 1, dtype=int)
    per_stratum = num_positions // num_strata
    remainder = num_positions - per_stratum * num_strata
    positions: List[Tuple[np.ndarray, int, int]] = []
    for i in range(num_strata):
        lo, hi = int(boundaries[i]), int(boundaries[i + 1])
        n = per_stratum + (1 if i < remainder else 0)
        child_seed = 0 if seed == 0 else seed + i + 1
        positions.extend(sample_positions(game, n, lo, hi, child_seed))
    return positions


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------

def model_policy_and_value_batch(
    game: ConnectFour,
    model,
    states: List[np.ndarray],
    players: List[int],
) -> Tuple[List[np.ndarray], List[float]]:
    neutral_states = [game.change_perspective(s, p) for s, p in zip(states, players)]
    encoded = np.stack([game.get_encoded_state(s) for s in neutral_states]).astype(np.float32, copy=False)
    with torch.inference_mode():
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
    neutral = game.change_perspective(state, player)
    with torch.inference_mode():
        encoded = torch.tensor(game.get_encoded_state(neutral), dtype=torch.float32, device=model.device).unsqueeze(0)
        policy_logits, value = model(encoded)
    policy_probs = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
    valid = game.get_valid_moves(state)
    policy_probs = mask_and_normalize(policy_probs, valid)

    if move_source == "mcts" and mcts is not None:
        action_probs = mcts.search(neutral)
        move = int(np.argmax(action_probs))
        return move, action_probs, float(value.item())
    move = int(np.argmax(policy_probs))
    return move, policy_probs, float(value.item())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Wilson score interval for a proportion."""
    if total == 0:
        return 0.0, 0.0, 0.0
    p_hat = successes / total
    denom = 1 + z * z / total
    center = (p_hat + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / total + z * z / (4 * total * total)) / denom
    return center, max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    if len(values) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.array([np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(n_bootstrap)])
    alpha = (1 - ci) / 2
    return float(np.percentile(means, 100 * alpha)), float(np.percentile(means, 100 * (1 - alpha)))


# ---------------------------------------------------------------------------
# Phase 1: Solve positions
# ---------------------------------------------------------------------------

_WORKER_SOLVER: Optional[ConnectFourSolver] = None


def _init_worker(max_tt_size: int, use_numba: bool) -> None:
    """Initializer for each multiprocessing worker — creates a bounded solver."""
    global _WORKER_SOLVER
    _WORKER_SOLVER = ConnectFourSolver(max_tt_size=max_tt_size, use_numba=use_numba)


def _init_worker_shared(shm_names: Dict[str, str], tt_size: int) -> None:
    """Initializer for workers using shared-memory TT."""
    global _WORKER_SOLVER
    _WORKER_SOLVER = ConnectFourSolver.from_shared_tt(shm_names, tt_size)


def _solve_one(args_tuple: Tuple[np.ndarray, int, int]) -> Tuple[int, Dict[int, int], List[int], int]:
    """Solve a single position in a worker process. Returns (ply, move_values, best_moves, opt_val)."""
    state, player, ply = args_tuple
    solver = _WORKER_SOLVER if _WORKER_SOLVER is not None else ConnectFourSolver()
    position, mask = board_to_bitboards(state, player)
    mv = solver.evaluate_moves(position, mask)
    opt_val = max(mv.values()) if mv else 0
    best = [m for m, v in mv.items() if v == opt_val] if mv else []
    return ply, mv, best, opt_val


def phase_solve(args, game: ConnectFour, results_dir: Path) -> Path:
    """Sample and solve positions, save to disk."""
    cache_path = args.solved_cache or (results_dir / "solved_positions.npz")

    if cache_path.exists() and not args.regenerate:
        print(f"Using cached solutions from {cache_path}")
        return cache_path

    use_numba, backend_name = resolve_solver_backend(args.solver_backend)
    if args.min_ply <= 12:
        print("[warn] Solving near the opening can be extremely slow. Consider --min-ply >= 14 for faster runs.")

    print(f"Sampling {args.positions} analysis positions (ply {args.min_ply}-{args.max_ply})...")
    if args.stratified:
        positions = sample_positions_stratified(game, args.positions, args.min_ply, args.max_ply, args.seed)
    else:
        positions = sample_positions(game, args.positions, args.min_ply, args.max_ply, args.seed)

    print(f"Sampling {args.games_vs_opt} vs-optimal start positions (ply {args.vs_opt_start_min_ply}-{args.vs_opt_start_max_ply})...")
    vs_opt_positions = sample_positions(
        game, args.games_vs_opt,
        args.vs_opt_start_min_ply, args.vs_opt_start_max_ply,
        args.seed + 1 if args.seed else 0,
    )

    # Sort by ply descending (deeper = easier, warms caches for shallower)
    sorted_positions = sorted(positions, key=lambda t: t[2], reverse=True)

    n_workers = args.solver_workers
    if n_workers == 0:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    states = []
    players_list = []
    plys_list = []
    optimal_values = []
    move_values_list = []
    best_moves_list = []

    if n_workers > 1:
        shm_names = None
        shm_list = None
        tt_size_actual = None
        try:
            if use_numba:
                shm_names, shm_list, tt_size_actual = create_shared_tt(args.max_tt_size)
                print(f"Solving {len(sorted_positions)} positions with {n_workers} workers (shared TT={tt_size_actual})...")
                pool = mp.Pool(processes=n_workers, initializer=_init_worker_shared,
                               initargs=(shm_names, tt_size_actual))
            else:
                print(f"Solving {len(sorted_positions)} positions with {n_workers} workers (TT={args.max_tt_size} per worker)...")
                pool = mp.Pool(processes=n_workers, initializer=_init_worker,
                               initargs=(args.max_tt_size, use_numba))

            results_iter = pool.imap(_solve_one, sorted_positions, chunksize=max(1, len(sorted_positions) // (n_workers * 4)))
            for i, (ply, mv, best, opt_val) in enumerate(tqdm(results_iter, total=len(sorted_positions), desc="Solving")):
                state, player, _ = sorted_positions[i]
                states.append(state)
                players_list.append(player)
                plys_list.append(ply)
                optimal_values.append(opt_val)
                move_values_list.append(mv)
                best_moves_list.append(best)

            pool.close()
            pool.join()
        finally:
            if shm_list is not None:
                for shm in shm_list:
                    shm.close()
                    shm.unlink()
    else:
        solver = ConnectFourSolver(max_tt_size=args.max_tt_size, use_numba=use_numba)
        print(f"Solving {len(sorted_positions)} positions (single solver, sorted by ply desc)...")
        for state, player, ply in tqdm(sorted_positions, desc="Solving"):
            position, mask = board_to_bitboards(state, player)
            mv = solver.evaluate_moves(position, mask)
            opt_val = max(mv.values()) if mv else 0
            best = [m for m, v in mv.items() if v == opt_val] if mv else []

            states.append(state)
            players_list.append(player)
            plys_list.append(ply)
            optimal_values.append(opt_val)
            move_values_list.append(mv)
            best_moves_list.append(best)
        if hasattr(solver, "_tt"):
            print(f"Solver TT size: {len(solver._tt)}")

    # Save vs-optimal start positions (states only; solving happens at game-time)
    vs_opt_states = [s for s, _p, _ply in vs_opt_positions]
    vs_opt_players = [p for _s, p, _ply in vs_opt_positions]
    vs_opt_plys = [ply for _s, _p, ply in vs_opt_positions]

    results_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "positions": int(args.positions),
        "min_ply": int(args.min_ply),
        "max_ply": int(args.max_ply),
        "stratified": bool(args.stratified),
        "seed": int(args.seed),
        "games_vs_opt": int(args.games_vs_opt),
        "vs_opt_start_min_ply": int(args.vs_opt_start_min_ply),
        "vs_opt_start_max_ply": int(args.vs_opt_start_max_ply),
        "solver_backend": backend_name,
        "max_tt_size": int(args.max_tt_size),
    }

    np.savez_compressed(
        str(cache_path),
        states=np.array(states),
        players=np.array(players_list),
        plys=np.array(plys_list),
        optimal_values=np.array(optimal_values),
        move_values_json=json.dumps([{str(k): v for k, v in mv.items()} for mv in move_values_list]),
        best_moves_json=json.dumps(best_moves_list),
        vs_opt_states=np.array(vs_opt_states) if vs_opt_states else np.zeros((0, 6, 7), dtype=np.int8),
        vs_opt_players=np.array(vs_opt_players),
        vs_opt_plys=np.array(vs_opt_plys),
        meta_json=json.dumps(meta),
    )
    print(f"Saved {len(states)} solved positions + {len(vs_opt_states)} vs-opt starts to {cache_path}")
    return cache_path


def load_solved(cache_path: Path):
    """Load cached solver results."""
    data = np.load(str(cache_path), allow_pickle=True)
    states = data["states"]
    players = data["players"]
    plys = data["plys"]
    optimal_values = data["optimal_values"]
    move_values_list = [{int(k): v for k, v in mv.items()} for mv in json.loads(str(data["move_values_json"]))]
    best_moves_list = json.loads(str(data["best_moves_json"]))
    vs_opt_states = data["vs_opt_states"]
    vs_opt_players = data["vs_opt_players"]
    vs_opt_plys = data["vs_opt_plys"] if "vs_opt_plys" in data else np.zeros(len(vs_opt_players))
    meta = None
    if "meta_json" in data:
        try:
            meta = json.loads(str(data["meta_json"]))
        except Exception:
            meta = None
    return states, players, plys, optimal_values, move_values_list, best_moves_list, vs_opt_states, vs_opt_players, vs_opt_plys, meta


# ---------------------------------------------------------------------------
# Phase 2: Evaluate models
# ---------------------------------------------------------------------------

def play_vs_optimal(
    game: ConnectFour,
    model,
    solver: ConnectFourSolver,
    move_source: str,
    mcts: MCTS | None,
    start_positions: List[Tuple[np.ndarray, int]],
) -> Tuple[int, int, int]:
    wins = draws = losses = 0
    for state, model_player in start_positions:
        state = state.copy()
        player = model_player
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


def phase_evaluate(args, game: ConnectFour, results_dir: Path, cache_path: Path):
    """Evaluate models against cached solver results."""
    entries = load_scenarios(args.csv, args.outputs_dir)
    if not entries:
        print("No checkpoints found. Check --csv and --outputs-dir.")
        return

    device = resolve_device(args.device)

    # Load cached solutions
    (states, players_arr, plys, optimal_values, move_values_list,
     best_moves_list, vs_opt_states, vs_opt_players, _vs_opt_plys, meta) = load_solved(cache_path)

    players = players_arr.tolist()
    states_list = [states[i] for i in range(len(states))]
    plys_list = plys.tolist()
    optimal_values_list = optimal_values.tolist()

    # Prepare vs-optimal start positions
    cached_vs_opt = len(vs_opt_players)
    if meta:
        if int(meta.get("games_vs_opt", cached_vs_opt)) != int(args.games_vs_opt):
            print("[warn] Cached vs-opt starts were generated with a different --games-vs-opt.")
        if int(meta.get("vs_opt_start_min_ply", args.vs_opt_start_min_ply)) != int(args.vs_opt_start_min_ply) or \
           int(meta.get("vs_opt_start_max_ply", args.vs_opt_start_max_ply)) != int(args.vs_opt_start_max_ply):
            print("[warn] Cached vs-opt starts were generated with different ply bounds.")

    if args.games_vs_opt <= 0:
        vs_opt_starts = []
    elif cached_vs_opt == 0:
        print("[warn] Cached solver file has 0 vs-opt starts. Re-run --phase solve with --games-vs-opt > 0.")
        vs_opt_starts = []
    else:
        if args.games_vs_opt < cached_vs_opt:
            vs_opt_starts = [(vs_opt_states[i], int(vs_opt_players[i])) for i in range(args.games_vs_opt)]
        else:
            if args.games_vs_opt > cached_vs_opt:
                print(f"[warn] Requested {args.games_vs_opt} vs-opt games but cache has {cached_vs_opt}. Using cached.")
            vs_opt_starts = [(vs_opt_states[i], int(vs_opt_players[i])) for i in range(cached_vs_opt)]

    # Open per-position CSV for streaming
    per_pos_writer = None
    per_pos_file = None
    per_pos_fieldnames = [
        "scenario_id", "position_id", "ply", "player", "optimal_value",
        "model_value", "model_move", "model_move_value", "model_move_optimal",
        "optimal_moves", "optimal_prob", "regret", "policy_entropy", "board",
    ]
    if args.write_per_position:
        per_pos_path = results_dir / "per_position.csv"
        per_pos_file = per_pos_path.open("w", newline="")
        per_pos_writer = csv.DictWriter(per_pos_file, fieldnames=per_pos_fieldnames)
        per_pos_writer.writeheader()

    summary_fieldnames = [
        "scenario_id", "checkpoint", "arch", "num_res_blocks", "num_hidden_channels",
        "eval_num_searches", "param_count", "positions", "move_source",
        "top1_acc", "top1_acc_lo", "top1_acc_hi",
        "top3_acc",
        "avg_optimal_prob",
        "avg_policy_entropy",
        "avg_regret", "avg_regret_lo", "avg_regret_hi",
        "regret_ply_early", "regret_ply_mid", "regret_ply_late",
        "value_mae", "value_mae_lo", "value_mae_hi",
        "value_sign_acc", "value_sign_acc_lo", "value_sign_acc_hi",
        "vs_opt_games", "vs_opt_wins", "vs_opt_draws", "vs_opt_losses",
        "vs_opt_score", "vs_opt_score_lo", "vs_opt_score_hi",
    ]
    summary_rows: List[Dict[str, str]] = []

    use_numba, _backend_name = resolve_solver_backend(args.solver_backend)
    solver = ConnectFourSolver(max_tt_size=args.max_tt_size, use_numba=use_numba)

    for entry in entries:
        print(f"Evaluating {entry.scenario_id} ({entry.checkpoint.name})...")
        model = build_model(game, entry, device)
        param_count = sum(p.numel() for p in model.parameters())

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

        # Batch inference
        batch_size = max(1, int(args.batch_size))
        all_probs: List[np.ndarray] = []
        all_values: List[float] = []

        if args.move_source == "policy":
            for start in range(0, len(states_list), batch_size):
                chunk_states = states_list[start:start + batch_size]
                chunk_players = players[start:start + batch_size]
                probs, values = model_policy_and_value_batch(game, model, chunk_states, chunk_players)
                all_probs.extend(probs)
                all_values.extend(values)
        else:
            for state, player in zip(states_list, players):
                move, move_probs, model_value = select_model_move(game, model, state, player, args.move_source, mcts)
                all_probs.append(move_probs)
                all_values.append(float(model_value))

        # Compare against cached solutions
        correct_top1 = 0
        correct_top3 = 0
        optimal_prob_sum = 0.0
        entropy_sum = 0.0
        regret_values = []
        value_errors = []
        value_sign_correct = 0
        regrets_by_ply: Dict[str, List[float]] = {"early": [], "mid": [], "late": []}

        for idx in range(len(states_list)):
            probs = all_probs[idx]
            model_value = all_values[idx]
            opt_val = optimal_values_list[idx]
            mv = move_values_list[idx]
            best = best_moves_list[idx]
            ply = plys_list[idx]

            model_move = int(np.argmax(probs))
            chosen_value = mv.get(model_move, -1)
            regret = float(opt_val - chosen_value)

            # Top-1 accuracy
            if chosen_value == opt_val:
                correct_top1 += 1

            # Top-3 accuracy
            top3_moves = np.argsort(probs)[-3:][::-1].tolist()
            if any(mv.get(m, -99) == opt_val for m in top3_moves):
                correct_top3 += 1

            # Optimal probability mass
            opt_prob = float(sum(probs[m] for m in best)) if best else 0.0
            optimal_prob_sum += opt_prob

            # Policy entropy
            p = probs[probs > 0]
            entropy = float(-np.sum(p * np.log(p)))
            entropy_sum += entropy

            # Regret
            regret_values.append(regret)

            # Value error
            value_errors.append(abs(model_value - opt_val))
            if (opt_val == 0 and abs(model_value) < 0.33) or (opt_val > 0 and model_value > 0) or (opt_val < 0 and model_value < 0):
                value_sign_correct += 1

            # Regret by ply stratum
            if ply <= 14:
                regrets_by_ply["early"].append(regret)
            elif ply <= 22:
                regrets_by_ply["mid"].append(regret)
            else:
                regrets_by_ply["late"].append(regret)

            # Stream per-position row
            if per_pos_writer:
                per_pos_writer.writerow({
                    "scenario_id": entry.scenario_id,
                    "position_id": str(idx),
                    "ply": str(ply),
                    "player": str(players[idx]),
                    "optimal_value": str(opt_val),
                    "model_value": f"{model_value:.4f}",
                    "model_move": str(model_move),
                    "model_move_value": str(chosen_value),
                    "model_move_optimal": "1" if chosen_value == opt_val else "0",
                    "optimal_moves": "|".join(str(m) for m in best),
                    "optimal_prob": f"{opt_prob:.4f}",
                    "regret": f"{regret:.4f}",
                    "policy_entropy": f"{entropy:.4f}",
                    "board": board_to_string(states_list[idx]),
                })

        n = len(states_list)
        regret_arr = np.array(regret_values)
        value_err_arr = np.array(value_errors)

        # Confidence intervals
        _, top1_lo, top1_hi = wilson_ci(correct_top1, n)
        _, vsign_lo, vsign_hi = wilson_ci(value_sign_correct, n)
        regret_lo, regret_hi = bootstrap_ci(regret_arr, n_bootstrap=args.ci_bootstrap, seed=args.seed or 42)
        mae_lo, mae_hi = bootstrap_ci(value_err_arr, n_bootstrap=args.ci_bootstrap, seed=(args.seed or 42) + 1)

        # Vs-optimal games
        wins, draws, losses = 0, 0, 0
        if vs_opt_starts:
            wins, draws, losses = play_vs_optimal(game, model, solver, args.move_source, mcts, vs_opt_starts)
        total_games = wins + draws + losses
        score = (wins + 0.5 * draws) / total_games if total_games else 0.0
        if total_games:
            outcomes = np.array([1.0] * wins + [0.5] * draws + [0.0] * losses, dtype=np.float32)
            vs_lo, vs_hi = bootstrap_ci(outcomes, n_bootstrap=args.ci_bootstrap, seed=(args.seed or 42) + 2)
        else:
            vs_lo, vs_hi = 0.0, 0.0

        summary_rows.append({
            "scenario_id": entry.scenario_id,
            "checkpoint": str(entry.checkpoint),
            "arch": entry.arch,
            "num_res_blocks": str(entry.num_res_blocks),
            "num_hidden_channels": str(entry.num_hidden_channels),
            "eval_num_searches": str(eval_num_searches),
            "param_count": str(param_count),
            "positions": str(n),
            "move_source": args.move_source,
            "top1_acc": f"{correct_top1 / n:.4f}",
            "top1_acc_lo": f"{top1_lo:.4f}",
            "top1_acc_hi": f"{top1_hi:.4f}",
            "top3_acc": f"{correct_top3 / n:.4f}",
            "avg_optimal_prob": f"{optimal_prob_sum / n:.4f}",
            "avg_policy_entropy": f"{entropy_sum / n:.4f}",
            "avg_regret": f"{regret_arr.mean():.4f}",
            "avg_regret_lo": f"{regret_lo:.4f}",
            "avg_regret_hi": f"{regret_hi:.4f}",
            "regret_ply_early": f"{np.mean(regrets_by_ply['early']):.4f}" if regrets_by_ply["early"] else "",
            "regret_ply_mid": f"{np.mean(regrets_by_ply['mid']):.4f}" if regrets_by_ply["mid"] else "",
            "regret_ply_late": f"{np.mean(regrets_by_ply['late']):.4f}" if regrets_by_ply["late"] else "",
            "value_mae": f"{value_err_arr.mean():.4f}",
            "value_mae_lo": f"{mae_lo:.4f}",
            "value_mae_hi": f"{mae_hi:.4f}",
            "value_sign_acc": f"{value_sign_correct / n:.4f}",
            "value_sign_acc_lo": f"{vsign_lo:.4f}",
            "value_sign_acc_hi": f"{vsign_hi:.4f}",
            "vs_opt_games": str(total_games),
            "vs_opt_wins": str(wins),
            "vs_opt_draws": str(draws),
            "vs_opt_losses": str(losses),
            "vs_opt_score": f"{score:.4f}",
            "vs_opt_score_lo": f"{vs_lo:.4f}",
            "vs_opt_score_hi": f"{vs_hi:.4f}",
        })

        print(
            f"  top1={correct_top1/n:.3f} top3={correct_top3/n:.3f} "
            f"regret={regret_arr.mean():.3f} mae={value_err_arr.mean():.3f} "
            f"vs_opt={wins}-{draws}-{losses} params={param_count}"
        )

        # Free model memory
        del model
        if mcts is not None:
            del mcts
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if per_pos_file:
        per_pos_file.close()

    # Write summary CSV
    summary_path = results_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved summary to {summary_path}")
    return summary_rows


# ---------------------------------------------------------------------------
# Phase 3: Plots
# ---------------------------------------------------------------------------

def parse_scenario_grid(scenario_id: str) -> Optional[Tuple[str, int]]:
    """Extract (size_name, search_budget) from scenario_id like c4_res_tiny_s32."""
    m = re.match(r"c4_res_(\w+)_s(\d+)$", scenario_id)
    if m:
        return m.group(1), int(m.group(2))
    return None


SIZE_ORDER = ["tiny", "small", "medium", "large"]
BUDGET_ORDER = [2, 8, 16, 32, 128, 256]


def build_grid(rows: List[Dict[str, str]], metric_key: str) -> Optional[Tuple[np.ndarray, List[str], List[int]]]:
    """Build a 2D grid (sizes x budgets) from summary rows. Returns None if grid incomplete."""
    grid = np.full((len(SIZE_ORDER), len(BUDGET_ORDER)), np.nan)
    for row in rows:
        parsed = parse_scenario_grid(row["scenario_id"])
        if parsed is None:
            continue
        size, budget = parsed
        if size in SIZE_ORDER and budget in BUDGET_ORDER:
            si = SIZE_ORDER.index(size)
            bi = BUDGET_ORDER.index(budget)
            val = row.get(metric_key, "")
            if val:
                grid[si, bi] = float(val)
    if np.all(np.isnan(grid)):
        return None
    return grid, SIZE_ORDER, BUDGET_ORDER


def plot_heatmap(grid: np.ndarray, sizes: List[str], budgets: List[int], title: str, out_path: Path, cmap: str = "RdYlGn", fmt: str = ".3f"):
    fig, ax = plt.subplots(figsize=(max(7, len(budgets) * 1.1), max(4, len(sizes) * 0.9)))
    mask = np.isnan(grid)
    display = np.where(mask, 0, grid)
    im = ax.imshow(display, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels(budgets)
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels(sizes)
    ax.set_xlabel("MCTS search budget")
    ax.set_ylabel("Network size")
    for i in range(len(sizes)):
        for j in range(len(budgets)):
            if not mask[i, j]:
                ax.text(j, i, f"{grid[i, j]:{fmt}}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scaling_law(rows: List[Dict[str, str]], out_dir: Path):
    """X = param_count * searches (log scale), Y = top1_acc, colored by size."""
    size_colors = {"tiny": "#4C78A8", "small": "#F58518", "medium": "#54A24B", "large": "#E45756"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for metric_key, ax, ylabel in [
        ("top1_acc", axes[0], "Top-1 optimal move accuracy"),
        ("vs_opt_score", axes[1], "Score vs optimal"),
    ]:
        for row in rows:
            parsed = parse_scenario_grid(row["scenario_id"])
            if parsed is None:
                continue
            size, budget = parsed
            pc = float(row.get("param_count", 0))
            searches = float(row.get("eval_num_searches", 1))
            compute = pc * searches
            val = float(row.get(metric_key, 0))
            color = size_colors.get(size, "#999999")
            ax.scatter(compute, val, c=color, s=50, zorder=5, edgecolors="k", linewidths=0.5)
            ax.annotate(f"s{budget}", (compute, val), fontsize=6, xytext=(3, 3), textcoords="offset points")

        ax.set_xscale("log")
        ax.set_xlabel("Compute proxy (params × searches)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs compute")
        ax.grid(True, alpha=0.3)

    # Legend
    for size, color in size_colors.items():
        axes[0].scatter([], [], c=color, s=50, label=size, edgecolors="k", linewidths=0.5)
    axes[0].legend(title="Network", frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "plot_scaling_law.png", dpi=150)
    plt.close(fig)


def plot_regret_by_ply(per_pos_path: Path, out_dir: Path):
    """Faceted regret-by-ply line plots."""
    if not per_pos_path.exists():
        return

    data: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}  # size -> budget_str -> [(ply, regret)]
    with per_pos_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = parse_scenario_grid(row["scenario_id"])
            if parsed is None:
                continue
            size, budget = parsed
            ply = int(row["ply"])
            regret = float(row["regret"])
            data.setdefault(size, {}).setdefault(str(budget), []).append((ply, regret))

    if not data:
        return

    sizes_present = [s for s in SIZE_ORDER if s in data]
    if not sizes_present:
        return

    budget_colors = {
        "2": "#4C78A8", "8": "#F58518", "16": "#54A24B",
        "32": "#E45756", "128": "#B279A2", "256": "#FF9DA7",
    }

    fig, axes = plt.subplots(1, len(sizes_present), figsize=(5 * len(sizes_present), 4), sharey=True, squeeze=False)

    for si, size in enumerate(sizes_present):
        ax = axes[0][si]
        for budget_str in sorted(data[size].keys(), key=lambda x: int(x)):
            pts = data[size][budget_str]
            # Bin by ply
            ply_bins: Dict[int, List[float]] = {}
            for ply, regret in pts:
                ply_bins.setdefault(ply, []).append(regret)
            plys_sorted = sorted(ply_bins.keys())
            means = [np.mean(ply_bins[p]) for p in plys_sorted]
            color = budget_colors.get(budget_str, "#999999")
            ax.plot(plys_sorted, means, label=f"s={budget_str}", color=color, marker=".", markersize=3)

        ax.set_title(f"ResNet-{size}")
        ax.set_xlabel("Ply")
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.set_ylabel("Avg Regret")
        ax.legend(fontsize=7, frameon=False)

    fig.suptitle("Regret by ply depth", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_regret_by_ply.png", dpi=150)
    plt.close(fig)


def plot_value_calibration(per_pos_path: Path, out_dir: Path):
    """Predicted vs optimal value scatter, faceted by model size."""
    if not per_pos_path.exists():
        return

    data: Dict[str, List[Tuple[float, float, int]]] = {}  # size -> [(model_val, opt_val, budget)]
    with per_pos_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = parse_scenario_grid(row["scenario_id"])
            if parsed is None:
                continue
            size, budget = parsed
            model_val = float(row["model_value"])
            opt_val = float(row["optimal_value"])
            data.setdefault(size, []).append((model_val, opt_val, budget))

    sizes_present = [s for s in SIZE_ORDER if s in data]
    if not sizes_present:
        return

    fig, axes = plt.subplots(1, len(sizes_present), figsize=(5 * len(sizes_present), 4.5), squeeze=False)
    rng = np.random.default_rng(42)

    for si, size in enumerate(sizes_present):
        ax = axes[0][si]
        pts = data[size]
        model_vals = np.array([p[0] for p in pts])
        opt_vals = np.array([p[1] for p in pts])
        jitter = rng.uniform(-0.08, 0.08, len(opt_vals))
        ax.scatter(model_vals, opt_vals + jitter, alpha=0.15, s=8, c="#4C78A8")
        ax.plot([-1, 1], [-1, 1], "k--", alpha=0.5, linewidth=1)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.5, 1.5)
        ax.set_title(f"ResNet-{size}")
        ax.set_xlabel("Model predicted value")
        if si == 0:
            ax.set_ylabel("Optimal value (jittered)")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Value calibration", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_value_calibration.png", dpi=150)
    plt.close(fig)


def plot_grouped_bars(rows: List[Dict[str, str]], out_dir: Path):
    """Grouped bar charts for key metrics."""
    metrics = [
        ("top1_acc", "Top-1 Accuracy", "top1_acc_lo", "top1_acc_hi"),
        ("avg_regret", "Average Regret", "avg_regret_lo", "avg_regret_hi"),
        ("vs_opt_score", "Score vs Optimal", "vs_opt_score_lo", "vs_opt_score_hi"),
        ("avg_optimal_prob", "Prob Mass on Optimal", None, None),
    ]

    # Build lookup: (size, budget) -> row
    lookup: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in rows:
        parsed = parse_scenario_grid(row["scenario_id"])
        if parsed:
            lookup[parsed] = row

    sizes_present = [s for s in SIZE_ORDER if any((s, b) in lookup for b in BUDGET_ORDER)]
    budgets_present = [b for b in BUDGET_ORDER if any((s, b) in lookup for s in SIZE_ORDER)]

    if not sizes_present or not budgets_present:
        return

    budget_colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#FF9DA7"]

    for metric_key, ylabel, lo_key, hi_key in metrics:
        fig, ax = plt.subplots(figsize=(max(8, len(sizes_present) * 2.5), 5))
        x = np.arange(len(sizes_present))
        width = 0.8 / len(budgets_present)

        for bi, budget in enumerate(budgets_present):
            vals = []
            errs_lo = []
            errs_hi = []
            for size in sizes_present:
                row = lookup.get((size, budget))
                if row and row.get(metric_key):
                    v = float(row[metric_key])
                    vals.append(v)
                    if lo_key and hi_key and row.get(lo_key) and row.get(hi_key):
                        errs_lo.append(v - float(row[lo_key]))
                        errs_hi.append(float(row[hi_key]) - v)
                    else:
                        errs_lo.append(0)
                        errs_hi.append(0)
                else:
                    vals.append(0)
                    errs_lo.append(0)
                    errs_hi.append(0)

            color = budget_colors[bi % len(budget_colors)]
            offset = x + bi * width - 0.4 + width / 2
            if any(e > 0 for e in errs_lo + errs_hi):
                ax.bar(offset, vals, width, label=f"s={budget}", color=color,
                       yerr=[errs_lo, errs_hi], capsize=2, error_kw={"linewidth": 0.8})
            else:
                ax.bar(offset, vals, width, label=f"s={budget}", color=color)

        ax.set_xticks(x)
        ax.set_xticklabels(sizes_present)
        ax.set_xlabel("Network size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by network size and search budget")
        ax.legend(title="Search", fontsize=8, frameon=False)
        ax.grid(True, alpha=0.2, axis="y")
        fig.tight_layout()
        fig.savefig(out_dir / f"plot_grouped_{metric_key}.png", dpi=150)
        plt.close(fig)


def plot_wdl_stacked(rows: List[Dict[str, str]], out_dir: Path):
    """W/D/L stacked bars faceted by model size."""
    lookup: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in rows:
        parsed = parse_scenario_grid(row["scenario_id"])
        if parsed:
            lookup[parsed] = row

    sizes_present = [s for s in SIZE_ORDER if any((s, b) in lookup for b in BUDGET_ORDER)]
    budgets_present = [b for b in BUDGET_ORDER if any((s, b) in lookup for s in SIZE_ORDER)]

    if not sizes_present or not budgets_present:
        return

    fig, axes = plt.subplots(1, len(sizes_present), figsize=(4 * len(sizes_present), 4), sharey=True, squeeze=False)

    for si, size in enumerate(sizes_present):
        ax = axes[0][si]
        x = np.arange(len(budgets_present))
        win_rates = []
        draw_rates = []
        loss_rates = []
        for budget in budgets_present:
            row = lookup.get((size, budget))
            if row:
                total = int(row.get("vs_opt_games", 0))
                if total > 0:
                    w = int(row.get("vs_opt_wins", 0)) / total
                    d = int(row.get("vs_opt_draws", 0)) / total
                    l = int(row.get("vs_opt_losses", 0)) / total
                else:
                    w = d = l = 0
            else:
                w = d = l = 0
            win_rates.append(w)
            draw_rates.append(d)
            loss_rates.append(l)

        win_rates = np.array(win_rates)
        draw_rates = np.array(draw_rates)
        loss_rates = np.array(loss_rates)

        ax.bar(x, win_rates, color="#4C78A8", label="Win")
        ax.bar(x, draw_rates, bottom=win_rates, color="#9C755F", label="Draw")
        ax.bar(x, loss_rates, bottom=win_rates + draw_rates, color="#E45756", label="Loss")

        ax.set_xticks(x)
        ax.set_xticklabels(budgets_present, fontsize=8)
        ax.set_xlabel("Search budget")
        ax.set_title(f"ResNet-{size}")
        ax.set_ylim(0, 1.0)
        if si == 0:
            ax.set_ylabel("Rate")
            ax.legend(fontsize=7, frameon=False)

    fig.suptitle("W/D/L vs Optimal Opponent", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_vs_opt_wdl.png", dpi=150)
    plt.close(fig)


def phase_plot(args, results_dir: Path):
    """Generate all plots from summary CSV (and optionally per_position CSV)."""
    summary_path = results_dir / "summary.csv"
    if not summary_path.exists():
        print(f"No summary.csv found at {summary_path}. Run --phase evaluate first.")
        return

    rows: List[Dict[str, str]] = []
    with summary_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("summary.csv is empty.")
        return

    print(f"Generating plots from {len(rows)} scenarios...")

    # Heatmaps
    heatmap_metrics = [
        ("top1_acc", "Top-1 Accuracy", "RdYlGn"),
        ("avg_regret", "Average Regret", "RdYlGn_r"),
        ("value_mae", "Value MAE", "RdYlGn_r"),
        ("vs_opt_score", "Score vs Optimal", "RdYlGn"),
        ("avg_optimal_prob", "Prob Mass on Optimal Moves", "RdYlGn"),
        ("avg_policy_entropy", "Policy Entropy", "viridis"),
    ]
    for metric_key, title, cmap in heatmap_metrics:
        result = build_grid(rows, metric_key)
        if result is not None:
            grid, sizes, budgets = result
            plot_heatmap(grid, sizes, budgets, title, results_dir / f"plot_heatmap_{metric_key}.png", cmap=cmap)

    # Scaling law
    plot_scaling_law(rows, results_dir)

    # Grouped bars
    plot_grouped_bars(rows, results_dir)

    # W/D/L stacked
    plot_wdl_stacked(rows, results_dir)

    # Per-position plots (need per_position.csv)
    per_pos_path = results_dir / "per_position.csv"
    plot_regret_by_ply(per_pos_path, results_dir)
    plot_value_calibration(per_pos_path, results_dir)

    print(f"Plots saved to {results_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Connect Four models vs optimal play.")
    parser.add_argument("--preset", type=str, default=None, choices=["fast", "full"],
                        help="Apply a preset configuration (fast or full)")
    parser.add_argument("--phase", type=str, default="all", choices=["all", "solve", "evaluate", "plot"],
                        help="Phase to run (default: all)")
    parser.add_argument("--csv", type=Path, default=None, help="Scenario CSV file")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Outputs root")
    parser.add_argument("--results-dir", type=Path, default=Path("analysis/optimal_connect_four"), help="Results dir")
    parser.add_argument("--positions", type=int, default=500, help="Number of sampled positions")
    parser.add_argument("--min-ply", type=int, default=8, help="Min ply for sampled positions")
    parser.add_argument("--max-ply", type=int, default=30, help="Max ply for sampled positions")
    parser.add_argument("--stratified", action="store_true", help="Stratified ply sampling")
    parser.add_argument("--move-source", type=str, default="policy", choices=["policy", "mcts"],
                        help="Use policy head or MCTS for moves")
    parser.add_argument("--games-vs-opt", type=int, default=50, help="Games vs optimal opponent")
    parser.add_argument("--vs-opt-start-min-ply", type=int, default=8, help="Min ply for vs-opt starts")
    parser.add_argument("--vs-opt-start-max-ply", type=int, default=12, help="Max ply for vs-opt starts")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--mcts-searches", type=int, default=0, help="Override eval_num_searches (0=use scenario)")
    parser.add_argument("--c-puct", type=float, default=0.0, help="Override c_puct (0=use scenario)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Override temperature (0=use scenario)")
    parser.add_argument("--use-amp", action="store_true", help="Enable AMP")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (0=random)")
    parser.add_argument("--write-per-position", action="store_true", help="Write per-position CSV")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for inference")
    parser.add_argument("--max-tt-size", type=int, default=8_388_608, help="Max transposition table entries (rounded to power of 2)")
    parser.add_argument("--solver-workers", type=int, default=0, help="Parallel solver workers (0=auto)")
    parser.add_argument("--solver-backend", type=str, default="auto", choices=["auto", "numba", "python"],
                        help="Solver backend (auto picks numba if available)")
    parser.add_argument("--ci-bootstrap", type=int, default=1000, help="Bootstrap resamples for CI estimates")
    parser.add_argument("--solved-cache", type=Path, default=None, help="Path to solved positions cache")
    parser.add_argument("--regenerate", action="store_true", help="Force re-solve even if cache exists")
    return parser.parse_args()


def apply_preset(args):
    if args.preset is None:
        return args
    if args.preset == "fast":
        args.positions = 300
        args.min_ply = 16
        args.max_ply = 30
        args.games_vs_opt = 0
        args.stratified = True
        args.solver_backend = "numba"
        args.max_tt_size = min(args.max_tt_size, 300_000)
        args.ci_bootstrap = min(args.ci_bootstrap, 300)
        args.write_per_position = False
    elif args.preset == "full":
        args.positions = max(args.positions, 800)
        args.games_vs_opt = max(args.games_vs_opt, 50)
        args.stratified = True
        args.solver_backend = "numba"
    return args


def main():
    args = parse_args()
    args = apply_preset(args)
    game = ConnectFour()
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.csv is None:
        default_csv = Path("scenarios_connect_four.csv")
        args.csv = default_csv if default_csv.exists() else Path("scenarios.csv")

    if args.seed:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    phase = args.phase

    if phase in ("all", "solve"):
        cache_path = phase_solve(args, game, results_dir)
    else:
        cache_path = args.solved_cache or (results_dir / "solved_positions.npz")

    if phase in ("all", "evaluate"):
        if not cache_path.exists():
            print(f"No solved cache at {cache_path}. Run --phase solve first.")
            return
        phase_evaluate(args, game, results_dir, cache_path)

    if phase in ("all", "plot"):
        phase_plot(args, results_dir)


if __name__ == "__main__":
    main()
