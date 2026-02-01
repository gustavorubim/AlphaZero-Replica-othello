# Evaluation Enhancement Plan

## Problem Summary
The `analyze_optimal_connect_four.py` script OOMs and runs too long because: (1) the pure-Python solver's transposition table grows unboundedly, and each multiprocessing worker has its own copy; (2) positions are re-solved for every model even though solutions are model-independent; (3) `_solver_task` does redundant solver calls. The plots and metrics are also too basic for the 4x6 (model_size x search_budget) grid analysis.

## Files Modified
- `connect_four_solver.py` — bounded transposition table
- `analyze_optimal_connect_four.py` — phases, metrics, plots, memory fixes

---

## Checklist

### 1. Solver Memory Fix (`connect_four_solver.py`)
- [x] Add `max_tt_size` parameter to `ConnectFourSolver.__init__()` (default 2,000,000 entries)
- [x] Add `_maybe_evict()` that clears ~25% of entries when limit is exceeded
- [x] Call `_maybe_evict()` inside `_negamax` every 50,000 nodes
- [x] Keep `clear_cache()` as-is

### 2. Two-Phase Architecture (`analyze_optimal_connect_four.py`)
- [x] Add `--phase {all,solve,evaluate,plot}` CLI argument
- [x] Implement `phase_solve`: sample positions, solve with single solver (sorted by ply desc), save to `solved_positions.npz`
- [x] Implement `phase_evaluate`: load cached solutions, batch-infer per model, compare against cached optimal, compute metrics, stream per-position CSV
- [x] Implement `phase_plot`: read summary.csv + per_position.csv, generate all plots
- [x] Default `--phase all` runs solve → evaluate → plot sequentially
- [x] Add `--solved-cache PATH` and `--regenerate` flags
- [x] GPU cleanup: `del model; torch.cuda.empty_cache()` between models
- [x] Stream per_position_rows to CSV incrementally instead of accumulating in memory

### 3. Fix `_solver_task` Redundancy
- [x] Replaced multiprocessing with single-process solver using `evaluate_moves()` once per position
- [x] Removed redundant `solve_value()` + `move_value()` + `solve_state()` triple-call pattern

### 4. Statistical Rigor & New Metrics
- [x] Increase defaults: `--positions 500`, `--games-vs-opt 50`
- [x] Add `--stratified` flag for stratified ply sampling (5 equal strata across ply range)
- [x] Add Wilson score confidence intervals for proportions (top1_acc, value_sign_acc, vs_opt_score)
- [x] Add bootstrap CI (1000 resamples) for continuous metrics (avg_regret, value_mae)
- [x] Add `_lo` / `_hi` columns to summary.csv
- [x] New metric: `top3_acc` — fraction where model's top-3 moves include an optimal move
- [x] New metric: `avg_optimal_prob` — mean policy mass on optimal moves
- [x] New metric: `avg_policy_entropy` — mean Shannon entropy of policy
- [x] New metrics: `regret_ply_early` (8-14), `regret_ply_mid` (15-22), `regret_ply_late` (23-30)
- [x] New metric: `param_count` — total model parameters
- [x] Include `num_res_blocks`, `num_hidden_channels`, `eval_num_searches` in summary.csv

### 5. Enhanced Plots
- [x] Heatmaps (model_size × search_budget): `plot_heatmap_{metric}.png` for top1_acc, avg_regret, value_mae, vs_opt_score, avg_optimal_prob, avg_policy_entropy
- [x] Scaling law plot: `plot_scaling_law.png` — X=param_count×searches (log), Y=metric, color by model size
- [x] Regret by ply: `plot_regret_by_ply.png` — faceted by model size, one line per search budget
- [x] Value calibration: `plot_value_calibration.png` — predicted vs optimal value scatter, faceted by model size
- [x] Grouped bar charts: `plot_grouped_{metric}.png` — grouped by model size, bars=search budgets, with CI error bars
- [x] W/D/L stacked bars: `plot_vs_opt_wdl.png` — faceted by model size, grouped by search budget

### 6. New CLI Arguments
- [x] `--phase {all,solve,evaluate,plot}` (default: all)
- [x] `--max-tt-size INT` (default: 2000000)
- [x] `--stratified` (stratified ply sampling)
- [x] `--solved-cache PATH` (default: results_dir/solved_positions.npz)
- [x] `--regenerate` (force re-solve even if cache exists)

### 7. Verification
- [x] Syntax check: both files parse without errors
- [x] Import check: all functions importable, `wilson_ci` and `parse_scenario_grid` return correct values
- [x] Bounded TT eviction: tested with small `max_tt_size`, entries correctly evicted
- [ ] Smoke test: `python analyze_optimal_connect_four.py --csv smoke_scenarios_cf.csv --positions 20 --games-vs-opt 5`
- [ ] Phase test: run `--phase solve`, `--phase evaluate`, `--phase plot` separately
- [ ] Full run: `python analyze_optimal_connect_four.py --csv scenarios_connect_four.csv --positions 500 --games-vs-opt 50 --stratified`
- [ ] Inspect all generated plots in `analysis/optimal_connect_four/`
