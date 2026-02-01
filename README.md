# AlphaZero From Scratch

An advanced implementation of the AlphaZero algorithm for classic board games, built with PyTorch. This repository provides a comprehensive, single-file training pipeline (`fullpipe.py`) that is highly configurable and supports parallel self-play.

![tictactoe](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/tictactoe.gif)
![connectfour](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/connectfour.gif)

## Features

- **Monolithic & Understandable**: The core logic is contained within `fullpipe.py`, making it easy to follow the entire pipeline from game logic to training.
- **Pluggable Games**: Easily switch between `TicTacToe`, `ConnectFour`, and `Othello`.
- **Parallel Self-Play**: Accelerates data generation by running multiple games in parallel.
- **Replay Buffer & DataLoader**: Fixed-size replay buffer with pinned-memory DataLoader keeps GPU fed.
- **Configurable**: Almost every hyperparameter can be controlled via `config.json` or CLI args.
- **PyTorch Native**: Leverages modern PyTorch features like `torch.compile()` and Automatic Mixed Precision (AMP) for performance.
- **Othello Acceleration**: Optional numba fast-path for valid move generation.
- **Arena Gating**: Optional self-play vs. best-model gate to avoid regressions.
- **Web UI**: Play against your trained models using a simple Flask-based web interface (`app.py`).

## Architecture Overview

The project is centered around `fullpipe.py`, which contains all the necessary components for AlphaZero. The `app.py` file serves as a frontend to interact with the trained models.

```mermaid
graph TD
    subgraph "Core Components"
        A[fullpipe.py]
        B[app.py]
    end

    subgraph "Data & Models"
        C["Game Checkpoints (*.pt)"]
        D["TensorBoard Logs (runs/)"]
    end

    subgraph "Learning & Prototyping"
        E["legacy/*.ipynb"]
    end

    A -- Trains & Saves --> C
    A -- Logs to --> D
    B -- Loads --> C
    E -- Educational Path --> A
```

## The AlphaZero Training Loop

The training process follows the classic AlphaZero loop: self-play, store, and train. This cycle is repeated for a configured number of iterations.

```mermaid
graph TD
    Start --> IterationLoop{For each iteration}
    IterationLoop --> SelfPlay(1. Generate Self-Play Games)
    SelfPlay --> Augment(2. Augment Game Data)
    Augment --> Store(3. Store in Replay Buffer)
    Store --> TrainingLoop{For each epoch}
    TrainingLoop --> Sample(4. Sample from Replay Buffer)
    Sample --> Train(5. Train Neural Network)
    Train --> TrainingLoop
    TrainingLoop -- End Epochs --> Evaluate(6. Evaluate Model)
    Evaluate --> Save(7. Save Checkpoint)
    Save --> IterationLoop
    IterationLoop -- End Iterations --> End
```

## Monte Carlo Tree Search (MCTS)

At the heart of AlphaZero's decision-making is the MCTS algorithm. At each move, it intelligently explores the game tree to find the best action.

```mermaid
graph TD
    StartSearch[Start MCTS Search at Root Node] --> Select
    subgraph "Repeat for N Searches"
        Select{1. Select leaf node using UCB score} --> CheckTerminal{Is node terminal?}
        CheckTerminal -- Yes --> Backpropagate[4. Backpropagate terminal value]
        CheckTerminal -- No --> Expand[2. Expand leaf node]
        Expand --> EvaluateNN[3. Evaluate new node with ResNet]
        EvaluateNN --> Backpropagate
        Backpropagate --> Select
    end
    Select -- Search Budget Exhausted --> GetProbs[Calculate Action Probabilities]
    GetProbs --> EndSearch[Return Probabilities]
```

## Getting Started

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/gvrubim/AlphaZeroFromScratch-main.git
    cd AlphaZeroFromScratch-main
    ```

2.  Create a Python environment and install dependencies with **uv** (recommended).

    Prereqs: Python 3.10+ and `uv` installed.

    Install `uv`:
    - Windows (PowerShell): `irm https://astral.sh/uv/install.ps1 | iex`
    - macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

    Create + activate a local virtualenv:
    - Windows (PowerShell):
      ```powershell
      uv venv
      .\.venv\Scripts\activate
      ```
    - macOS/Linux (bash/zsh):
      ```bash
      uv venv
      source .venv/bin/activate
      ```

    Install PyTorch (pick one):
    - NVIDIA CUDA (example: CUDA 12.1):
      ```bash
      uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
      ```
    - CPU-only:
      ```bash
      uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
      ```

    Install the remaining project dependencies:
    ```bash
    uv pip install -r requirements.txt
    ```

    Sanity check:
    ```bash
    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    python fullpipe.py --help
    ```

    Notes:
    - On Windows, `torch.compile` may require Triton; if it’s unavailable, this repo will automatically fall back to eager mode even if `--use-compile` is set.
    - `numba` is used for optional Othello speedups and the `mcts_backend=numba` scenarios.

### Training a Model

The main training script is `fullpipe.py`. Configuration is managed through `config.json` with command-line overrides.

-   To train a **Connect Four** model:
    ```bash
    python fullpipe.py --game connect_four
    ```

-   To train an **Othello/Reversi** model:
    ```bash
    python fullpipe.py --game othello
    python fullpipe.py --game othello --device cuda --batch-size 512 --num-parallel-games 256 --num-selfplay-iterations 4000 --num-searches 160
    ```

-   To train a **Tic-Tac-Toe** model:
    ```bash
    python fullpipe.py --game tic_tac_toe
    ```

-   To override specific hyperparameters:
    ```bash
    python fullpipe.py --game connect_four --num-iterations 50 --batch-size 1024
    ```

-   To tweak performance switches:
    ```bash
    # Enable AMP + torch.compile
    python fullpipe.py --game connect_four --use-amp --use-compile

    # Use async MCTS batching with a larger leaf batch
    python fullpipe.py --game othello --mcts-async --mcts-max-batch-size 64

    # Increase replay buffer and dataloader workers
    python fullpipe.py --game connect_four --memory-size 200000 --data-loader-workers 4
    ```

-   To resume training from a checkpoint:
    ```bash
    python fullpipe.py --game connect_four --resume model_10_ConnectFour.pt
    ```

Training progress is logged to console and TensorBoard. View TensorBoard with:
```bash
tensorboard --logdir runs
```

### Playing Against the Model

Once you have a trained model checkpoint (`.pt` file), you can play against it using the web UI.

1.  Run the Flask application:
    ```bash
    python app.py
    ```

2.  Open your web browser and navigate to `http://127.0.0.1:5001`.

The application will automatically load the latest appropriate model file from the root directory.

## Optimal Connect Four Analysis

Connect Four is solved, so this repo includes a perfect-play solver and an analysis script to compare
your models against optimal play for both **move quality** and **outcomes**.

The script supports three independent phases to avoid redundant work:

| Phase | What it does | When to run |
|-------|-------------|-------------|
| `solve` | Samples board positions and solves them with the perfect-play solver. Saves results to `solved_positions.npz`. | Once (expensive) |
| `evaluate` | Loads cached solutions, runs model inference, computes metrics, writes `summary.csv`. | Per model set (cheap) |
| `plot` | Reads CSVs and generates all plots. | Anytime (instant) |

### Quick start
```bash
# Run everything (solve → evaluate → plot) in one go
python analyze_optimal_connect_four.py --csv scenarios_connect_four.csv --outputs-dir outputs

# Or run phases separately for efficiency:
python analyze_optimal_connect_four.py --phase solve --stratified --positions 500
python analyze_optimal_connect_four.py --phase evaluate --csv scenarios_connect_four.csv --write-per-position
python analyze_optimal_connect_four.py --phase plot
```

### Common options
```bash
# Use MCTS for the model's move choice instead of raw policy
python analyze_optimal_connect_four.py --move-source mcts --mcts-searches 200

# Save per-position diagnostics (needed for regret-by-ply and calibration plots)
python analyze_optimal_connect_four.py --write-per-position

# Stratified sampling for balanced ply coverage
python analyze_optimal_connect_four.py --stratified

# Limit solver memory (default 2M entries)
python analyze_optimal_connect_four.py --max-tt-size 1000000

# Force solver backend (auto prefers numba if available)
python analyze_optimal_connect_four.py --solver-backend numba

# Reduce CI bootstrap cost for faster runs
python analyze_optimal_connect_four.py --ci-bootstrap 300

# Fast preset (midgame-only, no vs-opt, fewer CIs)
python analyze_optimal_connect_four.py --preset fast

# Force re-solve even if cached solutions exist
python analyze_optimal_connect_four.py --phase solve --regenerate

# Evaluate from the opening (slow)
python analyze_optimal_connect_four.py --vs-opt-start-min-ply 0 --vs-opt-start-max-ply 0
```

### Metrics
The script computes per-scenario metrics with confidence intervals:

| Metric | Description |
|--------|-------------|
| `top1_acc` | Fraction of positions where model picks an optimal move |
| `top3_acc` | Fraction where an optimal move is in model's top-3 |
| `avg_optimal_prob` | Mean policy mass on optimal moves |
| `avg_policy_entropy` | Mean Shannon entropy of policy distribution |
| `avg_regret` | Mean game-theoretic value lost per move |
| `regret_ply_early/mid/late` | Regret broken down by game phase |
| `value_mae` | Mean absolute error of value head vs optimal |
| `value_sign_acc` | Fraction with correct value sign |
| `vs_opt_score` | Win rate against optimal opponent |

### Outputs
- `analysis/optimal_connect_four/solved_positions.npz` — cached solver results (reusable)
- `analysis/optimal_connect_four/summary.csv` — aggregate metrics with confidence intervals
- `analysis/optimal_connect_four/per_position.csv` (when `--write-per-position`)
- **Plots** (all in `analysis/optimal_connect_four/`):
  - `plot_heatmap_*.png` — network size × search budget heatmaps
  - `plot_scaling_law.png` — compute proxy vs accuracy/score
  - `plot_regret_by_ply.png` — regret curves faceted by model size
  - `plot_value_calibration.png` — predicted vs optimal value scatter
  - `plot_grouped_*.png` — grouped bar charts with error bars
  - `plot_vs_opt_wdl.png` — W/D/L stacked bars by model size

### Notes on speed
The solver caches results in a bounded transposition table (default 2M entries). Positions are
solved once and cached to disk, so subsequent model evaluations skip the solver entirely.
Low-ply positions (near opening) are still expensive; the script solves positions in
deepest-first order to warm the cache. Use `--vs-opt-start-min-ply` / `--vs-opt-start-max-ply`
to control vs-optimal game starting depth.

Numba acceleration is auto-selected when available; for best performance use
`--solver-backend numba` with `--solver-workers 1` to maximize TT reuse.

## Configuration

The training pipeline uses `config.json` for default settings with command-line overrides via argparse.

### Configuration File (config.json)

The `config.json` file contains game-specific configurations (and can include Othello):

```json
{
  "games": {
    "connect_four": {
      "num_res_blocks": 12,
      "num_hidden_channels": 192,
      "optimizer": {
        "lr": 0.0015,
        "weight_decay": 0.00025
      },
          "args": {
            "C": 2.5,
            "num_searches": 256,
            "num_iterations": 60,
            "num_selfPlay_iterations": 4096,
            "num_parallel_games": 24,
            "num_epochs": 8,
            "batch_size": 512,
            "temperature": 0.95,
            "memory_size": 150000,
            "data_loader_workers": 2,
            "pin_memory": true,
            "mcts_async": false,
            "mcts_max_batch_size": 64,
            "arena_games": 20,
            "arena_interval": 1,
            "arena_win_rate": 0.55,
            ...
          }
        }
      }
}
```

### Command-Line Arguments

Override any configuration parameter via command line. Key recent flags:

- `--memory-size`: Replay buffer max length.
- `--data-loader-workers`: DataLoader worker count.
- `--pin-memory` / `--no-pin-memory`: Toggle pinned memory for DataLoader.
- `--mcts-async` / `--no-mcts-async`: Async-ready batching for parallel MCTS.
- `--mcts-max-batch-size`: Max leaves per NN batch during parallel MCTS.
- `--arena-games`: Games per arena evaluation.
- `--arena-interval`: Run arena every N iterations.
- `--arena-win-rate`: Acceptance threshold for promoting a new model.
- `--use-numba-othello` / `--no-numba-othello`: Toggle numba fast-path for Othello move gen.
- `--arch`: Select model (`resnet`, `conv`, `transformer`).
- `--num-transformer-layers`, `--num-attention-heads`: Transformer depth/heads when `--arch transformer`.

| Argument | Description | Example |
|----------|-------------|---------|
| `--game` | Game to train (required) | `--game connect_four` |
| `--num-iterations` | Total training iterations | `--num-iterations 50` |
| `--num-selfplay-iterations` | Games per iteration | `--num-selfplay-iterations 4096` |
| `--num-parallel-games` | Parallel self-play games | `--num-parallel-games 24` |
| `--num-searches` | MCTS simulations per move | `--num-searches 256` |
| `--batch-size` | Training batch size | `--batch-size 512` |
| `--learning-rate` | Optimizer learning rate | `--learning-rate 0.0015` |
| `--num-res-blocks` | ResNet residual blocks | `--num-res-blocks 12` |
| `--num-hidden` | ResNet hidden channels | `--num-hidden 192` |
| `--memory-size` | Replay buffer size | `--memory-size 200000` |
| `--data-loader-workers` | DataLoader workers | `--data-loader-workers 4` |
| `--pin-memory/--no-pin-memory` | DataLoader pin_memory toggle | `--no-pin-memory` |
| `--mcts-async/--no-mcts-async` | Async leaf batching in parallel MCTS | `--mcts-async` |
| `--mcts-max-batch-size` | Max leaves per NN batch | `--mcts-max-batch-size 64` |
| `--arena-games` | Arena games per evaluation | `--arena-games 20` |
| `--arena-interval` | Arena every N iterations | `--arena-interval 2` |
| `--arena-win-rate` | Acceptance threshold | `--arena-win-rate 0.55` |
| `--use-numba-othello/--no-numba-othello` | Toggle numba fast-path | `--no-numba-othello` |
| `--device` | Device (cuda/cpu/auto) | `--device cuda` |
| `--resume` | Resume from checkpoint | `--resume model_5_ConnectFour.pt` |
| `--log-level` | Logging level | `--log-level DEBUG` |
| `--use-amp/--no-amp` | Automatic Mixed Precision | `--use-amp` |
| `--use-compile/--no-compile` | torch.compile toggle | `--use-compile` |
| `--cudnn-benchmark` | Enable cuDNN autotuning | `--cudnn-benchmark` |

Run `python fullpipe.py --help` for a complete list of arguments.

## Experimental Workflow

This repository is designed for systematic studies of AlphaZero. The typical overflow involves three steps:

### 1. Define Experiments (`generate_scenarios.py`)
Create a set of experimental configurations (scenarios) covering different architectures and parameters.
```bash
python generate_scenarios.py
```
This generates `scenarios.csv`, which defines the hyperparameters for each run (e.g., `res_small_s16`, `tr_medium_s256`).

### 2. Run Training (`run_scenarios.py`)
Execute the scenarios defined in the CSV. Each scenario runs in its own isolated directory under `outputs/`.
```bash
# Run scenarios (incremental by default: skips scenarios whose `outputs/<scenario_id>/` folder already exists)
python run_scenarios.py --csv scenarios.csv

# Run a specific number of scenarios (e.g., for testing)
python run_scenarios.py --limit 1

# Re-run scenarios even if outputs already exist
python run_scenarios.py --run-all
```

### 3. Evaluate Results (`tournament.py`)
Run a round-robin tournament to evaluate the relative strength of your trained agents using an Elo rating system.
```bash
python tournament.py --csv scenarios.csv --games-per-pair 4
```

**Key Features:**
-   **Baselines**: Add `--include-baselines` to include `RandomAgent`, `GreedyMobilityAgent`, and `MinimaxAgent` (depth-3 alpha-beta) in the pool. This anchors your Elo ratings.
-   **Search Budgets**: Use `--search-presets 16,64,256` to evaluate the *same* trained model with different MCTS simulation counts during the tournament. This is crucial for studying the trade-off between network capacity and search depth.
-   **Analysis Outputs**: Results are saved to `analysis/tournament/`:
    -   `elo_leaderboard.csv`: Final rankings.
    -   `tournament_results.csv`: Aggregate win/loss stats.
    -   `game_results.csv`: Per-game metadata (outcome, moves, entropies).

### 4. Analysis
Visualize the results (learning curves, Elo ratings, entropy):
```bash
python analyze_scenarios.py --outputs-dir outputs --analysis-dir analysis
```

## Code Structure

-   `fullpipe.py`: The core training pipeline, including game logic, MCTS, neural network, and the main learning loop.
-   `app.py`: A Flask web server for playing against trained models.
-   `index.html`: The frontend for the web application.
-   `legacy/`: A directory containing Jupyter notebooks that show the incremental development of the concepts.
-   `runs/`: Default directory for TensorBoard log files.

## Original Resources

This implementation is based on the concepts and code from the following tutorial and papers:

-   **Original Tutorial**: [AlphaZero](https://github.com/foersterrobert/AlphaZero)
-   **AlphaZero Paper**: https://arxiv.org/pdf/1712.01815.pdf
-   **Paper Walkthrough**: https://youtu.be/0slFo1rV0EM
-   **MCTS Explained**: https://youtu.be/UXW2yZndl7U
-   **AlphaZero Explained**: https://youtu.be/62nq4Zsn8vc

## Optimal Connect Four Analysis (How To Run)

Run the optimal-play analysis with plots:
```bash
python analyze_optimal_connect_four.py --csv scenarios_connect_four.csv --outputs-dir outputs
```

Common options:
```bash
# Faster on your machine (GPU batching + multicore solver)
python analyze_optimal_connect_four.py --batch-size 256 --solver-workers 16

# Save per-position CSV + hist plots
python analyze_optimal_connect_four.py --write-per-position

# Evaluate from the opening (slow)
python analyze_optimal_connect_four.py --vs-opt-start-min-ply 0 --vs-opt-start-max-ply 0
```

Outputs:
- `analysis/optimal_connect_four/summary.csv`
- `analysis/optimal_connect_four/per_position.csv` (when `--write-per-position`)
- `analysis/optimal_connect_four/plot_*.png`
