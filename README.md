# AlphaZero From Scratch

A PyTorch research implementation of AlphaZero for Othello/Reversi, Connect Four and Tic-Tac-Toe. The training pipeline combines self-play, Monte Carlo tree search (MCTS) and a learned policy/value network. It supports parallel self-play, configurable experiments and optional Numba acceleration.

[Experiment guide](docs/experiment-guide.md) · [Web interface](README_WEB_INTERFACE.md) · [Contributing](CONTRIBUTING.md)

## Quick start

Python 3.10+ and [uv](https://docs.astral.sh/uv/) are recommended. For a CPU-only setup on Linux/macOS:

```bash
git clone https://github.com/gustavorubim/AlphaZero-Replica-othello.git
cd AlphaZero-Replica-othello
uv venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python fullpipe.py --help
```

The help command does not train a model. For GPU setup, Windows activation and performance configuration, read the [experiment guide](docs/experiment-guide.md).

## Train or explore

Training can be resource-intensive; select the game and adjust the iteration/search budget using the CLI and [config.json](config.json).

```bash
python fullpipe.py --game othello
python fullpipe.py --game connect_four
python fullpipe.py --game tic_tac_toe
```

With a trained checkpoint, run the Flask UI:

```bash
python app.py
```

Open http://127.0.0.1:5001 locally. Load only checkpoints you trust. See the [web interface guide](README_WEB_INTERFACE.md).

## Connect Four evaluation

[analyze_optimal_connect_four.py](analyze_optimal_connect_four.py) compares checkpoints with the perfect-play solver using position solving, model evaluation and plotting. The solve phase can be expensive. [Reproduction commands, metrics and caveats](docs/experiment-guide.md#optimal-connect-four-analysis) are in the experiment guide. This is a research implementation; no independent performance guarantee is implied.

## Repository map

- [fullpipe.py](fullpipe.py): game logic, MCTS, network and training.
- [connect_four_solver.py](connect_four_solver.py): perfect-play solver.
- [generate_scenarios.py](generate_scenarios.py), [run_scenarios.py](run_scenarios.py), [tournament.py](tournament.py): experiments.
- [legacy/](legacy/): earlier notebooks.
- [docs/experiment-guide.md](docs/experiment-guide.md): retained architecture diagrams and full original workflow.

## Attribution and reuse

Based on the [AlphaZero paper](https://arxiv.org/abs/1712.01815) and [Robert Foerster's tutorial](https://github.com/foersterrobert/AlphaZero). No repository-wide license is declared; upstream materials may have separate conditions. Check rights before redistribution or reuse.
