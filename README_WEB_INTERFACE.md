# AlphaZero Connect Four Web Interface

A web-based interface to play Connect Four against your trained AlphaZero agent with live MCTS visualization.

## Features

- Play Connect Four against your trained model (`model_7_ConnectFour.pt`)
- Live MCTS search visualization showing the decision-making process
- Real-time tree exploration statistics
- Policy probability display for top actions
- Adjustable MCTS search depth (4-256 simulations, default 600)

## Quick Start

### Prerequisites

Make sure you have the required dependencies installed:
```bash
pip install flask torch numpy
```

### Running the Application

1. Make sure `model_7_ConnectFour.pt` is in the same directory as `app.py`

2. Start the Flask server:
```bash
python app.py
```

3. Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### Command-Line Options

```bash
python app.py --help
```

Available options:
- `--host`: Host interface (default: 127.0.0.1)
- `--port`: Port number (default: 5000)
- `--debug`: Run in debug mode

Example:
```bash
python app.py --host 0.0.0.0 --port 8080
```

## How It Works

The web interface uses the same approach as your terminal script:

1. **Game Setup**: Creates a Connect Four game instance
2. **Model Loading**: Loads your pre-trained model (`model_7_ConnectFour.pt`)
3. **MCTS Configuration**: Uses the same parameters as your terminal script:
   - C: 2 (exploration constant)
   - num_searches: 600 (default)
   - dirichlet_epsilon: 0 (no noise for inference)
   - dirichlet_alpha: 0.3

4. **Gameplay**:
   - You play as player 1 (red circles)
   - The agent plays as player -1 (blue circles)
   - Each move triggers MCTS search with live visualization
   - The agent selects the action with highest visit count

## Configuration

To modify game settings, edit the `GAME_CONFIGS` dictionary in `app.py`:

```python
GAME_CONFIGS = {
    "connect_four": {
        "game_class": ConnectFour,
        "model_path": "model_7_ConnectFour.pt",  # Change model path here
        "num_res_blocks": 9,
        "num_hidden_channels": 128,
        "mcts_args": {
            'C': 2,                      # Exploration constant
            'num_searches': 600,         # Default search iterations
            'dirichlet_epsilon': 0.,     # No exploration noise
            'dirichlet_alpha': 0.3       # Dirichlet parameter
        }
    }
}
```

## Troubleshooting

### Model Not Found

If you see `[WARN] Model file model_7_ConnectFour.pt not found`:
- Make sure the model file is in the same directory as `app.py`
- Or update the `model_path` in `GAME_CONFIGS` to point to the correct location

### Port Already in Use

If port 5000 is already in use:
```bash
python app.py --port 5001
```

### Slow MCTS Search

If the agent takes too long to move:
- Reduce the number of MCTS searches using the slider in the web interface
- Or modify the default `num_searches` in `GAME_CONFIGS`

## Architecture

- **Backend**: Flask server (`app.py`)
  - Manages game sessions
  - Runs MCTS search
  - Streams search progress via Server-Sent Events (SSE)

- **Frontend**: Single-page HTML/CSS/JavaScript (`index.html`)
  - Interactive game board
  - Real-time MCTS visualization
  - Policy probability display

- **Game Logic**: From `fullpipe.py`
  - ConnectFour game rules
  - ResNet neural network
  - MCTS implementation

## Differences from Terminal Script

The web interface is essentially the same as your terminal script, but with:
- A graphical board instead of text output
- Live MCTS search visualization
- Ability to adjust search depth on the fly
- Session management for multiple games

The core logic (model loading, MCTS search, move selection) is identical.
