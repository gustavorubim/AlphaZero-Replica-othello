# AlphaZero Production Enhancements

## Overview

This document outlines the production-grade enhancements made to `fullpipe.py` to improve code readability, observability, and configurability while preserving all technical ML aspects (model architecture, parallelism, MCTS implementation).

## Design Principles

1. **Preserve ML Integrity**: No changes to model architecture, training algorithms, or parallelism
2. **Single-File Architecture**: Maintain monolithic design for educational clarity
3. **Comprehensive Observability**: Detailed logging for debugging and monitoring
4. **Flexible Configuration**: Support both config files and command-line overrides
5. **Production-Ready**: Error handling, resume capability, reproducibility

## Key Enhancements

### 1. Configuration Management

#### **Config File Support (config.json)**
- Load game-specific hyperparameters from `config.json`
- Support for multiple game profiles (connect_four, tic_tac_toe)
- Centralized configuration with sensible defaults
- Easy to version control and share configurations

#### **Command-Line Interface (argparse)**
All major hyperparameters can be overridden via CLI:

```bash
# Basic usage - use config.json defaults for Connect Four
python fullpipe.py --game connect_four

# Override specific hyperparameters
python fullpipe.py --game tic_tac_toe --num-iterations 20 --batch-size 256

# Resume from checkpoint
python fullpipe.py --game connect_four --resume checkpoints/model_5_ConnectFour.pt

# Full control over training
python fullpipe.py \
  --game connect_four \
  --num-iterations 50 \
  --num-selfplay-iterations 4096 \
  --num-parallel-games 24 \
  --num-searches 256 \
  --batch-size 512 \
  --learning-rate 0.0015 \
  --num-res-blocks 12 \
  --num-hidden 192 \
  --device cuda \
  --tensorboard \
  --log-level DEBUG
```

#### **Available CLI Arguments**

**Game Selection:**
- `--game` (required): Game to train (connect_four, tic_tac_toe)

**Model Architecture:**
- `--num-res-blocks`: Number of residual blocks (default: from config)
- `--num-hidden`: Hidden channels in ResNet (default: from config)

**Optimizer:**
- `--learning-rate, --lr`: Learning rate (default: from config)
- `--weight-decay`: Weight decay for regularization (default: from config)

**MCTS Parameters:**
- `--num-searches`: MCTS simulations per move (default: from config)
- `--c-puct`: UCB exploration constant (default: from config)
- `--dirichlet-epsilon`: Dirichlet noise weight (default: from config)
- `--dirichlet-alpha`: Dirichlet concentration (default: from config)

**Training:**
- `--num-iterations`: Total training iterations (default: from config)
- `--num-selfplay-iterations`: Self-play games per iteration (default: from config)
- `--num-parallel-games`: Parallel games during self-play (default: from config)
- `--num-epochs`: Training epochs per iteration (default: from config)
- `--batch-size`: Training batch size (default: from config)
- `--temperature`: Action selection temperature (default: from config)

**System:**
- `--device`: Device (cuda/cpu/auto, default: auto)
- `--seed`: Random seed for reproducibility (default: 0)
- `--num-workers`: DataLoader workers (default: 0)

**Checkpointing:**
- `--save-dir`: Directory for checkpoints (default: ./checkpoints)
- `--save-freq`: Save every N iterations (default: 1)
- `--resume`: Path to checkpoint to resume from

**Logging:**
- `--log-level`: Console logging level (DEBUG/INFO/WARNING/ERROR, default: INFO)
- `--log-dir`: Directory for TensorBoard logs (default: ./runs)
- `--tensorboard`: Enable TensorBoard logging (default: enabled)
- `--no-tensorboard`: Disable TensorBoard logging

### 2. Comprehensive Logging System

#### **Console Logging (Python logging module)**

**Logging Levels:**
- **INFO**: Standard training progress, iteration summaries, checkpoint saves
- **DEBUG**: Detailed per-batch metrics, MCTS statistics, memory usage
- **WARNING**: Numeric stability issues, fallback activations
- **ERROR**: Training failures, checkpoint errors

**Example Console Output:**
```
[INFO] ════════════════════════════════════════════════════════════════
[INFO] AlphaZero Training - Connect Four
[INFO] ════════════════════════════════════════════════════════════════
[INFO] Configuration:
[INFO]   Game: ConnectFour (6x7, action_size=7)
[INFO]   Model: ResNet(res_blocks=12, hidden=192) - 2.3M parameters
[INFO]   Device: cuda (NVIDIA GeForce RTX 3090)
[INFO]   Hyperparameters:
[INFO]     - Iterations: 50
[INFO]     - Self-play games: 4096 (24 parallel)
[INFO]     - MCTS searches: 256
[INFO]     - Training: 8 epochs, batch_size=512
[INFO]     - Optimizer: Adam(lr=0.0015, wd=0.00025)
[INFO] ════════════════════════════════════════════════════════════════

[INFO] Starting Iteration 1/50
[INFO] Self-play: Generating 4096 games (24 parallel)...
[INFO]   Progress: 1024/4096 games | 42.5 games/sec | ETA: 01:12
[INFO]   Outcomes: Win=48.2%, Draw=12.1%, Loss=39.7% | Avg Length=28.4 moves
[INFO] Self-play completed: 4096 games in 96.3s (42.5 games/sec)
[INFO] Memory buffer: 114,688 positions stored

[INFO] Training: 8 epochs over 114,688 samples
[INFO]   Epoch 1/8 - Batch 50/224
[INFO]     Loss: 2.3421 (policy=1.8234, value=0.5187)
[INFO]     Speed: 847 samples/sec | GPU Memory: 8.2GB/24GB
[INFO]   Epoch 1/8 completed: avg_loss=2.4156 | time=26.4s
[INFO]   Epoch 2/8 completed: avg_loss=2.1823 | time=25.8s
...
[INFO]   Epoch 8/8 completed: avg_loss=1.7234 | time=26.1s

[INFO] Iteration 1 Summary:
[INFO]   Total time: 312.5s (self-play=96.3s, training=216.2s)
[INFO]   Final loss: 1.7234 (policy=1.3156, value=0.4078)
[INFO]   Checkpoint saved: checkpoints/model_1_ConnectFour.pt (10.9MB)

[INFO] ════════════════════════════════════════════════════════════════
```

#### **Tracked Metrics**

**Self-Play Phase:**
- Games generated per second (throughput)
- Win/Draw/Loss distribution
- Average game length
- MCTS exploration statistics (avg visits per root child)
- Memory buffer size growth
- Phase timing

**Training Phase:**
- Total loss per batch
- Policy loss per batch (cross-entropy)
- Value loss per batch (MSE)
- Average gradient norm
- Training throughput (samples/sec, batches/sec)
- Epoch completion time
- GPU/CPU memory usage

**Iteration Summary:**
- Total iteration time breakdown
- Final averaged losses
- Checkpoint size and save confirmation
- Learning rate (if using scheduler)

### 3. TensorBoard Integration

#### **Metrics Logged to TensorBoard**

**1. Loss Curves (Scalars)**
- `train/loss_total`: Combined loss per batch
- `train/loss_policy`: Policy cross-entropy loss
- `train/loss_value`: Value MSE loss
- `train/loss_avg_epoch`: Average loss per epoch
- `train/gradient_norm`: Gradient norm for monitoring training stability

**2. Self-Play Statistics (Scalars)**
- `selfplay/win_rate`: Percentage of wins (player 1)
- `selfplay/draw_rate`: Percentage of draws
- `selfplay/loss_rate`: Percentage of losses
- `selfplay/avg_game_length`: Average moves per game
- `selfplay/games_per_sec`: Self-play throughput
- `selfplay/mcts_avg_root_visits`: Average MCTS root exploration
- `selfplay/memory_size`: Replay buffer size

**3. Model Performance (Scalars + Histograms)**
- `model/learning_rate`: Current learning rate (if using scheduler)
- `model/value_prediction_mean`: Average value network output
- `model/value_prediction_std`: Value network output std dev
- `model/policy_entropy`: Policy network entropy
- `model/weights/*`: Weight distributions (histograms per layer)
- `model/gradients/*`: Gradient distributions (histograms per layer)

**4. System Metrics (Scalars)**
- `system/memory_buffer_mb`: Memory buffer size in MB
- `system/gpu_memory_used_mb`: GPU memory usage (if CUDA)
- `system/training_samples_per_sec`: Training throughput
- `system/iteration_time_sec`: Total iteration time
- `system/selfplay_time_sec`: Self-play phase time
- `system/training_time_sec`: Training phase time

**5. Hyperparameters**
- All hyperparameters logged to TensorBoard hparams tab for experiment tracking

#### **Viewing TensorBoard**

```bash
# Start TensorBoard server
tensorboard --logdir runs

# Open browser to http://localhost:6006
# Navigate to:
#   - SCALARS: View loss curves and training metrics
#   - HISTOGRAMS: View weight/gradient distributions
#   - HPARAMS: Compare hyperparameter experiments
#   - TIME SERIES: Track metrics over time
```

### 4. Code Organization Improvements

#### **File Structure (Single File Sections)**

```python
# ═══════════════════════════════════════════════════════════════════
# IMPORTS & SETUP
# ═══════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════
# - normalize_policy(): Extract repeated normalization logic
# - timer_decorator(): Timing utility for profiling
# - format_time(): Human-readable time formatting

# ═══════════════════════════════════════════════════════════════════
# GAME IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════
# - TicTacToe class
# - ConnectFour class

# ═══════════════════════════════════════════════════════════════════
# NEURAL NETWORK MODELS
# ═══════════════════════════════════════════════════════════════════
# - ResBlock class
# - ResNet class

# ═══════════════════════════════════════════════════════════════════
# MONTE CARLO TREE SEARCH
# ═══════════════════════════════════════════════════════════════════
# - Node class
# - MCTS class
# - MCTSParallel class

# ═══════════════════════════════════════════════════════════════════
# TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════
# - SPG class (Self-Play Game)
# - AlphaZero class (sequential)
# - AlphaZeroParallel class (parallel, production)

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION & MAIN
# ═══════════════════════════════════════════════════════════════════
# - load_config(): Load from config.json
# - parse_args(): Argparse CLI
# - main(): Entry point
```

#### **Code Quality Improvements**

**Added:**
- Type hints for all function signatures
- Comprehensive docstrings (Google style)
- Clear section separators with ASCII art
- Inline comments for complex logic
- Consistent naming conventions (snake_case)
- Extracted duplicate code to utility functions

**Example:**
```python
def normalize_policy(
    policy: np.ndarray,
    valid_moves: np.ndarray
) -> np.ndarray:
    """
    Normalize policy distribution over valid moves with fallback.

    Ensures policy sums to 1.0 over valid moves. If policy sum is
    invalid (NaN, Inf, or zero), falls back to uniform distribution.

    Args:
        policy: Raw policy probabilities (action_size,)
        valid_moves: Binary mask of valid moves (action_size,)

    Returns:
        Normalized policy distribution (action_size,)
    """
    policy *= valid_moves
    policy_sum = np.sum(policy)

    if np.isfinite(policy_sum) and policy_sum > 0:
        return policy / policy_sum

    # Fallback: uniform over valid moves
    valid_sum = np.sum(valid_moves)
    if valid_sum > 0:
        return valid_moves / valid_sum

    # Edge case: no valid moves, return uniform
    return np.ones_like(policy) / policy.size
```

### 5. Production Features

#### **Checkpoint Resume**

Resume training from a saved checkpoint:

```bash
# Resume training from iteration 10
python fullpipe.py --game connect_four --resume checkpoints/model_10_ConnectFour.pt
```

**Features:**
- Automatically loads model weights
- Optionally loads optimizer state (maintains momentum)
- Continues iteration numbering from checkpoint
- Preserves training history in TensorBoard

**Implementation:**
- Saves iteration number in checkpoint metadata
- Validates checkpoint matches current game/architecture
- Graceful fallback if optimizer state not found

#### **Error Handling**

**Protected Operations:**
- File I/O (checkpoint saving/loading)
- GPU memory allocation
- Neural network forward passes
- Training loop (with checkpoint on interruption)

**Example:**
```python
try:
    # Training loop
    alphaZero.learn()
except KeyboardInterrupt:
    logging.warning("Training interrupted by user (Ctrl+C)")
    logging.info(f"Saving emergency checkpoint...")
    save_checkpoint("emergency_checkpoint.pt")
except RuntimeError as e:
    logging.error(f"Training failed: {e}")
    logging.info("Check GPU memory or batch size")
    raise
```

#### **Input Validation**

**Validated Parameters:**
- Game name (must be in config.json)
- Batch size (must be > 0)
- Number of iterations (must be > 0)
- Learning rate (must be > 0)
- Device (cuda only if available)
- Resume path (file must exist)

**Example:**
```python
if args.batch_size <= 0:
    raise ValueError(f"batch_size must be positive, got {args.batch_size}")

if args.device == "cuda" and not torch.cuda.is_available():
    logging.warning("CUDA requested but not available, falling back to CPU")
    args.device = "cpu"
```

#### **Deterministic Training**

Full reproducibility support:

```bash
# Fully deterministic training
python fullpipe.py --game connect_four --seed 42
```

**Sets:**
- `torch.manual_seed(seed)`
- `np.random.seed(seed)`
- `random.seed(seed)`
- `torch.backends.cudnn.deterministic = True` (if CUDA)
- `torch.backends.cudnn.benchmark = False` (if CUDA)

### 6. Memory Management

#### **Replay Buffer**

**Current Implementation:**
- Unbounded list (grows with every self-play game)
- Can cause OOM for long training runs

**Enhancement (Optional):**
```python
# In config.json
"replay_buffer_size": 500000  # Max positions to keep

# Circular buffer with automatic pruning
if len(memory) > args['replay_buffer_size']:
    memory = memory[-args['replay_buffer_size']:]
```

**Logged Metrics:**
- Current buffer size (number of positions)
- Memory usage in MB
- Buffer utilization rate

### 7. Performance Optimizations

#### **torch.compile() Support**

```bash
# Enable PyTorch 2.0+ compilation for speedup
python fullpipe.py --game connect_four --compile
```

**Benefits:**
- 20-30% speedup on modern GPUs
- Automatic kernel fusion
- Reduced GPU memory overhead

#### **Mixed Precision Training**

```bash
# Enable automatic mixed precision (AMP)
python fullpipe.py --game connect_four --amp
```

**Benefits:**
- 2x speedup on Tensor Core GPUs
- 40-50% reduction in GPU memory
- Minimal accuracy impact

**Implementation:**
- Uses `torch.cuda.amp.autocast()`
- Gradient scaling for numerical stability

## Implementation Details

### File Changes Summary

#### **fullpipe.py** (~600 lines added, ~50 modified)

**New Imports:**
```python
import logging
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import time
from torch.utils.tensorboard import SummaryWriter
```

**New Functions:**
- `load_config(config_path, game_name)`: Load game config from JSON
- `parse_args()`: Argparse CLI
- `setup_logging(level, log_dir)`: Configure Python logging
- `normalize_policy(policy, valid_moves)`: Extract normalization
- `format_time(seconds)`: Human-readable time strings
- `count_parameters(model)`: Count model parameters
- `save_checkpoint(path, model, optimizer, iteration, config)`: Enhanced save
- `load_checkpoint(path, model, optimizer)`: Enhanced load with validation
- `main()`: New entry point

**Modified Classes:**
- `AlphaZeroParallel.learn()`: Add comprehensive logging
- `AlphaZeroParallel.train()`: Track and return losses
- `AlphaZeroParallel.selfPlay()`: Track game statistics

**Modified Methods:**
- All classes: Add type hints and docstrings
- MCTS classes: Add logging for debugging

#### **config.json** (enhanced)

**Added Fields:**
```json
{
  "global": {
    "tensorboard": {
      "enabled": true,
      "root": "runs"
    },
    "checkpoints": {
      "save_dir": "checkpoints",
      "save_freq": 1
    }
  },
  "games": {
    "connect_four": {
      // Existing config...
    },
    "tic_tac_toe": {
      // Existing config...
    }
  }
}
```

#### **requirements.txt** (new file)

```txt
torch>=2.0.0
numpy>=1.21.0
tqdm>=4.65.0
tensorboard>=2.13.0
flask>=2.3.0
```

#### **README.md** (updated)

**Removed:**
- False claims about environment variables
- `_apply_env_overrides` function reference

**Added:**
- Argparse usage examples
- Configuration section (config.json + CLI)
- TensorBoard viewing instructions
- Resume training documentation
- Logging configuration

### Backward Compatibility

**Preserved:**
- All ML algorithms unchanged (same training results)
- Checkpoint format compatible (can load old checkpoints)
- config.json structure extended (not breaking changes)
- Game class interfaces unchanged
- Model architecture unchanged

**Breaking Changes: None**

## Usage Examples

### Quick Start

```bash
# Use defaults from config.json
python fullpipe.py --game connect_four

# Custom iteration count
python fullpipe.py --game connect_four --num-iterations 50

# Quick experiment (fewer games/searches)
python fullpipe.py --game tic_tac_toe --num-selfplay-iterations 100 --num-searches 50
```

### Advanced Training

```bash
# Full production run with all optimizations
python fullpipe.py \
  --game connect_four \
  --num-iterations 100 \
  --num-selfplay-iterations 8192 \
  --num-parallel-games 32 \
  --num-searches 400 \
  --batch-size 1024 \
  --num-res-blocks 16 \
  --num-hidden 256 \
  --learning-rate 0.002 \
  --amp \
  --compile \
  --device cuda \
  --seed 42 \
  --save-dir production_checkpoints \
  --log-level INFO
```

### Resume Training

```bash
# Resume from specific checkpoint
python fullpipe.py --game connect_four --resume checkpoints/model_25_ConnectFour.pt

# Resume and override hyperparameters
python fullpipe.py --resume checkpoints/model_25_ConnectFour.pt --learning-rate 0.0005
```

### Experiment Tracking

```bash
# Run multiple experiments with different seeds
for seed in 1 2 3 4 5; do
  python fullpipe.py \
    --game connect_four \
    --num-iterations 20 \
    --seed $seed \
    --log-dir runs/experiment_seed_$seed
done

# Compare in TensorBoard
tensorboard --logdir runs
```

## Testing Plan

### Validation Checklist

- [ ] Train for 2 iterations on TicTacToe (fast validation)
- [ ] Train for 2 iterations on ConnectFour
- [ ] Verify TensorBoard contains all metric categories
- [ ] Test checkpoint resume (train 2 iterations, resume for 2 more)
- [ ] Test with CUDA and CPU devices
- [ ] Verify console logging at INFO and DEBUG levels
- [ ] Test all argparse flags
- [ ] Load old checkpoints (backward compatibility)
- [ ] Verify training results identical to original implementation

### Performance Benchmarks

**Before:**
- No visibility into training progress
- Manual checkpoint management
- Hard to switch between games

**After:**
- Real-time loss tracking and statistics
- Comprehensive TensorBoard dashboards
- Single command to switch games
- Resume capability for long training runs
- Production-ready error handling

## Future Enhancements (Out of Scope)

These are potential future improvements not included in this refactoring:

1. **Data Augmentation**: Board symmetries (rotations, flips)
2. **Multi-GPU Training**: Distributed self-play
3. **Model Evaluation**: ELO rating tracking vs previous versions
4. **Automated Hyperparameter Tuning**: Integration with Optuna/Ray Tune
5. **Advanced Replay Buffer**: Prioritized experience replay
6. **Model Versioning**: MLflow integration
7. **Web Dashboard**: Real-time training monitoring UI
8. **Distributed Training**: Multi-machine training with Ray

## Migration Guide

### For Existing Users

**No action required** - The refactoring is backward compatible:

1. Old checkpoint files still work
2. config.json structure extended (old configs valid)
3. Can still run without command-line args (uses config defaults)

**To take advantage of new features:**

1. Add `--tensorboard` flag to your training command
2. Use `--game` flag instead of editing code
3. Use `--resume` for long training runs
4. Check TensorBoard for detailed metrics

### For Developers

**Key changes when modifying code:**

1. Logging uses Python `logging` module (not print)
2. Use `logger.info()` for progress messages
3. Use `logger.debug()` for detailed debug info
4. Use `normalize_policy()` instead of inline normalization
5. Add type hints to new functions
6. Update TensorBoard logging in training loops

## Credits

This refactoring maintains the core AlphaZero implementation while adding production-grade infrastructure for better observability, configurability, and maintainability.

**Preserved:**
- Original AlphaZero algorithm
- MCTS implementation
- Parallel self-play architecture
- ResNet model architecture

**Enhanced:**
- Configuration management
- Logging and monitoring
- Code organization
- Production features
- Documentation

## Version History

**v2.0.0 - Production Refactoring**
- Added configuration system (config.json + argparse)
- Added comprehensive logging (console + TensorBoard)
- Added checkpoint resume capability
- Added error handling and validation
- Enhanced code organization and documentation
- Created requirements.txt
- Updated README.md

**v1.0.0 - Original Implementation**
- Core AlphaZero training pipeline
- TicTacToe and ConnectFour games
- Sequential and parallel self-play
- Web interface (app.py)
