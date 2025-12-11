
import os
import time
import torch
import numpy as np
import warnings
from typing import Dict, List

# Suppress warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
warnings.filterwarnings("ignore", category=DeprecationWarning)

from fullpipe import Othello, ResNet, AlphaZeroParallel

def benchmark_config(device_name: str, batch_size: int, num_parallel: int, compile_model: bool = False):
    print(f"\n--- Benchmarking: Batch Size={batch_size}, Parallel Games={num_parallel}, Compile={compile_model} ---")
    
    # 1. Setup
    game = Othello()
    device = torch.device(device_name)
    
    # Use medium ResNet as standard for benchmarking
    model = ResNet(game, num_resBlocks=10, num_hidden=160, device=device)
    if compile_model and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"Compilation failed: {e}")
            
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    args = {
        'num_iterations': 1,
        'num_selfplay_iterations': 1, # Unused for direct call
        'num_epochs': 1, # Unused for direct call
        'batch_size': batch_size,
        'num_parallel_games': num_parallel,
        'num_searches': 32, # Moderate search depth
        'temperature': 1.0,
        'dirichlet_epsilon': 0.25,
        'dirichlet_alpha': 0.3,
        'temperature': 1.0,
        'dirichlet_epsilon': 0.25,
        'dirichlet_alpha': 0.3,
        'C': 2.5,
        'data_loader_workers': 0, # Safer valid default for windows
        'memory_size': 10000,
        'use_amp': True, # Always assume AMP for modern GPU
        'pin_memory': True
    }
    
    az = AlphaZeroParallel(model, optimizer, game, args)
    
    # 2. Benchmark Self-Play (Inference)
    print("  Benchmarking Self-Play (Inference)...")
    try:
        start_time = time.time()
        # Run one iteration of selfPlay (which plays 'num_parallel_games' simultaneously until finished)
        # To get a stable rate per second, we might want to limit it or run just one pass.
        # selfPlay runs full games.
        memory, stats = az.selfPlay()
        end_time = time.time()
        
        duration = end_time - start_time
        total_moves = stats['total_moves']
        moves_per_sec = total_moves / duration
        print(f"    -> Self-Play Speed: {moves_per_sec:.2f} moves/sec (Total moves: {total_moves} in {duration:.2f}s)")
    except RuntimeError as e:
        print(f"    -> Self-Play Failed (OOM?): {e}")
        return None, None
        
    # 3. Benchmark Training
    print("  Benchmarking Training...")
    # Fill memory with dummy data if needed, or use what we just generated
    if len(memory) < batch_size * 5:
        # Augment memory to have enough for a few batches
        needed = batch_size * 10
        replication = (needed // len(memory)) + 1
        training_memory = memory * replication
    else:
        training_memory = memory
        
    try:
        # Warmup
        # az.train(training_memory[:batch_size])
        
        start_time = time.time()
        # Train for fixed number of "epochs" manually or just call train
        # az.train runs one epoch over the dataset.
        train_stats = az.train(training_memory)
        end_time = time.time()
        
        duration = end_time - start_time
        num_batches = train_stats['num_batches']
        batches_per_sec = num_batches / duration
        samples_per_sec = batches_per_sec * batch_size
        print(f"    -> Train Speed: {samples_per_sec:.2f} samples/sec ({batches_per_sec:.2f} batches/sec)")
    except RuntimeError as e:
        print(f"    -> Training Failed (OOM?): {e}")
        return moves_per_sec, None

    return moves_per_sec, samples_per_sec

def main():
    if not torch.cuda.is_available():
        print("CUDA not available. Profiling on CPU is not recommended for performance tuning.")
        return

    device_name = "cuda"
    props = torch.cuda.get_device_properties(device_name)
    print(f"Profiling on {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)")
    
    # Configurations to sweep
    # Batch sizes: powers of 2
    batch_sizes = [128, 256, 512, 1024]
    
    # Parallel games: critical for hiding dispatch latency
    parallel_counts = [32, 64, 128, 256]
    
    results = []
    
    for bs in batch_sizes:
        for para in parallel_counts:
            # Skip obviously mismatched pairs to save time (opt)
            if para > 256 and bs < 256: continue
            
            p_moves, p_train = benchmark_config(device_name, bs, para)
            
            if p_moves is not None and p_train is not None:
                results.append({
                    "batch_size": bs,
                    "num_parallel": para,
                    "self_play_mps": p_moves,
                    "train_sps": p_train,
                    "score": p_moves * 10 + p_train # Arbitrary weighting: moves cost more time usually
                })
                
    # Sort by 'score' or just list bests
    print("\n\n=== Tuning Results ===")
    print(f"{'Batch':<8} {'Parallel':<10} {'Self-Play (mv/s)':<20} {'Train (smp/s)':<20}")
    print("-" * 60)
    
    results.sort(key=lambda x: x['self_play_mps'], reverse=True)
    
    for r in results:
        print(f"{r['batch_size']:<8} {r['num_parallel']:<10} {r['self_play_mps']:<20.2f} {r['train_sps']:<20.2f}")
        
    best_sp = max(results, key=lambda x: x['self_play_mps'])
    best_tr = max(results, key=lambda x: x['train_sps'])
    
    print("\nRecommendations:")
    print(f"  Best Self-Play config: Parallel={best_sp['num_parallel']} (Batch {best_sp['batch_size']})")
    print(f"  Best Training config:  Batch={best_tr['batch_size']} (Parallel {best_tr['num_parallel']})")
    print("\nUse the config that maximizes Self-Play speed as that is usually the bottleneck in AlphaZero.")

if __name__ == "__main__":
    main()
