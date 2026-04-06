#!/usr/bin/env python3
"""
DDP Launcher for CIFAR-10 CNN Training
"""
import os
import torch
import torch.multiprocessing as mp
from main import train

def main():
    # Get configuration
    world_size = int(os.environ.get("WORLD_SIZE", 2))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = os.environ.get("MASTER_PORT", "29500")

    # Set environment variables
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    os.environ["WORLD_SIZE"] = str(world_size)

    print(f"Starting DDP training with {world_size} processes...")
    print(f"Master address: {master_addr}:{master_port}")

    if torch.cuda.is_available():
        print(f"Using {torch.cuda.device_count()} GPUs")
        # For GPU training, spawn one process per GPU
        world_size = min(world_size, torch.cuda.device_count())
        mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)
    else:
        print("Using CPU training")
        # For CPU training, spawn multiple processes
        mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()