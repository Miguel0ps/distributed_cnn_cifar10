#!/usr/bin/env python3
"""
Simple DDP Launcher
Usage: python launch_ddp.py [world_size] [master_addr] [master_port]
"""
import os
import sys
import subprocess

def main():
    world_size = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    master_addr = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
    master_port = sys.argv[3] if len(sys.argv) > 3 else "29500"

    # Set environment variables
    env = os.environ.copy()
    env["WORLD_SIZE"] = str(world_size)
    env["MASTER_ADDR"] = master_addr
    env["MASTER_PORT"] = master_port

    print(f"Launching DDP training with {world_size} processes on {master_addr}:{master_port}")

    # Launch the training script
    cmd = [sys.executable, "main.py"]
    result = subprocess.run(cmd, env=env)

    return result.returncode

if __name__ == "__main__":
    exit(main())