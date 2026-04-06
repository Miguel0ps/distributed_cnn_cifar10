import os
import argparse

def get_config():
    parser = argparse.ArgumentParser()

    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--world_size", type=int, default=None)
    parser.add_argument("--master_addr", type=str, default=None)
    parser.add_argument("--master_port", type=str, default=None)

    args = parser.parse_args()

    # For multiprocessing spawn, rank and world_size might be passed differently
    rank = int(os.environ.get("RANK", args.rank if args.rank is not None else 0))
    world_size = int(os.environ.get("WORLD_SIZE", args.world_size if args.world_size is not None else 1))
    master_addr = os.environ.get("MASTER_ADDR", args.master_addr if args.master_addr else "127.0.0.1")
    master_port = os.environ.get("MASTER_PORT", args.master_port if args.master_port else "29500")

    # Set environment variables for distributed training
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    return rank, world_size