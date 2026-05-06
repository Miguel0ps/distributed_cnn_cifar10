# Distributed CIFAR-10 CNN Training with PyTorch DDP

This project implements distributed training of a CNN on CIFAR-10 using PyTorch's DistributedDataParallel (DDP).

## Files

- `main.py` - Main training script with DDP implementation
- `model.py` - SimpleCNN model definition
- `distributed_cnn.py` - Configuration utilities
- `launch_ddp.py` - Cross-platform launcher script
- `run_ddp.bat` - Windows batch launcher
- `parameter_server.py` - Legacy parameter server (no longer used)
- `training_curves.png` - Generated training curves plot (after running)
- `training_metrics.csv` - Training metrics data (after running)

## Features

- **Distributed Training**: Uses PyTorch DDP for efficient multi-GPU/multi-machine training
- **Automatic Visualization**: Generates loss and accuracy curves after training
- **Data Export**: Saves training metrics to CSV for further analysis
- **GPU Support**: Automatically detects and uses available GPUs

## Visualization

After training completes, the following files are automatically generated:

- **`training_curves.png`**: High-resolution plot showing:
  - Training loss vs epochs (left plot)
  - Training accuracy vs epochs (right plot)
- **`training_metrics.csv`**: Raw training data with columns: epoch, loss, accuracy

The plots use matplotlib with professional styling and are saved at 300 DPI for publication quality.

### Viewing the Plot

To view the generated plot interactively:
```bash
python view_plot.py
```

Or open `training_curves.png` directly in any image viewer.

## Running the Training

### Single Process (for testing)
```bash
python main.py --rank 0 --world_size 1
```

### Multi-Process Training

#### Using Python Launcher (Cross-platform)
```bash
# 2 processes on localhost
python launch_ddp.py 2

# 4 processes on specific address
python launch_ddp.py 4 192.168.1.100 29500
```

#### Using Batch Script (Windows)
```bash
# 2 processes on localhost
run_ddp.bat 2

# 4 processes on specific address
run_ddp.bat 4 192.168.1.100 29500
```

#### Manual Environment Variables
```bash
# Terminal 1
set RANK=0
set WORLD_SIZE=2
set MASTER_ADDR=127.0.0.1
set MASTER_PORT=29500
python main.py

# Terminal 2
set RANK=1
set WORLD_SIZE=2
set MASTER_ADDR=127.0.0.1
set MASTER_PORT=29500
python main.py
```

## Asynchronous Parameter Server + Worker
This project includes an asynchronous parameter-server workflow for LAN training with timing tracking.

- `parameter_server.py` waits for a configured number of workers to connect
- It verifies and waits for manual permission before starting training
- `worker.py` is a single worker file that can be launched on each machine
- Workers train asynchronously without waiting for other workers to complete epochs
- Workers send their local weights and metrics to the server after each epoch
- The server immediately updates the global model with received weights
- Workers can pull updated global weights at any time during training
- Comprehensive timing tracking for each epoch and total training time per worker

### Features
- **Asynchronous Training**: Workers don't wait for synchronization, improving resource utilization
- **Real-time Weight Updates**: Global model updates immediately when receiving worker weights
- **Timing Analytics**: Tracks per-epoch timing and total training time for each worker
- **Enhanced Logging**: CSV output includes worker rank, epoch time, and individual metrics

### Example usage
```bash
# Start the parameter server on the host machine
python parameter_server.py --num_workers 2 --host 0.0.0.0 --port 29500 --epochs 10

# On worker machine 0
python worker.py --rank 0 --num_workers 2 --host 192.168.1.100 --port 29500

# On worker machine 1
python worker.py --rank 1 --num_workers 2 --host 192.168.1.100 --port 29500
```

### Output Files
- **`training_log.csv`**: Contains columns: `epoch`, `worker_rank`, `loss`, `accuracy`, `epoch_time`
- Console output shows real-time timing information for each worker

### Timing Information
The system tracks:
- **Per-epoch timing**: How long each worker takes to complete each epoch
- **Total training time**: Overall duration for each worker to complete all epochs
- **Average epoch time**: Statistical summary of training performance

## Key Changes from RPC to DDP

1. **No Parameter Server**: DDP automatically synchronizes gradients across processes
2. **DistributedSampler**: Automatically splits dataset across processes
3. **DDP Wrapper**: Wraps model for automatic gradient synchronization
4. **Simplified Code**: No manual RPC calls or gradient aggregation

## Architecture

- **Model**: Simple CNN with 2 conv layers and 2 FC layers
- **Dataset**: CIFAR-10 (automatically downloaded)
- **Training**: 2 epochs, SGD optimizer, CrossEntropy loss
- **Batch Size**: 64 per process
- **Data Parallelism**: Each process trains on subset of data

## Requirements

- PyTorch 2.0+
- torchvision
- matplotlib
- pandas
- Python 3.8+

## GPU Support

The code automatically detects and uses GPUs if available. Set `CUDA_VISIBLE_DEVICES` to control which GPUs are used.