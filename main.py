import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms, datasets
import os
import matplotlib.pyplot as plt
import pandas as pd

from model import SimpleCNN
from distributed_cnn import get_config

def plot_metrics(epochs, losses, accuracies):
    """Plot training curves for loss and accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot Loss
    ax1.plot(epochs, losses, 'r-', marker='o', linewidth=2, markersize=6)
    ax1.set_title('Training Loss vs Epochs', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)

    # Plot Accuracy
    ax2.plot(epochs, accuracies, 'b-', marker='s', linewidth=2, markersize=6)
    ax2.set_title('Training Accuracy vs Epochs', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(epochs)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Also save the data
    import pandas as pd
    df = pd.DataFrame({
        'epoch': epochs,
        'loss': losses,
        'accuracy': accuracies
    })
    df.to_csv('training_metrics.csv', index=False)
    print("Training curves saved as 'training_curves.png'")
    print("Training metrics saved as 'training_metrics.csv'")

def setup(rank, world_size):
    """Initialize the distributed training environment."""
    # Initialize the process group
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(42)

def cleanup():
    """Clean up the distributed training environment."""
    dist.destroy_process_group()

def train(rank, world_size):
    """Training function for each process."""
    # Set environment variables for this process
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    setup(rank, world_size)

    # Create model and move to GPU if available
    model = SimpleCNN()
    device = rank if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)

    # Wrap model with DDP
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)

    # Create optimizer
    optimizer = optim.SGD(model.parameters(), lr=0.01) # learning rate 
    criterion = nn.CrossEntropyLoss()

    # Create dataset and distributed sampler
    transform = transforms.ToTensor()
    dataset = datasets.CIFAR10("./data", train=True, download=True, transform=transform)

    # Use DistributedSampler to split data across processes
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)

    # Initialize metrics tracking (only on rank 0)
    epochs_list = []
    losses_list = []
    accuracies_list = []

    # Training loop
    for epoch in range(400):
        sampler.set_epoch(epoch)  # Important for shuffling in distributed training

        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            # Accumulate metrics
            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            correct += (predicted == target).sum().item()
            total += target.size(0)

        # Calculate average loss and accuracy for this epoch
        avg_loss = total_loss / len(loader)
        accuracy = correct / total

        # Collect metrics only on rank 0
        if rank == 0:
            epochs_list.append(epoch + 1)
            losses_list.append(avg_loss)
            accuracies_list.append(accuracy)
            print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")

    # Plot metrics only on rank 0
    if rank == 0:
        plot_metrics(epochs_list, losses_list, accuracies_list)

    cleanup()

def main():
    # Get configuration from command line or environment
    rank, world_size = get_config()

    print(f"Starting process with rank {rank}, world_size {world_size}")

    # For single-process execution (when called directly)
    if world_size == 1:
        train(rank, world_size)
    else:
        # For multi-process execution, use spawn
        if torch.cuda.is_available():
            world_size = min(world_size, torch.cuda.device_count())
        mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()