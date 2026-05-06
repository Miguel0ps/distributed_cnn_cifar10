import argparse
import socket
import struct
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import transforms, datasets
from model import SimpleCNN
import time

HEADER_SIZE = 8


def send_msg(sock, message):
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    length = struct.pack(">Q", len(payload))
    sock.sendall(length + payload)


def recvall(sock, n):
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data


def recv_msg(sock):
    raw_len = recvall(sock, HEADER_SIZE)
    if raw_len is None:
        return None
    msg_len = struct.unpack(">Q", raw_len)[0]
    return pickle.loads(recvall(sock, msg_len))


def state_dict_to_cpu(state_dict):
    return {k: v.cpu() for k, v in state_dict.items()}


def create_loader(data_dir, rank, num_workers, batch_size):
    transform = transforms.ToTensor()
    dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    total_size = len(dataset)
    indices = list(range(total_size))
    local_indices = indices[rank::num_workers]
    sampler = SubsetRandomSampler(local_indices)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    return loader


def train_epoch(model, device, loader, optimizer, criterion):
    model.train()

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

        total_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        correct += (predicted == target).sum().item()
        total += target.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="LAN-friendly worker for asynchronous CIFAR-10 training")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--num_workers", type=int, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--data_dir", type=str, default="./data")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))

    send_msg(sock, {"type": "READY", "rank": args.rank})
    print(f"Worker {args.rank} connected to parameter server at {args.host}:{args.port}")

    message = recv_msg(sock)
    if message is None or message.get("type") != "START":
        raise RuntimeError("Did not receive a valid START message from the server")

    config = message["config"]
    model = SimpleCNN().to(device)
    model.load_state_dict(message["weights"])
    optimizer = optim.SGD(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    loader = create_loader(config["data_dir"], args.rank, args.num_workers, config["batch_size"])

    print(f"Worker {args.rank} starting asynchronous training for {config['epochs']} epochs")

    epoch_times = []
    training_start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        epoch_start_time = time.time()

        loss, accuracy = train_epoch(model, device, loader, optimizer, criterion)

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_duration)

        print(f"Worker {args.rank} epoch {epoch}: loss={loss:.4f}, accuracy={accuracy:.4f}, time={epoch_duration:.2f}s")

        # Send weights to server (asynchronous - don't wait for response)
        send_msg(
            sock,
            {
                "type": "WEIGHTS",
                "rank": args.rank,
                "epoch": epoch,
                "weights": state_dict_to_cpu(model.state_dict()),
                "loss": loss,
                "accuracy": accuracy,
                "epoch_time": epoch_duration,
            },
        )

        # Try to receive updated weights from server (non-blocking)
        try:
            sock.settimeout(0.1)  # Short timeout to check for updates
            update = recv_msg(sock)
            if update and update.get("type") == "UPDATE":
                model.load_state_dict(update["weights"])
                print(f"Worker {args.rank} loaded updated weights for epoch {epoch}")
        except socket.timeout:
            # No update available, continue with current weights
            pass
        finally:
            sock.settimeout(None)  # Reset to blocking mode

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time

    # Send completion message with timing information
    send_msg(sock, {
        "type": "DONE",
        "rank": args.rank,
        "epoch_times": epoch_times,
        "total_training_time": total_training_time
    })

    sock.close()
    print(f"Worker {args.rank} finished training in {total_training_time:.2f}s and disconnected.")


if __name__ == "__main__":
    main()
